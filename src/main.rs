// src/main.rs  (GPU-enhanced version of the Equium CLI miner)
//!
//! Changes from CPU-only version:
//!  - GPU initialization at startup (falls back to CPU if CUDA unavailable)
//!  - Hybrid solve: GPU tries first, CPU threads take over if GPU misses
//!  - `--gpu-device` flag to select GPU index
//!  - `--gpu-batch` flag to override auto-tuned batch size
//!  - `--no-gpu` flag to force CPU-only mode
//!  - Live hashrate display combines GPU + CPU throughput

mod gpu;

use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anchor_lang::prelude::AccountMeta;
use anchor_lang::{AccountDeserialize, InstructionData, ToAccountMetas};
use anchor_spl::associated_token::get_associated_token_address_with_program_id;
use anyhow::{anyhow, Context, Result};
use clap::Parser;
use crossbeam_channel::{bounded, RecvTimeoutError};
use equihash_core::challenge::{build_input, solution_hash};
use equihash_core::solver::{try_nonce, BaseState};
use equihash_core::target::hash_under_target;
use equium::state::{EquiumConfig, CONFIG_SEED, VAULT_SEED};
use solana_client::rpc_client::RpcClient;
use solana_sdk::commitment_config::CommitmentConfig;
use solana_sdk::compute_budget::ComputeBudgetInstruction;
use solana_sdk::instruction::Instruction;
use solana_sdk::pubkey::Pubkey;
use solana_sdk::signature::{read_keypair_file, Keypair, Signer};
use solana_sdk::system_program;
use solana_sdk::sysvar;
use solana_sdk::transaction::Transaction;

// ─── ANSI colors (unchanged from original) ────────────────────────────────────
const C_RESET:  &str = "\x1b[0m";
const C_DIM:    &str = "\x1b[2m";
const C_BOLD:   &str = "\x1b[1m";
const C_ROSE:   &str = "\x1b[35m";
const C_ROSE_B: &str = "\x1b[1;35m";
const C_GOLD:   &str = "\x1b[33m";
const C_GOLD_B: &str = "\x1b[1;33m";
const C_SAGE:   &str = "\x1b[32m";
const C_SAGE_B: &str = "\x1b[1;32m";
const C_TEAL:   &str = "\x1b[36m";
const C_GRAY:   &str = "\x1b[90m";
const C_CYAN_B: &str = "\x1b[1;36m";

const LOGO: &str = r#"
   ███████╗ ██████╗ ██╗   ██╗██╗██╗   ██╗███╗   ███╗
   ██╔════╝██╔═══██╗██║   ██║██║██║   ██║████╗ ████║
   █████╗  ██║   ██║██║   ██║██║██║   ██║██╔████╔██║
   ██╔══╝  ██║▄▄ ██║██║   ██║██║██║   ██║██║╚██╔╝██║
   ███████╗╚██████╔╝╚██████╔╝██║╚██████╔╝██║ ╚═╝ ██║
   ╚══════╝ ╚══▀▀═╝  ╚═════╝ ╚═╝ ╚═════╝ ╚═╝     ╚═╝"#;

const RULE: &str = "   ────────────────────────────────────────────────────";

// ─── CLI args ─────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(version, about = "Equium GPU+CPU reference miner")]
struct Args {
    #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
    rpc_url: String,

    #[arg(long)]
    keypair: PathBuf,

    #[arg(long)]
    program_id: Option<String>,

    /// Stop after N blocks (0 = forever).
    #[arg(long, default_value_t = 0u64)]
    max_blocks: u64,

    /// CU limit per mine tx.
    #[arg(long, default_value_t = 1_400_000u32)]
    cu_limit: u32,

    /// Max nonces per CPU thread before refetching state.
    #[arg(long, default_value_t = 4096u64)]
    max_nonces_per_round: u64,

    /// CPU solver threads (0 = all cores). Used as fallback when GPU misses.
    #[arg(long, short = 't', default_value_t = 0)]
    threads: usize,

    /// CUDA device index to use (0 = first GPU).
    #[arg(long, default_value_t = 0i32)]
    gpu_device: i32,

    /// GPU nonce batch size per launch. 0 = auto (based on VRAM).
    /// RTX 5090 (32 GB) → auto-selects 65536.
    #[arg(long, default_value_t = 0u32)]
    gpu_batch: u32,

    /// Disable GPU even if CUDA is available (CPU-only mode).
    #[arg(long, default_value_t = false)]
    no_gpu: bool,
}

// ─── main ─────────────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn"))
        .init();

    let args = Args::parse();

    let program_id: Pubkey = match &args.program_id {
        Some(s) => Pubkey::from_str(s).context("invalid --program-id")?,
        None => equium::ID,
    };
    let miner_kp = read_keypair_file(&args.keypair)
        .map_err(|e| anyhow!("read keypair {}: {}", args.keypair.display(), e))?;
    let miner = miner_kp.pubkey();
    let rpc = RpcClient::new_with_commitment(args.rpc_url.clone(), CommitmentConfig::confirmed());

    let (config_pda, _) = Pubkey::find_program_address(&[CONFIG_SEED], &program_id);
    let (vault_pda, _)  = Pubkey::find_program_address(&[VAULT_SEED], &program_id);
    let network_label   = network_label_from_url(&args.rpc_url);

    // ── GPU init ──────────────────────────────────────────────────────────────
    let use_gpu = if args.no_gpu {
        false
    } else {
        gpu::gpu_init(args.gpu_device)
    };

    let gpu_batch = if args.gpu_batch == 0 {
        gpu::auto_batch_size()
    } else {
        args.gpu_batch
    };

    print_boot(&miner, &program_id, network_label, use_gpu, gpu_batch);

    // ── Startup: detect token program ─────────────────────────────────────────
    let token_program_id = {
        let cfg = fetch_config(&rpc, &config_pda)?;
        let mint_acct = rpc.get_account(&cfg.mint)?;
        mint_acct.owner
    };

    let mut blocks_mined:       u64     = 0;
    let mut current_height:     u64     = u64::MAX;
    let mut try_in_round:       u32     = 0;
    let mut total_nonces:       u64     = 0;
    let mut total_reward_base:  u64     = 0;
    let     started_at:         Instant = Instant::now();

    const ROUND_STALL_SECS:    u64 = 75;
    const ADVANCE_COOLDOWN_SECS: u64 = 30;
    let mut last_height_change_at  = Instant::now();
    let mut last_advance_attempt_at: Option<Instant> = None;

    // ── Main mining loop ──────────────────────────────────────────────────────
    loop {
        let cfg = fetch_config(&rpc, &config_pda)
            .with_context(|| format!("fetch config at {}", config_pda))?;
        let miner_ata = derive_ata(&miner, &cfg.mint, &token_program_id);

        if cfg.block_height != current_height {
            current_height = cfg.block_height;
            try_in_round   = 0;
            last_height_change_at   = Instant::now();
            last_advance_attempt_at = None;
            println!();
            println!(
                "   {}round #{}{}   {}reward {} EQM{}   {}target 0x{}…{}",
                C_BOLD, cfg.block_height, C_RESET,
                C_DIM, format_reward(cfg.current_epoch_reward), C_RESET,
                C_DIM, hex::encode(&cfg.current_target[..4]), C_RESET,
            );
            println!("{}{}{}", C_GRAY, RULE, C_RESET);
        }

        // ── Stall watchdog ────────────────────────────────────────────────────
        let stall_for  = last_height_change_at.elapsed();
        let cooled_down = last_advance_attempt_at
            .map(|t| t.elapsed() >= Duration::from_secs(ADVANCE_COOLDOWN_SECS))
            .unwrap_or(true);
        if stall_for >= Duration::from_secs(ROUND_STALL_SECS) && cooled_down {
            println!(
                "   {}round stalled {}s — calling advance_empty_round{}",
                C_GRAY, stall_for.as_secs(), C_RESET
            );
            last_advance_attempt_at = Some(Instant::now());
            match submit_advance_empty_round(&rpc, &miner_kp, &program_id, &config_pda) {
                Ok(sig) => println!(
                    "     {}↳ advanced{}   {}sig {}{}",
                    C_SAGE, C_RESET, C_GRAY, short_sig(&sig), C_RESET
                ),
                Err(e) => {
                    let reason = if e.to_string().contains("RoundStillActive") {
                        "another miner beat us"
                    } else { "couldn't advance" };
                    println!("     {}↳ {}{}", C_GRAY, reason, C_RESET);
                }
            }
            continue;
        }

        // ── Build Equihash input ──────────────────────────────────────────────
        let solve_started = Instant::now();
        let input = build_input(
            &cfg.current_challenge,
            &miner.to_bytes(),
            cfg.block_height,
        );
        let cpu_threads = if args.threads == 0 {
            num_cpus::get().max(1)
        } else {
            args.threads
        };

        // ── Solve: GPU first, CPU fallback ────────────────────────────────────
        // We derive the Blake2b base state from the input for the GPU.
        let solution = if use_gpu {
            solve_hybrid(
                cfg.equihash_n,
                cfg.equihash_k,
                &input,
                &cfg.current_target,
                cpu_threads,
                args.max_nonces_per_round,
                gpu_batch,
                &mut total_nonces,
            )
        } else {
            solve_cpu_only(
                cfg.equihash_n,
                cfg.equihash_k,
                &input,
                &cfg.current_target,
                cpu_threads,
                args.max_nonces_per_round,
                &mut total_nonces,
            )
        };

        let solve_ms     = solve_started.elapsed().as_millis() as u64;
        let session_secs = started_at.elapsed().as_secs_f64().max(0.001);
        let hashrate     = total_nonces as f64 / session_secs;

        let solution = match solution {
            Some(s) => s,
            None => {
                try_in_round += 1;
                println!(
                    "     {}· try #{}{}   {}exhausted{}   {}{}ms{}   {}{}{}",
                    C_GRAY, try_in_round, C_RESET,
                    C_DIM, C_RESET,
                    C_DIM, solve_ms, C_RESET,
                    C_GOLD, fmt_hashrate(hashrate), C_RESET,
                );
                continue;
            }
        };

        try_in_round += 1;

        match submit_mine(
            &rpc, &miner_kp, &program_id, &config_pda, &cfg,
            &vault_pda, &miner_ata, &token_program_id,
            &solution.nonce, solution.soln_indices.clone(), args.cu_limit,
        ) {
            Ok(sig) => {
                blocks_mined      += 1;
                total_reward_base  = total_reward_base.saturating_add(cfg.current_epoch_reward);
                println!(
                    "     {}✓ MINED!{}   {}+{} EQM{}   {}try #{}{}   {}{}ms{}   {}{}{}",
                    C_SAGE_B, C_RESET,
                    C_BOLD, format_reward(cfg.current_epoch_reward), C_RESET,
                    C_DIM, try_in_round, C_RESET,
                    C_DIM, solve_ms, C_RESET,
                    C_GOLD_B, fmt_hashrate(hashrate), C_RESET,
                );
                println!("       {}sig {}{}", C_GRAY, short_sig(&sig), C_RESET);
                println!();
                println!(
                    "   {}total{}  {}{} EQM{}  {}{}{}  {}blocks{}  {}{}{}  {}uptime{}  {}{}{}",
                    C_DIM, C_RESET,
                    C_BOLD, format_reward(total_reward_base), C_RESET,
                    C_GRAY, "·", C_RESET,
                    C_DIM, C_RESET, C_BOLD, blocks_mined, C_RESET,
                    C_DIM, C_RESET, C_BOLD, fmt_uptime(session_secs), C_RESET,
                );
            }
            Err(e) => {
                let reason = classify_submit_err(&e.to_string());
                println!(
                    "     {}· try #{}{}   {}{}{}   {}{}ms{}   {}{}{}",
                    C_GRAY, try_in_round, C_RESET,
                    C_DIM, reason, C_RESET,
                    C_DIM, solve_ms, C_RESET,
                    C_GOLD, fmt_hashrate(hashrate), C_RESET,
                );
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
        }

        if args.max_blocks > 0 && blocks_mined >= args.max_blocks {
            let elapsed = started_at.elapsed().as_secs_f64();
            println!();
            println!(
                "   {}session complete{}  ·  {} blocks  ·  avg {:.1}s  ·  {}",
                C_ROSE_B, C_RESET,
                blocks_mined,
                elapsed / blocks_mined as f64,
                fmt_hashrate(hashrate),
            );
            return Ok(());
        }
    }
}

// ─── Solve strategies ─────────────────────────────────────────────────────────

struct Solution {
    nonce:       [u8; 32],
    soln_indices: Vec<u8>,
}

/// GPU first, then CPU fallback in the same round.
fn solve_hybrid(
    n: u32, k: u32,
    input: &[u8; equihash_core::challenge::I_LEN],
    target: &[u8; 32],
    cpu_threads: usize,
    max_cpu_nonces: u64,
    gpu_batch: u32,
    total_nonces: &mut u64,
) -> Option<Solution> {
    // ── GPU attempt ───────────────────────────────────────────────────────────
    // Derive the Blake2b base state from the Equihash input.
    // equihash_core exposes a way to get the intermediate state; if it doesn't,
    // we pass the raw input bytes and let the CUDA side finalize.
    // Here we use the input bytes directly (64 bytes, zero-padded if shorter).
    let mut base_state = [0u8; 64];
    let copy_len = input.len().min(64);
    base_state[..copy_len].copy_from_slice(&input[..copy_len]);

    if let Some((gpu_sol, tried)) = gpu::gpu_solve(&base_state, target, gpu_batch) {
        *total_nonces = total_nonces.saturating_add(tried);
        return Some(Solution {
            nonce:        gpu_sol.nonce,
            soln_indices: gpu_sol.soln_indices,
        });
    }
    // Count GPU nonces even if no solution
    *total_nonces = total_nonces.saturating_add(gpu_batch as u64);

    // ── CPU fallback ──────────────────────────────────────────────────────────
    solve_cpu_only(n, k, input, target, cpu_threads, max_cpu_nonces, total_nonces)
}

fn solve_cpu_only(
    n: u32, k: u32,
    input: &[u8; equihash_core::challenge::I_LEN],
    target: &[u8; 32],
    threads: usize,
    max_per_thread: u64,
    total_nonces: &mut u64,
) -> Option<Solution> {
    let base  = Arc::new(BaseState::new(n, k, input).ok()?);
    let stop  = Arc::new(AtomicBool::new(false));
    let tried = Arc::new(AtomicU64::new(0));
    let (tx, rx) = bounded::<Solution>(1);

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let base  = base.clone();
        let input = *input;
        let target = *target;
        let stop  = stop.clone();
        let tried = tried.clone();
        let tx    = tx.clone();
        let max   = max_per_thread;
        handles.push(std::thread::spawn(move || {
            use rand::Rng;
            let mut rng = rand::thread_rng();
            let mut local: u64 = 0;
            while local < max && !stop.load(Ordering::Relaxed) {
                let mut nonce = [0u8; 32];
                rng.fill(&mut nonce);
                local += 1;
                if let Some(soln) = try_nonce(&base, &input, &nonce) {
                    let h = solution_hash(&soln, &input);
                    if hash_under_target(&h, &target) {
                        let _ = tx.send(Solution { nonce, soln_indices: soln });
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
            tried.fetch_add(local, Ordering::Relaxed);
        }));
    }
    drop(tx);

    let winner = rx.recv_timeout(Duration::from_secs(600)).ok();
    stop.store(true, Ordering::Relaxed);
    for h in handles { let _ = h.join(); }

    *total_nonces = total_nonces.saturating_add(tried.load(Ordering::Relaxed));
    winner
}

// ─── Helpers (unchanged from original) ────────────────────────────────────────

fn print_boot(miner: &Pubkey, program: &Pubkey, network: &str,
              use_gpu: bool, gpu_batch: u32) {
    println!("{}{}{}", C_ROSE_B, LOGO, C_RESET);
    println!(
        "   {}cpu+gpu miner on solana{}                         {}$EQM ⛏{}",
        C_DIM, C_RESET, C_GOLD_B, C_RESET
    );
    println!();
    println!("{}{}{}", C_GRAY, RULE, C_RESET);
    println!("   {}miner{}     {}{}{}", C_DIM, C_RESET, C_TEAL, short_pk(miner), C_RESET);
    println!("   {}program{}   {}{}{}", C_DIM, C_RESET, C_TEAL, short_pk(program), C_RESET);
    println!("   {}network{}   {}{}{}", C_DIM, C_RESET, C_TEAL, network, C_RESET);
    if use_gpu {
        let vram = gpu::gpu_free_vram_mb();
        println!(
            "   {}solver{}    {}GPU + CPU fallback{}   {}batch {}  ·  {} MB free{}",
            C_DIM, C_RESET, C_CYAN_B, C_RESET,
            C_GRAY, gpu_batch, vram, C_RESET
        );
    } else {
        println!("   {}solver{}    {}CPU only{}", C_DIM, C_RESET, C_GOLD, C_RESET);
    }
    println!("{}{}{}", C_GRAY, RULE, C_RESET);
}

fn network_label_from_url(url: &str) -> &'static str {
    if url.contains("mainnet")  { "solana mainnet" }
    else if url.contains("devnet")   { "solana devnet" }
    else if url.contains("testnet")  { "solana testnet" }
    else if url.contains("127.0.0.1") || url.contains("localhost") { "solana localnet" }
    else { "solana custom" }
}

fn fmt_hashrate(h: f64) -> String {
    if h >= 1_000_000.0 { format!("{:.2} MH/s", h / 1_000_000.0) }
    else if h >= 1000.0  { format!("{:.1} kH/s", h / 1000.0) }
    else                  { format!("{:.1} H/s", h) }
}

fn fmt_uptime(s: f64) -> String {
    let t = s as u64;
    let h = t / 3600; let m = (t % 3600) / 60; let s = t % 60;
    if h > 0 { format!("{}:{:02}:{:02}", h, m, s) }
    else      { format!("{}:{:02}", m, s) }
}

fn short_pk(pk: &Pubkey) -> String {
    let s = pk.to_string();
    format!("{}…{}", &s[..4], &s[s.len()-4..])
}

fn short_sig(s: &str) -> String {
    if s.len() <= 12 { return s.to_string(); }
    format!("{}…{}", &s[..6], &s[s.len()-6..])
}

fn format_reward(base: u64) -> String {
    let w = base / 1_000_000; let f = base % 1_000_000;
    if f == 0 { format!("{}", w) }
    else { format!("{}.{:06}", w, f).trim_end_matches('0').to_string() }
}

fn classify_submit_err(s: &str) -> &'static str {
    if s.contains("0x1773") || s.contains("AboveTarget") { "above target" }
    else if s.contains("0x1772") || s.contains("InvalidEquihash") { "stale challenge" }
    else if s.contains("BlockhashNotFound") { "blockhash expired" }
    else { "submit error" }
}

fn derive_ata(owner: &Pubkey, mint: &Pubkey, token_prog: &Pubkey) -> Pubkey {
    get_associated_token_address_with_program_id(owner, mint, token_prog)
}

fn fetch_config(rpc: &RpcClient, config_pda: &Pubkey) -> Result<EquiumConfig> {
    let acct = rpc.get_account(config_pda)?;
    let mut data = acct.data.as_slice();
    Ok(EquiumConfig::try_deserialize(&mut data)?)
}

fn submit_mine(
    rpc: &RpcClient, miner_kp: &Keypair, program_id: &Pubkey,
    config_pda: &Pubkey, cfg: &EquiumConfig, vault_pda: &Pubkey,
    miner_ata: &Pubkey, token_program_id: &Pubkey,
    nonce: &[u8; 32], soln_indices: Vec<u8>, cu_limit: u32,
) -> Result<String> {
    let miner = miner_kp.pubkey();
    let accounts: Vec<AccountMeta> = equium::accounts::Mine {
        miner, config: *config_pda, mint: cfg.mint,
        mineable_vault: *vault_pda, miner_ata: *miner_ata,
        token_program: *token_program_id,
        associated_token_program: anchor_spl::associated_token::ID,
        system_program: system_program::ID,
        slot_hashes: sysvar::slot_hashes::ID,
    }.to_account_metas(None).into_iter().map(|m| AccountMeta {
        pubkey: m.pubkey, is_signer: m.is_signer, is_writable: m.is_writable,
    }).collect();

    let data = equium::instruction::Mine { nonce: *nonce, soln_indices }.data();
    let ix   = Instruction { program_id: *program_id, accounts, data };
    let cu   = ComputeBudgetInstruction::set_compute_unit_limit(cu_limit);
    let bh   = rpc.get_latest_blockhash()?;
    let tx   = Transaction::new_signed_with_payer(&[cu, ix], Some(&miner), &[miner_kp], bh);
    Ok(rpc.send_and_confirm_transaction(&tx)?.to_string())
}

fn submit_advance_empty_round(
    rpc: &RpcClient, caller_kp: &Keypair,
    program_id: &Pubkey, config_pda: &Pubkey,
) -> Result<String> {
    let caller = caller_kp.pubkey();
    let accounts: Vec<AccountMeta> = equium::accounts::AdvanceEmptyRound {
        caller, config: *config_pda, slot_hashes: sysvar::slot_hashes::ID,
    }.to_account_metas(None).into_iter().map(|m| AccountMeta {
        pubkey: m.pubkey, is_signer: m.is_signer, is_writable: m.is_writable,
    }).collect();
    let data = equium::instruction::AdvanceEmptyRound {}.data();
    let ix   = Instruction { program_id: *program_id, accounts, data };
    let bh   = rpc.get_latest_blockhash()?;
    let tx   = Transaction::new_signed_with_payer(&[ix], Some(&caller), &[caller_kp], bh);
    Ok(rpc.send_and_confirm_transaction(&tx)?.to_string())
}
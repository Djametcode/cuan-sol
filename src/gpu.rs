// src/gpu.rs
//! Safe Rust wrapper around the CUDA Equihash solver (equihash_solver.cu).
//!
//! The CUDA library is linked statically via build.rs. If CUDA is not
//! available at compile time or runtime, all functions return `None` /
//! `Err` and the miner falls back to CPU threads automatically.

use anyhow::{anyhow, Result};
use std::sync::OnceLock;

// ─── FFI declarations (must match extern "C" in equihash_solver.cu) ──────────

#[allow(dead_code)]
mod ffi {
    extern "C" {
        /// Initialize CUDA device. Returns 0 on success, -1 on failure.
        pub fn gpu_init(device_index: i32) -> i32;

        /// Solve a batch of nonces on GPU.
        /// Returns 1 if solution found, 0 if not.
        pub fn gpu_solve_batch(
            base_state_bytes: *const u8,  // 64 bytes Blake2b state
            target:           *const u8,  // 32 bytes target
            batch_size:       u32,
            out_nonce:        *mut u8,    // 32 bytes output nonce
            out_indices:      *mut u8,    // 32 * 4 = 128 bytes output indices
            out_nonces_tried: *mut u64,
        ) -> i32;

        /// Return free GPU VRAM in bytes.
        pub fn gpu_free_vram() -> u64;
    }
}

// ─── GPU availability (checked once at startup) ───────────────────────────────

static GPU_AVAILABLE: OnceLock<bool> = OnceLock::new();

/// Initialize GPU. Returns true if a CUDA device is available and ready.
/// Safe to call multiple times — only initializes once.
pub fn gpu_init(device_index: i32) -> bool {
    *GPU_AVAILABLE.get_or_init(|| {
        // Feature gate: if compiled without CUDA support, always false.
        #[cfg(feature = "cuda")]
        {
            let ret = unsafe { ffi::gpu_init(device_index) };
            ret == 0
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device_index;
            false
        }
    })
}

pub fn gpu_available() -> bool {
    GPU_AVAILABLE.get().copied().unwrap_or(false)
}

/// Free GPU VRAM in MB (for display / batch-size tuning).
pub fn gpu_free_vram_mb() -> u64 {
    if !gpu_available() {
        return 0;
    }
    #[cfg(feature = "cuda")]
    {
        unsafe { ffi::gpu_free_vram() / 1024 / 1024 }
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

// ─── Solution type ────────────────────────────────────────────────────────────

pub struct GpuSolution {
    pub nonce:       [u8; 32],
    pub soln_indices: Vec<u8>,
}

// ─── Main GPU solve entry point ───────────────────────────────────────────────

/// Try to solve Equihash for the given base Blake2b state and target.
///
/// `base_state` must be the 64-byte Blake2b hash state after absorbing the
/// Equihash input (challenge || miner_pubkey || block_height), matching what
/// `equihash_core::challenge::build_input` + Blake2b produces.
///
/// `batch_size` controls how many nonces are tried per GPU launch.
/// Auto-tune based on VRAM: ~1 GB VRAM → 8192 nonces, 24 GB → 131072.
///
/// Returns `Some(solution)` if found, `None` if no valid nonce in batch.
pub fn gpu_solve(
    base_state: &[u8; 64],
    target:     &[u8; 32],
    batch_size: u32,
) -> Option<(GpuSolution, u64)> {
    if !gpu_available() {
        return None;
    }

    let mut out_nonce   = [0u8; 32];
    let mut out_indices = [0u8; 128]; // 32 u32 indices = 128 bytes
    let mut nonces_tried: u64 = 0;

    #[cfg(feature = "cuda")]
    let found = unsafe {
        ffi::gpu_solve_batch(
            base_state.as_ptr(),
            target.as_ptr(),
            batch_size,
            out_nonce.as_mut_ptr(),
            out_indices.as_mut_ptr(),
            &mut nonces_tried,
        )
    };

    #[cfg(not(feature = "cuda"))]
    let found = 0i32;

    if found == 1 {
        Some((
            GpuSolution {
                nonce: out_nonce,
                soln_indices: out_indices.to_vec(),
            },
            nonces_tried,
        ))
    } else {
        None
    }
}

/// Auto-tune batch size based on available VRAM.
/// RTX 5090 has 32 GB → we can launch very large batches.
pub fn auto_batch_size() -> u32 {
    let vram_mb = gpu_free_vram_mb();
    match vram_mb {
        0         => 4_096,    // fallback / CPU
        1..=4095  => 4_096,
        4096..=8191  => 8_192,
        8192..=15999 => 16_384,
        16000..=23999 => 32_768,
        24000..=u64::MAX => 65_536,  // RTX 5090 32 GB → large batches
    }
}
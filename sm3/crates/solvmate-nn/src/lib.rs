//! Zero-dependency neural network, arena autograd, Apple Accelerate AMX GEMM,
//! `GINEConv` molecular encoder, `AdamW` optimizer, and weighted least-squares ranker.
//!
//! All code is safe Rust except the ~15-line macOS `Accelerate.framework` `cblas_sgemm`
//! FFI binding in [`blas`].

pub mod autograd;
pub mod blas;
pub mod gnn;
pub mod optim;
pub mod rank;
pub mod rng;

pub use autograd::{Param, Tape, Var};
pub use blas::{gemm, gemm_fallback, using_accelerate};
pub use gnn::{BatchedGraph, GatedAttentionReadout, GineLayer, LayerNorm, Linear, MolEncoder};
pub use optim::{AdamW, AdamWConfig};
pub use rank::{AnchorObs, PairwiseObs, solve_least_squares};
pub use rng::Rng;

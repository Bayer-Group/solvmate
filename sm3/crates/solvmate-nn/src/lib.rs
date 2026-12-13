#![cfg_attr(not(target_os = "macos"), forbid(unsafe_code))]

//! Zero-dependency neural network, arena autograd, Apple Accelerate AMX GEMM,
//! `GINEConv` molecular encoder, Siamese antisymmetric solubility model, `f16` checkpoints,
//! `AdamW` optimizer, `BigSolDB` 2.2 trainer/evaluator, and weighted least-squares ranker.
//!
//! All code is safe Rust except the ~15-line macOS `Accelerate.framework` `cblas_sgemm`
//! FFI binding in [`blas`].

pub mod autograd;
pub mod blas;
pub mod checkpoint;
pub mod dataset;
pub mod external;
pub mod gnn;
pub mod model;
pub mod optim;
pub mod rank;
pub mod rng;
pub mod train;

pub use autograd::{Param, Tape, Var};
pub use blas::{gemm, gemm_fallback, using_accelerate};
pub use checkpoint::{
    CheckpointError, CheckpointHeader, WeightDtype, decode_checkpoint, encode_checkpoint,
    f16_to_f32, f32_to_f16,
};
pub use dataset::{
    EvalMetrics, Observation, SolubilityDataset, SoluteSplit, evaluate_model, kendall_tau_b,
    parent_connectivity_key, parent_molecule, spearman_rho,
};
pub use external::{
    ExternalDataset, ExternalEvalReport, ExternalObs, ExternalSolute, ExternalSoluteResult,
    NUM_SIM_BINS, SimAggregation, SimilarityBinReport, SimilarityStats, TrainExclusionIndex,
    aggregate_by_bins, aggregate_solute_metrics, evaluate_external, similarity_bin_index,
};
pub use gnn::{BatchedGraph, GatedAttentionReadout, GineLayer, LayerNorm, Linear, MolEncoder};
pub use model::{
    ModelConfig, RankedSolventResult, SolvmateModel, TCurveSeries, TempHead, TrainingBatch,
    VAN_T_HOFF_KJ_PER_B, encode_temp_features, encode_thermo_basis,
};
pub use optim::{AdamW, AdamWConfig};
pub use rank::{AnchorObs, PairwiseObs, solve_least_squares};
pub use rng::Rng;
pub use train::{TrainConfig, TrainSummary, train_model};

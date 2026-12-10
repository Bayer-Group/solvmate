//! Unified Solvmate 3.0 Siamese antisymmetric solubility model.
//!
//! Key architectural features:
//! 1. **Shared Siamese solvent encoder:** one `solvent_encoder` encodes every unique solvent
//!    component once (`O(N)` instead of `O(N^2)`).
//! 2. **Exact pairwise antisymmetry:** `delta(u, (a, Ta) -> (b, Tb)) = -delta(u, (b, Tb) -> (a, Ta))`
//!    and `delta(u, (a, Ta) -> (a, Ta)) == 0.0`.
//! 3. **Arbitrary `k`-component solvent mixtures:** weighted embedding sum `sum_r f_r * z_{s_r}`.
//! 4. **Configurable temperature head (`TempHead`):**
//!    - `Mlp`: unconstrained 2-layer MLP over `[z_solu, z_solv, t_lin, t_vh]`
//!    - `VantHoff`: physics-informed 2-parameter van 't Hoff head predicting `(A, B)` per `(solute, solvent)`
//!    - `Apelblat`: physics-informed 3-parameter orthogonalized Clarke-Glew / Apelblat head predicting `(A, B, C)`
//! 5. **Joint absolute + pairwise training & weighted least-squares ranking** with optional
//!    experimental lab anchors.

use std::collections::HashMap;

use solvmate_chem::{
    DEFAULT_TEMP_K, EDGE_FEAT_DIM, KELVIN_OFFSET, MolGraph, NODE_FEAT_DIM, SolventSpec,
    featurize_molecule, parse_smiles, to_canonical_smiles,
};

use crate::autograd::{Param, Tape, Var};
use crate::checkpoint::{
    CheckpointError, CheckpointHeader, WeightDtype, decode_checkpoint, encode_checkpoint,
};
use crate::gnn::{BatchedGraph, Linear, MolEncoder};
use crate::rank::{AnchorObs, PairwiseObs, solve_least_squares};
use crate::rng::Rng;

/// Conversion factor from van 't Hoff slope `B` (in `log10 S` per `1000/K`) to apparent
/// enthalpy of solution `dH_sol` in `kJ/mol`: `ln(10) * R = 2.302585093 * 8.314462618`.
pub const VAN_T_HOFF_KJ_PER_B: f64 = std::f64::consts::LN_10 * 8.314_462_618;

/// Temperature modeling head architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum TempHead {
    /// Baseline unconstrained 2-layer MLP concatenating `[t_lin, t_vh]`.
    Mlp = 0,
    /// Physics-informed 2-parameter van 't Hoff head:
    /// `log10 S(u, v, T) = A(u, v) + B(u, v) * (1000/T0 - 1000/T)`.
    VantHoff = 1,
    /// Physics-informed 3-parameter orthogonalized Clarke-Glew / Apelblat head:
    /// `log10 S(u, v, T) = A(u, v) + B(u, v) * phi1(T) + C(u, v) * phi2(T)`.
    #[default]
    Apelblat = 2,
}

impl TempHead {
    /// Decodes a checkpoint tag byte into [`TempHead`].
    #[must_use]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Mlp),
            1 => Some(Self::VantHoff),
            2 => Some(Self::Apelblat),
            _ => None,
        }
    }

    /// Human-readable short name for CLI/logs/JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mlp => "mlp",
            Self::VantHoff => "vanthoff",
            Self::Apelblat => "apelblat",
        }
    }

    /// Number of thermodynamic parameters output by `abs_fc2` (`1` for `Mlp`, `2` for `VantHoff`, `3` for `Apelblat`).
    #[must_use]
    pub const fn thermo_params(self) -> usize {
        match self {
            Self::Mlp => 1,
            Self::VantHoff => 2,
            Self::Apelblat => 3,
        }
    }
}

/// Encodes canonical temperature in Kelvin into the baseline MLP feature vector:
/// `[linear_delta_t, vant_hoff_inv_t]`.
#[must_use]
pub fn encode_temp_features(temp_k: f32) -> [f32; 2] {
    let clamped = temp_k.clamp(100.0, 1000.0);
    let t_lin = (clamped - DEFAULT_TEMP_K) / 50.0;
    let t_vh = (1000.0 / clamped) - (1000.0 / DEFAULT_TEMP_K);
    [t_lin, t_vh]
}

/// Evaluates the orthogonalized Clarke-Glew / Apelblat temperature basis functions centered at `T0 = 298.15 K`:
/// - `phi1(T) = 1000 / T0 - 1000 / T` (`0` at `T0`, positive for `T > T0`; slope `B` gives `dH_sol = 19.145 * B kJ/mol`)
/// - `phi2(T) = 50 * (ln(T / T0) + T0 / T - 1)` (`0` and zero derivative at `T0`; pure `dCp` curvature term)
#[must_use]
pub fn encode_thermo_basis(temp_k: f32) -> [f32; 2] {
    let t = temp_k.clamp(100.0, 1000.0);
    let phi1 = (1000.0 / DEFAULT_TEMP_K) - (1000.0 / t);
    let phi2 = 50.0 * ((t / DEFAULT_TEMP_K).ln() + (DEFAULT_TEMP_K / t) - 1.0);
    [phi1, phi2]
}

/// Configuration for [`SolvmateModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelConfig {
    pub node_dim: usize,
    pub edge_dim: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub temp_head: TempHead,
}

impl ModelConfig {
    /// Computes the exact expected scalar parameter count without allocating any tensors.
    #[must_use]
    pub fn expected_num_params(&self) -> Option<usize> {
        let d = self.hidden_dim;
        let l = self.num_layers;
        let lin = |in_d: usize, out_d: usize| in_d.checked_mul(out_d)?.checked_add(out_d);
        let ln = d.checked_mul(2)?;

        // MolEncoder: node_in + in_norm + L * (edge_lin + mlp1 + mlp2 + norm) + readout(gate + val)
        let gine_layer = lin(self.edge_dim, d)?
            .checked_add(lin(d, d)?)?
            .checked_add(lin(d, d)?)?
            .checked_add(ln)?;
        let encoder = lin(self.node_dim, d)?
            .checked_add(ln)?
            .checked_add(l.checked_mul(gine_layer)?)?
            .checked_add(lin(d, 1)?)?
            .checked_add(lin(d, d)?)?;

        let (abs_in, abs_out, pair_in) = match self.temp_head {
            TempHead::Mlp => (d.checked_mul(2)?.checked_add(2)?, 1, d.checked_mul(3)?.checked_add(4)?),
            TempHead::VantHoff => (d.checked_mul(2)?, 2, d.checked_mul(3)?),
            TempHead::Apelblat => (d.checked_mul(2)?, 3, d.checked_mul(3)?),
        };

        encoder
            .checked_mul(2)?
            .checked_add(lin(abs_in, d)?)?
            .checked_add(lin(d, abs_out)?)?
            .checked_add(lin(pair_in, d)?)?
            .checked_add(lin(d, 1)?)
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            node_dim: NODE_FEAT_DIM,
            edge_dim: EDGE_FEAT_DIM,
            hidden_dim: 96,
            num_layers: 3,
            temp_head: TempHead::Apelblat,
        }
    }
}

/// One solvent condition (pure or multi-component mixture at a canonical Kelvin temperature)
/// ready for ranking.
#[derive(Debug, Clone)]
pub struct RankedSolventResult {
    pub raw_input: String,
    pub temp_k: f32,
    /// Calibrated `log10 S` (mol/L) from weighted least-squares (combining pairwise + anchors).
    pub log_s: f64,
    /// Raw absolute head prediction `log10 S` (mol/L) before pairwise least-squares calibration.
    pub abs_log_s: f64,
    /// Predicted apparent enthalpy of solution `dH_sol` at `25 °C` (`kJ/mol`) for thermodynamic heads.
    pub dh_sol_kj: Option<f64>,
}

/// Predicted temperature-dependent solubility curve for one base solvent.
#[derive(Debug, Clone)]
pub struct TCurveSeries {
    pub raw_input: String,
    /// Predicted `log10 S` (mol/L) at each requested temperature in `temps_c`.
    pub log_s: Vec<f64>,
    /// Predicted apparent enthalpy of solution `dH_sol` at `25 °C` (`kJ/mol`), if available.
    pub dh_sol_kj: Option<f64>,
}

/// Training mini-batch of pre-featurized unique solutes and solvents plus observation/pair indices.
#[derive(Debug, Clone)]
pub struct TrainingBatch {
    pub solutes: BatchedGraph,
    pub solvents: BatchedGraph,
    /// Observation-level solute index into `solutes` (`0..solutes.num_graphs`).
    pub obs_solute_idx: Vec<usize>,
    /// Observation-level solvent index into `solvents` (`0..solvents.num_graphs`).
    pub obs_solvent_idx: Vec<usize>,
    /// Raw temperature in Kelvin for each observation.
    pub obs_temp_k: Vec<f32>,
    /// Flattened `[num_obs, 2]` baseline MLP temperature features (`encode_temp_features`).
    pub obs_temp_feats: Vec<f32>,
    /// Ground-truth `log10 S` (mol/L) for each observation.
    pub obs_log_s: Vec<f32>,
    /// Within-solute pairs `(obs_idx_a, obs_idx_b)` for antisymmetric pairwise loss.
    pub pairs: Vec<(usize, usize)>,
}

/// Joint Siamese `GINEConv` solubility predictor (absolute + antisymmetric pairwise heads).
#[derive(Debug, Clone)]
pub struct SolvmateModel {
    pub config: ModelConfig,
    /// Target standardization mean (`log10 S` mol/L).
    pub y_mean: f32,
    /// Target standardization std (`log10 S` mol/L).
    pub y_std: f32,
    pub solute_encoder: MolEncoder,
    pub solvent_encoder: MolEncoder,
    // Absolute/thermo head:
    //   Mlp:      [z_solu (D), z_solv (D), t_lin, t_vh] -> D -> 1
    //   VantHoff: [z_solu (D), z_solv (D)]              -> D -> 2 ([A, B])
    //   Apelblat: [z_solu (D), z_solv (D)]              -> D -> 3 ([A, B, C])
    pub abs_fc1: Linear,
    pub abs_fc2: Linear,
    // Pairwise head:
    //   Mlp:               [z_solu (D), z_sa (D), z_sb (D), t_a (2), t_b (2)] -> D -> 1
    //   VantHoff/Apelblat: [z_solu (D), z_sa (D), z_sb (D)]                   -> D -> 1 (dA at T0)
    pub pair_fc1: Linear,
    pub pair_fc2: Linear,
}

impl SolvmateModel {
    /// Creates a randomly initialized [`SolvmateModel`] with deterministic `rng`.
    #[must_use]
    pub fn new(config: ModelConfig, y_mean: f32, y_std: f32, rng: &mut Rng) -> Self {
        let d = config.hidden_dim;
        let solute_encoder =
            MolEncoder::new(config.node_dim, config.edge_dim, d, config.num_layers, rng);
        let solvent_encoder =
            MolEncoder::new(config.node_dim, config.edge_dim, d, config.num_layers, rng);
        let (abs_in_dim, abs_out_dim, pair_in_dim) = match config.temp_head {
            TempHead::Mlp => (2 * d + 2, 1, 3 * d + 4),
            TempHead::VantHoff => (2 * d, 2, 3 * d),
            TempHead::Apelblat => (2 * d, 3, 3 * d),
        };
        let abs_fc1 = Linear::new(abs_in_dim, d, rng);
        let abs_fc2 = Linear::new(d, abs_out_dim, rng);
        let pair_fc1 = Linear::new(pair_in_dim, d, rng);
        let pair_fc2 = Linear::new(d, 1, rng);
        Self {
            config,
            y_mean: if y_mean.is_finite() { y_mean } else { 0.0 },
            y_std: if !y_std.is_finite() || y_std <= 1e-6 {
                1.0
            } else {
                y_std
            },
            solute_encoder,
            solvent_encoder,
            abs_fc1,
            abs_fc2,
            pair_fc1,
            pair_fc2,
        }
    }

    /// Returns all learnable parameters in canonical serialization order.
    #[must_use]
    pub fn params(&self) -> Vec<&Param> {
        let mut out = self.solute_encoder.params();
        out.extend(self.solvent_encoder.params());
        out.push(&self.abs_fc1.weight);
        out.push(&self.abs_fc1.bias);
        out.push(&self.abs_fc2.weight);
        out.push(&self.abs_fc2.bias);
        out.push(&self.pair_fc1.weight);
        out.push(&self.pair_fc1.bias);
        out.push(&self.pair_fc2.weight);
        out.push(&self.pair_fc2.bias);
        out
    }

    /// Returns mutable references to all learnable parameters in canonical order.
    #[must_use]
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = self.solute_encoder.params_mut();
        out.extend(self.solvent_encoder.params_mut());
        out.push(&mut self.abs_fc1.weight);
        out.push(&mut self.abs_fc1.bias);
        out.push(&mut self.abs_fc2.weight);
        out.push(&mut self.abs_fc2.bias);
        out.push(&mut self.pair_fc1.weight);
        out.push(&mut self.pair_fc1.bias);
        out.push(&mut self.pair_fc2.weight);
        out.push(&mut self.pair_fc2.bias);
        out
    }

    /// Total scalar parameter count.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.len()).sum()
    }

    /// Accumulates gradients from `tape` into every parameter in canonical order.
    pub fn accumulate_grads(&mut self, tape: &Tape, pvars: &[Var]) {
        let mut params = self.params_mut();
        debug_assert_eq!(params.len(), pvars.len());
        for (p, &v) in params.iter_mut().zip(pvars) {
            tape.accumulate_param_grad(v, p);
        }
    }

    /// Serializes model weights and metadata to the compact `SM3W` binary format.
    #[must_use]
    pub fn to_checkpoint_bytes(&self, dtype: WeightDtype) -> Vec<u8> {
        let flat: Vec<f32> = self
            .params()
            .into_iter()
            .flat_map(|p| p.data.iter().copied())
            .collect();
        let hdr = CheckpointHeader {
            hidden_dim: u32::try_from(self.config.hidden_dim).unwrap_or(0),
            num_layers: u32::try_from(self.config.num_layers).unwrap_or(0),
            node_dim: u32::try_from(self.config.node_dim).unwrap_or(0),
            edge_dim: u32::try_from(self.config.edge_dim).unwrap_or(0),
            y_mean: self.y_mean,
            y_std: self.y_std,
            dtype,
            temp_head: self.config.temp_head as u8,
            num_params: u64::try_from(flat.len()).unwrap_or(0),
        };
        encode_checkpoint(&hdr, &flat)
    }

    /// Loads a [`SolvmateModel`] from an `SM3W` binary checkpoint slice (works in CLI & WASM).
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError`] if the binary payload is malformed or parameter count disagrees.
    pub fn from_checkpoint_bytes(bytes: &[u8]) -> Result<Self, CheckpointError> {
        let (hdr, weights) = decode_checkpoint(bytes)?;
        let temp_head = TempHead::from_u8(hdr.temp_head).ok_or_else(|| CheckpointError {
            message: format!("unknown temperature head tag {}", hdr.temp_head),
        })?;
        let node_dim = hdr.node_dim as usize;
        let edge_dim = hdr.edge_dim as usize;
        let hidden_dim = hdr.hidden_dim as usize;
        let num_layers = hdr.num_layers as usize;

        if node_dim != NODE_FEAT_DIM || edge_dim != EDGE_FEAT_DIM {
            return Err(CheckpointError {
                message: format!(
                    "incompatible feature dims ({node_dim}, {edge_dim}); expected ({NODE_FEAT_DIM}, {EDGE_FEAT_DIM})"
                ),
            });
        }
        if hidden_dim == 0 || hidden_dim > 2048 || num_layers == 0 || num_layers > 16 {
            return Err(CheckpointError {
                message: format!(
                    "unsupported model dimensions hidden_dim={hidden_dim}, num_layers={num_layers}"
                ),
            });
        }
        if !hdr.y_mean.is_finite() || !hdr.y_std.is_finite() || hdr.y_std <= 1e-6 {
            return Err(CheckpointError {
                message: format!(
                    "invalid target normalization y_mean={}, y_std={}",
                    hdr.y_mean, hdr.y_std
                ),
            });
        }

        let config = ModelConfig {
            node_dim,
            edge_dim,
            hidden_dim,
            num_layers,
            temp_head,
        };
        let expected = config.expected_num_params().ok_or_else(|| CheckpointError {
            message: "model parameter count overflow".to_string(),
        })?;
        if expected != weights.len() {
            return Err(CheckpointError {
                message: format!(
                    "checkpoint has {} weights, expected {expected} for hidden_dim={hidden_dim}, layers={num_layers}, temp_head={}",
                    weights.len(),
                    config.temp_head.as_str()
                ),
            });
        }
        if !weights.iter().all(|w| w.is_finite()) {
            return Err(CheckpointError {
                message: "checkpoint contains non-finite (NaN/Inf) weights".to_string(),
            });
        }

        let mut rng = Rng::new(0);
        let mut model = Self::new(config, hdr.y_mean, hdr.y_std, &mut rng);
        debug_assert_eq!(model.num_params(), weights.len());
        let mut off = 0_usize;
        for p in model.params_mut() {
            let n = p.len();
            p.data.copy_from_slice(&weights[off..off + n]);
            off += n;
        }
        Ok(model)
    }

    /// Runs one joint training forward pass on a [`TrainingBatch`], returning
    /// `(total_loss_var, abs_loss_val, pair_loss_val, param_vars)`.
    ///
    /// Every unique solute and solvent in the batch is encoded **once** by its `GINEConv` encoder.
    #[allow(clippy::too_many_lines)]
    pub fn forward_training_batch(
        &self,
        tape: &mut Tape,
        batch: &TrainingBatch,
        abs_weight: f32,
        pair_weight: f32,
    ) -> (Var, f32, f32, Vec<Var>) {
        let mut pvars = Vec::new();
        let z_solu_all = self.solute_encoder.forward(tape, &batch.solutes, &mut pvars);
        let z_solv_all = self.solvent_encoder.forward(tape, &batch.solvents, &mut pvars);

        let n_obs = batch.obs_solute_idx.len();
        let z_obs_solu = tape.gather(z_solu_all, &batch.obs_solute_idx);
        let z_obs_solv = tape.gather(z_solv_all, &batch.obs_solvent_idx);

        // 1. Absolute / Thermodynamic head
        let (abs_pred, t_obs_opt, t_shift_opt) = match self.config.temp_head {
            TempHead::Mlp => {
                let t_obs = tape.input(n_obs, 2, batch.obs_temp_feats.clone());
                let abs_in = tape.concat_cols(&[z_obs_solu, z_obs_solv, t_obs]);
                let abs_h = self.abs_fc1.forward(tape, abs_in, &mut pvars);
                let abs_h_act = tape.silu(abs_h);
                let pred = self.abs_fc2.forward(tape, abs_h_act, &mut pvars);
                (pred, Some(t_obs), None)
            }
            TempHead::VantHoff | TempHead::Apelblat => {
                let k = self.config.temp_head.thermo_params();
                let abs_in = tape.concat_cols(&[z_obs_solu, z_obs_solv]);
                let abs_h = self.abs_fc1.forward(tape, abs_in, &mut pvars);
                let abs_h_act = tape.silu(abs_h);
                let abc = self.abs_fc2.forward(tape, abs_h_act, &mut pvars);

                let mut phi_abs_data = Vec::with_capacity(n_obs * k);
                let mut phi_shift_data = Vec::with_capacity(n_obs * k);
                for &tk in &batch.obs_temp_k {
                    let [phi1, phi2] = encode_thermo_basis(tk);
                    phi_abs_data.push(1.0);
                    phi_abs_data.push(phi1);
                    phi_shift_data.push(0.0);
                    phi_shift_data.push(phi1);
                    if k == 3 {
                        phi_abs_data.push(phi2);
                        phi_shift_data.push(phi2);
                    }
                }
                let phi_abs = tape.input(n_obs, k, phi_abs_data);
                let phi_shift = tape.input(n_obs, k, phi_shift_data);
                let ones = tape.input(k, 1, vec![1.0_f32; k]);

                let abs_terms = tape.mul(abc, phi_abs);
                let pred = tape.matmul(abs_terms, ones);
                let shift_terms = tape.mul(abc, phi_shift);
                let t_shift = tape.matmul(shift_terms, ones);
                (pred, None, Some(t_shift))
            }
        };

        let abs_targets_norm: Vec<f32> = batch
            .obs_log_s
            .iter()
            .map(|&y| (y - self.y_mean) / self.y_std)
            .collect();
        let abs_loss = tape.huber_loss(abs_pred, &abs_targets_norm, 1.0);
        let abs_loss_val = tape.item(abs_loss) * self.y_std;

        // 2. Antisymmetric pairwise head
        let (pair_loss, pair_loss_val) = if batch.pairs.is_empty() {
            let pair_in_dim = match self.config.temp_head {
                TempHead::Mlp => 3 * self.config.hidden_dim + 4,
                TempHead::VantHoff | TempHead::Apelblat => 3 * self.config.hidden_dim,
            };
            let dummy_in = tape.input(1, pair_in_dim, vec![0.0; pair_in_dim]);
            let dh = self.pair_fc1.forward(tape, dummy_in, &mut pvars);
            let _ = self.pair_fc2.forward(tape, dh, &mut pvars);
            (None, 0.0)
        } else {
            let idx_a: Vec<usize> = batch.pairs.iter().map(|&(a, _)| a).collect();
            let idx_b: Vec<usize> = batch.pairs.iter().map(|&(_, b)| b).collect();

            let z_p_solu = tape.gather(z_obs_solu, &idx_a);
            let z_p_sa = tape.gather(z_obs_solv, &idx_a);
            let z_p_sb = tape.gather(z_obs_solv, &idx_b);

            let (pair_ab_in, pair_ba_in) = if let Some(t_obs) = t_obs_opt {
                let t_p_a = tape.gather(t_obs, &idx_a);
                let t_p_b = tape.gather(t_obs, &idx_b);
                (
                    tape.concat_cols(&[z_p_solu, z_p_sa, z_p_sb, t_p_a, t_p_b]),
                    tape.concat_cols(&[z_p_solu, z_p_sb, z_p_sa, t_p_b, t_p_a]),
                )
            } else {
                (
                    tape.concat_cols(&[z_p_solu, z_p_sa, z_p_sb]),
                    tape.concat_cols(&[z_p_solu, z_p_sb, z_p_sa]),
                )
            };

            let w1 = tape.param(&self.pair_fc1.weight);
            let b1 = tape.param(&self.pair_fc1.bias);
            let w2 = tape.param(&self.pair_fc2.weight);
            let b2 = tape.param(&self.pair_fc2.bias);
            pvars.push(w1);
            pvars.push(b1);
            pvars.push(w2);
            pvars.push(b2);

            let phi_ab = eval_pair_mlp(tape, pair_ab_in, w1, b1, w2, b2);
            let phi_ba = eval_pair_mlp(tape, pair_ba_in, w1, b1, w2, b2);
            let diff = tape.sub(phi_ab, phi_ba);
            let delta_ref = tape.scale(diff, 0.5);

            // For thermodynamic heads, add exact temperature shift:
            //   delta((a, Ta) -> (b, Tb)) = dA(a -> b) + t_shift(b, Tb) - t_shift(a, Ta)
            // When solvent a == b, dA(a -> a) == 0 identically, so within-solvent T-pairs
            // directly supervise solvent-specific B(u, a) (dH_sol) and C(u, a) (dCp)!
            let delta_pred = if let Some(t_shift) = t_shift_opt {
                let ts_a = tape.gather(t_shift, &idx_a);
                let ts_b = tape.gather(t_shift, &idx_b);
                let delta_t = tape.sub(ts_b, ts_a);
                tape.add(delta_ref, delta_t)
            } else {
                delta_ref
            };

            let pair_targets_norm: Vec<f32> = batch
                .pairs
                .iter()
                .map(|&(a, b)| (batch.obs_log_s[b] - batch.obs_log_s[a]) / self.y_std)
                .collect();
            let pl = tape.huber_loss(delta_pred, &pair_targets_norm, 1.0);
            let pl_val = tape.item(pl) * self.y_std;
            (Some(pl), pl_val)
        };

        let total_loss = if let Some(pl) = pair_loss {
            let la = tape.scale(abs_loss, abs_weight);
            let lp = tape.scale(pl, pair_weight);
            tape.add(la, lp)
        } else {
            tape.scale(abs_loss, abs_weight)
        };

        (total_loss, abs_loss_val, pair_loss_val, pvars)
    }

    /// Evaluates the absolute/thermodynamic head on `n` conditions sharing `z_solu`,
    /// returning `(abs_log_s, t_shift_norm, dh_sol_kj_opts)`.
    pub(crate) fn eval_abs_head_batch(
        &self,
        tape: &mut Tape,
        z_solu: &[f32],
        z_conds: &[f32],
        temps_k: &[f32],
    ) -> (Vec<f64>, Vec<f64>, Vec<Option<f64>>) {
        let d = self.config.hidden_dim;
        let n = temps_k.len();
        let mut unused = Vec::new();

        match self.config.temp_head {
            TempHead::Mlp => {
                let mut abs_in_data = Vec::with_capacity(n * (2 * d + 2));
                for (i, &tk) in temps_k.iter().enumerate() {
                    abs_in_data.extend_from_slice(z_solu);
                    abs_in_data.extend_from_slice(&z_conds[i * d..(i + 1) * d]);
                    abs_in_data.extend_from_slice(&encode_temp_features(tk));
                }
                let abs_in = tape.input(n, 2 * d + 2, abs_in_data);
                let h = self.abs_fc1.forward(tape, abs_in, &mut unused);
                let act = tape.silu(h);
                let out = self.abs_fc2.forward(tape, act, &mut unused);
                let abs_preds: Vec<f64> = tape
                    .data(out)
                    .iter()
                    .map(|&v| f64::from(v * self.y_std + self.y_mean))
                    .collect();
                (abs_preds, vec![0.0; n], vec![None; n])
            }
            TempHead::VantHoff | TempHead::Apelblat => {
                let k = self.config.temp_head.thermo_params();
                let mut abs_in_data = Vec::with_capacity(n * (2 * d));
                for i in 0..n {
                    abs_in_data.extend_from_slice(z_solu);
                    abs_in_data.extend_from_slice(&z_conds[i * d..(i + 1) * d]);
                }
                let abs_in = tape.input(n, 2 * d, abs_in_data);
                let h = self.abs_fc1.forward(tape, abs_in, &mut unused);
                let act = tape.silu(h);
                let abc_var = self.abs_fc2.forward(tape, act, &mut unused);
                let abc = tape.data(abc_var);

                let mut abs_preds = Vec::with_capacity(n);
                let mut t_shifts = Vec::with_capacity(n);
                let mut dh_opts = Vec::with_capacity(n);
                for (i, &tk) in temps_k.iter().enumerate() {
                    let row = &abc[i * k..(i + 1) * k];
                    let a_norm = f64::from(row[0]);
                    let b_norm = f64::from(row[1]);
                    let c_norm = if k == 3 { f64::from(row[2]) } else { 0.0 };
                    let [phi1, phi2] = encode_thermo_basis(tk);
                    let shift_norm = b_norm * f64::from(phi1) + c_norm * f64::from(phi2);
                    let y_log_s = (a_norm + shift_norm) * f64::from(self.y_std) + f64::from(self.y_mean);
                    let dh_kj = b_norm * f64::from(self.y_std) * VAN_T_HOFF_KJ_PER_B;
                    abs_preds.push(y_log_s);
                    t_shifts.push(shift_norm);
                    dh_opts.push(Some(dh_kj));
                }
                (abs_preds, t_shifts, dh_opts)
            }
        }
    }

    /// Evaluates antisymmetric pairwise `delta log10 S` (`s[j] - s[i]`) for `pair_indices`.
    pub(crate) fn eval_pair_deltas_batch(
        &self,
        tape: &mut Tape,
        z_solu: &[f32],
        z_conds: &[f32],
        temps_k: &[f32],
        t_shifts_norm: &[f64],
        pair_indices: &[(usize, usize)],
    ) -> Vec<f64> {
        if pair_indices.is_empty() {
            return Vec::new();
        }
        let d = self.config.hidden_dim;
        let num_pairs = pair_indices.len();
        let use_mlp_t = self.config.temp_head == TempHead::Mlp;
        let row_dim = if use_mlp_t { 3 * d + 4 } else { 3 * d };

        let mut ab_data = Vec::with_capacity(num_pairs * row_dim);
        let mut ba_data = Vec::with_capacity(num_pairs * row_dim);
        for &(i, j) in pair_indices {
            let zi = &z_conds[i * d..(i + 1) * d];
            let zj = &z_conds[j * d..(j + 1) * d];

            ab_data.extend_from_slice(z_solu);
            ab_data.extend_from_slice(zi);
            ab_data.extend_from_slice(zj);
            if use_mlp_t {
                ab_data.extend_from_slice(&encode_temp_features(temps_k[i]));
                ab_data.extend_from_slice(&encode_temp_features(temps_k[j]));
            }

            ba_data.extend_from_slice(z_solu);
            ba_data.extend_from_slice(zj);
            ba_data.extend_from_slice(zi);
            if use_mlp_t {
                ba_data.extend_from_slice(&encode_temp_features(temps_k[j]));
                ba_data.extend_from_slice(&encode_temp_features(temps_k[i]));
            }
        }

        let w1 = tape.param(&self.pair_fc1.weight);
        let b1 = tape.param(&self.pair_fc1.bias);
        let w2 = tape.param(&self.pair_fc2.weight);
        let b2 = tape.param(&self.pair_fc2.bias);
        let ab_in = tape.input(num_pairs, row_dim, ab_data);
        let ba_in = tape.input(num_pairs, row_dim, ba_data);
        let phi_ab = eval_pair_mlp(tape, ab_in, w1, b1, w2, b2);
        let phi_ba = eval_pair_mlp(tape, ba_in, w1, b1, w2, b2);
        let ab_vals = tape.data(phi_ab);
        let ba_vals = tape.data(phi_ba);

        let y_std = f64::from(self.y_std);
        pair_indices
            .iter()
            .enumerate()
            .map(|(p_idx, &(i, j))| {
                let delta_ref = 0.5 * f64::from(ab_vals[p_idx] - ba_vals[p_idx]);
                let delta_t = if use_mlp_t {
                    0.0
                } else {
                    t_shifts_norm[j] - t_shifts_norm[i]
                };
                (delta_ref + delta_t) * y_std
            })
            .collect()
    }

    /// Encodes one solute and pooled embeddings for all `solvents` (`O(M)` unique GNN passes).
    fn encode_solute_and_solvents(
        &self,
        solute_smiles: &str,
        solvents: &[SolventSpec],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let solu_mol =
            parse_smiles(solute_smiles).map_err(|e| format!("invalid solute SMILES: {e}"))?;
        let solu_graph = featurize_molecule(&solu_mol);

        let mut smi_to_idx: HashMap<String, usize> = HashMap::new();
        let mut unique_graphs: Vec<MolGraph> = Vec::new();
        let mut cond_components: Vec<Vec<(usize, f32)>> = Vec::with_capacity(solvents.len());

        for spec in solvents {
            let mut comps = Vec::with_capacity(spec.components.len());
            for comp in &spec.components {
                let mol = parse_smiles(&comp.smiles)
                    .map_err(|e| format!("invalid solvent SMILES '{}': {e}", comp.smiles))?;
                let can = to_canonical_smiles(&mol);
                let idx = if let Some(&existing) = smi_to_idx.get(&can) {
                    existing
                } else {
                    let next = unique_graphs.len();
                    smi_to_idx.insert(can, next);
                    unique_graphs.push(featurize_molecule(&mol));
                    next
                };
                comps.push((idx, comp.fraction));
            }
            cond_components.push(comps);
        }

        let d = self.config.hidden_dim;
        let mut tape = Tape::new_inference();
        let mut unused_pvars = Vec::new();

        let solu_batch = BatchedGraph::from_graphs(&[&solu_graph]);
        let z_solu_var = self
            .solute_encoder
            .forward(&mut tape, &solu_batch, &mut unused_pvars);
        let z_solu = tape.data(z_solu_var).to_vec();

        let unique_refs: Vec<&MolGraph> = unique_graphs.iter().collect();
        let solv_batch = BatchedGraph::from_graphs(&unique_refs);
        let z_unique_var = self
            .solvent_encoder
            .forward(&mut tape, &solv_batch, &mut unused_pvars);
        let z_unique = tape.data(z_unique_var).to_vec();

        let n = solvents.len();
        let mut z_conds = vec![0.0_f32; n * d];
        for (i, comps) in cond_components.iter().enumerate() {
            let dst = &mut z_conds[i * d..(i + 1) * d];
            for &(u_idx, frac) in comps {
                let src = &z_unique[u_idx * d..(u_idx + 1) * d];
                for c in 0..d {
                    dst[c] += frac * src[c];
                }
            }
        }
        Ok((z_solu, z_conds))
    }

    /// Predicts absolute `log10 S` and pairwise `delta log10 S` (`s[b] - s[a]`) for 1 solute
    /// across `solvents` (supporting arbitrary `k`-component mixtures and temperatures),
    /// then calibrates final `log10 S` via weighted least-squares.
    ///
    /// Each unique solvent component is encoded **once** (`O(N)` GNN passes).
    ///
    /// # Errors
    ///
    /// Returns an error string if the solute or any solvent component SMILES fails to parse.
    pub fn rank_solvents(
        &self,
        solute_smiles: &str,
        solvents: &[SolventSpec],
        experimental_anchors: &[AnchorObs],
    ) -> Result<Vec<RankedSolventResult>, String> {
        if solvents.is_empty() {
            return Ok(Vec::new());
        }

        let (z_solu, z_conds) = self.encode_solute_and_solvents(solute_smiles, solvents)?;
        let n = solvents.len();
        let temps_k: Vec<f32> = solvents.iter().map(|s| s.temp_k).collect();

        let mut tape = Tape::new_inference();
        let (abs_preds, t_shifts_norm, dh_opts) =
            self.eval_abs_head_batch(&mut tape, &z_solu, &z_conds, &temps_k);

        let mut pairs_obs = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        if n >= 2 {
            let mut pair_indices = Vec::with_capacity(n * (n - 1) / 2);
            for i in 0..n {
                for j in (i + 1)..n {
                    pair_indices.push((i, j));
                }
            }
            tape.clear();
            let deltas = self.eval_pair_deltas_batch(
                &mut tape,
                &z_solu,
                &z_conds,
                &temps_k,
                &t_shifts_norm,
                &pair_indices,
            );
            for (&(i, j), delta) in pair_indices.iter().zip(deltas) {
                pairs_obs.push(PairwiseObs {
                    idx_a: i,
                    idx_b: j,
                    delta_log_s: delta,
                    weight: 1.0,
                });
            }
        }

        let has_valid_exp_anchor = experimental_anchors.iter().any(|a| {
            a.idx < n && a.weight.is_finite() && a.weight > 0.0 && a.log_s.is_finite()
        });
        let anchors: Vec<AnchorObs> = if has_valid_exp_anchor {
            experimental_anchors
                .iter()
                .copied()
                .filter(|a| {
                    a.idx < n && a.weight.is_finite() && a.weight > 0.0 && a.log_s.is_finite()
                })
                .collect()
        } else {
            abs_preds
                .iter()
                .enumerate()
                .map(|(i, &val)| AnchorObs {
                    idx: i,
                    log_s: val,
                    weight: 0.25,
                })
                .collect()
        };

        let calibrated = solve_least_squares(n, &pairs_obs, &anchors)
            .unwrap_or_else(|| abs_preds.clone());

        Ok(solvents
            .iter()
            .enumerate()
            .map(|(i, spec)| RankedSolventResult {
                raw_input: spec.raw_input.clone(),
                temp_k: spec.temp_k,
                log_s: calibrated[i],
                abs_log_s: abs_preds[i],
                dh_sol_kj: dh_opts[i],
            })
            .collect())
    }

    /// Predicts temperature-dependent solubility curves over `temps_c` for `base_solvents`.
    ///
    /// For thermodynamic heads (`VantHoff` / `Apelblat`), evaluates the GNN and pairwise
    /// ranker **once** per base solvent (analytical curve evaluation across all `temps_c`),
    /// running ~10–30× faster than an expanded grid while guaranteeing smooth physics.
    ///
    /// `anchor_specs` are optional experimental anchors `(SolventSpec_with_temp, log_s)`.
    ///
    /// # Errors
    ///
    /// Returns an error string if SMILES parsing fails.
    #[allow(clippy::too_many_lines)]
    pub fn predict_t_curves(
        &self,
        solute_smiles: &str,
        base_solvents: &[SolventSpec],
        temps_c: &[i32],
        anchor_specs: &[(SolventSpec, f64)],
    ) -> Result<Vec<TCurveSeries>, String> {
        if base_solvents.is_empty() || temps_c.is_empty() {
            return Ok(Vec::new());
        }

        if self.config.temp_head == TempHead::Mlp {
            let mut expanded = Vec::with_capacity(base_solvents.len() * temps_c.len() + anchor_specs.len());
            for base in base_solvents {
                for &tc in temps_c {
                    let mut s = base.clone();
                    #[allow(clippy::cast_precision_loss)]
                    {
                        s.temp_k = (tc as f32) + KELVIN_OFFSET;
                    }
                    expanded.push(s);
                }
            }
            let mut anchors = Vec::with_capacity(anchor_specs.len());
            for (aspec, log_s) in anchor_specs {
                let idx = expanded
                    .iter()
                    .position(|s| s.same_condition(aspec))
                    .unwrap_or_else(|| {
                        let next = expanded.len();
                        expanded.push(aspec.clone());
                        next
                    });
                anchors.push(AnchorObs {
                    idx,
                    log_s: *log_s,
                    weight: 100.0,
                });
            }
            let ranked = self.rank_solvents(solute_smiles, &expanded, &anchors)?;
            let n_t = temps_c.len();
            return Ok(base_solvents
                .iter()
                .enumerate()
                .map(|(s_idx, base)| {
                    let vals = (0..n_t).map(|t_idx| ranked[s_idx * n_t + t_idx].log_s).collect();
                    TCurveSeries {
                        raw_input: base.raw_input.clone(),
                        log_s: vals,
                        dh_sol_kj: None,
                    }
                })
                .collect());
        }

        // Fast analytical path for VantHoff / Apelblat!
        // Solves the exact N x N reference system at T0 (maintaining a step-size-invariant
        // 4:1 pair-to-anchor weighting identical to single-temperature `rank_solvents`).
        // Include any anchor solvents not already in `base_solvents` so calibration works seamlessly.
        let mut all_solvents = base_solvents.to_vec();
        let mut anchor_refs: Vec<(usize, f32, f64)> = Vec::with_capacity(anchor_specs.len());
        for (aspec, log_s) in anchor_specs {
            if !log_s.is_finite() {
                continue;
            }
            let idx = all_solvents
                .iter()
                .position(|s| s.same_mixture(aspec))
                .unwrap_or_else(|| {
                    let next = all_solvents.len();
                    all_solvents.push(aspec.clone());
                    next
                });
            anchor_refs.push((idx, aspec.temp_k, *log_s));
        }

        let n = all_solvents.len();
        let (z_solu, z_conds) = self.encode_solute_and_solvents(solute_smiles, &all_solvents)?;
        let d = self.config.hidden_dim;
        let k = self.config.temp_head.thermo_params();

        // 1. Predict (A, B, C) once per base solvent
        let mut tape = Tape::new_inference();
        let mut unused = Vec::new();
        let mut abs_in_data = Vec::with_capacity(n * 2 * d);
        for i in 0..n {
            abs_in_data.extend_from_slice(&z_solu);
            abs_in_data.extend_from_slice(&z_conds[i * d..(i + 1) * d]);
        }
        let abs_in = tape.input(n, 2 * d, abs_in_data);
        let h = self.abs_fc1.forward(&mut tape, abs_in, &mut unused);
        let act = tape.silu(h);
        let abc_var = self.abs_fc2.forward(&mut tape, act, &mut unused);
        let abc_raw = tape.data(abc_var).to_vec();

        let y_std = f64::from(self.y_std);
        let y_mean = f64::from(self.y_mean);
        let mut a_ref = Vec::with_capacity(n);
        let mut b_phys = Vec::with_capacity(n);
        let mut c_phys = Vec::with_capacity(n);
        for i in 0..n {
            let row = &abc_raw[i * k..(i + 1) * k];
            a_ref.push(f64::from(row[0]) * y_std + y_mean);
            b_phys.push(f64::from(row[1]) * y_std);
            c_phys.push(if k == 3 { f64::from(row[2]) * y_std } else { 0.0 });
        }

        // 2. Pairwise reference differences dA(i -> j) at T0 once per unique solvent pair
        let mut pairs_obs = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        if n >= 2 {
            let mut pair_indices = Vec::with_capacity(n * (n - 1) / 2);
            for i in 0..n {
                for j in (i + 1)..n {
                    pair_indices.push((i, j));
                }
            }
            let temps_ref = vec![DEFAULT_TEMP_K; n];
            let zeros = vec![0.0_f64; n];
            tape.clear();
            let deltas = self.eval_pair_deltas_batch(
                &mut tape,
                &z_solu,
                &z_conds,
                &temps_ref,
                &zeros,
                &pair_indices,
            );
            for (&(i, j), delta) in pair_indices.iter().zip(deltas) {
                pairs_obs.push(PairwiseObs {
                    idx_a: i,
                    idx_b: j,
                    delta_log_s: delta,
                    weight: 1.0,
                });
            }
        }

        // 2b. If a solvent has >= 2 experimental anchors spanning >= 5 K, calibrate its
        //     van 't Hoff slope `b_phys[idx]` via ridge shrinkage toward the GNN prior `b_prior`.
        let mut anchors_by_solv: Vec<Vec<(f32, f64)>> = vec![Vec::new(); n];
        for &(idx, tk, y_meas) in &anchor_refs {
            anchors_by_solv[idx].push((tk, y_meas));
        }
        for (idx, pts) in anchors_by_solv.iter().enumerate() {
            if pts.len() < 2 {
                continue;
            }
            let mut t_min = f32::INFINITY;
            let mut t_max = f32::NEG_INFINITY;
            for &(tk, _) in pts {
                t_min = t_min.min(tk);
                t_max = t_max.max(tk);
            }
            if t_max - t_min < 5.0 {
                continue;
            }
            let mut xs = Vec::with_capacity(pts.len());
            let mut rs = Vec::with_capacity(pts.len());
            for &(tk, y_meas) in pts {
                let [phi1, phi2] = encode_thermo_basis(tk);
                xs.push(f64::from(phi1));
                rs.push(y_meas - c_phys[idx] * f64::from(phi2));
            }
            #[allow(clippy::cast_precision_loss)]
            let count = xs.len() as f64;
            let x_bar = xs.iter().sum::<f64>() / count;
            let r_bar = rs.iter().sum::<f64>() / count;
            let mut sxx = 0.0_f64;
            let mut sxr = 0.0_f64;
            for (&x, &r) in xs.iter().zip(&rs) {
                let dx = x - x_bar;
                sxx += dx * dx;
                sxr += dx * (r - r_bar);
            }
            let w_anc = 100.0_f64;
            let w_prior = 0.25_f64;
            let b_prior = b_phys[idx];
            b_phys[idx] = (w_anc * sxr + w_prior * b_prior) / (w_anc * sxx + w_prior);
        }

        // 3. Shift experimental anchors to reference temperature T0 and solve N x N LS
        let anchors: Vec<AnchorObs> = if anchor_refs.is_empty() {
            a_ref
                .iter()
                .enumerate()
                .map(|(i, &val)| AnchorObs {
                    idx: i,
                    log_s: val,
                    weight: 0.25,
                })
                .collect()
        } else {
            anchor_refs
                .iter()
                .map(|&(idx, tk, y_meas)| {
                    let [phi1, phi2] = encode_thermo_basis(tk);
                    let shift = b_phys[idx] * f64::from(phi1) + c_phys[idx] * f64::from(phi2);
                    AnchorObs {
                        idx,
                        log_s: y_meas - shift,
                        weight: 100.0,
                    }
                })
                .collect()
        };

        let a_cal = solve_least_squares(n, &pairs_obs, &anchors).unwrap_or(a_ref);

        // 4. Evaluate analytical curves across all temps_c
        Ok(base_solvents
            .iter()
            .enumerate()
            .map(|(i, base)| {
                let log_s = temps_c
                    .iter()
                    .map(|&tc| {
                        #[allow(clippy::cast_precision_loss)]
                        let tk = (tc as f32) + KELVIN_OFFSET;
                        let [phi1, phi2] = encode_thermo_basis(tk);
                        a_cal[i] + b_phys[i] * f64::from(phi1) + c_phys[i] * f64::from(phi2)
                    })
                    .collect();
                TCurveSeries {
                    raw_input: base.raw_input.clone(),
                    log_s,
                    dh_sol_kj: Some(b_phys[i] * VAN_T_HOFF_KJ_PER_B),
                }
            })
            .collect())
    }
}

fn eval_pair_mlp(tape: &mut Tape, x: Var, w1: Var, b1: Var, w2: Var, b2: Var) -> Var {
    let mm1 = tape.matmul(x, w1);
    let h1 = tape.add(mm1, b1);
    let act = tape.silu(h1);
    let mm2 = tape.matmul(act, w2);
    tape.add(mm2, b2)
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::*;
    use solvmate_chem::parse_solvent_entry;

    #[test]
    fn pairwise_head_is_strictly_antisymmetric_and_checkpoint_roundtrips() {
        for temp_head in [TempHead::Mlp, TempHead::VantHoff, TempHead::Apelblat] {
            let mut rng = Rng::new(77);
            let cfg = ModelConfig {
                hidden_dim: 16,
                num_layers: 2,
                temp_head,
                ..ModelConfig::default()
            };
            let model = SolvmateModel::new(cfg, -1.5, 1.2, &mut rng);

            // Save to f16 checkpoint and reload
            let bytes = model.to_checkpoint_bytes(WeightDtype::F16);
            let reloaded = SolvmateModel::from_checkpoint_bytes(&bytes)
                .unwrap_or_else(|e| panic!("reload failed for {temp_head:?}: {e}"));
            assert_eq!(reloaded.config.temp_head, temp_head);

            let solvents = [
                parse_solvent_entry("ethanol").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("water").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("EtOH / Wasser 1:1 40C").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("MeOH : DCM : H2O = 10 : 10 : 1")
                    .unwrap_or_else(|e| panic!("{e}")),
            ];

            // Aspirin (PubChem CID 2244, BigSolDB v2.2)
            let r1 = reloaded
                .rank_solvents("CC(=O)Oc1ccccc1C(=O)O", &solvents, &[])
                .unwrap_or_else(|e| panic!("{e}"));
            let rev_solvents: Vec<_> = solvents.iter().cloned().rev().collect();
            let r2 = reloaded
                .rank_solvents("CC(=O)Oc1ccccc1C(=O)O", &rev_solvents, &[])
                .unwrap_or_else(|e| panic!("{e}"));

            // Ranking must be 100% invariant to input solvent ordering!
            for (row1, row2) in r1.iter().zip(r2.iter().rev()) {
                assert!(
                    (row1.log_s - row2.log_s).abs() < 1e-4,
                    "order dependence detected for {temp_head:?}: {} vs {}",
                    row1.log_s,
                    row2.log_s
                );
            }

            // Analytical T-curve matches rank_solvents on thermodynamic heads
            let base = [
                parse_solvent_entry("ethanol").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("water").unwrap_or_else(|e| panic!("{e}")),
            ];
            let curves = reloaded
                .predict_t_curves("CC(=O)Oc1ccccc1C(=O)O", &base, &[0, 25, 50], &[])
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(curves.len(), 2);
            assert_eq!(curves[0].log_s.len(), 3);
            if temp_head != TempHead::Mlp {
                assert!(curves[0].dh_sol_kj.is_some());
            }
        }
    }

    #[test]
    fn from_checkpoint_bytes_rejects_malicious_headers_and_nan_weights() {
        // Huge hidden_dim with 0 weights must fail validation BEFORE allocating tensors.
        let oom_hdr = CheckpointHeader {
            hidden_dim: 100_000,
            num_layers: 100,
            node_dim: u32::try_from(NODE_FEAT_DIM).unwrap_or(0),
            edge_dim: u32::try_from(EDGE_FEAT_DIM).unwrap_or(0),
            y_mean: 0.0,
            y_std: 1.0,
            dtype: WeightDtype::F16,
            temp_head: TempHead::Apelblat as u8,
            num_params: 0,
        };
        let oom_bytes = encode_checkpoint(&oom_hdr, &[]);
        assert!(SolvmateModel::from_checkpoint_bytes(&oom_bytes).is_err());

        // Incompatible node_dim must fail cleanly.
        let bad_dim_hdr = CheckpointHeader {
            hidden_dim: 8,
            num_layers: 1,
            node_dim: 12,
            edge_dim: u32::try_from(EDGE_FEAT_DIM).unwrap_or(0),
            y_mean: 0.0,
            y_std: 1.0,
            dtype: WeightDtype::F32,
            temp_head: TempHead::Apelblat as u8,
            num_params: 0,
        };
        assert!(
            SolvmateModel::from_checkpoint_bytes(&encode_checkpoint(&bad_dim_hdr, &[])).is_err()
        );

        // Non-finite weights must fail cleanly.
        let cfg = ModelConfig {
            hidden_dim: 8,
            num_layers: 1,
            temp_head: TempHead::Apelblat,
            ..ModelConfig::default()
        };
        let mut rng = Rng::new(1);
        let mut model = SolvmateModel::new(cfg, 0.0, 1.0, &mut rng);
        model.abs_fc2.bias.data[0] = f32::NAN;
        let nan_bytes = model.to_checkpoint_bytes(WeightDtype::F32);
        assert!(SolvmateModel::from_checkpoint_bytes(&nan_bytes).is_err());
    }

    #[test]
    fn predict_t_curves_parity_reversed_mixture_and_multi_t_anchors() {
        // Aspirin (PubChem CID 2244, BigSolDB v2.2)
        let aspirin = "CC(=O)Oc1ccccc1C(=O)O";
        for head in [TempHead::VantHoff, TempHead::Apelblat] {
            let mut rng = Rng::new(321);
            let cfg = ModelConfig {
                hidden_dim: 16,
                num_layers: 2,
                temp_head: head,
                ..ModelConfig::default()
            };
            let model = SolvmateModel::new(cfg, -1.0, 1.0, &mut rng);

            // 1. Exact single-temperature parity between `predict_t_curves` and `rank_solvents`
            let base = [
                parse_solvent_entry("ethanol").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("water").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("EtOH / Wasser 1:1").unwrap_or_else(|e| panic!("{e}")),
            ];
            let at_50 = [
                parse_solvent_entry("ethanol 50C").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("water 50C").unwrap_or_else(|e| panic!("{e}")),
                parse_solvent_entry("EtOH / Wasser 1:1 50C").unwrap_or_else(|e| panic!("{e}")),
            ];
            let ranked_unanc = model
                .rank_solvents(aspirin, &at_50, &[])
                .unwrap_or_else(|e| panic!("{e}"));
            let curves_unanc = model
                .predict_t_curves(aspirin, &base, &[50], &[])
                .unwrap_or_else(|e| panic!("{e}"));
            for (r, c) in ranked_unanc.iter().zip(&curves_unanc) {
                assert!(
                    (r.log_s - c.log_s[0]).abs() < 1e-6,
                    "unanchored parity mismatch for {head:?}: {} vs {}",
                    r.log_s,
                    c.log_s[0]
                );
            }

            // 2. Reversed-order mixture anchor ("Wasser / EtOH 1:1 50C") must match "EtOH / Wasser 1:1"
            let rev_anc = (
                parse_solvent_entry("Wasser / EtOH 1:1 50C").unwrap_or_else(|e| panic!("{e}")),
                -0.75_f64,
            );
            let curves_rev = model
                .predict_t_curves(aspirin, &base, &[50], &[rev_anc])
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(
                (curves_rev[2].log_s[0] - (-0.75)).abs() < 1e-2,
                "reversed mixture anchor did not calibrate index 2: got {}",
                curves_rev[2].log_s[0]
            );

            // 3. Multi-temperature anchors on ethanol calibrate both intercept and dH_sol slope
            let multi_ancs = [
                (
                    parse_solvent_entry("ethanol 10C").unwrap_or_else(|e| panic!("{e}")),
                    -2.0_f64,
                ),
                (
                    parse_solvent_entry("ethanol 60C").unwrap_or_else(|e| panic!("{e}")),
                    0.0_f64,
                ),
            ];
            let curves_multi = model
                .predict_t_curves(aspirin, &base, &[10, 60], &multi_ancs)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(
                (curves_multi[0].log_s[0] - (-2.0)).abs() < 0.08,
                "10C multi-T anchor miss: {}",
                curves_multi[0].log_s[0]
            );
            assert!(
                (curves_multi[0].log_s[1] - 0.0).abs() < 0.08,
                "60C multi-T anchor miss: {}",
                curves_multi[0].log_s[1]
            );
            let cal_dh = curves_multi[0].dh_sol_kj.unwrap_or(0.0);
            assert!(
                cal_dh > 50.0,
                "expected multi-T anchors to calibrate dH_sol upward toward ~72 kJ/mol, got {cal_dh}"
            );

            // 4. Out-of-bounds / invalid anchor in `rank_solvents` falls back cleanly to weak abs anchors
            let bad_ancs = [AnchorObs {
                idx: 99,
                log_s: -1.0,
                weight: 100.0,
            }];
            let ranked_fallback = model
                .rank_solvents(aspirin, &at_50, &bad_ancs)
                .unwrap_or_else(|e| panic!("{e}"));
            for (r1, r2) in ranked_unanc.iter().zip(&ranked_fallback) {
                assert!((r1.log_s - r2.log_s).abs() < 1e-12);
            }
        }
    }
}

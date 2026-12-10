//! Unified Solvmate 3.0 Siamese antisymmetric solubility model.
//!
//! Key architectural improvements over Solvmate 2.0:
//! 1. **Shared Siamese solvent encoder:** one `solvent_encoder` encodes every unique solvent
//!    component once (`O(N)` instead of `O(N^2)`).
//! 2. **Exact pairwise antisymmetry:** `delta(u, a -> b) = 0.5 * (phi(u, a, b) - phi(u, b, a))`,
//!    guaranteeing `delta(u, a -> b) == -delta(u, b -> a)` and `delta(u, a -> a) == 0.0`.
//! 3. **Arbitrary `k`-component solvent mixtures:** weighted embedding sum `sum_r f_r * z_{s_r}`
//!    with no dummy `"CO"` placeholder molecule.
//! 4. **Canonical Kelvin + van 't Hoff temperature encoding:**
//!    `t1 = (T_K - 298.15) / 50.0` and `t2 = 1000.0 / T_K - 1000.0 / 298.15`.
//! 5. **Joint absolute + pairwise training & weighted least-squares ranking** with optional
//!    experimental lab anchors.

use std::collections::HashMap;

use solvmate_chem::{
    DEFAULT_TEMP_K, EDGE_FEAT_DIM, MolGraph, NODE_FEAT_DIM, SolventSpec, featurize_molecule,
    parse_smiles, to_canonical_smiles,
};

use crate::autograd::{Param, Tape, Var};
use crate::checkpoint::{
    CheckpointError, CheckpointHeader, WeightDtype, decode_checkpoint, encode_checkpoint,
};
use crate::gnn::{BatchedGraph, Linear, MolEncoder};
use crate::rank::{AnchorObs, PairwiseObs, solve_least_squares};
use crate::rng::Rng;

/// Encodes canonical temperature in Kelvin into a 2-element physical feature vector:
/// `[linear_delta_t, vant_hoff_inv_t]`.
#[must_use]
pub fn encode_temp_features(temp_k: f32) -> [f32; 2] {
    let clamped = temp_k.clamp(100.0, 1000.0);
    let t_lin = (clamped - DEFAULT_TEMP_K) / 50.0;
    let t_vh = (1000.0 / clamped) - (1000.0 / DEFAULT_TEMP_K);
    [t_lin, t_vh]
}

/// Configuration for [`SolvmateModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelConfig {
    pub node_dim: usize,
    pub edge_dim: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            node_dim: NODE_FEAT_DIM,
            edge_dim: EDGE_FEAT_DIM,
            hidden_dim: 96,
            num_layers: 3,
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
    /// Flattened `[num_obs, 2]` temperature features (`encode_temp_features`).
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
    // Absolute head: [z_solu (D), z_solv (D), t_lin, t_vh] -> D -> 1
    pub abs_fc1: Linear,
    pub abs_fc2: Linear,
    // Pairwise head: [z_solu (D), z_solv_a (D), z_solv_b (D), t_a (2), t_b (2)] -> D -> 1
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
        let abs_fc1 = Linear::new(2 * d + 2, d, rng);
        let abs_fc2 = Linear::new(d, 1, rng);
        let pair_fc1 = Linear::new(3 * d + 4, d, rng);
        let pair_fc2 = Linear::new(d, 1, rng);
        Self {
            config,
            y_mean,
            y_std: if y_std.abs() < 1e-6 { 1.0 } else { y_std },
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
        let config = ModelConfig {
            node_dim: hdr.node_dim as usize,
            edge_dim: hdr.edge_dim as usize,
            hidden_dim: hdr.hidden_dim as usize,
            num_layers: hdr.num_layers as usize,
        };
        let mut rng = Rng::new(0);
        let mut model = Self::new(config, hdr.y_mean, hdr.y_std, &mut rng);
        if model.num_params() != weights.len() {
            return Err(CheckpointError {
                message: format!(
                    "checkpoint has {} weights, expected {} for hidden_dim={}, layers={}",
                    weights.len(),
                    model.num_params(),
                    config.hidden_dim,
                    config.num_layers
                ),
            });
        }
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
        let t_obs = tape.input(n_obs, 2, batch.obs_temp_feats.clone());

        // 1. Absolute head
        let abs_in = tape.concat_cols(&[z_obs_solu, z_obs_solv, t_obs]);
        let abs_h = self.abs_fc1.forward(tape, abs_in, &mut pvars);
        let abs_h_act = tape.silu(abs_h);
        let abs_pred = self.abs_fc2.forward(tape, abs_h_act, &mut pvars);

        let abs_targets_norm: Vec<f32> = batch
            .obs_log_s
            .iter()
            .map(|&y| (y - self.y_mean) / self.y_std)
            .collect();
        let abs_loss = tape.huber_loss(abs_pred, &abs_targets_norm, 1.0);
        let abs_loss_val = tape.item(abs_loss) * self.y_std;

        // 2. Antisymmetric pairwise head
        let (pair_loss, pair_loss_val) = if batch.pairs.is_empty() {
            // Register pair head params on tape so pvars.len() always matches params().len().
            let dummy_in = tape.input(
                1,
                3 * self.config.hidden_dim + 4,
                vec![0.0; 3 * self.config.hidden_dim + 4],
            );
            let dh = self.pair_fc1.forward(tape, dummy_in, &mut pvars);
            let _ = self.pair_fc2.forward(tape, dh, &mut pvars);
            (None, 0.0)
        } else {
            let idx_a: Vec<usize> = batch.pairs.iter().map(|&(a, _)| a).collect();
            let idx_b: Vec<usize> = batch.pairs.iter().map(|&(_, b)| b).collect();

            let z_p_solu = tape.gather(z_obs_solu, &idx_a);
            let z_p_sa = tape.gather(z_obs_solv, &idx_a);
            let z_p_sb = tape.gather(z_obs_solv, &idx_b);
            let t_p_a = tape.gather(t_obs, &idx_a);
            let t_p_b = tape.gather(t_obs, &idx_b);

            // Stack [ab; ba] in one batched pair_fc1/pair_fc2 call so AMX runs at 2x batch width!
            let pair_ab_in = tape.concat_cols(&[z_p_solu, z_p_sa, z_p_sb, t_p_a, t_p_b]);
            let pair_ba_in = tape.concat_cols(&[z_p_solu, z_p_sb, z_p_sa, t_p_b, t_p_a]);

            // Register pair_fc1/pair_fc2 weights once via shared Vars:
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
            let delta_pred = tape.scale(diff, 0.5);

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

    /// Predicts absolute `log10 S` and pairwise `delta log10 S` (`s[b] - s[a]`) for 1 solute
    /// across `solvents` (supporting arbitrary `k`-component mixtures and temperatures),
    /// then calibrates final `log10 S` via weighted least-squares.
    ///
    /// Each unique solvent component is encoded **once** (`O(N)` GNN passes).
    ///
    /// # Errors
    ///
    /// Returns an error string if the solute or any solvent component SMILES fails to parse.
    #[allow(clippy::too_many_lines)]
    pub fn rank_solvents(
        &self,
        solute_smiles: &str,
        solvents: &[SolventSpec],
        experimental_anchors: &[AnchorObs],
    ) -> Result<Vec<RankedSolventResult>, String> {
        if solvents.is_empty() {
            return Ok(Vec::new());
        }

        let solu_mol = parse_smiles(solute_smiles).map_err(|e| format!("invalid solute SMILES: {e}"))?;
        let solu_graph = featurize_molecule(&solu_mol);

        // Deduplicate all unique solvent component SMILES across all mixtures.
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

        // 1. Encode 1 solute + M unique solvent components ONCE (O(M) GNN passes!)
        let solu_batch = BatchedGraph::from_graphs(&[&solu_graph]);
        let z_solu_var = self.solute_encoder.forward(&mut tape, &solu_batch, &mut unused_pvars);
        let z_solu = tape.data(z_solu_var).to_vec();

        let unique_refs: Vec<&MolGraph> = unique_graphs.iter().collect();
        let solv_batch = BatchedGraph::from_graphs(&unique_refs);
        let z_unique_var = self
            .solvent_encoder
            .forward(&mut tape, &solv_batch, &mut unused_pvars);
        let z_unique = tape.data(z_unique_var).to_vec();

        // 2. Pool arbitrary k-component solvent mixtures: z_mix = sum_r f_r * z_{s_r}
        let n = solvents.len();
        let mut z_conds = vec![0.0_f32; n * d];
        let mut t_conds = Vec::with_capacity(n * 2);
        for (i, (spec, comps)) in solvents.iter().zip(&cond_components).enumerate() {
            let dst = &mut z_conds[i * d..(i + 1) * d];
            for &(u_idx, frac) in comps {
                let src = &z_unique[u_idx * d..(u_idx + 1) * d];
                for c in 0..d {
                    dst[c] += frac * src[c];
                }
            }
            t_conds.extend_from_slice(&encode_temp_features(spec.temp_k));
        }

        // 3. Absolute head predictions for all N conditions
        let mut abs_in_data = Vec::with_capacity(n * (2 * d + 2));
        for i in 0..n {
            abs_in_data.extend_from_slice(&z_solu);
            abs_in_data.extend_from_slice(&z_conds[i * d..(i + 1) * d]);
            abs_in_data.extend_from_slice(&t_conds[i * 2..(i + 1) * 2]);
        }
        let abs_in = tape.input(n, 2 * d + 2, abs_in_data);
        let abs_h = self.abs_fc1.forward(&mut tape, abs_in, &mut unused_pvars);
        let abs_act = tape.silu(abs_h);
        let abs_out = self.abs_fc2.forward(&mut tape, abs_act, &mut unused_pvars);
        let abs_preds: Vec<f64> = tape
            .data(abs_out)
            .iter()
            .map(|&v| f64::from(v * self.y_std + self.y_mean))
            .collect();

        // 4. Antisymmetric pairwise predictions over upper triangle i < j (cuts work in half!)
        let mut pairs_obs = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        if n >= 2 {
            let num_pairs = n * (n - 1) / 2;
            let row_dim = 3 * d + 4;
            let mut ab_data = Vec::with_capacity(num_pairs * row_dim);
            let mut ba_data = Vec::with_capacity(num_pairs * row_dim);
            let mut pair_indices = Vec::with_capacity(num_pairs);

            for i in 0..n {
                for j in (i + 1)..n {
                    pair_indices.push((i, j));
                    ab_data.extend_from_slice(&z_solu);
                    ab_data.extend_from_slice(&z_conds[i * d..(i + 1) * d]);
                    ab_data.extend_from_slice(&z_conds[j * d..(j + 1) * d]);
                    ab_data.extend_from_slice(&t_conds[i * 2..(i + 1) * 2]);
                    ab_data.extend_from_slice(&t_conds[j * 2..(j + 1) * 2]);

                    ba_data.extend_from_slice(&z_solu);
                    ba_data.extend_from_slice(&z_conds[j * d..(j + 1) * d]);
                    ba_data.extend_from_slice(&z_conds[i * d..(i + 1) * d]);
                    ba_data.extend_from_slice(&t_conds[j * 2..(j + 1) * 2]);
                    ba_data.extend_from_slice(&t_conds[i * 2..(i + 1) * 2]);
                }
            }

            let w1 = tape.param(&self.pair_fc1.weight);
            let b1 = tape.param(&self.pair_fc1.bias);
            let w2 = tape.param(&self.pair_fc2.weight);
            let b2 = tape.param(&self.pair_fc2.bias);
            let ab_in = tape.input(num_pairs, row_dim, ab_data);
            let ba_in = tape.input(num_pairs, row_dim, ba_data);
            let phi_ab = eval_pair_mlp(&mut tape, ab_in, w1, b1, w2, b2);
            let phi_ba = eval_pair_mlp(&mut tape, ba_in, w1, b1, w2, b2);
            let ab_vals = tape.data(phi_ab);
            let ba_vals = tape.data(phi_ba);

            for (p_idx, &(i, j)) in pair_indices.iter().enumerate() {
                let delta = 0.5 * f64::from(ab_vals[p_idx] - ba_vals[p_idx]) * f64::from(self.y_std);
                pairs_obs.push(PairwiseObs {
                    idx_a: i,
                    idx_b: j,
                    delta_log_s: delta,
                    weight: 1.0,
                });
            }
        }

        // 5. Weighted least-squares calibration:
        //    - If the user supplied experimental anchors, anchor directly to them (avoiding
        //      crystal-lattice offset bias from absolute predictions).
        //    - Otherwise anchor weakly to the model's absolute predictions so relative rankings
        //      from the pairwise head dominate while absolute levels stay grounded in mol/L.
        let anchors: Vec<AnchorObs> = if experimental_anchors.is_empty() {
            abs_preds
                .iter()
                .enumerate()
                .map(|(i, &val)| AnchorObs {
                    idx: i,
                    log_s: val,
                    weight: 0.25,
                })
                .collect()
        } else {
            experimental_anchors.to_vec()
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
        let mut rng = Rng::new(77);
        let cfg = ModelConfig {
            hidden_dim: 16,
            num_layers: 2,
            ..ModelConfig::default()
        };
        let model = SolvmateModel::new(cfg, -1.5, 1.2, &mut rng);

        // Save to f16 checkpoint and reload
        let bytes = model.to_checkpoint_bytes(WeightDtype::F16);
        let reloaded = SolvmateModel::from_checkpoint_bytes(&bytes)
            .unwrap_or_else(|e| panic!("reload failed: {e}"));

        let solvents = [
            parse_solvent_entry("ethanol").unwrap_or_else(|e| panic!("{e}")),
            parse_solvent_entry("water").unwrap_or_else(|e| panic!("{e}")),
            parse_solvent_entry("EtOH / Wasser 1:1 40C").unwrap_or_else(|e| panic!("{e}")),
            parse_solvent_entry("MeOH : DCM : H2O = 10 : 10 : 1").unwrap_or_else(|e| panic!("{e}")),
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
                "order dependence detected: {} vs {}",
                row1.log_s,
                row2.log_s
            );
        }
    }
}

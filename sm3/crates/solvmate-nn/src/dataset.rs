//! `BigSolDB` 2.2 CSV loader, solute-grouped train/val/test splits, batch sampling,
//! and ranking/regression evaluation metrics (Spearman ρ, Kendall τ, MAE, RMSE, R²).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use solvmate_chem::{MolGraph, featurize_molecule, parse_smiles, to_canonical_smiles};

use crate::gnn::BatchedGraph;
use crate::model::{
    SolvmateModel, TrainingBatch, VAN_T_HOFF_KJ_PER_B, encode_temp_features, encode_thermo_basis,
};
use crate::rank::{AnchorObs, PairwiseObs, solve_least_squares};
use crate::rng::Rng;
use crate::autograd::Tape;

/// One experimental solubility measurement from `BigSolDB` 2.2.
#[derive(Debug, Clone, Copy)]
pub struct Observation {
    pub solute_id: usize,
    pub solvent_id: usize,
    pub temp_k: f32,
    pub log_s: f32,
}

/// Pre-featurized in-memory solubility dataset with unique molecule pools.
#[derive(Debug, Clone)]
pub struct SolubilityDataset {
    pub solute_smiles: Vec<String>,
    pub solute_graphs: Vec<MolGraph>,
    pub solvent_smiles: Vec<String>,
    pub solvent_graphs: Vec<MolGraph>,
    /// All valid observations grouped by `solute_id` (`by_solute[solute_id]`).
    pub by_solute: Vec<Vec<Observation>>,
    pub total_observations: usize,
    pub skipped_rows: usize,
}

/// Solute-disjoint train / val / test split indices (`solute_id` lists).
#[derive(Debug, Clone)]
pub struct SoluteSplit {
    pub train_solutes: Vec<usize>,
    pub val_solutes: Vec<usize>,
    pub test_solutes: Vec<usize>,
}

/// Summary evaluation metrics on an unseen set of solutes.
#[derive(Debug, Clone, Copy, Default)]
pub struct EvalMetrics {
    pub num_solutes: usize,
    pub num_ranked_solutes: usize,
    pub num_cross_solvent_solutes: usize,
    pub num_observations: usize,
    // --- All conditions (solvents + temperatures) ---
    /// Mean per-solute Spearman ρ (joint pairwise + abs-anchor least squares).
    pub mean_spearman: f64,
    pub median_spearman: f64,
    pub mean_kendall: f64,
    /// Mean per-solute Spearman ρ using pure pairwise least-squares (`anchors = []`).
    pub pair_only_spearman: f64,
    /// Mean per-solute Spearman ρ using the absolute head alone.
    pub abs_only_spearman: f64,
    // --- Distinct solvents near ambient temperature (298.15 ± 10 K, removes T monotonicity) ---
    /// Mean cross-solvent Spearman ρ (joint pairwise + abs-anchor LS).
    pub cross_solvent_spearman: f64,
    pub cross_solvent_median_spearman: f64,
    pub cross_solvent_kendall: f64,
    /// Mean cross-solvent Spearman ρ using pure pairwise LS (`anchors = []`).
    pub pair_only_cross_solvent_spearman: f64,
    pub pair_only_cross_solvent_kendall: f64,
    /// Mean cross-solvent Spearman ρ using the absolute head alone.
    pub abs_only_cross_solvent_spearman: f64,
    pub abs_only_cross_solvent_kendall: f64,
    // --- Absolute regression accuracy (mol/L) ---
    pub abs_mae: f64,
    pub abs_rmse: f64,
    pub abs_r2: f64,
    // --- Temperature-dependence accuracy (within same solute & solvent) ---
    /// Number of unseen solute-solvent curves (`>= 4` pts, `dT >= 20 K`) evaluated for `dH_sol`.
    pub num_temp_curves: usize,
    /// MAE of predicted vs. experimental within-solvent `log10 S(T2) - log10 S(T1)` (`|dT| >= 10 K`).
    pub temp_delta_mae: f64,
    /// MAE (kJ/mol) of predicted vs. experimental apparent `dH_sol` across unseen T-curves.
    pub dh_sol_mae_kj: f64,
    /// Pearson `r` between predicted and experimental apparent `dH_sol` across unseen T-curves.
    pub dh_sol_pearson_r: f64,
    /// Mean per-solute Spearman `rho` ranking distinct solvents by their `dH_sol` slope.
    pub within_solute_dh_spearman: f64,
}

impl SolubilityDataset {
    /// Loads `BigSolDBv2.2.csv` (Zenodo `22648301`, CC-BY-4.0), deduplicating and featurizing
    /// every unique solute and solvent molecule once.
    ///
    /// Expects `BigSolDB` v2.2 columns:
    /// - col 0: `SMILES_Solute`
    /// - col 1: `Temperature_K`
    /// - col 3: `SMILES_Solvent`
    /// - col 6: `LogS(mol/L)`
    ///
    /// # Errors
    ///
    /// Returns an error message if the CSV cannot be opened or contains no valid rows.
    #[allow(clippy::too_many_lines)]
    pub fn load_bigsoldb_csv(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = BufReader::new(file);

        let mut solute_map: HashMap<String, usize> = HashMap::new();
        let mut solute_smiles = Vec::new();
        let mut solute_graphs = Vec::new();
        let mut by_solute: Vec<Vec<Observation>> = Vec::new();

        let mut solvent_map: HashMap<String, usize> = HashMap::new();
        let mut solvent_smiles = Vec::new();
        let mut solvent_graphs = Vec::new();

        let mut total_observations = 0_usize;
        let mut skipped_rows = 0_usize;

        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| format!("I/O error on line {}: {e}", line_idx + 1))?;
            if line_idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols = csv_first_cols(&line, 7);
            if cols.len() < 7 {
                skipped_rows += 1;
                continue;
            }
            let raw_solu = cols[0].trim();
            let raw_temp = cols[1].trim();
            let raw_solv = cols[3].trim();
            let raw_logs = cols[6].trim();

            if raw_solu.is_empty()
                || raw_solu == "-"
                || raw_solv.is_empty()
                || raw_solv == "-"
                || raw_logs.is_empty()
            {
                skipped_rows += 1;
                continue;
            }

            let (Ok(temp_k), Ok(log_s)) = (raw_temp.parse::<f32>(), raw_logs.parse::<f32>()) else {
                skipped_rows += 1;
                continue;
            };
            if !temp_k.is_finite() || temp_k <= 0.0 || !log_s.is_finite() {
                skipped_rows += 1;
                continue;
            }

            let solute_id = if let Some(&id) = solute_map.get(raw_solu) {
                id
            } else {
                let Ok(mol) = parse_smiles(raw_solu) else {
                    skipped_rows += 1;
                    continue;
                };
                let can = to_canonical_smiles(&mol);
                if let Some(&id) = solute_map.get(&can) {
                    solute_map.insert(raw_solu.to_string(), id);
                    id
                } else {
                    let id = solute_graphs.len();
                    solute_smiles.push(can.clone());
                    solute_graphs.push(featurize_molecule(&mol));
                    by_solute.push(Vec::new());
                    solute_map.insert(can, id);
                    solute_map.insert(raw_solu.to_string(), id);
                    id
                }
            };

            let solvent_id = if let Some(&id) = solvent_map.get(raw_solv) {
                id
            } else {
                let Ok(mol) = parse_smiles(raw_solv) else {
                    skipped_rows += 1;
                    continue;
                };
                let can = to_canonical_smiles(&mol);
                if let Some(&id) = solvent_map.get(&can) {
                    solvent_map.insert(raw_solv.to_string(), id);
                    id
                } else {
                    let id = solvent_graphs.len();
                    solvent_smiles.push(can.clone());
                    solvent_graphs.push(featurize_molecule(&mol));
                    solvent_map.insert(can, id);
                    solvent_map.insert(raw_solv.to_string(), id);
                    id
                }
            };

            by_solute[solute_id].push(Observation {
                solute_id,
                solvent_id,
                temp_k,
                log_s,
            });
            total_observations += 1;
        }

        if total_observations == 0 {
            return Err("dataset contains 0 valid solubility observations".to_string());
        }

        Ok(Self {
            solute_smiles,
            solute_graphs,
            solvent_smiles,
            solvent_graphs,
            by_solute,
            total_observations,
            skipped_rows,
        })
    }

    /// Creates a deterministic solute-disjoint `(train, val, test)` split (e.g. `0.8, 0.1, 0.1`).
    ///
    /// Every solute appears in strictly one split so validation/test measure true unseen-solute generalization.
    #[must_use]
    pub fn split_by_solute(&self, train_frac: f32, val_frac: f32, seed: u64) -> SoluteSplit {
        let mut ids: Vec<usize> = (0..self.solute_graphs.len()).collect();
        let mut rng = Rng::new(seed);
        rng.shuffle(&mut ids);

        let n = ids.len();
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n_train = ((n as f32) * train_frac).round() as usize;
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n_val = ((n as f32) * val_frac).round() as usize;

        let n_train = n_train.min(n);
        let n_val = n_val.min(n.saturating_sub(n_train));

        SoluteSplit {
            train_solutes: ids[..n_train].to_vec(),
            val_solutes: ids[n_train..n_train + n_val].to_vec(),
            test_solutes: ids[n_train + n_val..].to_vec(),
        }
    }

    /// Computes `(mean, std)` of `log_s` over a subset of `solute_ids`.
    #[must_use]
    pub fn target_stats(&self, solute_ids: &[usize]) -> (f32, f32) {
        let mut sum = 0.0_f64;
        let mut count = 0_u64;
        for &sid in solute_ids {
            for obs in &self.by_solute[sid] {
                sum += f64::from(obs.log_s);
                count += 1;
            }
        }
        if count == 0 {
            return (0.0, 1.0);
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = sum / (count as f64);
        let mut var_sum = 0.0_f64;
        for &sid in solute_ids {
            for obs in &self.by_solute[sid] {
                let d = f64::from(obs.log_s) - mean;
                var_sum += d * d;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let std = (var_sum / (count as f64)).sqrt().max(1e-6);
        #[allow(clippy::cast_possible_truncation)]
        (mean as f32, std as f32)
    }

    /// Builds one deduplicated [`TrainingBatch`] for a mini-batch of `batch_solute_ids`.
    ///
    /// Caps sampled observations (`max_obs_per_solute`) and pairs (`max_pairs_per_solute`)
    /// per solute so heavily measured compounds do not dominate the loss.
    #[must_use]
    pub fn build_training_batch(
        &self,
        batch_solute_ids: &[usize],
        max_obs_per_solute: usize,
        max_pairs_per_solute: usize,
        rng: &mut Rng,
    ) -> TrainingBatch {
        let mut solu_refs: Vec<&MolGraph> = Vec::with_capacity(batch_solute_ids.len());
        let mut solv_local_map: HashMap<usize, usize> = HashMap::new();
        let mut solv_refs: Vec<&MolGraph> = Vec::new();

        let mut obs_solute_idx = Vec::new();
        let mut obs_solvent_idx = Vec::new();
        let mut obs_temp_k = Vec::new();
        let mut obs_temp_feats = Vec::new();
        let mut obs_log_s = Vec::new();
        let mut pairs = Vec::new();

        for (local_solu_idx, &sid) in batch_solute_ids.iter().enumerate() {
            solu_refs.push(&self.solute_graphs[sid]);
            let all_obs = &self.by_solute[sid];
            if all_obs.is_empty() {
                continue;
            }

            // Sample up to `max_obs_per_solute` observations uniformly without replacement.
            let mut indices: Vec<usize> = (0..all_obs.len()).collect();
            if indices.len() > max_obs_per_solute {
                rng.shuffle(&mut indices);
                indices.truncate(max_obs_per_solute);
            }

            let obs_start = obs_solute_idx.len();
            for &oi in &indices {
                let obs = all_obs[oi];
                let local_solv = if let Some(&ls) = solv_local_map.get(&obs.solvent_id) {
                    ls
                } else {
                    let next = solv_refs.len();
                    solv_local_map.insert(obs.solvent_id, next);
                    solv_refs.push(&self.solvent_graphs[obs.solvent_id]);
                    next
                };
                obs_solute_idx.push(local_solu_idx);
                obs_solvent_idx.push(local_solv);
                obs_temp_k.push(obs.temp_k);
                obs_temp_feats.extend_from_slice(&encode_temp_features(obs.temp_k));
                obs_log_s.push(obs.log_s);
            }
            let obs_end = obs_solute_idx.len();
            let k = obs_end - obs_start;

            // Sample within-solute pairs (a, b) with distinct measurements.
            if k >= 2 {
                let mut cand_pairs = Vec::with_capacity(k * (k - 1) / 2);
                for i in obs_start..obs_end {
                    for j in (i + 1)..obs_end {
                        if (obs_log_s[j] - obs_log_s[i]).abs() >= 0.05 {
                            cand_pairs.push((i, j));
                        }
                    }
                }
                if cand_pairs.len() > max_pairs_per_solute {
                    rng.shuffle(&mut cand_pairs);
                    cand_pairs.truncate(max_pairs_per_solute);
                }
                pairs.extend(cand_pairs);
            }
        }

        TrainingBatch {
            solutes: BatchedGraph::from_graphs(&solu_refs),
            solvents: BatchedGraph::from_graphs(&solv_refs),
            obs_solute_idx,
            obs_solvent_idx,
            obs_temp_k,
            obs_temp_feats,
            obs_log_s,
            pairs,
        }
    }
}

/// Evaluates a [`SolvmateModel`] on a set of unseen `solute_ids`.
///
/// Pre-encodes all unique solutes and solvents **once** in a single inference pass, then
/// scores both the absolute head and the antisymmetric pairwise + least-squares ranker per solute.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn evaluate_model(
    model: &SolvmateModel,
    dataset: &SolubilityDataset,
    solute_ids: &[usize],
) -> EvalMetrics {
    let d = model.config.hidden_dim;
    let mut tape = Tape::new_inference();
    let mut unused = Vec::new();

    // 1. Encode all evaluation solutes once
    let solu_refs: Vec<&MolGraph> = solute_ids
        .iter()
        .map(|&sid| &dataset.solute_graphs[sid])
        .collect();
    let solu_batch = BatchedGraph::from_graphs(&solu_refs);
    let z_solu_var = model
        .solute_encoder
        .forward(&mut tape, &solu_batch, &mut unused);
    let z_solu_all = tape.data(z_solu_var).to_vec();

    // 2. Encode all solvents in dataset once
    let solv_refs: Vec<&MolGraph> = dataset.solvent_graphs.iter().collect();
    let solv_batch = BatchedGraph::from_graphs(&solv_refs);
    let z_solv_var = model
        .solvent_encoder
        .forward(&mut tape, &solv_batch, &mut unused);
    let z_solv_all = tape.data(z_solv_var).to_vec();

    let mut spears = Vec::new();
    let mut pair_only_spears = Vec::new();
    let mut abs_spears = Vec::new();
    let mut kendalls = Vec::new();

    let mut cs_spears = Vec::new();
    let mut cs_kendalls = Vec::new();
    let mut cs_pair_spears = Vec::new();
    let mut cs_pair_kendalls = Vec::new();
    let mut cs_abs_spears = Vec::new();
    let mut cs_abs_kendalls = Vec::new();

    let mut all_y_true: Vec<f64> = Vec::new();
    let mut all_y_pred: Vec<f64> = Vec::new();
    let mut temp_delta_errs: Vec<f64> = Vec::new();
    let mut dh_true_all: Vec<f64> = Vec::new();
    let mut dh_pred_all: Vec<f64> = Vec::new();
    let mut within_solute_dh_rhos: Vec<f64> = Vec::new();

    for (local_s, &sid) in solute_ids.iter().enumerate() {
        let obs_list = &dataset.by_solute[sid];
        if obs_list.is_empty() {
            continue;
        }
        let z_solu = &z_solu_all[local_s * d..(local_s + 1) * d];
        let n = obs_list.len();

        // Absolute / thermodynamic head predictions for all conditions of this solute
        tape.clear();
        let mut z_conds = Vec::with_capacity(n * d);
        let mut temps_k = Vec::with_capacity(n);
        for obs in obs_list {
            z_conds.extend_from_slice(&z_solv_all[obs.solvent_id * d..(obs.solvent_id + 1) * d]);
            temps_k.push(obs.temp_k);
        }
        let (abs_preds, t_shifts_norm, _) =
            model.eval_abs_head_batch(&mut tape, z_solu, &z_conds, &temps_k);

        let y_true: Vec<f64> = obs_list.iter().map(|o| f64::from(o.log_s)).collect();
        all_y_true.extend_from_slice(&y_true);
        all_y_pred.extend_from_slice(&abs_preds);

        // 0) Within-solvent temperature-dependence & apparent dH_sol evaluation
        let mut by_solvent: HashMap<usize, Vec<usize>> = HashMap::new();
        for (idx, obs) in obs_list.iter().enumerate() {
            by_solvent.entry(obs.solvent_id).or_default().push(idx);
        }
        let mut solute_dh_true = Vec::new();
        let mut solute_dh_pred = Vec::new();
        for idxs in by_solvent.values() {
            if idxs.len() < 2 {
                continue;
            }
            for a_pos in 0..idxs.len() {
                let ia = idxs[a_pos];
                for &ib in &idxs[a_pos + 1..] {
                    if (obs_list[ib].temp_k - obs_list[ia].temp_k).abs() >= 10.0 {
                        let d_true = y_true[ib] - y_true[ia];
                        let d_pred = abs_preds[ib] - abs_preds[ia];
                        temp_delta_errs.push((d_pred - d_true).abs());
                    }
                }
            }
            if idxs.len() >= 4 {
                let mut t_min = f32::INFINITY;
                let mut t_max = f32::NEG_INFINITY;
                for &idx in idxs {
                    t_min = t_min.min(obs_list[idx].temp_k);
                    t_max = t_max.max(obs_list[idx].temp_k);
                }
                if t_max - t_min >= 20.0 {
                    let phis: Vec<f64> = idxs
                        .iter()
                        .map(|&idx| f64::from(encode_thermo_basis(obs_list[idx].temp_k)[0]))
                        .collect();
                    let yt: Vec<f64> = idxs.iter().map(|&idx| y_true[idx]).collect();
                    let yp: Vec<f64> = idxs.iter().map(|&idx| abs_preds[idx]).collect();
                    if let (Some(bt), Some(bp)) = (ols_slope(&phis, &yt), ols_slope(&phis, &yp)) {
                        let dht = bt * VAN_T_HOFF_KJ_PER_B;
                        let dhp = bp * VAN_T_HOFF_KJ_PER_B;
                        dh_true_all.push(dht);
                        dh_pred_all.push(dhp);
                        solute_dh_true.push(dht);
                        solute_dh_pred.push(dhp);
                    }
                }
            }
        }
        if solute_dh_true.len() >= 3
            && let Some(rho_dh) = spearman_rho(&solute_dh_true, &solute_dh_pred)
        {
            within_solute_dh_rhos.push(rho_dh);
        }

        // 1) Overall ranking (all solvents + temperatures, subsampled to <= 48 points)
        if n >= 3 {
            let step = (n / 48).max(1);
            let sub_idx: Vec<usize> = (0..n).step_by(step).take(48).collect();
            if sub_idx.len() >= 3 {
                let (joint_ranked, pair_ranked, sub_abs, sub_true) = score_subset(
                    model,
                    &mut tape,
                    z_solu,
                    &z_conds,
                    &temps_k,
                    &t_shifts_norm,
                    &abs_preds,
                    &y_true,
                    &sub_idx,
                );
                if let Some(rho) = spearman_rho(&sub_true, &joint_ranked) {
                    spears.push(rho);
                }
                if let Some(rho_p) = spearman_rho(&sub_true, &pair_ranked) {
                    pair_only_spears.push(rho_p);
                }
                if let Some(rho_abs) = spearman_rho(&sub_true, &sub_abs) {
                    abs_spears.push(rho_abs);
                }
                if let Some(tau) = kendall_tau_b(&sub_true, &joint_ranked) {
                    kendalls.push(tau);
                }
            }
        }

        // 2) Cross-solvent-only ranking: 1 observation per distinct solvent closest to 298.15 K
        //    within [288.15 K, 308.15 K] (eliminates trivial temperature-monotonicity inflation).
        let mut best_per_solvent: HashMap<usize, (usize, f32)> = HashMap::new();
        for (idx, obs) in obs_list.iter().enumerate() {
            let dt = (obs.temp_k - 298.15).abs();
            if dt <= 10.0 {
                let replace = best_per_solvent
                    .get(&obs.solvent_id)
                    .is_none_or(|&(_, best_dt)| dt < best_dt);
                if replace {
                    best_per_solvent.insert(obs.solvent_id, (idx, dt));
                }
            }
        }
        if best_per_solvent.len() >= 3 {
            let mut cs_idx: Vec<usize> = best_per_solvent.values().map(|&(i, _)| i).collect();
            cs_idx.sort_unstable();
            if cs_idx.len() > 48 {
                cs_idx.truncate(48);
            }
            let (joint_ranked, pair_ranked, sub_abs, sub_true) = score_subset(
                model,
                &mut tape,
                z_solu,
                &z_conds,
                &temps_k,
                &t_shifts_norm,
                &abs_preds,
                &y_true,
                &cs_idx,
            );
            if let Some(rho) = spearman_rho(&sub_true, &joint_ranked) {
                cs_spears.push(rho);
            }
            if let Some(tau) = kendall_tau_b(&sub_true, &joint_ranked) {
                cs_kendalls.push(tau);
            }
            if let Some(rho_p) = spearman_rho(&sub_true, &pair_ranked) {
                cs_pair_spears.push(rho_p);
            }
            if let Some(tau_p) = kendall_tau_b(&sub_true, &pair_ranked) {
                cs_pair_kendalls.push(tau_p);
            }
            if let Some(rho_a) = spearman_rho(&sub_true, &sub_abs) {
                cs_abs_spears.push(rho_a);
            }
            if let Some(tau_a) = kendall_tau_b(&sub_true, &sub_abs) {
                cs_abs_kendalls.push(tau_a);
            }
        }
    }

    let (abs_mae, abs_rmse, abs_r2) = regression_metrics(&all_y_true, &all_y_pred);
    let mean_spearman = mean_slice(&spears);
    let median_spearman = median_slice(&mut spears);
    let mean_kendall = mean_slice(&kendalls);
    let pair_only_spearman = mean_slice(&pair_only_spears);
    let abs_only_spearman = mean_slice(&abs_spears);

    let cross_solvent_spearman = mean_slice(&cs_spears);
    let cross_solvent_median_spearman = median_slice(&mut cs_spears);
    let cross_solvent_kendall = mean_slice(&cs_kendalls);
    let pair_only_cross_solvent_spearman = mean_slice(&cs_pair_spears);
    let pair_only_cross_solvent_kendall = mean_slice(&cs_pair_kendalls);
    let abs_only_cross_solvent_spearman = mean_slice(&cs_abs_spears);
    let abs_only_cross_solvent_kendall = mean_slice(&cs_abs_kendalls);

    let temp_delta_mae = mean_slice(&temp_delta_errs);
    let (dh_sol_mae_kj, _, _) = regression_metrics(&dh_true_all, &dh_pred_all);
    let dh_sol_pearson_r = pearson_r(&dh_true_all, &dh_pred_all).unwrap_or(0.0);
    let within_solute_dh_spearman = mean_slice(&within_solute_dh_rhos);

    EvalMetrics {
        num_solutes: solute_ids.len(),
        num_ranked_solutes: spears.len(),
        num_cross_solvent_solutes: cs_spears.len(),
        num_observations: all_y_true.len(),
        mean_spearman,
        median_spearman,
        mean_kendall,
        pair_only_spearman,
        abs_only_spearman,
        cross_solvent_spearman,
        cross_solvent_median_spearman,
        cross_solvent_kendall,
        pair_only_cross_solvent_spearman,
        pair_only_cross_solvent_kendall,
        abs_only_cross_solvent_spearman,
        abs_only_cross_solvent_kendall,
        abs_mae,
        abs_rmse,
        abs_r2,
        num_temp_curves: dh_true_all.len(),
        temp_delta_mae,
        dh_sol_mae_kj,
        dh_sol_pearson_r,
        within_solute_dh_spearman,
    }
}

#[allow(clippy::too_many_arguments)]
fn score_subset(
    model: &SolvmateModel,
    tape: &mut Tape,
    z_solu: &[f32],
    z_conds: &[f32],
    temps_k: &[f32],
    t_shifts_norm: &[f64],
    abs_preds: &[f64],
    y_true: &[f64],
    sub_idx: &[usize],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let m = sub_idx.len();
    let num_pairs = m * (m - 1) / 2;
    let mut pair_orig = Vec::with_capacity(num_pairs);
    let mut pair_local = Vec::with_capacity(num_pairs);
    for i in 0..m {
        for j in (i + 1)..m {
            pair_orig.push((sub_idx[i], sub_idx[j]));
            pair_local.push((i, j));
        }
    }

    tape.clear();
    let deltas = model.eval_pair_deltas_batch(
        tape,
        z_solu,
        z_conds,
        temps_k,
        t_shifts_norm,
        &pair_orig,
    );
    let p_obs: Vec<PairwiseObs> = pair_local
        .into_iter()
        .zip(deltas)
        .map(|((i, j), delta)| PairwiseObs {
            idx_a: i,
            idx_b: j,
            delta_log_s: delta,
            weight: 1.0,
        })
        .collect();

    let sub_abs: Vec<f64> = sub_idx.iter().map(|&idx| abs_preds[idx]).collect();
    let sub_true: Vec<f64> = sub_idx.iter().map(|&idx| y_true[idx]).collect();
    let anchors: Vec<AnchorObs> = sub_abs
        .iter()
        .enumerate()
        .map(|(i, &val)| AnchorObs {
            idx: i,
            log_s: val,
            weight: 0.25,
        })
        .collect();
    let joint_ranked =
        solve_least_squares(m, &p_obs, &anchors).unwrap_or_else(|| sub_abs.clone());
    let pair_ranked = solve_least_squares(m, &p_obs, &[]).unwrap_or_else(|| vec![0.0; m]);
    (joint_ranked, pair_ranked, sub_abs, sub_true)
}

fn ols_slope(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() < 2 || xs.len() != ys.len() {
        return None;
    }
    let mx = mean_slice(xs);
    let my = mean_slice(ys);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys) {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den < 1e-12 {
        None
    } else {
        Some(num / den)
    }
}

fn mean_slice(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        xs.iter().sum::<f64>() / (xs.len() as f64)
    }
}

fn median_slice(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(f64::total_cmp);
    let mid = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        f64::midpoint(xs[mid - 1], xs[mid])
    } else {
        xs[mid]
    }
}

fn regression_metrics(y_true: &[f64], y_pred: &[f64]) -> (f64, f64, f64) {
    if y_true.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    #[allow(clippy::cast_precision_loss)]
    let n = y_true.len() as f64;
    let mean_y = y_true.iter().sum::<f64>() / n;
    let mut mae = 0.0_f64;
    let mut sse = 0.0_f64;
    let mut sst = 0.0_f64;
    for (&yt, &yp) in y_true.iter().zip(y_pred) {
        let err = yp - yt;
        mae += err.abs();
        sse += err * err;
        let dy = yt - mean_y;
        sst += dy * dy;
    }
    let r2 = if sst > 1e-12 { 1.0 - sse / sst } else { 0.0 };
    (mae / n, (sse / n).sqrt(), r2)
}

/// Computes Spearman's rank correlation $\rho$ with average tie ranks.
#[must_use]
pub fn spearman_rho(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson_r(&rx, &ry)
}

/// Computes Kendall's `tau-b` rank correlation (handles ties cleanly).
#[must_use]
pub fn kendall_tau_b(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len();
    if n != y.len() || n < 2 {
        return None;
    }
    let mut concordant = 0.0_f64;
    let mut discordant = 0.0_f64;
    let mut ties_x = 0.0_f64;
    let mut ties_y = 0.0_f64;

    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[j] - x[i];
            let dy = y[j] - y[i];
            let tx = dx.abs() < 1e-12;
            let ty = dy.abs() < 1e-12;
            if tx && ty {
                continue;
            }
            if tx {
                ties_x += 1.0;
            } else if ty {
                ties_y += 1.0;
            } else if dx * dy > 0.0 {
                concordant += 1.0;
            } else {
                discordant += 1.0;
            }
        }
    }
    let denom = ((concordant + discordant + ties_x) * (concordant + discordant + ties_y)).sqrt();
    if denom < 1e-12 {
        None
    } else {
        Some((concordant - discordant) / denom)
    }
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0_usize;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[idx[j]] - vals[idx[i]]).abs() < 1e-12 {
            j += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        let avg_rank = 0.5 * ((i + j - 1) as f64);
        for &pos in &idx[i..j] {
            ranks[pos] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn pearson_r(x: &[f64], y: &[f64]) -> Option<f64> {
    #[allow(clippy::cast_precision_loss)]
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y) {
        let dx = xi - mx;
        let dy = yi - my;
        num += dx * dy;
        sx += dx * dx;
        sy += dy * dy;
    }
    let denom = (sx * sy).sqrt();
    if denom < 1e-12 { None } else { Some(num / denom) }
}

/// Splits the first `max_cols` fields of an RFC 4180 CSV line (handling quoted commas).
fn csv_first_cols(line: &str, max_cols: usize) -> Vec<String> {
    let mut cols = Vec::with_capacity(max_cols);
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '"' => in_quotes = true,
                ',' => {
                    cols.push(std::mem::take(&mut cur));
                    if cols.len() == max_cols {
                        return cols;
                    }
                }
                '\r' => {}
                _ => cur.push(ch),
            }
        }
    }
    if cols.len() < max_cols {
        cols.push(cur);
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spearman_and_kendall_exact_values() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [10.0, 20.0, 30.0, 40.0, 50.0];
        let rev = [5.0, 4.0, 3.0, 2.0, 1.0];
        assert!((spearman_rho(&a, &b).unwrap_or(0.0) - 1.0).abs() < 1e-12);
        assert!((spearman_rho(&a, &rev).unwrap_or(0.0) - (-1.0)).abs() < 1e-12);
        assert!((kendall_tau_b(&a, &b).unwrap_or(0.0) - 1.0).abs() < 1e-12);
        assert!((kendall_tau_b(&a, &rev).unwrap_or(0.0) - (-1.0)).abs() < 1e-12);
    }
}

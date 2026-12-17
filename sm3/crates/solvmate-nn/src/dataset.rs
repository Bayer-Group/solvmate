//! `BigSolDB` 2.2 CSV loader, solute-grouped train/val/test splits, batch sampling,
//! and ranking/regression evaluation metrics (Spearman ρ, Kendall τ, MAE, RMSE, R²).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use solvmate_chem::{
    BondStereo, Chirality, Element, MolGraph, Molecule, featurize_molecule, parse_smiles, perceive,
    to_canonical_smiles,
};

use crate::autograd::Tape;
use crate::gnn::BatchedGraph;
use crate::model::{
    SolvmateModel, TempHead, TrainingBatch, VAN_T_HOFF_KJ_PER_B, encode_temp_features,
    encode_thermo_basis,
};
use crate::rank::{AnchorObs, PairwiseObs, solve_least_squares};
use crate::rng::Rng;

/// One experimental solubility measurement from `BigSolDB` 2.2.
#[derive(Debug, Clone, Copy)]
pub struct Observation {
    pub solute_id: usize,
    pub solvent_id: usize,
    pub temp_k: f32,
    pub log_s: f32,
    /// 0-based index of the source data row in the CSV (header excluded), so that
    /// `pandas.read_csv(path).iloc[source_row]` returns the original measurement.
    pub source_row: usize,
}

/// Pre-featurized in-memory solubility dataset with unique molecule pools.
#[derive(Debug, Clone)]
pub struct SolubilityDataset {
    pub solute_smiles: Vec<String>,
    /// Stereo-stripped largest-fragment canonical SMILES per solute (used to prevent
    /// salt/hydrate/enantiomer/diastereomer split leakage across train/val/test).
    pub solute_parent_keys: Vec<String>,
    /// Optional `PubChem_CID` per solute (used to group tautomers/duplicates during splitting).
    pub solute_pubchem_cids: Vec<Option<String>>,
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
        let mut solute_parent_keys = Vec::new();
        let mut solute_pubchem_cids: Vec<Option<String>> = Vec::new();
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
            let cols = csv_first_cols(&line, 11);
            if cols.len() < 7 {
                skipped_rows += 1;
                continue;
            }
            let raw_solu = cols[0].trim();
            let raw_temp = cols[1].trim();
            let raw_solv = cols[3].trim();
            let raw_logs = cols[6].trim();
            let raw_cid = cols
                .get(10)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && *s != "-");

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
                    let parent_key = parent_connectivity_key(&mol);
                    solute_smiles.push(can.clone());
                    solute_parent_keys.push(parent_key);
                    solute_pubchem_cids.push(raw_cid.map(str::to_string));
                    solute_graphs.push(featurize_molecule(&mol));
                    by_solute.push(Vec::new());
                    solute_map.insert(can, id);
                    solute_map.insert(raw_solu.to_string(), id);
                    id
                }
            };
            if solute_pubchem_cids[solute_id].is_none()
                && let Some(cid) = raw_cid
            {
                solute_pubchem_cids[solute_id] = Some(cid.to_string());
            }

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
                source_row: line_idx - 1,
            });
            total_observations += 1;
        }

        if total_observations == 0 {
            return Err("dataset contains 0 valid solubility observations".to_string());
        }

        Ok(Self {
            solute_smiles,
            solute_parent_keys,
            solute_pubchem_cids,
            solute_graphs,
            solvent_smiles,
            solvent_graphs,
            by_solute,
            total_observations,
            skipped_rows,
        })
    }

    /// Groups solutes that must never be separated across train/val/test: solutes sharing
    /// the same stereo-stripped largest-fragment parent connectivity key (salts, hydrates,
    /// enantiomers, diastereomers, racemates) or the same `PubChem_CID` (tautomers).
    ///
    /// Groups are returned in a deterministic order (by union-find root); each group lists
    /// its `solute_id`s in ascending order. [`Self::split_by_solute`] shuffles exactly this list.
    #[must_use]
    pub fn leakage_groups(&self) -> Vec<Vec<usize>> {
        let n = self.solute_graphs.len();
        // Union-find grouping solutes by parent connectivity key and PubChem CID
        let mut parent: Vec<usize> = (0..n).collect();
        let mut key_owner: HashMap<&str, usize> = HashMap::new();
        for (i, key) in self.solute_parent_keys.iter().enumerate() {
            if key.is_empty() {
                continue;
            }
            if let Some(&first) = key_owner.get(key.as_str()) {
                uf_union(&mut parent, first, i);
            } else {
                key_owner.insert(key.as_str(), i);
            }
        }
        let mut cid_owner: HashMap<&str, usize> = HashMap::new();
        for (i, cid_opt) in self.solute_pubchem_cids.iter().enumerate() {
            if let Some(cid) = cid_opt.as_deref() {
                if let Some(&first) = cid_owner.get(cid) {
                    uf_union(&mut parent, first, i);
                } else {
                    cid_owner.insert(cid, i);
                }
            }
        }

        let mut grouped: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..n {
            let root = uf_find(&mut parent, i);
            grouped.entry(root).or_default().push(i);
        }
        grouped.into_values().collect()
    }

    /// Creates a deterministic parent-grouped solute-disjoint `(train, val, test)` split
    /// (e.g. `0.8, 0.1, 0.1`).
    ///
    /// Solutes sharing the same stereo-stripped largest-fragment parent scaffold (salts,
    /// hydrates, enantiomers, diastereomers, racemates) or the same `PubChem_CID` (tautomers)
    /// are assigned together to strictly one split, preventing cross-split data leakage.
    #[must_use]
    pub fn split_by_solute(&self, train_frac: f32, val_frac: f32, seed: u64) -> SoluteSplit {
        let n = self.solute_graphs.len();
        if n == 0 {
            return SoluteSplit {
                train_solutes: Vec::new(),
                val_solutes: Vec::new(),
                test_solutes: Vec::new(),
            };
        }

        let mut groups = self.leakage_groups();
        let mut rng = Rng::new(seed);
        rng.shuffle(&mut groups);

        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n_train = ((n as f32) * train_frac).round() as usize;
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n_val = ((n as f32) * val_frac).round() as usize;
        let n_train = n_train.min(n);
        let n_val = n_val.min(n.saturating_sub(n_train));

        let mut train_solutes = Vec::with_capacity(n_train);
        let mut val_solutes = Vec::with_capacity(n_val);
        let mut test_solutes = Vec::with_capacity(n.saturating_sub(n_train + n_val));

        for g in groups {
            if train_solutes.len() < n_train {
                train_solutes.extend(g);
            } else if val_solutes.len() < n_val {
                val_solutes.extend(g);
            } else {
                test_solutes.extend(g);
            }
        }

        SoluteSplit {
            train_solutes,
            val_solutes,
            test_solutes,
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

            // Sample within-solute pairs (a, b) with distinct (solvent, T) conditions and measurements.
            // Pairs at identical (solvent, T) have identically zero antisymmetric prediction & gradient.
            if k >= 2 {
                let mut cand_pairs = Vec::with_capacity(k * (k - 1) / 2);
                for i in obs_start..obs_end {
                    for j in (i + 1)..obs_end {
                        let same_cond = obs_solvent_idx[i] == obs_solvent_idx[j]
                            && (obs_temp_k[i] - obs_temp_k[j]).abs() < 0.5;
                        if !same_cond && (obs_log_s[j] - obs_log_s[i]).abs() >= 0.05 {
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

        // 0) Within-solvent temperature-dependence & apparent dH_sol evaluation.
        //    For thermodynamic heads (VantHoff/Apelblat), within a single solvent `predict_t_curves`
        //    differs from `abs_preds` only by a T-independent offset `a_cal[s] - a_ref[s]`, so
        //    within-solvent deltas and OLS slopes match `abs_preds` algebraically.
        //    For `TempHead::Mlp`, `predict_t_curves` runs the joint pairwise + abs-anchor solver
        //    (`score_subset`), so we score `Mlp` via `score_subset` for a strictly fair comparison.
        let mut by_solvent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, obs) in obs_list.iter().enumerate() {
            by_solvent.entry(obs.solvent_id).or_default().push(idx);
        }
        let mut solute_dh_true = Vec::new();
        let mut solute_dh_pred = Vec::new();
        for idxs_raw in by_solvent.values() {
            if idxs_raw.len() < 2 {
                continue;
            }
            let mut sorted_idxs = idxs_raw.clone();
            sorted_idxs.sort_by(|&a, &b| obs_list[a].temp_k.total_cmp(&obs_list[b].temp_k));
            let eval_idxs: Vec<usize> = if model.config.temp_head == TempHead::Mlp && sorted_idxs.len() > 48 {
                evenly_spaced_indices(sorted_idxs.len(), 48)
                    .into_iter()
                    .map(|p| sorted_idxs[p])
                    .collect()
            } else {
                sorted_idxs
            };
            let curve_preds: Vec<f64> = if model.config.temp_head == TempHead::Mlp {
                let (joint_ranked, _, _, _) = score_subset(
                    model,
                    &mut tape,
                    z_solu,
                    &z_conds,
                    &temps_k,
                    &t_shifts_norm,
                    &abs_preds,
                    &y_true,
                    &eval_idxs,
                );
                joint_ranked
            } else {
                eval_idxs.iter().map(|&idx| abs_preds[idx]).collect()
            };

            for a_pos in 0..eval_idxs.len() {
                let ia = eval_idxs[a_pos];
                for b_pos in (a_pos + 1)..eval_idxs.len() {
                    let ib = eval_idxs[b_pos];
                    if (obs_list[ib].temp_k - obs_list[ia].temp_k).abs() >= 10.0 {
                        let d_true = y_true[ib] - y_true[ia];
                        let d_pred = curve_preds[b_pos] - curve_preds[a_pos];
                        temp_delta_errs.push((d_pred - d_true).abs());
                    }
                }
            }
            if eval_idxs.len() >= 4 {
                let t_min = obs_list[eval_idxs[0]].temp_k;
                let t_max = obs_list[eval_idxs[eval_idxs.len() - 1]].temp_k;
                if t_max - t_min >= 20.0 {
                    let phis: Vec<f64> = eval_idxs
                        .iter()
                        .map(|&idx| f64::from(encode_thermo_basis(obs_list[idx].temp_k)[0]))
                        .collect();
                    let yt: Vec<f64> = eval_idxs.iter().map(|&idx| y_true[idx]).collect();
                    if let (Some(bt), Some(bp)) = (ols_slope(&phis, &yt), ols_slope(&phis, &curve_preds)) {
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

        // 1) Overall ranking (all solvents + temperatures, evenly subsampled to <= 48 points)
        if n >= 3 {
            let sub_idx = evenly_spaced_indices(n, 48);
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
                let pick = evenly_spaced_indices(cs_idx.len(), 48);
                cs_idx = pick.into_iter().map(|p| cs_idx[p]).collect();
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
pub(crate) fn score_subset(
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

pub(crate) fn ols_slope(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() < 2
        || xs.len() != ys.len()
        || !xs.iter().all(|v| v.is_finite())
        || !ys.iter().all(|v| v.is_finite())
    {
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
    if !den.is_finite() || den < 1e-12 {
        None
    } else {
        let slope = num / den;
        slope.is_finite().then_some(slope)
    }
}

/// Returns up to `max_k` indices uniformly spanning `0..n` (covering both endpoints when `n > max_k >= 2`).
pub(crate) fn evenly_spaced_indices(n: usize, max_k: usize) -> Vec<usize> {
    if n <= max_k {
        return (0..n).collect();
    }
    if max_k == 0 {
        return Vec::new();
    }
    if max_k == 1 {
        return vec![0];
    }
    (0..max_k).map(|i| i * (n - 1) / (max_k - 1)).collect()
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

/// Extracts the stereo-stripped, salt-neutralized, largest-fragment parent [`Molecule`].
///
/// Used both by [`parent_connectivity_key`] (for leak-free split & hold-out deduplication)
/// and for parent-structure ECFP4 fingerprint similarity so counterions/hydrates do not
/// distort structural similarity against training solutes.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn parent_molecule(mol: &Molecule) -> Molecule {
    let n = mol.atoms.len();
    if n == 0 {
        return Molecule::new();
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in &mol.bonds {
        adj[b.u].push(b.v);
        adj[b.v].push(b.u);
    }

    let mut visited = vec![false; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut stack = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        components.push(comp);
    }

    let multi_component = components.len() > 1;
    let mut best: Option<(usize, usize, String, Molecule)> = None;

    for comp in &components {
        let heavy_count = comp
            .iter()
            .filter(|&&idx| mol.atoms[idx].element != Element::H)
            .count();
        let mut old_to_new = vec![usize::MAX; n];
        let mut sub = Molecule::new();
        for (new_idx, &old_idx) in comp.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
            let mut atom = mol.atoms[old_idx].clone();
            atom.chirality = Chirality::None;
            atom.isotope = None;
            atom.atom_class = None;
            sub.add_atom(atom);
        }
        for b in &mol.bonds {
            let na = old_to_new[b.u];
            let nb = old_to_new[b.v];
            if na != usize::MAX && nb != usize::MAX {
                let mut bond = *b;
                bond.u = na;
                bond.v = nb;
                bond.stereo = BondStereo::None;
                let _ = sub.add_bond(bond);
            }
        }

        // Neutralize simple counterion-balanced salt protonation on multi-component entries
        // (e.g., R-NH3+ . Cl- -> R-NH2; R-COO- . Na+ -> R-COOH) without disturbing zwitterions/nitro.
        if multi_component {
            let sub_n = sub.atoms.len();
            let mut has_neg_nbr = vec![false; sub_n];
            let mut has_pos_nbr = vec![false; sub_n];
            let mut deg = vec![0_usize; sub_n];
            for b in &sub.bonds {
                deg[b.u] += 1;
                deg[b.v] += 1;
                if sub.atoms[b.v].formal_charge < 0 {
                    has_neg_nbr[b.u] = true;
                }
                if sub.atoms[b.u].formal_charge < 0 {
                    has_neg_nbr[b.v] = true;
                }
                if sub.atoms[b.v].formal_charge > 0 {
                    has_pos_nbr[b.u] = true;
                }
                if sub.atoms[b.u].formal_charge > 0 {
                    has_pos_nbr[b.v] = true;
                }
            }
            for i in 0..sub_n {
                let a = &mut sub.atoms[i];
                let is_protonated_base = a.formal_charge == 1
                    && a.element == Element::N
                    && a.implicit_hs >= 1
                    && !has_neg_nbr[i];
                let is_deprotonated_acid = a.formal_charge == -1
                    && a.element == Element::O
                    && deg[i] == 1
                    && !has_pos_nbr[i];
                if is_protonated_base || is_deprotonated_acid {
                    a.formal_charge = 0;
                    a.explicit_hs = None;
                }
            }
        }

        perceive(&mut sub);
        let can = to_canonical_smiles(&sub);
        let is_better = best.as_ref().is_none_or(|(bh, bl, bc, _)| {
            (heavy_count, comp.len(), can.as_str()) > (*bh, *bl, bc.as_str())
        });
        if is_better {
            best = Some((heavy_count, comp.len(), can, sub));
        }
    }

    best.map_or_else(Molecule::new, |(_, _, _, sub)| sub)
}

/// Computes a stereo-stripped, largest-fragment canonical SMILES key for solute split grouping.
///
/// Groups anhydrous/hydrate forms, salts/free bases, enantiomers, racemates, and diastereomers
/// sharing the same organic parent connectivity so they never leak across train/val/test splits.
#[must_use]
pub fn parent_connectivity_key(mol: &Molecule) -> String {
    let parent = parent_molecule(mol);
    if parent.num_atoms() == 0 {
        String::new()
    } else {
        to_canonical_smiles(&parent)
    }
}

pub(crate) fn mean_slice(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        xs.iter().sum::<f64>() / (xs.len() as f64)
    }
}

pub(crate) fn median_slice(xs: &mut [f64]) -> f64 {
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

pub(crate) fn regression_metrics(y_true: &[f64], y_pred: &[f64]) -> (f64, f64, f64) {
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
    if x.len() != y.len()
        || x.len() < 2
        || !x.iter().all(|v| v.is_finite())
        || !y.iter().all(|v| v.is_finite())
    {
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
    if n != y.len()
        || n < 2
        || !x.iter().all(|v| v.is_finite())
        || !y.iter().all(|v| v.is_finite())
    {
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
    if !denom.is_finite() || denom < 1e-12 {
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

pub(crate) fn pearson_r(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len()
        || x.len() < 2
        || !x.iter().all(|v| v.is_finite())
        || !y.iter().all(|v| v.is_finite())
    {
        return None;
    }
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
    if !denom.is_finite() || denom < 1e-12 {
        None
    } else {
        let r = num / denom;
        r.is_finite().then_some(r)
    }
}

/// Splits the first `max_cols` fields of an RFC 4180 CSV line (handling quoted commas).
pub(crate) fn csv_first_cols(line: &str, max_cols: usize) -> Vec<String> {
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
#[allow(clippy::panic)]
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

        // NaN and Inf inputs must return None rather than corrupting aggregates
        let with_nan = [1.0, f64::NAN, 3.0, 4.0, 5.0];
        let with_inf = [1.0, 2.0, f64::INFINITY, 4.0, 5.0];
        assert!(spearman_rho(&with_nan, &b).is_none());
        assert!(kendall_tau_b(&a, &with_inf).is_none());
        assert!(pearson_r(&with_nan, &b).is_none());
        assert!(ols_slope(&with_inf, &b).is_none());

        // Evenly spaced subsampling covers both endpoints uniformly
        let sub = evenly_spaced_indices(60, 48);
        assert_eq!(sub.len(), 48);
        assert_eq!(sub[0], 0);
        assert_eq!(sub[47], 59);
        assert!(sub.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn parent_connectivity_key_and_split_prevent_salt_hydrate_stereo_leakage() {
        // Public compounds from BigSolDB v2.2 (Zenodo 22648301, CC-BY-4.0):
        let parse_key = |s: &str| {
            let m = parse_smiles(s).unwrap_or_else(|e| panic!("parse failed for {s}: {e}"));
            parent_connectivity_key(&m)
        };

        // Gabapentin (CID 3446) vs Gabapentin monohydrate (CID 14598836)
        assert_eq!(
            parse_key("NCC1(CC(=O)O)CCCCC1"),
            parse_key("NCC1(CC(=O)O)CCCCC1.O")
        );
        // Ofloxacin (CID 4583) vs Levofloxacin (CID 149096)
        assert_eq!(
            parse_key("CC1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23"),
            parse_key("C[C@H]1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23")
        );
        // L-tryptophan (CID 6305) vs D-tryptophan (CID 9060)
        assert_eq!(
            parse_key("N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O"),
            parse_key("N[C@H](Cc1c[nH]c2ccccc12)C(=O)O")
        );
        // Fumaric acid (CID 444972) vs Maleic acid (CID 444266):
        // Distinct canonical SMILES (separate solute_ids) but same parent split key!
        let fum = parse_smiles("O=C(O)/C=C/C(=O)O").unwrap_or_else(|e| panic!("{e}"));
        let mal = parse_smiles("O=C(O)/C=C\\C(=O)O").unwrap_or_else(|e| panic!("{e}"));
        assert_ne!(to_canonical_smiles(&fum), to_canonical_smiles(&mal));
        assert_eq!(parent_connectivity_key(&fum), parent_connectivity_key(&mal));

        // Distinct drugs remain distinct: Aspirin (CID 2244) vs Ibuprofen (CID 3672)
        assert_ne!(
            parse_key("CC(=O)Oc1ccccc1C(=O)O"),
            parse_key("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
        );

        // Verify split_by_solute never splits same parent key or same PubChem CID across splits
        let entries: [(&str, Option<&str>); 10] = [
            ("NCC1(CC(=O)O)CCCCC1", Some("3446")),             // Gabapentin
            ("NCC1(CC(=O)O)CCCCC1.O", Some("14598836")),       // Gabapentin monohydrate
            ("N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O", Some("6305")), // L-tryptophan
            ("N[C@H](Cc1c[nH]c2ccccc12)C(=O)O", Some("9060")),  // D-tryptophan
            ("N#CN=C(N)N", Some("10005")),                      // Cyanoguanidine tautomer 1
            ("N#CNC(=N)N", Some("10005")),                      // Cyanoguanidine tautomer 2
            ("CC(=O)Oc1ccccc1C(=O)O", Some("2244")),            // Aspirin
            ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", Some("3672")),       // Ibuprofen
            ("Cn1c(=O)c2c(ncn2C)n(C)c1=O", Some("2519")),       // Caffeine
            ("CC(=O)Nc1ccc(O)cc1", Some("1983")),               // Paracetamol
        ];
        let mut solute_smiles = Vec::new();
        let mut solute_parent_keys = Vec::new();
        let mut solute_pubchem_cids = Vec::new();
        let mut solute_graphs = Vec::new();
        let mut by_solute = Vec::new();
        for (smi, cid) in entries {
            let m = parse_smiles(smi).unwrap_or_else(|e| panic!("{e}"));
            solute_smiles.push(to_canonical_smiles(&m));
            solute_parent_keys.push(parent_connectivity_key(&m));
            solute_pubchem_cids.push(cid.map(str::to_string));
            solute_graphs.push(featurize_molecule(&m));
            by_solute.push(Vec::new());
        }
        let ds = SolubilityDataset {
            solute_smiles,
            solute_parent_keys,
            solute_pubchem_cids,
            solute_graphs,
            solvent_smiles: Vec::new(),
            solvent_graphs: Vec::new(),
            by_solute,
            total_observations: 0,
            skipped_rows: 0,
        };

        for seed in 1..=10 {
            let sp = ds.split_by_solute(0.6, 0.2, seed);
            let split_of = |id: usize| -> usize {
                if sp.train_solutes.contains(&id) {
                    0
                } else if sp.val_solutes.contains(&id) {
                    1
                } else {
                    2
                }
            };
            // Paired entries (0,1), (2,3), (4,5) must ALWAYS land in the same split!
            assert_eq!(split_of(0), split_of(1), "hydrate split leak on seed {seed}");
            assert_eq!(split_of(2), split_of(3), "enantiomer split leak on seed {seed}");
            assert_eq!(split_of(4), split_of(5), "same-CID tautomer leak on seed {seed}");
        }
    }
}

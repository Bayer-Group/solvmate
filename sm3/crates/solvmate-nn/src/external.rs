//! External hold-out validation with hard solute deduplication and ECFP4 Tanimoto binning.
//!
//! Evaluates a trained [`SolvmateModel`] on external datasets (supporting both pure solvents
//! and multi-component mixtures across arbitrary temperatures) after strictly excluding every
//! solute present in the training corpus (by canonical SMILES, stereo/salt-stripped
//! [`parent_connectivity_key`], `PubChem_CID`, or `CAS`), and stratifies performance into
//! ECFP4 Tanimoto similarity buckets (`[0.0, 0.1)`, `[0.1, 0.2)`, ..., `[0.9, 1.0]`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use solvmate_chem::{
    Fingerprint, MolGraph, ecfp4_fingerprint, featurize_molecule, parse_smiles,
    tanimoto_similarity, to_canonical_smiles,
};

use crate::autograd::Tape;
use crate::dataset::{
    EvalMetrics, SolubilityDataset, csv_first_cols, evenly_spaced_indices, kendall_tau_b,
    mean_slice, median_slice, ols_slope, parent_connectivity_key, parent_molecule, pearson_r,
    regression_metrics, score_subset, spearman_rho,
};
use crate::gnn::BatchedGraph;
use crate::model::{SolvmateModel, TempHead, VAN_T_HOFF_KJ_PER_B, encode_thermo_basis};

/// Number of equal-width Tanimoto similarity buckets (`0.0-0.1`, `0.1-0.2`, ..., `0.9-1.0`).
pub const NUM_SIM_BINS: usize = 10;

/// Similarity aggregation mode against the training-set parent molecules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimAggregation {
    /// Maximum Tanimoto similarity to any training solute ("closest training molecule").
    Max,
    /// Mean Tanimoto similarity across the top-5 nearest training solutes.
    Top5Mean,
    /// Mean Tanimoto similarity across all unique training parent solutes.
    Mean,
}

impl SimAggregation {
    /// Canonical lowercase label for CLI / tables.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Max => "max",
            Self::Top5Mean => "top5_mean",
            Self::Mean => "mean",
        }
    }
}

/// Hard-exclusion index + training-split ECFP4 fingerprint bank built from `BigSolDBv2.2.csv`.
#[derive(Debug, Clone)]
pub struct TrainExclusionIndex {
    /// All canonical SMILES across the entire `BigSolDB` file (train + val + test).
    pub all_canonical_smiles: HashSet<String>,
    /// All parent connectivity keys across the entire `BigSolDB` file.
    pub all_parent_keys: HashSet<String>,
    /// All `PubChem_CID` values across the entire `BigSolDB` file.
    pub all_pubchem_cids: HashSet<String>,
    /// All `CAS` numbers across the entire `BigSolDB` file.
    pub all_cas: HashSet<String>,
    /// Unique parent ECFP4 fingerprints from `split.train_solutes` (`(fp, parent_smiles, name)`).
    pub train_parent_fps: Vec<(Fingerprint, String, String)>,
    /// Total solutes in the reference `BigSolDB` dataset.
    pub total_ref_solutes: usize,
    /// Number of solutes in the training split.
    pub train_split_solutes: usize,
}

impl TrainExclusionIndex {
    /// Loads `BigSolDBv2.2.csv`, reconstructs the exact `seed`-matched `80/10/10` parent-grouped
    /// split, builds hard-exclusion sets over **all** `BigSolDB` solutes, and computes ECFP4
    /// fingerprints for the unique parent molecules in the **training split**.
    ///
    /// # Errors
    ///
    /// Returns an error if the CSV cannot be loaded.
    pub fn from_bigsoldb_csv(path: &Path, seed: u64) -> Result<Self, String> {
        let dataset = SolubilityDataset::load_bigsoldb_csv(path)?;
        let split = dataset.split_by_solute(0.8, 0.1, seed);

        let mut all_canonical_smiles = HashSet::with_capacity(dataset.solute_smiles.len());
        let mut all_parent_keys = HashSet::with_capacity(dataset.solute_parent_keys.len());
        let mut all_pubchem_cids = HashSet::new();
        let mut all_cas = HashSet::new();
        let mut smiles_to_name: HashMap<String, String> = HashMap::new();

        for smi in &dataset.solute_smiles {
            all_canonical_smiles.insert(smi.clone());
        }
        for pk in &dataset.solute_parent_keys {
            if !pk.is_empty() {
                all_parent_keys.insert(pk.clone());
            }
        }
        for cid in dataset.solute_pubchem_cids.iter().flatten() {
            all_pubchem_cids.insert(cid.clone());
        }

        // Scan BigSolDB CSV for CAS numbers (col 9) and Compound_Name (col 8), plus any rows
        // whose LogS(mol/L) was blank (skipped by `load_bigsoldb_csv` but still present in file).
        let file = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        for (line_idx, line_res) in BufReader::new(file).lines().enumerate() {
            let line = line_res.map_err(|e| format!("I/O error on line {}: {e}", line_idx + 1))?;
            if line_idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols = csv_first_cols(&line, 11);
            if cols.len() < 10 {
                continue;
            }
            let raw_smi = cols[0].trim();
            let raw_name = cols.get(8).map_or("", |s| s.trim());
            let raw_cas = cols.get(9).map_or("", |s| s.trim());
            let raw_cid = cols.get(10).map_or("", |s| s.trim());

            if !raw_cas.is_empty() && raw_cas != "-" {
                all_cas.insert(raw_cas.to_string());
            }
            if !raw_cid.is_empty() && raw_cid != "-" {
                all_pubchem_cids.insert(raw_cid.to_string());
            }
            if !raw_smi.is_empty() && raw_smi != "-" && !all_canonical_smiles.contains(raw_smi) {
                if let Ok(mol) = parse_smiles(raw_smi) {
                    let can = to_canonical_smiles(&mol);
                    let pk = parent_connectivity_key(&mol);
                    all_canonical_smiles.insert(can.clone());
                    if !pk.is_empty() {
                        all_parent_keys.insert(pk);
                    }
                    if !raw_name.is_empty() {
                        smiles_to_name
                            .entry(can)
                            .or_insert_with(|| raw_name.to_string());
                    }
                }
            } else if !raw_name.is_empty() && !raw_smi.is_empty() {
                smiles_to_name
                    .entry(raw_smi.to_string())
                    .or_insert_with(|| raw_name.to_string());
                if let Ok(mol) = parse_smiles(raw_smi) {
                    let can = to_canonical_smiles(&mol);
                    smiles_to_name
                        .entry(can)
                        .or_insert_with(|| raw_name.to_string());
                }
            }
        }

        // Build unique parent ECFP4 fingerprints over the training split solutes.
        let mut seen_train_parents: HashSet<String> = HashSet::new();
        let mut train_parent_fps: Vec<(Fingerprint, String, String)> =
            Vec::with_capacity(split.train_solutes.len());
        for &sid in &split.train_solutes {
            let can = &dataset.solute_smiles[sid];
            let pk = &dataset.solute_parent_keys[sid];
            let key = if pk.is_empty() { can } else { pk };
            if !seen_train_parents.insert(key.clone()) {
                continue;
            }
            if let Ok(mol) = parse_smiles(can) {
                let parent = parent_molecule(&mol);
                let fp = ecfp4_fingerprint(&parent);
                let name = smiles_to_name
                    .get(can)
                    .cloned()
                    .unwrap_or_else(|| can.clone());
                train_parent_fps.push((fp, key.clone(), name));
            }
        }

        Ok(Self {
            all_canonical_smiles,
            all_parent_keys,
            all_pubchem_cids,
            all_cas,
            train_parent_fps,
            total_ref_solutes: dataset.solute_smiles.len(),
            train_split_solutes: split.train_solutes.len(),
        })
    }

    /// Returns the exclusion reason if `solute` appears anywhere in `BigSolDB`, or `None` if unseen.
    #[must_use]
    pub fn exclusion_reason(&self, solute: &ExternalSolute) -> Option<&'static str> {
        if self.all_canonical_smiles.contains(&solute.canonical_smiles) {
            return Some("canonical_smiles");
        }
        if !solute.parent_key.is_empty() && self.all_parent_keys.contains(&solute.parent_key) {
            return Some("parent_connectivity_key");
        }
        if let Some(cid) = &solute.pubchem_cid
            && self.all_pubchem_cids.contains(cid)
        {
            return Some("pubchem_cid");
        }
        if let Some(cas) = &solute.cas
            && self.all_cas.contains(cas)
        {
            return Some("cas");
        }
        None
    }

    /// Computes `(max, top5_mean, mean)` ECFP4 Tanimoto similarity of `fp` against all unique
    /// training-split parent molecules, along with the nearest training parent `(smiles, name)`.
    #[must_use]
    pub fn similarity_to_train(&self, fp: &Fingerprint) -> SimilarityStats {
        if self.train_parent_fps.is_empty() {
            return SimilarityStats::default();
        }
        let mut max_sim = -1.0_f64;
        let mut best_idx = 0_usize;
        let mut sum_sim = 0.0_f64;
        let mut top5 = [0.0_f64; 5];
        let mut top5_len = 0_usize;

        for (i, (tfp, _, _)) in self.train_parent_fps.iter().enumerate() {
            let s = tanimoto_similarity(fp, tfp);
            sum_sim += s;
            if s > max_sim {
                max_sim = s;
                best_idx = i;
            }
            if top5_len < 5 {
                top5[top5_len] = s;
                top5_len += 1;
            } else {
                let mut min_pos = 0_usize;
                for j in 1..5 {
                    if top5[j] < top5[min_pos] {
                        min_pos = j;
                    }
                }
                if s > top5[min_pos] {
                    top5[min_pos] = s;
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let mean_sim = sum_sim / (self.train_parent_fps.len() as f64);
        #[allow(clippy::cast_precision_loss)]
        let top5_mean = if top5_len == 0 {
            0.0
        } else {
            top5[..top5_len].iter().sum::<f64>() / (top5_len as f64)
        };
        let (_, ref nearest_smi, ref nearest_name) = self.train_parent_fps[best_idx];

        SimilarityStats {
            max_tanimoto: max_sim.max(0.0),
            top5_mean_tanimoto: top5_mean,
            mean_tanimoto: mean_sim,
            nearest_train_smiles: nearest_smi.clone(),
            nearest_train_name: nearest_name.clone(),
        }
    }
}

/// Similarity statistics of one external solute against the training split.
#[derive(Debug, Clone, Default)]
pub struct SimilarityStats {
    pub max_tanimoto: f64,
    pub top5_mean_tanimoto: f64,
    pub mean_tanimoto: f64,
    pub nearest_train_smiles: String,
    pub nearest_train_name: String,
}

/// One external solubility measurement (pure solvent or multi-component mixture at `temp_k`).
#[derive(Debug, Clone)]
pub struct ExternalObs {
    /// `(solvent_graph_idx, normalized_fraction)` pairs summing to `1.0`.
    pub solvent_components: Vec<(usize, f32)>,
    /// Canonical solvent/mixture identity string (for grouping T-curves and distinct solvents).
    pub condition_key: String,
    pub temp_k: f32,
    pub log_s: f32,
}

/// One unique solute in an external hold-out dataset.
#[derive(Debug, Clone)]
pub struct ExternalSolute {
    pub canonical_smiles: String,
    pub parent_key: String,
    pub pubchem_cid: Option<String>,
    pub cas: Option<String>,
    pub name: String,
    pub graph: MolGraph,
    pub parent_ecfp4: Fingerprint,
    pub obs: Vec<ExternalObs>,
}

/// Parsed external validation dataset (pure solvents and/or mixtures).
#[derive(Debug, Clone)]
pub struct ExternalDataset {
    pub solutes: Vec<ExternalSolute>,
    pub solvent_graphs: Vec<MolGraph>,
    pub total_observations: usize,
    pub skipped_rows: usize,
}

impl ExternalDataset {
    /// Loads a standardized 7-column TSV file:
    /// `solute_smiles\tsolvent_components\ttemp_k\tlog_s\tpubchem_cid\tcas\tcompound_name`
    ///
    /// `solvent_components` is either a single pure solvent SMILES (e.g. `CCO`) or a
    /// semicolon-separated `SMILES=fraction` mixture (e.g. `CCO=0.5;O=0.5`).
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or has zero valid rows.
    #[allow(clippy::too_many_lines)]
    pub fn load_tsv(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;

        let mut solute_map: HashMap<String, usize> = HashMap::new();
        let mut solutes: Vec<ExternalSolute> = Vec::new();
        let mut solvent_map: HashMap<String, usize> = HashMap::new();
        let mut solvent_graphs: Vec<MolGraph> = Vec::new();

        let mut total_observations = 0_usize;
        let mut skipped_rows = 0_usize;

        for (line_idx, line_res) in BufReader::new(file).lines().enumerate() {
            let line = line_res.map_err(|e| format!("I/O error on line {}: {e}", line_idx + 1))?;
            if line_idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 4 {
                skipped_rows += 1;
                continue;
            }
            let raw_solu = cols[0].trim();
            let raw_solv = cols[1].trim();
            let raw_temp = cols[2].trim();
            let raw_logs = cols[3].trim();
            let raw_cid = cols
                .get(4)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && *s != "-");
            let raw_cas = cols
                .get(5)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && *s != "-");
            let raw_name = cols.get(6).map_or("", |s| s.trim());

            if raw_solu.is_empty() || raw_solv.is_empty() {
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

            // Parse pure solvent or semicolon-delimited `SMILES=fraction` mixture.
            let Some((components, condition_key)) =
                parse_solvent_components(raw_solv, &mut solvent_map, &mut solvent_graphs)
            else {
                skipped_rows += 1;
                continue;
            };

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
                    let parent = parent_molecule(&mol);
                    let parent_key = if parent.num_atoms() == 0 {
                        String::new()
                    } else {
                        to_canonical_smiles(&parent)
                    };
                    let parent_ecfp4 = ecfp4_fingerprint(&parent);
                    let id = solutes.len();
                    solutes.push(ExternalSolute {
                        canonical_smiles: can.clone(),
                        parent_key,
                        pubchem_cid: raw_cid.map(str::to_string),
                        cas: raw_cas.map(str::to_string),
                        name: if raw_name.is_empty() {
                            can.clone()
                        } else {
                            raw_name.to_string()
                        },
                        graph: featurize_molecule(&mol),
                        parent_ecfp4,
                        obs: Vec::new(),
                    });
                    solute_map.insert(can, id);
                    solute_map.insert(raw_solu.to_string(), id);
                    id
                }
            };

            if solutes[solute_id].pubchem_cid.is_none()
                && let Some(cid) = raw_cid
            {
                solutes[solute_id].pubchem_cid = Some(cid.to_string());
            }
            if solutes[solute_id].cas.is_none()
                && let Some(cas) = raw_cas
            {
                solutes[solute_id].cas = Some(cas.to_string());
            }

            solutes[solute_id].obs.push(ExternalObs {
                solvent_components: components,
                condition_key,
                temp_k,
                log_s,
            });
            total_observations += 1;
        }

        if total_observations == 0 {
            return Err("external dataset contains 0 valid observations".to_string());
        }

        Ok(Self {
            solutes,
            solvent_graphs,
            total_observations,
            skipped_rows,
        })
    }
}

fn parse_solvent_components(
    raw: &str,
    solvent_map: &mut HashMap<String, usize>,
    solvent_graphs: &mut Vec<MolGraph>,
) -> Option<(Vec<(usize, f32)>, String)> {
    let mut parsed: Vec<(String, usize, f32)> = Vec::new();
    let mut sum_f = 0.0_f32;

    for part in raw.split(';') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Only split on the last `=` if the suffix parses as a finite non-negative float;
        // SMILES double bonds like `CC=O` will not parse as float and stay intact.
        let (smi_str, frac) = if let Some(pos) = trimmed.rfind('=') {
            let rhs = trimmed[pos + 1..].trim();
            if let Ok(f) = rhs.parse::<f32>()
                && f.is_finite()
                && f >= 0.0
            {
                (trimmed[..pos].trim(), f)
            } else {
                (trimmed, 1.0_f32)
            }
        } else {
            (trimmed, 1.0_f32)
        };
        if frac <= 0.0 {
            continue;
        }
        let idx_and_can = if let Some(&idx) = solvent_map.get(smi_str) {
            let mol = parse_smiles(smi_str).ok()?;
            (to_canonical_smiles(&mol), idx)
        } else {
            let mol = parse_smiles(smi_str).ok()?;
            let can = to_canonical_smiles(&mol);
            let idx = if let Some(&existing) = solvent_map.get(&can) {
                solvent_map.insert(smi_str.to_string(), existing);
                existing
            } else {
                let next = solvent_graphs.len();
                solvent_graphs.push(featurize_molecule(&mol));
                solvent_map.insert(can.clone(), next);
                solvent_map.insert(smi_str.to_string(), next);
                next
            };
            (can, idx)
        };
        parsed.push((idx_and_can.0, idx_and_can.1, frac));
        sum_f += frac;
    }

    if parsed.is_empty() || sum_f <= 0.0 {
        return None;
    }

    // Aggregate identical canonical solvent components and normalize fractions.
    let mut by_can: BTreeMap<String, (usize, f32)> = BTreeMap::new();
    for (can, idx, frac) in parsed {
        let norm_f = frac / sum_f;
        by_can
            .entry(can)
            .and_modify(|e| e.1 += norm_f)
            .or_insert((idx, norm_f));
    }

    let mut comps = Vec::with_capacity(by_can.len());
    let mut key_parts = Vec::with_capacity(by_can.len());
    for (can, (idx, frac)) in by_can {
        comps.push((idx, frac));
        if comps.len() == 1 && (frac - 1.0).abs() < 1e-4 {
            key_parts.push(can);
        } else {
            key_parts.push(format!("{can}:{frac:.4}"));
        }
    }
    let condition_key = if key_parts.len() == 1 {
        key_parts.into_iter().next().unwrap_or_default()
    } else {
        key_parts.join("+")
    };
    Some((comps, condition_key))
}

/// Per-solute evaluation result on an unseen external solute.
#[derive(Debug, Clone)]
pub struct ExternalSoluteResult {
    pub canonical_smiles: String,
    pub parent_key: String,
    pub name: String,
    pub num_obs: usize,
    pub num_distinct_conditions: usize,
    pub sim: SimilarityStats,
    pub all_cond_spearman: Option<f64>,
    pub all_cond_pair_spearman: Option<f64>,
    pub all_cond_abs_spearman: Option<f64>,
    pub all_cond_kendall: Option<f64>,
    pub cs_spearman: Option<f64>,
    pub cs_kendall: Option<f64>,
    pub cs_pair_spearman: Option<f64>,
    pub cs_pair_kendall: Option<f64>,
    pub cs_abs_spearman: Option<f64>,
    pub cs_abs_kendall: Option<f64>,
    pub abs_mae: f64,
    pub abs_rmse: f64,
    pub y_true: Vec<f64>,
    pub y_pred: Vec<f64>,
    pub temp_delta_errs: Vec<f64>,
    pub dh_true: Vec<f64>,
    pub dh_pred: Vec<f64>,
    pub within_solute_dh_spearman: Option<f64>,
}

/// Aggregated metrics for one Tanimoto similarity bin `[low, high)`.
#[derive(Debug, Clone)]
pub struct SimilarityBinReport {
    pub bin_index: usize,
    pub low: f64,
    pub high: f64,
    pub mean_sim: f64,
    pub metrics: EvalMetrics,
}

/// Complete external validation summary with hard-exclusion audit and Tanimoto-binned metrics.
#[derive(Debug, Clone)]
pub struct ExternalEvalReport {
    pub total_input_solutes: usize,
    pub excluded_solutes: usize,
    pub excluded_by_reason: BTreeMap<String, usize>,
    pub unseen_solutes: usize,
    pub overall: EvalMetrics,
    pub mean_max_tanimoto: f64,
    pub median_max_tanimoto: f64,
    pub mean_top5_tanimoto: f64,
    pub mean_all_tanimoto: f64,
    pub bins_max: Vec<SimilarityBinReport>,
    pub bins_top5: Vec<SimilarityBinReport>,
    pub bins_mean: Vec<SimilarityBinReport>,
    pub solute_results: Vec<ExternalSoluteResult>,
}

/// Maps a Tanimoto similarity `s in [0.0, 1.0]` to bucket index `0..NUM_SIM_BINS` (`0.0-0.1`, ..., `0.9-1.0`).
#[must_use]
pub fn similarity_bin_index(sim: f64) -> usize {
    if !sim.is_finite() || sim <= 0.0 {
        return 0;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = (sim * 10.0).floor() as usize;
    idx.min(NUM_SIM_BINS - 1)
}

/// Evaluates `model` on all strictly unseen solutes in `ext_dataset` (excluding every solute
/// matched by `train_index`), and stratifies performance across ECFP4 Tanimoto similarity bins.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn evaluate_external(
    model: &SolvmateModel,
    train_index: &TrainExclusionIndex,
    ext_dataset: &ExternalDataset,
) -> ExternalEvalReport {
    let mut excluded_by_reason: BTreeMap<String, usize> = BTreeMap::new();
    let mut unseen_indices: Vec<usize> = Vec::new();
    let mut excluded_solutes = 0_usize;

    for (idx, solute) in ext_dataset.solutes.iter().enumerate() {
        if let Some(reason) = train_index.exclusion_reason(solute) {
            excluded_solutes += 1;
            *excluded_by_reason.entry(reason.to_string()).or_insert(0) += 1;
        } else if !solute.obs.is_empty() {
            unseen_indices.push(idx);
        }
    }

    if unseen_indices.is_empty() {
        return ExternalEvalReport {
            total_input_solutes: ext_dataset.solutes.len(),
            excluded_solutes,
            excluded_by_reason,
            unseen_solutes: 0,
            overall: EvalMetrics::default(),
            mean_max_tanimoto: 0.0,
            median_max_tanimoto: 0.0,
            mean_top5_tanimoto: 0.0,
            mean_all_tanimoto: 0.0,
            bins_max: aggregate_by_bins(&[], SimAggregation::Max),
            bins_top5: aggregate_by_bins(&[], SimAggregation::Top5Mean),
            bins_mean: aggregate_by_bins(&[], SimAggregation::Mean),
            solute_results: Vec::new(),
        };
    }

    let d = model.config.hidden_dim;
    let mut tape = Tape::new_inference();
    let mut unused = Vec::new();

    // 1. Encode all unseen external solutes once.
    let solu_refs: Vec<&MolGraph> = unseen_indices
        .iter()
        .map(|&idx| &ext_dataset.solutes[idx].graph)
        .collect();
    let solu_batch = BatchedGraph::from_graphs(&solu_refs);
    let z_solu_var = model
        .solute_encoder
        .forward(&mut tape, &solu_batch, &mut unused);
    let z_solu_all = tape.data(z_solu_var).to_vec();

    // 2. Encode all unique external solvent components once.
    let solv_refs: Vec<&MolGraph> = ext_dataset.solvent_graphs.iter().collect();
    let solv_batch = BatchedGraph::from_graphs(&solv_refs);
    let z_solv_var = model
        .solvent_encoder
        .forward(&mut tape, &solv_batch, &mut unused);
    let z_solv_all = tape.data(z_solv_var).to_vec();

    // 3. Evaluate each strictly unseen solute.
    let mut solute_results = Vec::with_capacity(unseen_indices.len());

    for (local_s, &s_idx) in unseen_indices.iter().enumerate() {
        let solute = &ext_dataset.solutes[s_idx];
        let obs_list = &solute.obs;
        let n = obs_list.len();
        let z_solu = &z_solu_all[local_s * d..(local_s + 1) * d];

        let sim = train_index.similarity_to_train(&solute.parent_ecfp4);

        // Pool weighted solvent embeddings per observation (handles pure & k-component mixtures).
        let mut z_conds = vec![0.0_f32; n * d];
        let mut temps_k = Vec::with_capacity(n);
        for (i, obs) in obs_list.iter().enumerate() {
            let dst = &mut z_conds[i * d..(i + 1) * d];
            for &(comp_idx, frac) in &obs.solvent_components {
                let src = &z_solv_all[comp_idx * d..(comp_idx + 1) * d];
                for c in 0..d {
                    dst[c] += frac * src[c];
                }
            }
            temps_k.push(obs.temp_k);
        }

        tape.clear();
        let (abs_preds, t_shifts_norm, _) =
            model.eval_abs_head_batch(&mut tape, z_solu, &z_conds, &temps_k);
        let y_true: Vec<f64> = obs_list.iter().map(|o| f64::from(o.log_s)).collect();
        let (abs_mae, abs_rmse, _) = regression_metrics(&y_true, &abs_preds);

        // Within-condition temperature curves (same solvent or same mixture composition).
        let mut by_cond: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (idx, obs) in obs_list.iter().enumerate() {
            by_cond
                .entry(obs.condition_key.as_str())
                .or_default()
                .push(idx);
        }
        let num_distinct_conditions = by_cond.len();

        let mut temp_delta_errs = Vec::new();
        let mut dh_true = Vec::new();
        let mut dh_pred = Vec::new();

        for idxs_raw in by_cond.values() {
            if idxs_raw.len() < 2 {
                continue;
            }
            let mut sorted_idxs = idxs_raw.clone();
            sorted_idxs.sort_by(|&a, &b| obs_list[a].temp_k.total_cmp(&obs_list[b].temp_k));
            let eval_idxs: Vec<usize> =
                if model.config.temp_head == TempHead::Mlp && sorted_idxs.len() > 48 {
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
                    if let (Some(bt), Some(bp)) =
                        (ols_slope(&phis, &yt), ols_slope(&phis, &curve_preds))
                    {
                        dh_true.push(bt * VAN_T_HOFF_KJ_PER_B);
                        dh_pred.push(bp * VAN_T_HOFF_KJ_PER_B);
                    }
                }
            }
        }

        let within_solute_dh_spearman = if dh_true.len() >= 3 {
            spearman_rho(&dh_true, &dh_pred)
        } else {
            None
        };

        // 1) All-condition ranking (evenly subsampled to <= 48 points).
        let (mut all_cond_spearman, mut all_cond_pair_spearman, mut all_cond_abs_spearman, mut all_cond_kendall) =
            (None, None, None, None);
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
                all_cond_spearman = spearman_rho(&sub_true, &joint_ranked);
                all_cond_pair_spearman = spearman_rho(&sub_true, &pair_ranked);
                all_cond_abs_spearman = spearman_rho(&sub_true, &sub_abs);
                all_cond_kendall = kendall_tau_b(&sub_true, &joint_ranked);
            }
        }

        // 2) Cross-solvent / cross-condition ranking near ambient (298.15 ± 10 K, 1 obs per condition).
        let mut best_per_cond: HashMap<&str, (usize, f32)> = HashMap::new();
        for (idx, obs) in obs_list.iter().enumerate() {
            let dt = (obs.temp_k - 298.15).abs();
            if dt <= 10.0 {
                let replace = best_per_cond
                    .get(obs.condition_key.as_str())
                    .is_none_or(|&(_, best_dt)| dt < best_dt);
                if replace {
                    best_per_cond.insert(obs.condition_key.as_str(), (idx, dt));
                }
            }
        }
        let (
            mut cs_spearman,
            mut cs_kendall,
            mut cs_pair_spearman,
            mut cs_pair_kendall,
            mut cs_abs_spearman,
            mut cs_abs_kendall,
        ) = (None, None, None, None, None, None);

        if best_per_cond.len() >= 3 {
            let mut cs_idx: Vec<usize> = best_per_cond.values().map(|&(i, _)| i).collect();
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
            cs_spearman = spearman_rho(&sub_true, &joint_ranked);
            cs_kendall = kendall_tau_b(&sub_true, &joint_ranked);
            cs_pair_spearman = spearman_rho(&sub_true, &pair_ranked);
            cs_pair_kendall = kendall_tau_b(&sub_true, &pair_ranked);
            cs_abs_spearman = spearman_rho(&sub_true, &sub_abs);
            cs_abs_kendall = kendall_tau_b(&sub_true, &sub_abs);
        }

        solute_results.push(ExternalSoluteResult {
            canonical_smiles: solute.canonical_smiles.clone(),
            parent_key: solute.parent_key.clone(),
            name: solute.name.clone(),
            num_obs: n,
            num_distinct_conditions,
            sim,
            all_cond_spearman,
            all_cond_pair_spearman,
            all_cond_abs_spearman,
            all_cond_kendall,
            cs_spearman,
            cs_kendall,
            cs_pair_spearman,
            cs_pair_kendall,
            cs_abs_spearman,
            cs_abs_kendall,
            abs_mae,
            abs_rmse,
            y_true,
            y_pred: abs_preds,
            temp_delta_errs,
            dh_true,
            dh_pred,
            within_solute_dh_spearman,
        });
    }

    let overall = aggregate_solute_metrics(&solute_results);
    let mut max_sims: Vec<f64> = solute_results.iter().map(|r| r.sim.max_tanimoto).collect();
    let top5_sims: Vec<f64> = solute_results
        .iter()
        .map(|r| r.sim.top5_mean_tanimoto)
        .collect();
    let mean_sims: Vec<f64> = solute_results.iter().map(|r| r.sim.mean_tanimoto).collect();
    let mean_max_tanimoto = mean_slice(&max_sims);
    let median_max_tanimoto = median_slice(&mut max_sims);
    let mean_top5_tanimoto = mean_slice(&top5_sims);
    let mean_all_tanimoto = mean_slice(&mean_sims);

    let bins_max = aggregate_by_bins(&solute_results, SimAggregation::Max);
    let bins_top5 = aggregate_by_bins(&solute_results, SimAggregation::Top5Mean);
    let bins_mean = aggregate_by_bins(&solute_results, SimAggregation::Mean);

    ExternalEvalReport {
        total_input_solutes: ext_dataset.solutes.len(),
        excluded_solutes,
        excluded_by_reason,
        unseen_solutes: solute_results.len(),
        overall,
        mean_max_tanimoto,
        median_max_tanimoto,
        mean_top5_tanimoto,
        mean_all_tanimoto,
        bins_max,
        bins_top5,
        bins_mean,
        solute_results,
    }
}

/// Aggregates a slice of per-solute results into summary [`EvalMetrics`].
#[must_use]
pub fn aggregate_solute_metrics(results: &[ExternalSoluteResult]) -> EvalMetrics {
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

    let mut all_y_true = Vec::new();
    let mut all_y_pred = Vec::new();
    let mut temp_delta_errs = Vec::new();
    let mut dh_true_all = Vec::new();
    let mut dh_pred_all = Vec::new();
    let mut within_solute_dh_rhos = Vec::new();

    for r in results {
        all_y_true.extend_from_slice(&r.y_true);
        all_y_pred.extend_from_slice(&r.y_pred);
        temp_delta_errs.extend_from_slice(&r.temp_delta_errs);
        dh_true_all.extend_from_slice(&r.dh_true);
        dh_pred_all.extend_from_slice(&r.dh_pred);

        if let Some(v) = r.all_cond_spearman {
            spears.push(v);
        }
        if let Some(v) = r.all_cond_pair_spearman {
            pair_only_spears.push(v);
        }
        if let Some(v) = r.all_cond_abs_spearman {
            abs_spears.push(v);
        }
        if let Some(v) = r.all_cond_kendall {
            kendalls.push(v);
        }
        if let Some(v) = r.cs_spearman {
            cs_spears.push(v);
        }
        if let Some(v) = r.cs_kendall {
            cs_kendalls.push(v);
        }
        if let Some(v) = r.cs_pair_spearman {
            cs_pair_spears.push(v);
        }
        if let Some(v) = r.cs_pair_kendall {
            cs_pair_kendalls.push(v);
        }
        if let Some(v) = r.cs_abs_spearman {
            cs_abs_spears.push(v);
        }
        if let Some(v) = r.cs_abs_kendall {
            cs_abs_kendalls.push(v);
        }
        if let Some(v) = r.within_solute_dh_spearman {
            within_solute_dh_rhos.push(v);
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
        num_solutes: results.len(),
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

/// Groups per-solute results into 10 equal-width Tanimoto bins `[0.0, 0.1) .. [0.9, 1.0]`.
#[must_use]
pub fn aggregate_by_bins(
    results: &[ExternalSoluteResult],
    agg: SimAggregation,
) -> Vec<SimilarityBinReport> {
    let mut buckets: Vec<Vec<ExternalSoluteResult>> = vec![Vec::new(); NUM_SIM_BINS];
    let mut sim_vals: Vec<Vec<f64>> = vec![Vec::new(); NUM_SIM_BINS];

    for r in results {
        let s = match agg {
            SimAggregation::Max => r.sim.max_tanimoto,
            SimAggregation::Top5Mean => r.sim.top5_mean_tanimoto,
            SimAggregation::Mean => r.sim.mean_tanimoto,
        };
        let b = similarity_bin_index(s);
        buckets[b].push(r.clone());
        sim_vals[b].push(s);
    }

    (0..NUM_SIM_BINS)
        .map(|b| {
            #[allow(clippy::cast_precision_loss)]
            let low = (b as f64) * 0.1;
            #[allow(clippy::cast_precision_loss)]
            let high = ((b + 1) as f64) * 0.1;
            SimilarityBinReport {
                bin_index: b,
                low,
                high,
                mean_sim: mean_slice(&sim_vals[b]),
                metrics: aggregate_solute_metrics(&buckets[b]),
            }
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn similarity_bin_boundaries() {
        assert_eq!(similarity_bin_index(-0.1), 0);
        assert_eq!(similarity_bin_index(0.0), 0);
        assert_eq!(similarity_bin_index(0.099), 0);
        assert_eq!(similarity_bin_index(0.1), 1);
        assert_eq!(similarity_bin_index(0.45), 4);
        assert_eq!(similarity_bin_index(0.9), 9);
        assert_eq!(similarity_bin_index(1.0), 9);
    }

    #[test]
    fn solvent_component_parser_handles_pure_double_bond_and_mixtures() {
        let mut map = HashMap::new();
        let mut graphs = Vec::new();

        // Double bond `=` inside SMILES (acetaldehyde `CC=O`) must NOT be mistaken for a fraction separator.
        let (pure, key) = parse_solvent_components("CC=O", &mut map, &mut graphs).expect("pure");
        assert_eq!(pure.len(), 1);
        assert!((pure[0].1 - 1.0).abs() < 1e-6);
        assert!(!key.contains('+'));

        // Binary mixture normalizes arbitrary weights and orders canonically.
        let (mix_a, key_a) =
            parse_solvent_components("CCO=1;O=3", &mut map, &mut graphs).expect("mix_a");
        let (mix_b, key_b) =
            parse_solvent_components("O=0.75;OCC=0.25", &mut map, &mut graphs).expect("mix_b");
        assert_eq!(mix_a.len(), 2);
        assert_eq!(key_a, key_b);
        let sum_f: f32 = mix_a.iter().map(|&(_, f)| f).sum();
        assert!((sum_f - 1.0).abs() < 1e-5);
        assert_eq!(mix_b.len(), 2);
    }

    #[test]
    fn exclusion_index_catches_salt_stereo_cid_and_cas() {
        let mol_aspirin = parse_smiles("CC(=O)Oc1ccccc1C(=O)O").expect("aspirin");
        let mol_naproxen_s = parse_smiles("COc1ccc2cc([C@H](C)C(=O)O)ccc2c1").expect("naproxen");
        let mol_naproxen_r_salt =
            parse_smiles("COc1ccc2cc([C@@H](C)C(=O)[O-])ccc2c1.[Na+]").expect("naproxen salt");
        let mol_caffeine = parse_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").expect("caffeine");

        let idx = TrainExclusionIndex {
            all_canonical_smiles: HashSet::from([to_canonical_smiles(&mol_aspirin)]),
            all_parent_keys: HashSet::from([parent_connectivity_key(&mol_naproxen_s)]),
            all_pubchem_cids: HashSet::from(["2519".to_string()]),
            all_cas: HashSet::from(["58-08-2".to_string()]),
            train_parent_fps: vec![(
                ecfp4_fingerprint(&parent_molecule(&mol_aspirin)),
                parent_connectivity_key(&mol_aspirin),
                "Aspirin".to_string(),
            )],
            total_ref_solutes: 2,
            train_split_solutes: 1,
        };

        let make_solute = |mol: &solvmate_chem::Molecule, cid: Option<&str>, cas: Option<&str>| {
            let parent = parent_molecule(mol);
            ExternalSolute {
                canonical_smiles: to_canonical_smiles(mol),
                parent_key: parent_connectivity_key(mol),
                pubchem_cid: cid.map(str::to_string),
                cas: cas.map(str::to_string),
                name: String::new(),
                graph: featurize_molecule(mol),
                parent_ecfp4: ecfp4_fingerprint(&parent),
                obs: Vec::new(),
            }
        };

        assert_eq!(
            idx.exclusion_reason(&make_solute(&mol_aspirin, None, None)),
            Some("canonical_smiles")
        );
        // Enantiomer + sodium salt must be excluded via parent_connectivity_key!
        assert_eq!(
            idx.exclusion_reason(&make_solute(&mol_naproxen_r_salt, None, None)),
            Some("parent_connectivity_key")
        );
        assert_eq!(
            idx.exclusion_reason(&make_solute(&mol_caffeine, Some("2519"), None)),
            Some("pubchem_cid")
        );
        assert_eq!(
            idx.exclusion_reason(&make_solute(&mol_caffeine, None, Some("58-08-2"))),
            Some("cas")
        );
        assert_eq!(
            idx.exclusion_reason(&make_solute(&mol_caffeine, None, None)),
            None
        );
    }
}

//! Training loop for [`SolvmateModel`] with cosine LR decay, validation Spearman tracking,
//! and best-model checkpoint tracking.

use std::time::Instant;

use crate::autograd::Tape;
use crate::dataset::{EvalMetrics, SolubilityDataset, SoluteSplit, evaluate_model};
use crate::model::{ModelConfig, SolvmateModel};
use crate::optim::{AdamW, AdamWConfig};
use crate::rng::Rng;

/// Hyperparameters for training [`SolvmateModel`].
#[derive(Debug, Clone, Copy)]
pub struct TrainConfig {
    pub model: ModelConfig,
    pub epochs: usize,
    pub batch_solutes: usize,
    pub max_obs_per_solute: usize,
    pub max_pairs_per_solute: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub abs_loss_weight: f32,
    pub pair_loss_weight: f32,
    pub eval_every: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            model: ModelConfig::default(),
            epochs: 40,
            batch_solutes: 32,
            max_obs_per_solute: 20,
            max_pairs_per_solute: 40,
            lr: 2e-3,
            weight_decay: 1e-4,
            abs_loss_weight: 0.4,
            pair_loss_weight: 1.0,
            eval_every: 5,
            seed: 42,
        }
    }
}

/// Result of a completed training run.
#[derive(Debug, Clone)]
pub struct TrainSummary {
    pub best_model: SolvmateModel,
    pub best_epoch: usize,
    pub best_val_metrics: EvalMetrics,
    pub test_metrics: EvalMetrics,
    pub elapsed_secs: f64,
}

/// Trains a [`SolvmateModel`] on `dataset` using `split`, logging epoch progress via `on_log`.
#[allow(clippy::too_many_lines)]
pub fn train_model(
    dataset: &SolubilityDataset,
    split: &SoluteSplit,
    config: TrainConfig,
    mut on_log: impl FnMut(&str),
) -> TrainSummary {
    let start_all = Instant::now();
    let (y_mean, y_std) = dataset.target_stats(&split.train_solutes);
    let mut rng = Rng::new(config.seed);
    let mut model = SolvmateModel::new(config.model, y_mean, y_std, &mut rng);

    let mut opt = {
        let p_refs = model.params();
        AdamW::new(
            &p_refs,
            AdamWConfig {
                lr: config.lr,
                weight_decay: config.weight_decay,
                ..AdamWConfig::default()
            },
        )
    };

    on_log(&format!(
        "Model: hidden_dim={}, layers={}, params={}, target logS mean={:.3}, std={:.3}",
        config.model.hidden_dim,
        config.model.num_layers,
        model.num_params(),
        y_mean,
        y_std
    ));
    on_log(&format!(
        "Split (solutes): train={}, val={}, test={} | total obs={}",
        split.train_solutes.len(),
        split.val_solutes.len(),
        split.test_solutes.len(),
        dataset.total_observations
    ));

    let mut best_model = model.clone();
    let mut best_epoch = 0_usize;
    let mut best_val_metrics = if config.epochs == 0 {
        evaluate_model(&model, dataset, &split.val_solutes)
    } else {
        EvalMetrics::default()
    };
    let mut best_score = f64::NEG_INFINITY;

    let mut train_ids = split.train_solutes.clone();
    let mut tape = Tape::new();

    for epoch in 1..=config.epochs {
        let t_ep = Instant::now();
        // Cosine annealing down to 5% of initial LR
        #[allow(clippy::cast_precision_loss)]
        let progress = ((epoch - 1) as f32) / (config.epochs.max(1) as f32);
        let lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        opt.config.lr = config.lr * lr_mult;

        rng.shuffle(&mut train_ids);

        let mut abs_sum = 0.0_f64;
        let mut pair_sum = 0.0_f64;
        let mut batch_count = 0_usize;

        for chunk in train_ids.chunks(config.batch_solutes) {
            let batch = dataset.build_training_batch(
                chunk,
                config.max_obs_per_solute,
                config.max_pairs_per_solute,
                &mut rng,
            );
            if batch.obs_solute_idx.is_empty() {
                continue;
            }
            tape.clear();
            let (loss_var, abs_val, pair_val, pvars) = model.forward_training_batch(
                &mut tape,
                &batch,
                config.abs_loss_weight,
                config.pair_loss_weight,
            );
            tape.backward(loss_var);
            model.accumulate_grads(&tape, &pvars);
            let mut pm = model.params_mut();
            let _gnorm = opt.step(&mut pm);

            abs_sum += f64::from(abs_val);
            pair_sum += f64::from(pair_val);
            batch_count += 1;
        }

        #[allow(clippy::cast_precision_loss)]
        let denom = batch_count.max(1) as f64;
        let ep_abs = abs_sum / denom;
        let ep_pair = pair_sum / denom;
        let ep_sec = t_ep.elapsed().as_secs_f64();

        let should_eval = epoch == 1
            || epoch == config.epochs
            || (config.eval_every > 0 && epoch.is_multiple_of(config.eval_every));

        if should_eval {
            let val_m = evaluate_model(&model, dataset, &split.val_solutes);
            // Fair per-mode best-checkpoint selection criterion:
            let score = if config.pair_loss_weight <= 0.0 {
                // Pure Absolute mode: evaluate strictly via absolute head
                f64::midpoint(val_m.abs_only_spearman, val_m.abs_only_cross_solvent_spearman)
                    - 0.15 * val_m.abs_mae
            } else if config.abs_loss_weight <= 0.0 {
                // Pure Relative mode: evaluate strictly via pure pairwise least-squares
                f64::midpoint(
                    val_m.pair_only_spearman,
                    val_m.pair_only_cross_solvent_spearman,
                )
            } else {
                // Joint mode: evaluate via joint pairwise + abs-anchor least-squares
                f64::midpoint(val_m.mean_spearman, val_m.cross_solvent_spearman)
                    - 0.15 * val_m.abs_mae
            };
            let mut marker = "";
            if score > best_score {
                best_score = score;
                best_epoch = epoch;
                best_val_metrics = val_m;
                best_model = model.clone();
                marker = " *best*";
            }
            let (disp_all, disp_cs) = if config.pair_loss_weight <= 0.0 {
                (val_m.abs_only_spearman, val_m.abs_only_cross_solvent_spearman)
            } else if config.abs_loss_weight <= 0.0 {
                (
                    val_m.pair_only_spearman,
                    val_m.pair_only_cross_solvent_spearman,
                )
            } else {
                (val_m.mean_spearman, val_m.cross_solvent_spearman)
            };
            on_log(&format!(
                "epoch {:>3}/{:<3} ({:.2}s, lr={:.1e}) | train abs={:.3} pair={:.3} | val all_rho={:.3} cross_solv_rho={:.3} abs_MAE={:.3}{marker}",
                epoch,
                config.epochs,
                ep_sec,
                opt.config.lr,
                ep_abs,
                ep_pair,
                disp_all,
                disp_cs,
                val_m.abs_mae,
            ));
        } else {
            on_log(&format!(
                "epoch {:>3}/{:<3} ({:.2}s, lr={:.1e}) | train abs={:.3} pair={:.3}",
                epoch, config.epochs, ep_sec, opt.config.lr, ep_abs, ep_pair
            ));
        }
    }

    let test_metrics = evaluate_model(&best_model, dataset, &split.test_solutes);
    let elapsed_secs = start_all.elapsed().as_secs_f64();
    on_log(&format!(
        "\nDone in {:.1}s (best epoch {best_epoch}) | TEST all_rho={:.3} cross_solv_rho={:.3} (pair_only={:.3}, abs_only={:.3}) | abs_MAE={:.3} R2={:.3}",
        elapsed_secs,
        test_metrics.mean_spearman,
        test_metrics.cross_solvent_spearman,
        test_metrics.pair_only_cross_solvent_spearman,
        test_metrics.abs_only_cross_solvent_spearman,
        test_metrics.abs_mae,
        test_metrics.abs_r2,
    ));

    TrainSummary {
        best_model,
        best_epoch,
        best_val_metrics,
        test_metrics,
        elapsed_secs,
    }
}

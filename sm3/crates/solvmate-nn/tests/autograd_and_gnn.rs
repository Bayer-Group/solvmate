#![allow(clippy::expect_used, clippy::panic, clippy::many_single_char_names, clippy::too_many_lines)]

use solvmate_chem::{EDGE_FEAT_DIM, NODE_FEAT_DIM, featurize_molecule, parse_smiles};
use solvmate_nn::{
    AdamW, AdamWConfig, BatchedGraph, Linear, ModelConfig, MolEncoder, Param, Rng, SolvmateModel,
    Tape, TempHead, TrainingBatch, encode_temp_features,
};

/// Finite-difference numerical gradient check helper for a single `Param` inside a closure
/// returning scalar loss.
fn check_param_grad(
    param: &mut Param,
    eps: f32,
    rel_tol: f32,
    abs_tol: f32,
    mut eval_and_backward: impl FnMut(&mut Param) -> (f32, Vec<f32>),
    mut eval_forward: impl FnMut(&Param) -> f32,
) {
    let (_, analytic) = eval_and_backward(param);
    assert_eq!(analytic.len(), param.data.len());

    for i in 0..param.data.len() {
        let orig = param.data[i];
        param.data[i] = orig + eps;
        let lp = eval_forward(param);
        param.data[i] = orig - eps;
        let lm = eval_forward(param);
        param.data[i] = orig;

        let numeric = (lp - lm) / (2.0 * eps);
        let a = analytic[i];
        let diff = (a - numeric).abs();
        let denom = a.abs().max(numeric.abs()).max(1e-6);
        assert!(
            diff <= abs_tol || diff / denom <= rel_tol,
            "grad mismatch at idx {i}: analytic={a}, numeric={numeric}, diff={diff}"
        );
    }
}

#[test]
fn finite_difference_checks_all_primitive_ops() {
    let mut rng = Rng::new(7);

    // 1. MatMul + Add (row-broadcast) + LayerNorm + SiLU + Tanh + Sigmoid + ConcatCols + HuberLoss
    let mut w1 = Param::new(4, 5, rng.xavier_uniform(4, 5));
    let b1 = Param::new(1, 5, (0..5).map(|_| rng.uniform(0.3)).collect());
    let mut gamma = Param::new(1, 5, (0..5).map(|_| 1.0 + rng.uniform(0.2)).collect());
    let beta = Param::new(1, 5, (0..5).map(|_| rng.uniform(0.2)).collect());
    let w2 = Param::new(10, 1, rng.xavier_uniform(10, 1));

    let x_data: Vec<f32> = (0..12).map(|_| rng.uniform(1.0)).collect();
    let targets = [0.4_f32, -0.7, 1.2];

    let run = |w1: &Param, gamma: &Param, do_bwd: bool| -> (f32, Vec<f32>, Vec<f32>) {
        let mut tape = Tape::new();
        let x = tape.input(3, 4, x_data.clone());
        let vw1 = tape.param(w1);
        let vb1 = tape.param(&b1);
        let vg = tape.param(gamma);
        let vb = tape.param(&beta);
        let vw2 = tape.param(&w2);

        let mm = tape.matmul(x, vw1);
        let h = tape.add(mm, vb1);
        let ln = tape.layer_norm(h, vg, vb, 1e-5);
        let a = tape.silu(ln);
        let b = tape.tanh(ln);
        let c = tape.concat_cols(&[a, b]);
        let pred = tape.matmul(c, vw2);
        let loss = tape.huber_loss(pred, &targets, 0.5);
        let val = tape.item(loss);
        if do_bwd {
            tape.backward(loss);
            (val, tape.grad(vw1).to_vec(), tape.grad(vg).to_vec())
        } else {
            (val, Vec::new(), Vec::new())
        }
    };

    check_param_grad(
        &mut w1,
        1e-3,
        2e-2,
        2e-3,
        |p| {
            let (l, gw, _) = run(p, &gamma, true);
            (l, gw)
        },
        |p| run(p, &gamma, false).0,
    );

    check_param_grad(
        &mut gamma,
        1e-3,
        2e-2,
        2e-3,
        |p| {
            let (l, _, gg) = run(&w1, p, true);
            (l, gg)
        },
        |p| run(&w1, p, false).0,
    );

    // 2. Gather + ScatterAdd + SegmentSoftmax + Mul (col-broadcast) + SegmentSum + MseLoss
    let mut node_p = Param::new(5, 3, (0..15).map(|_| rng.uniform(0.8)).collect());
    let mut gate_w = Param::new(3, 1, rng.xavier_uniform(3, 1));
    let edge_src = [0_usize, 1, 2, 3, 4];
    let edge_dst = [1_usize, 0, 1, 4, 3];
    let segments = [0_usize, 0, 0, 1, 1];
    let graph_targets = [0.2_f32, -0.5, 0.1, 0.9, -0.3, 0.4];

    let run_graph = |np: &Param, gw: &Param, do_bwd: bool| -> (f32, Vec<f32>, Vec<f32>) {
        let mut tape = Tape::new();
        let vn = tape.param(np);
        let vgw = tape.param(gw);
        let gathered = tape.gather(vn, &edge_src);
        let msg = tape.sigmoid(gathered);
        let agg = tape.scatter_add(msg, &edge_dst, 5);
        let h = tape.add(vn, agg);
        let logits = tape.matmul(h, vgw);
        let alpha = tape.segment_softmax(logits, &segments, 2);
        let weighted = tape.mul(h, alpha);
        let pooled = tape.segment_sum(weighted, &segments, 2);
        let loss = tape.mse_loss(pooled, &graph_targets);
        let val = tape.item(loss);
        if do_bwd {
            tape.backward(loss);
            (val, tape.grad(vn).to_vec(), tape.grad(vgw).to_vec())
        } else {
            (val, Vec::new(), Vec::new())
        }
    };

    check_param_grad(
        &mut node_p,
        1e-3,
        2e-2,
        2e-3,
        |p| {
            let (l, gn, _) = run_graph(p, &gate_w, true);
            (l, gn)
        },
        |p| run_graph(p, &gate_w, false).0,
    );

    check_param_grad(
        &mut gate_w,
        1e-3,
        2e-2,
        2e-3,
        |p| {
            let (l, _, gg) = run_graph(&node_p, p, true);
            (l, gg)
        },
        |p| run_graph(&node_p, p, false).0,
    );
}

#[test]
fn finite_difference_checks_end_to_end_mol_encoder() {
    // Build a real 3-molecule batch including single-atom water ("O"), ethanol, and benzene!
    let mols: Vec<_> = ["O", "CCO", "c1ccccc1"]
        .iter()
        .map(|s| featurize_molecule(&parse_smiles(s).expect("parse")))
        .collect();
    let refs: Vec<_> = mols.iter().collect();
    let batch = BatchedGraph::from_graphs(&refs);

    let mut rng = Rng::new(99);
    let mut enc = MolEncoder::new(NODE_FEAT_DIM, EDGE_FEAT_DIM, 8, 2, &mut rng);
    let head = Linear::new(8, 1, &mut rng);
    let targets = [-0.5_f32, 0.3, -1.2];

    let eval_loss = |enc: &MolEncoder| -> f32 {
        let mut tape = Tape::new_inference();
        let mut pvars = Vec::new();
        let emb = enc.forward(&mut tape, &batch, &mut pvars);
        let mut hvars = Vec::new();
        let pred = head.forward(&mut tape, emb, &mut hvars);
        let loss = tape.mse_loss(pred, &targets);
        tape.item(loss)
    };

    // Analytic backward pass through the entire MolEncoder
    let mut tape = Tape::new();
    let mut pvars = Vec::new();
    let emb = enc.forward(&mut tape, &batch, &mut pvars);
    let mut hvars = Vec::new();
    let pred = head.forward(&mut tape, emb, &mut hvars);
    let loss = tape.mse_loss(pred, &targets);
    tape.backward(loss);
    enc.accumulate_grads(&tape, &pvars);

    // Spot-check finite differences across node_in, GineLayer edge_lin/mlp/norm, and readout gate/val!
    let eps = 1e-3_f32;
    let params_snapshot: Vec<Vec<f32>> = enc.params().iter().map(|p| p.grad.clone()).collect();
    for (p_idx, grad_snap) in params_snapshot.iter().enumerate() {
        let n_elems = enc.params()[p_idx].len();
        // Check 4 deterministic entries per parameter tensor across all layers
        for sample in 0..n_elems.min(4) {
            let elem_idx = (sample * 7) % n_elems;
            let orig = enc.params()[p_idx].data[elem_idx];

            enc.params_mut()[p_idx].data[elem_idx] = orig + eps;
            let lp = eval_loss(&enc);
            enc.params_mut()[p_idx].data[elem_idx] = orig - eps;
            let lm = eval_loss(&enc);
            enc.params_mut()[p_idx].data[elem_idx] = orig;

            let numeric = (lp - lm) / (2.0 * eps);
            let analytic = grad_snap[elem_idx];
            let diff = (analytic - numeric).abs();
            let denom = analytic.abs().max(numeric.abs()).max(1e-6);
            assert!(
                diff <= 3e-3 || diff / denom <= 3e-2,
                "MolEncoder grad mismatch at param[{p_idx}][{elem_idx}]: analytic={analytic}, numeric={numeric}, diff={diff}"
            );
        }
    }
}

#[test]
fn adamw_overfits_small_molecular_batch() {
    // Common solvents and public FDA-approved drugs from BigSolDB v2.2 (Zenodo 22648301, CC-BY-4.0):
    let smiles = [
        "O",                            // Water (PubChem CID 962)
        "CO",                           // Methanol (PubChem CID 887)
        "CCO",                          // Ethanol (PubChem CID 702)
        "c1ccccc1",                     // Benzene (PubChem CID 241)
        "CS(C)=O",                      // Dimethyl sulfoxide / DMSO (PubChem CID 679)
        "CC(=O)Oc1ccccc1C(=O)O",        // Aspirin (PubChem CID 2244)
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O",   // Caffeine (PubChem CID 2519)
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",   // Ibuprofen (PubChem CID 3672)
    ];
    let targets = [-3.5_f32, -1.2, -0.8, 0.2, 1.5, -0.4, -1.1, 0.9];
    let graphs: Vec<_> = smiles
        .iter()
        .map(|s| featurize_molecule(&parse_smiles(s).expect("parse")))
        .collect();
    let refs: Vec<_> = graphs.iter().collect();
    let batch = BatchedGraph::from_graphs(&refs);

    let mut rng = Rng::new(2026);
    let mut enc = MolEncoder::new(NODE_FEAT_DIM, EDGE_FEAT_DIM, 32, 3, &mut rng);
    let mut head = Linear::new(32, 1, &mut rng);

    let mut all_p: Vec<&Param> = enc.params();
    all_p.push(&head.weight);
    all_p.push(&head.bias);
    let mut opt = AdamW::new(
        &all_p,
        AdamWConfig {
            lr: 1e-2,
            weight_decay: 0.0,
            ..AdamWConfig::default()
        },
    );

    let mut initial_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    let mut tape = Tape::new();

    for step in 0..120 {
        tape.clear();
        let mut pvars = Vec::new();
        let emb = enc.forward(&mut tape, &batch, &mut pvars);
        let mut hvars = Vec::new();
        let pred = head.forward(&mut tape, emb, &mut hvars);
        let loss = tape.mse_loss(pred, &targets);
        let lval = tape.item(loss);
        if step == 0 {
            initial_loss = lval;
        }
        final_loss = lval;

        tape.backward(loss);
        enc.accumulate_grads(&tape, &pvars);
        tape.accumulate_param_grad(hvars[0], &mut head.weight);
        tape.accumulate_param_grad(hvars[1], &mut head.bias);

        let mut all_mut = enc.params_mut();
        all_mut.push(&mut head.weight);
        all_mut.push(&mut head.bias);
        let _norm = opt.step(&mut all_mut);
    }

    assert!(
        final_loss < initial_loss * 0.05 && final_loss < 0.05,
        "expected AdamW to converge cleanly: initial={initial_loss}, final={final_loss}"
    );
}

#[test]
fn finite_difference_checks_solvmate_model_all_temp_heads() {
    // Public FDA-approved drugs & common solvents from BigSolDB v2.2 (Zenodo 22648301, CC-BY-4.0):
    let solute_graphs: Vec<_> = [
        "CC(=O)Oc1ccccc1C(=O)O",      // Aspirin (PubChem CID 2244)
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", // Ibuprofen (PubChem CID 3672)
    ]
    .iter()
    .map(|s| featurize_molecule(&parse_smiles(s).expect("parse solute")))
    .collect();
    let solvent_graphs: Vec<_> = [
        "O",       // Water (PubChem CID 962)
        "CCO",     // Ethanol (PubChem CID 702)
        "CS(C)=O", // DMSO (PubChem CID 679)
    ]
    .iter()
    .map(|s| featurize_molecule(&parse_smiles(s).expect("parse solvent")))
    .collect();

    let solu_refs: Vec<_> = solute_graphs.iter().collect();
    let solv_refs: Vec<_> = solvent_graphs.iter().collect();

    let obs_temp_k = vec![283.15_f32, 313.15, 298.15, 328.15, 298.15, 333.15];
    let obs_temp_feats: Vec<f32> = obs_temp_k
        .iter()
        .flat_map(|&tk| encode_temp_features(tk))
        .collect();

    let full_batch = TrainingBatch {
        solutes: BatchedGraph::from_graphs(&solu_refs),
        solvents: BatchedGraph::from_graphs(&solv_refs),
        obs_solute_idx: vec![0, 0, 0, 0, 1, 1],
        obs_solvent_idx: vec![0, 0, 1, 2, 1, 1],
        obs_temp_k: obs_temp_k.clone(),
        obs_temp_feats: obs_temp_feats.clone(),
        obs_log_s: vec![-2.1, -1.5, -0.4, 0.7, -0.2, 0.5],
        // Mix of within-solvent T-pairs (0,1), (4,5) and cross-solvent pairs (0,2), (2,3)
        pairs: vec![(0, 1), (0, 2), (2, 3), (4, 5)],
    };
    let empty_pairs_batch = TrainingBatch {
        pairs: Vec::new(),
        ..full_batch.clone()
    };

    for head in [TempHead::Mlp, TempHead::VantHoff, TempHead::Apelblat] {
        for (case_name, batch) in [("joint", &full_batch), ("empty_pairs", &empty_pairs_batch)] {
            let mut rng = Rng::new(100 + u64::from(head as u8));
            let cfg = ModelConfig {
                hidden_dim: 8,
                num_layers: 1,
                temp_head: head,
                ..ModelConfig::default()
            };
            let mut model = SolvmateModel::new(cfg, -0.5, 1.1, &mut rng);

            let eval_loss = |m: &SolvmateModel| -> f32 {
                let mut tape = Tape::new_inference();
                let (loss_var, _, _, _) = m.forward_training_batch(&mut tape, batch, 0.4, 1.0);
                tape.item(loss_var)
            };

            let mut tape = Tape::new();
            let (loss_var, abs_v, pair_v, pvars) =
                model.forward_training_batch(&mut tape, batch, 0.4, 1.0);
            assert!(abs_v.is_finite() && pair_v.is_finite());
            tape.backward(loss_var);
            model.accumulate_grads(&tape, &pvars);

            let eps = 1e-3_f32;
            let grads_snap: Vec<Vec<f32>> = model.params().iter().map(|p| p.grad.clone()).collect();
            for (p_idx, grad_snap) in grads_snap.iter().enumerate() {
                let n_elems = model.params()[p_idx].len();
                for sample in 0..n_elems.min(3) {
                    let elem_idx = (sample * 5) % n_elems;
                    let orig = model.params()[p_idx].data[elem_idx];

                    model.params_mut()[p_idx].data[elem_idx] = orig + eps;
                    let lp = eval_loss(&model);
                    model.params_mut()[p_idx].data[elem_idx] = orig - eps;
                    let lm = eval_loss(&model);
                    model.params_mut()[p_idx].data[elem_idx] = orig;

                    let numeric = (lp - lm) / (2.0 * eps);
                    let analytic = grad_snap[elem_idx];
                    let diff = (analytic - numeric).abs();
                    let denom = analytic.abs().max(numeric.abs()).max(1e-6);
                    assert!(
                        diff <= 3e-3 || diff / denom <= 3e-2,
                        "SolvmateModel({head:?}, {case_name}) grad mismatch at param[{p_idx}][{elem_idx}]: analytic={analytic}, numeric={numeric}, diff={diff}"
                    );
                }
            }
        }
    }
}

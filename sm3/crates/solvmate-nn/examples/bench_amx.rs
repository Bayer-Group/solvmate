//! Micro-benchmark comparing Apple Accelerate (AMX) vs. pure-Rust fallback GEMM
//! and timing a realistic packed-batch `GINEConv` forward + backward + `AdamW` step on `MacBook`.
//!
//! Run with:
//! `RUSTFLAGS="-C target-cpu=native" cargo run --offline --release -p solvmate-nn --example bench_amx`

#![allow(clippy::expect_used, clippy::many_single_char_names, clippy::cast_precision_loss, clippy::too_many_lines)]

use std::time::Instant;

use solvmate_chem::{EDGE_FEAT_DIM, NODE_FEAT_DIM, featurize_molecule, parse_smiles};
use solvmate_nn::{
    AdamW, AdamWConfig, BatchedGraph, Linear, MolEncoder, Param, Rng, Tape, gemm, gemm_fallback,
    using_accelerate,
};

fn main() {
    println!("=== Solvmate 3.0 MacBook Benchmark (zero external crates) ===");
    println!("Accelerate AMX enabled: {}", using_accelerate());

    // 1. Raw GEMM benchmark on realistic packed GNN super-graph shape: [3200 x 128] @ [128 x 128]
    let (m, k, n) = (3200_usize, 128_usize, 128_usize);
    let mut rng = Rng::new(42);
    let a: Vec<f32> = (0..m * k).map(|_| rng.uniform(1.0)).collect();
    let b: Vec<f32> = (0..k * n).map(|_| rng.uniform(1.0)).collect();
    let mut c = vec![0.0_f32; m * n];
    let iters = 50_u32;

    // Warmup
    gemm(false, false, m, n, k, 1.0, &a, &b, 0.0, &mut c);
    let t0 = Instant::now();
    for _ in 0..iters {
        gemm(false, false, m, n, k, 1.0, &a, &b, 0.0, &mut c);
    }
    let amx_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    gemm_fallback(false, false, m, n, k, 1.0, &a, &b, 0.0, &mut c);
    let t1 = Instant::now();
    for _ in 0..iters {
        gemm_fallback(false, false, m, n, k, 1.0, &a, &b, 0.0, &mut c);
    }
    let rust_ms = t1.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let amx_gflops = flops / (amx_ms * 1e6);
    let rust_gflops = flops / (rust_ms * 1e6);
    println!(
        "\n1) GEMM [{m}x{k}] @ [{k}x{n}]:\n   Pure-Rust fallback: {rust_ms:.3} ms ({rust_gflops:.1} GFLOPS)\n   Accelerate (AMX):   {amx_ms:.3} ms ({amx_gflops:.1} GFLOPS)\n   GEMM speedup:       {:.1}x",
        rust_ms / amx_ms
    );

    // 2. End-to-end 128-molecule packed super-graph forward + backward + AdamW step (4-layer D=128 GINEConv).
    // Public FDA-approved drugs taken verbatim from BigSolDB v2.2 (Zenodo 22648301, CC-BY-4.0):
    let sample_drugs = [
        "CC(=O)Nc1ccc(O)cc1",                                       // Paracetamol (PubChem CID 1983)
        "CC(=O)Oc1ccccc1C(=O)O",                                    // Aspirin (PubChem CID 2244)
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O",                               // Caffeine (PubChem CID 2519)
        "NC(=O)N1c2ccccc2C=Cc2ccccc21",                             // Carbamazepine (PubChem CID 2554)
        "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",       // Celecoxib (PubChem CID 2662)
        "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",                           // Diclofenac (PubChem CID 3033)
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",                               // Ibuprofen (PubChem CID 3672)
        "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",           // Indomethacin (PubChem CID 3715)
    ];
    let unique_graphs: Vec<_> = sample_drugs
        .iter()
        .map(|s| featurize_molecule(&parse_smiles(s).expect("parse")))
        .collect();
    let batch_refs: Vec<_> = (0..128)
        .map(|i| &unique_graphs[i % unique_graphs.len()])
        .collect();
    let batch = BatchedGraph::from_graphs(&batch_refs);
    let targets: Vec<f32> = (0..128).map(|_| rng.uniform(2.0)).collect();

    let mut enc = MolEncoder::new(NODE_FEAT_DIM, EDGE_FEAT_DIM, 128, 4, &mut rng);
    let mut head = Linear::new(128, 1, &mut rng);
    let total_params = enc.num_params() + head.weight.len() + head.bias.len();
    let mut p_init: Vec<&Param> = enc.params();
    p_init.push(&head.weight);
    p_init.push(&head.bias);
    let mut opt = AdamW::new(&p_init, AdamWConfig::default());

    let mut tape = Tape::new();
    let steps = 10_u32;

    // Warmup
    {
        tape.clear();
        let mut pvars = Vec::new();
        let emb = enc.forward(&mut tape, &batch, &mut pvars);
        let mut hvars = Vec::new();
        let pred = head.forward(&mut tape, emb, &mut hvars);
        let loss = tape.huber_loss(pred, &targets, 1.0);
        tape.backward(loss);
        enc.accumulate_grads(&tape, &pvars);
        tape.accumulate_param_grad(hvars[0], &mut head.weight);
        tape.accumulate_param_grad(hvars[1], &mut head.bias);
        let mut pm = enc.params_mut();
        pm.push(&mut head.weight);
        pm.push(&mut head.bias);
        let _ = opt.step(&mut pm);
    }

    let t2 = Instant::now();
    for _ in 0..steps {
        tape.clear();
        let mut pvars = Vec::new();
        let emb = enc.forward(&mut tape, &batch, &mut pvars);
        let mut hvars = Vec::new();
        let pred = head.forward(&mut tape, emb, &mut hvars);
        let loss = tape.huber_loss(pred, &targets, 1.0);
        tape.backward(loss);
        enc.accumulate_grads(&tape, &pvars);
        tape.accumulate_param_grad(hvars[0], &mut head.weight);
        tape.accumulate_param_grad(hvars[1], &mut head.bias);
        let mut pm = enc.params_mut();
        pm.push(&mut head.weight);
        pm.push(&mut head.bias);
        let _ = opt.step(&mut pm);
    }
    let step_ms = t2.elapsed().as_secs_f64() * 1000.0 / f64::from(steps);

    // Inference-only timing for 60 solvents (1 solute + 60 solvents = 61 graphs)
    let inf_refs: Vec<_> = (0..61)
        .map(|i| &unique_graphs[i % unique_graphs.len()])
        .collect();
    let inf_batch = BatchedGraph::from_graphs(&inf_refs);
    let mut inf_tape = Tape::new_inference();
    let t3 = Instant::now();
    for _ in 0..20 {
        inf_tape.clear();
        let mut pvars = Vec::new();
        let emb = enc.forward(&mut inf_tape, &inf_batch, &mut pvars);
        let mut hvars = Vec::new();
        let _pred = head.forward(&mut inf_tape, emb, &mut hvars);
    }
    let inf_ms = t3.elapsed().as_secs_f64() * 1000.0 / 20.0;

    // Extrapolate 1 epoch over 1,835 unique BigSolDB v2.2 molecules (~15 batches of 128):
    let est_epoch_s = step_ms * (1835.0 / 128.0) / 1000.0;
    println!(
        "\n2) 4-layer D=128 GINEConv ({total_params} params, batch=128 mols, {} nodes, {} edges):",
        batch.num_nodes,
        batch.num_edges()
    );
    println!("   Fwd + Bwd + AdamW per batch(128): {step_ms:.1} ms");
    println!("   Est. 1 epoch (1,835 unique BigSolDB mols): {est_epoch_s:.2} s (~{:.1} min for 200 epochs)", est_epoch_s * 200.0 / 60.0);
    println!("   Inference (1 solute + 60 solvents):        {inf_ms:.2} ms");
}

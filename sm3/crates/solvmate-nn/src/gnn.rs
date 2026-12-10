//! Packed super-graph batching and lean `GINEConv` + Gated Attention molecular encoder.

use solvmate_chem::{EDGE_FEAT_DIM, MolGraph, NODE_FEAT_DIM};

use crate::autograd::{Param, Tape, Var};
use crate::rng::Rng;

/// Disjoint union of `num_graphs` molecular graphs packed into contiguous matrices
/// so all message-passing `Linear` layers execute as single large GEMM calls (ideal for AMX).
#[derive(Debug, Clone)]
pub struct BatchedGraph {
    pub num_graphs: usize,
    pub num_nodes: usize,
    pub node_dim: usize,
    pub edge_dim: usize,
    /// Flattened `[num_nodes, node_dim]`.
    pub node_features: Vec<f32>,
    /// Directed edge sources in `0..num_nodes`.
    pub edge_src: Vec<usize>,
    /// Directed edge destinations in `0..num_nodes`.
    pub edge_dst: Vec<usize>,
    /// Flattened `[num_edges, edge_dim]`.
    pub edge_features: Vec<f32>,
    /// Maps each node index `0..num_nodes` to its graph index `0..num_graphs`.
    pub node_to_graph: Vec<usize>,
}

impl BatchedGraph {
    /// Packs a slice of [`MolGraph`]s into one disjoint super-graph.
    #[must_use]
    pub fn from_graphs(graphs: &[&MolGraph]) -> Self {
        let num_graphs = graphs.len();
        let node_dim = graphs.first().map_or(NODE_FEAT_DIM, |g| g.node_dim);
        let edge_dim = graphs.first().map_or(EDGE_FEAT_DIM, |g| g.edge_dim);
        let total_nodes: usize = graphs.iter().map(|g| g.num_nodes).sum();
        let total_edges: usize = graphs.iter().map(|g| g.num_edges()).sum();

        let mut node_features = Vec::with_capacity(total_nodes * node_dim);
        let mut edge_src = Vec::with_capacity(total_edges);
        let mut edge_dst = Vec::with_capacity(total_edges);
        let mut edge_features = Vec::with_capacity(total_edges * edge_dim);
        let mut node_to_graph = Vec::with_capacity(total_nodes);

        let mut node_offset = 0_usize;
        for (g_idx, g) in graphs.iter().enumerate() {
            node_features.extend_from_slice(&g.node_features);
            for _ in 0..g.num_nodes {
                node_to_graph.push(g_idx);
            }
            for &s in &g.edge_src {
                edge_src.push(s + node_offset);
            }
            for &d in &g.edge_dst {
                edge_dst.push(d + node_offset);
            }
            edge_features.extend_from_slice(&g.edge_features);
            node_offset += g.num_nodes;
        }

        Self {
            num_graphs,
            num_nodes: total_nodes,
            node_dim,
            edge_dim,
            node_features,
            edge_src,
            edge_dst,
            edge_features,
            node_to_graph,
        }
    }

    /// Number of directed edges in the packed super-graph.
    #[must_use]
    pub const fn num_edges(&self) -> usize {
        self.edge_src.len()
    }
}

/// Affine projection `y = x @ weight + bias`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Param,
    pub bias: Param,
}

impl Linear {
    /// Xavier-uniform initialized linear layer `(in_dim -> out_dim)`.
    #[must_use]
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        Self {
            weight: Param::new(in_dim, out_dim, rng.xavier_uniform(in_dim, out_dim)),
            bias: Param::zeros(1, out_dim),
        }
    }

    /// Applies the linear projection on `tape`, pushing parameter handles into `pvars`.
    pub fn forward(&self, tape: &mut Tape, x: Var, pvars: &mut Vec<Var>) -> Var {
        let w = tape.param(&self.weight);
        let b = tape.param(&self.bias);
        pvars.push(w);
        pvars.push(b);
        let prod = tape.matmul(x, w);
        tape.add(prod, b)
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.weight);
        out.push(&mut self.bias);
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.weight);
        out.push(&self.bias);
    }
}

/// Learnable `LayerNorm` over feature dimension `dim`.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub gamma: Param,
    pub beta: Param,
    pub eps: f32,
}

impl LayerNorm {
    /// Creates a `LayerNorm` initialized to identity (`gamma = 1, beta = 0`).
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            gamma: Param::ones(1, dim),
            beta: Param::zeros(1, dim),
            eps: 1e-5,
        }
    }

    /// Applies `LayerNorm` on `tape`, pushing parameter handles into `pvars`.
    pub fn forward(&self, tape: &mut Tape, x: Var, pvars: &mut Vec<Var>) -> Var {
        let g = tape.param(&self.gamma);
        let b = tape.param(&self.beta);
        pvars.push(g);
        pvars.push(b);
        tape.layer_norm(x, g, b, self.eps)
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        out.push(&mut self.gamma);
        out.push(&mut self.beta);
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        out.push(&self.gamma);
        out.push(&self.beta);
    }
}

/// One `GINEConv` message-passing block with residual connection and `LayerNorm`.
///
/// For each directed edge `(u -> v)`:
///   `m_{u->v} = SiLU(h_u + W_e * e_{u->v})`
///   `h'_v = LayerNorm(h_v + MLP(h_v + sum_{u in N(v)} m_{u->v}))`
#[derive(Debug, Clone)]
pub struct GineLayer {
    pub edge_lin: Linear,
    pub mlp1: Linear,
    pub mlp2: Linear,
    pub norm: LayerNorm,
}

impl GineLayer {
    /// Creates a `GineLayer` operating on `hidden_dim` node features and `edge_dim` edge features.
    #[must_use]
    pub fn new(hidden_dim: usize, edge_dim: usize, rng: &mut Rng) -> Self {
        Self {
            edge_lin: Linear::new(edge_dim, hidden_dim, rng),
            mlp1: Linear::new(hidden_dim, hidden_dim, rng),
            mlp2: Linear::new(hidden_dim, hidden_dim, rng),
            norm: LayerNorm::new(hidden_dim),
        }
    }

    /// Runs one message-passing step on `tape`.
    pub fn forward(
        &self,
        tape: &mut Tape,
        h: Var,
        edge_feats: Option<Var>,
        batch: &BatchedGraph,
        pvars: &mut Vec<Var>,
    ) -> Var {
        let combined = if let Some(ef) = edge_feats {
            let e_proj = self.edge_lin.forward(tape, ef, pvars);
            let h_src = tape.gather(h, &batch.edge_src);
            let msg_in = tape.add(h_src, e_proj);
            let msg = tape.silu(msg_in);
            let agg = tape.scatter_add(msg, &batch.edge_dst, batch.num_nodes);
            tape.add(h, agg)
        } else {
            // Single-atom batch (0 edges): register edge_lin params only for consistent param count.
            let zero_e = tape.input(1, batch.edge_dim, vec![0.0; batch.edge_dim]);
            let _unused = self.edge_lin.forward(tape, zero_e, pvars);
            h
        };
        let u1 = self.mlp1.forward(tape, combined, pvars);
        let u1_act = tape.silu(u1);
        let u2 = self.mlp2.forward(tape, u1_act, pvars);
        let res = tape.add(h, u2);
        self.norm.forward(tape, res, pvars)
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.edge_lin.collect_params_mut(out);
        self.mlp1.collect_params_mut(out);
        self.mlp2.collect_params_mut(out);
        self.norm.collect_params_mut(out);
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        self.edge_lin.collect_params(out);
        self.mlp1.collect_params(out);
        self.mlp2.collect_params(out);
        self.norm.collect_params(out);
    }
}

/// Gated attention graph-level readout:
/// `alpha_v = SegmentSoftmax_g(W_gate * h_v)`, `z_g = sum_{v in g} alpha_v * (W_val * h_v)`.
#[derive(Debug, Clone)]
pub struct GatedAttentionReadout {
    pub gate_lin: Linear,
    pub val_lin: Linear,
}

impl GatedAttentionReadout {
    /// Creates a gated attention readout for `hidden_dim`.
    #[must_use]
    pub fn new(hidden_dim: usize, rng: &mut Rng) -> Self {
        Self {
            gate_lin: Linear::new(hidden_dim, 1, rng),
            val_lin: Linear::new(hidden_dim, hidden_dim, rng),
        }
    }

    /// Pools node representations `[V, D]` into graph representations `[G, D]`.
    pub fn forward(
        &self,
        tape: &mut Tape,
        h: Var,
        batch: &BatchedGraph,
        pvars: &mut Vec<Var>,
    ) -> Var {
        let logits = self.gate_lin.forward(tape, h, pvars);
        let weights = tape.segment_softmax(logits, &batch.node_to_graph, batch.num_graphs);
        let vals = self.val_lin.forward(tape, h, pvars);
        let gated = tape.mul(vals, weights);
        tape.segment_sum(gated, &batch.node_to_graph, batch.num_graphs)
    }

    fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Param>) {
        self.gate_lin.collect_params_mut(out);
        self.val_lin.collect_params_mut(out);
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a Param>) {
        self.gate_lin.collect_params(out);
        self.val_lin.collect_params(out);
    }
}

/// Full `GINEConv` molecular encoder mapping a [`BatchedGraph`] to `[num_graphs, hidden_dim]`.
#[derive(Debug, Clone)]
pub struct MolEncoder {
    pub hidden_dim: usize,
    pub node_in: Linear,
    pub in_norm: LayerNorm,
    pub layers: Vec<GineLayer>,
    pub readout: GatedAttentionReadout,
}

impl MolEncoder {
    /// Builds a `MolEncoder` with `num_layers` `GINEConv` blocks of width `hidden_dim`.
    #[must_use]
    pub fn new(
        node_dim: usize,
        edge_dim: usize,
        hidden_dim: usize,
        num_layers: usize,
        rng: &mut Rng,
    ) -> Self {
        let node_in = Linear::new(node_dim, hidden_dim, rng);
        let in_norm = LayerNorm::new(hidden_dim);
        let layers = (0..num_layers)
            .map(|_| GineLayer::new(hidden_dim, edge_dim, rng))
            .collect();
        let readout = GatedAttentionReadout::new(hidden_dim, rng);
        Self {
            hidden_dim,
            node_in,
            in_norm,
            layers,
            readout,
        }
    }

    /// Encodes `batch` into `[batch.num_graphs, hidden_dim]`, appending parameter handles to `pvars`.
    pub fn forward(&self, tape: &mut Tape, batch: &BatchedGraph, pvars: &mut Vec<Var>) -> Var {
        let x_node = tape.input(batch.num_nodes, batch.node_dim, batch.node_features.clone());
        let x_edge = if batch.num_edges() > 0 {
            Some(tape.input(batch.num_edges(), batch.edge_dim, batch.edge_features.clone()))
        } else {
            None
        };

        let h0 = self.node_in.forward(tape, x_node, pvars);
        let h0_norm = self.in_norm.forward(tape, h0, pvars);
        let mut h = tape.silu(h0_norm);

        for layer in &self.layers {
            h = layer.forward(tape, h, x_edge, batch, pvars);
        }

        self.readout.forward(tape, h, batch, pvars)
    }

    /// Returns mutable references to all learnable parameters in canonical forward order.
    #[must_use]
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut out = Vec::new();
        self.node_in.collect_params_mut(&mut out);
        self.in_norm.collect_params_mut(&mut out);
        for layer in &mut self.layers {
            layer.collect_params_mut(&mut out);
        }
        self.readout.collect_params_mut(&mut out);
        out
    }

    /// Returns immutable references to all learnable parameters in canonical forward order.
    #[must_use]
    pub fn params(&self) -> Vec<&Param> {
        let mut out = Vec::new();
        self.node_in.collect_params(&mut out);
        self.in_norm.collect_params(&mut out);
        for layer in &self.layers {
            layer.collect_params(&mut out);
        }
        self.readout.collect_params(&mut out);
        out
    }

    /// Total scalar parameter count.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.len()).sum()
    }

    /// Zeroes all parameter gradient buffers.
    pub fn zero_grad(&mut self) {
        for p in self.params_mut() {
            p.zero_grad();
        }
    }

    /// Accumulates gradients from a backward-completed `tape` using the `pvars` returned by `forward`.
    pub fn accumulate_grads(&mut self, tape: &Tape, pvars: &[Var]) {
        let mut params = self.params_mut();
        debug_assert_eq!(params.len(), pvars.len());
        for (p, &v) in params.iter_mut().zip(pvars) {
            tape.accumulate_param_grad(v, p);
        }
    }
}

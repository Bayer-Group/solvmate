//! Arena-based reverse-mode automatic differentiation engine (`Tape` + `Var`).
//!
//! Every node stores a row-major 2D matrix `[rows, cols]`. Because operations only reference
//! earlier `Var` indices, iterating `loss..=0` is automatically a valid reverse topological
//! order with zero extra graph traversal overhead.

use crate::blas::gemm;

/// Handle into a [`Tape`] node arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var(usize);

/// Persistent learnable parameter (stored outside the ephemeral per-step [`Tape`]).
#[derive(Debug, Clone)]
pub struct Param {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
}

impl Param {
    /// Creates a learnable parameter with zero-initialized gradient buffer.
    #[must_use]
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self {
            rows,
            cols,
            grad: vec![0.0_f32; rows * cols],
            data,
        }
    }

    /// Creates a zero-initialized parameter of shape `(rows, cols)`.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols, vec![0.0_f32; rows * cols])
    }

    /// Creates a one-initialized parameter of shape `(rows, cols)` (e.g., `LayerNorm` `gamma`).
    #[must_use]
    pub fn ones(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols, vec![1.0_f32; rows * cols])
    }

    /// Resets accumulated gradients to zero.
    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    /// Number of scalar elements in this parameter.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Returns true if the parameter has zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
enum Op {
    Leaf,
    Add(Var, Var),
    Sub(Var, Var),
    Mul(Var, Var),
    Scale(Var, f32),
    MatMul(Var, Var),
    Relu(Var),
    Silu(Var),
    Sigmoid(Var),
    Tanh(Var),
    LayerNorm {
        x: Var,
        gamma: Var,
        beta: Var,
        x_hat: Vec<f32>,
        inv_std: Vec<f32>,
    },
    Gather {
        src: Var,
        indices: Vec<usize>,
    },
    ScatterAdd {
        src: Var,
        dst: Vec<usize>,
    },
    SegmentSoftmax {
        logits: Var,
        segments: Vec<usize>,
        num_segments: usize,
    },
    SegmentSum {
        src: Var,
        segments: Vec<usize>,
    },
    ConcatCols {
        inputs: Vec<Var>,
    },
    L1Loss {
        pred: Var,
        target: Vec<f32>,
    },
    MseLoss {
        pred: Var,
        target: Vec<f32>,
    },
    HuberLoss {
        pred: Var,
        target: Vec<f32>,
        delta: f32,
    },
}

#[derive(Debug, Clone)]
struct Node {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
    grad: Vec<f32>,
    requires_grad: bool,
    op: Op,
}

/// Ephemeral computation graph arena for a single forward (+ optional backward) pass.
#[derive(Debug, Default)]
pub struct Tape {
    nodes: Vec<Node>,
    grad_enabled: bool,
}

impl Tape {
    /// Creates a training tape that records operations and allocates gradient buffers on `backward`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            grad_enabled: true,
        }
    }

    /// Creates an inference-only tape (`no_grad`: skips saving backward intermediates).
    #[must_use]
    pub const fn new_inference() -> Self {
        Self {
            nodes: Vec::new(),
            grad_enabled: false,
        }
    }

    /// Clears all nodes while retaining arena capacity for reuse across batches.
    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    /// Registers a non-differentiable input tensor `[rows, cols]`.
    pub fn input(&mut self, rows: usize, cols: usize, data: Vec<f32>) -> Var {
        debug_assert_eq!(data.len(), rows * cols);
        self.push_node(rows, cols, data, false, Op::Leaf)
    }

    /// Registers a learnable [`Param`] onto the tape, returning its [`Var`] handle.
    pub fn param(&mut self, p: &Param) -> Var {
        self.push_node(p.rows, p.cols, p.data.clone(), self.grad_enabled, Op::Leaf)
    }

    /// Accumulates the computed gradient of `var` back into `p.grad`.
    pub fn accumulate_param_grad(&self, var: Var, p: &mut Param) {
        let g = &self.nodes[var.0].grad;
        if g.len() == p.grad.len() {
            for (dst, &src) in p.grad.iter_mut().zip(g) {
                *dst += src;
            }
        }
    }

    /// Returns `(rows, cols)` of a tape node.
    #[must_use]
    pub fn shape(&self, var: Var) -> (usize, usize) {
        let n = &self.nodes[var.0];
        (n.rows, n.cols)
    }

    /// Returns a slice of the forward values of `var`.
    #[must_use]
    pub fn data(&self, var: Var) -> &[f32] {
        &self.nodes[var.0].data
    }

    /// Returns a slice of the computed gradients of `var` (populated after [`Self::backward`]).
    #[must_use]
    pub fn grad(&self, var: Var) -> &[f32] {
        &self.nodes[var.0].grad
    }

    /// Returns the scalar value of a `[1, 1]` node.
    #[must_use]
    pub fn item(&self, var: Var) -> f32 {
        self.nodes[var.0].data[0]
    }

    fn push_node(
        &mut self,
        rows: usize,
        cols: usize,
        data: Vec<f32>,
        requires_grad: bool,
        op: Op,
    ) -> Var {
        let id = self.nodes.len();
        self.nodes.push(Node {
            rows,
            cols,
            data,
            grad: Vec::new(),
            requires_grad: self.grad_enabled && requires_grad,
            op,
        });
        Var(id)
    }

    /// Elementwise addition `[r, c] + [r, c]` or row-broadcast `[r, c] + [1, c]`.
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let (ar, ac) = self.shape(a);
        let (br, bc) = self.shape(b);
        debug_assert_eq!(ac, bc);
        debug_assert!(ar == br || br == 1);

        let mut out = vec![0.0_f32; ar * ac];
        let ad = &self.nodes[a.0].data;
        let bd = &self.nodes[b.0].data;
        if ar == br {
            for i in 0..out.len() {
                out[i] = ad[i] + bd[i];
            }
        } else {
            for r in 0..ar {
                let row_off = r * ac;
                for c in 0..ac {
                    out[row_off + c] = ad[row_off + c] + bd[c];
                }
            }
        }
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_node(ar, ac, out, req, Op::Add(a, b))
    }

    /// Elementwise subtraction `[r, c] - [r, c]` or row-broadcast `[r, c] - [1, c]`.
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        let (ar, ac) = self.shape(a);
        let (br, bc) = self.shape(b);
        debug_assert_eq!(ac, bc);
        debug_assert!(ar == br || br == 1);

        let mut out = vec![0.0_f32; ar * ac];
        let ad = &self.nodes[a.0].data;
        let bd = &self.nodes[b.0].data;
        if ar == br {
            for i in 0..out.len() {
                out[i] = ad[i] - bd[i];
            }
        } else {
            for r in 0..ar {
                let row_off = r * ac;
                for c in 0..ac {
                    out[row_off + c] = ad[row_off + c] - bd[c];
                }
            }
        }
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_node(ar, ac, out, req, Op::Sub(a, b))
    }

    /// Elementwise multiply `[r, c] * [r, c]` or column-broadcast `[r, c] * [r, 1]`.
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let (ar, ac) = self.shape(a);
        let (br, bc) = self.shape(b);
        debug_assert_eq!(ar, br);
        debug_assert!(ac == bc || bc == 1);

        let mut out = vec![0.0_f32; ar * ac];
        let ad = &self.nodes[a.0].data;
        let bd = &self.nodes[b.0].data;
        if ac == bc {
            for i in 0..out.len() {
                out[i] = ad[i] * bd[i];
            }
        } else {
            for (r, &scale) in bd.iter().enumerate().take(ar) {
                let row_off = r * ac;
                for c in 0..ac {
                    out[row_off + c] = ad[row_off + c] * scale;
                }
            }
        }
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_node(ar, ac, out, req, Op::Mul(a, b))
    }

    /// Multiplies every element of `x` by constant scalar `factor`.
    pub fn scale(&mut self, x: Var, factor: f32) -> Var {
        let (r, c) = self.shape(x);
        let out: Vec<f32> = self.nodes[x.0].data.iter().map(|&v| v * factor).collect();
        let req = self.nodes[x.0].requires_grad;
        self.push_node(r, c, out, req, Op::Scale(x, factor))
    }

    /// Matrix multiplication `[m, k] @ [k, n] -> [m, n]` (uses Apple Accelerate AMX on macOS).
    #[allow(clippy::many_single_char_names)]
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        let (m, k) = self.shape(a);
        let (bk, n) = self.shape(b);
        debug_assert_eq!(k, bk);

        let mut out = vec![0.0_f32; m * n];
        let _ok = gemm(
            false,
            false,
            m,
            n,
            k,
            1.0,
            &self.nodes[a.0].data,
            &self.nodes[b.0].data,
            0.0,
            &mut out,
        );
        let req = self.nodes[a.0].requires_grad || self.nodes[b.0].requires_grad;
        self.push_node(m, n, out, req, Op::MatMul(a, b))
    }

    /// Elementwise `ReLU(x) = max(0, x)`.
    pub fn relu(&mut self, x: Var) -> Var {
        let (r, c) = self.shape(x);
        let out: Vec<f32> = self.nodes[x.0].data.iter().map(|&v| v.max(0.0)).collect();
        let req = self.nodes[x.0].requires_grad;
        self.push_node(r, c, out, req, Op::Relu(x))
    }

    /// Elementwise `SiLU(x) = x * sigmoid(x)` (Swish).
    pub fn silu(&mut self, x: Var) -> Var {
        let (r, c) = self.shape(x);
        let out: Vec<f32> = self.nodes[x.0]
            .data
            .iter()
            .map(|&v| v * sigmoid_f32(v))
            .collect();
        let req = self.nodes[x.0].requires_grad;
        self.push_node(r, c, out, req, Op::Silu(x))
    }

    /// Elementwise `sigmoid(x)`.
    pub fn sigmoid(&mut self, x: Var) -> Var {
        let (r, c) = self.shape(x);
        let out: Vec<f32> = self.nodes[x.0].data.iter().map(|&v| sigmoid_f32(v)).collect();
        let req = self.nodes[x.0].requires_grad;
        self.push_node(r, c, out, req, Op::Sigmoid(x))
    }

    /// Elementwise `tanh(x)`.
    pub fn tanh(&mut self, x: Var) -> Var {
        let (r, c) = self.shape(x);
        let out: Vec<f32> = self.nodes[x.0].data.iter().map(|&v| v.tanh()).collect();
        let req = self.nodes[x.0].requires_grad;
        self.push_node(r, c, out, req, Op::Tanh(x))
    }

    /// Per-row `LayerNorm` over columns `[r, c]` with scale `gamma [1, c]` and shift `beta [1, c]`.
    pub fn layer_norm(&mut self, x: Var, gamma: Var, beta: Var, eps: f32) -> Var {
        let (rows, cols) = self.shape(x);
        debug_assert_eq!(self.shape(gamma), (1, cols));
        debug_assert_eq!(self.shape(beta), (1, cols));

        let xd = &self.nodes[x.0].data;
        let gd = &self.nodes[gamma.0].data;
        let bd = &self.nodes[beta.0].data;
        let mut out = vec![0.0_f32; rows * cols];
        let mut x_hat = if self.grad_enabled {
            vec![0.0_f32; rows * cols]
        } else {
            Vec::new()
        };
        let mut inv_std = if self.grad_enabled {
            vec![0.0_f32; rows]
        } else {
            Vec::new()
        };

        #[allow(clippy::cast_precision_loss)]
        let inv_cols = 1.0_f32 / (cols.max(1) as f32);

        for r in 0..rows {
            let row = &xd[r * cols..(r + 1) * cols];
            let mean: f32 = row.iter().sum::<f32>() * inv_cols;
            let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_cols;
            let istd = 1.0_f32 / (var + eps).sqrt();
            if self.grad_enabled {
                inv_std[r] = istd;
            }
            for c in 0..cols {
                let norm = (row[c] - mean) * istd;
                if self.grad_enabled {
                    x_hat[r * cols + c] = norm;
                }
                out[r * cols + c] = norm * gd[c] + bd[c];
            }
        }

        let req = self.nodes[x.0].requires_grad
            || self.nodes[gamma.0].requires_grad
            || self.nodes[beta.0].requires_grad;
        self.push_node(
            rows,
            cols,
            out,
            req,
            Op::LayerNorm {
                x,
                gamma,
                beta,
                x_hat,
                inv_std,
            },
        )
    }

    /// Gathers rows `out[i, :] = src[indices[i], :]`.
    pub fn gather(&mut self, src: Var, indices: &[usize]) -> Var {
        let (_, cols) = self.shape(src);
        let out_rows = indices.len();
        let sd = &self.nodes[src.0].data;
        let mut out = vec![0.0_f32; out_rows * cols];
        for (i, &src_row) in indices.iter().enumerate() {
            out[i * cols..(i + 1) * cols].copy_from_slice(&sd[src_row * cols..(src_row + 1) * cols]);
        }
        let req = self.nodes[src.0].requires_grad;
        let saved = if req { indices.to_vec() } else { Vec::new() };
        self.push_node(
            out_rows,
            cols,
            out,
            req,
            Op::Gather {
                src,
                indices: saved,
            },
        )
    }

    /// Scatters and sums rows `out[dst[i], :] += src[i, :]` into `[num_dst, cols]`.
    pub fn scatter_add(&mut self, src: Var, dst: &[usize], num_dst: usize) -> Var {
        let (in_rows, cols) = self.shape(src);
        debug_assert_eq!(in_rows, dst.len());
        let sd = &self.nodes[src.0].data;
        let mut out = vec![0.0_f32; num_dst * cols];
        for (i, &dst_row) in dst.iter().enumerate() {
            let s_row = &sd[i * cols..(i + 1) * cols];
            let d_row = &mut out[dst_row * cols..(dst_row + 1) * cols];
            for c in 0..cols {
                d_row[c] += s_row[c];
            }
        }
        let req = self.nodes[src.0].requires_grad;
        let saved = if req { dst.to_vec() } else { Vec::new() };
        self.push_node(num_dst, cols, out, req, Op::ScatterAdd { src, dst: saved })
    }

    /// Per-segment numerically stable softmax over `[n, 1]` logits grouped by `segments[i] in 0..num_segments`.
    pub fn segment_softmax(&mut self, logits: Var, segments: &[usize], num_segments: usize) -> Var {
        let (rows, cols) = self.shape(logits);
        debug_assert_eq!(cols, 1);
        debug_assert_eq!(rows, segments.len());

        let ld = &self.nodes[logits.0].data;
        let mut seg_max = vec![f32::NEG_INFINITY; num_segments];
        for (i, &seg) in segments.iter().enumerate() {
            if ld[i] > seg_max[seg] {
                seg_max[seg] = ld[i];
            }
        }
        let mut exps = vec![0.0_f32; rows];
        let mut seg_sum = vec![0.0_f32; num_segments];
        for (i, &seg) in segments.iter().enumerate() {
            let e = (ld[i] - seg_max[seg]).exp();
            exps[i] = e;
            seg_sum[seg] += e;
        }
        let mut out = vec![0.0_f32; rows];
        for (i, &seg) in segments.iter().enumerate() {
            out[i] = exps[i] / seg_sum[seg].max(1e-12);
        }
        let req = self.nodes[logits.0].requires_grad;
        let saved = if req { segments.to_vec() } else { Vec::new() };
        self.push_node(
            rows,
            1,
            out,
            req,
            Op::SegmentSoftmax {
                logits,
                segments: saved,
                num_segments,
            },
        )
    }

    /// Sums rows `[n, cols]` per segment `segments[i] in 0..num_segments` -> `[num_segments, cols]`.
    pub fn segment_sum(&mut self, src: Var, segments: &[usize], num_segments: usize) -> Var {
        let (rows, cols) = self.shape(src);
        debug_assert_eq!(rows, segments.len());
        let sd = &self.nodes[src.0].data;
        let mut out = vec![0.0_f32; num_segments * cols];
        for (i, &seg) in segments.iter().enumerate() {
            let s_row = &sd[i * cols..(i + 1) * cols];
            let d_row = &mut out[seg * cols..(seg + 1) * cols];
            for c in 0..cols {
                d_row[c] += s_row[c];
            }
        }
        let req = self.nodes[src.0].requires_grad;
        let saved = if req { segments.to_vec() } else { Vec::new() };
        self.push_node(
            num_segments,
            cols,
            out,
            req,
            Op::SegmentSum {
                src,
                segments: saved,
            },
        )
    }

    /// Concatenates tensors with equal row count horizontally (`[r, c1], [r, c2] -> [r, c1 + c2]`).
    pub fn concat_cols(&mut self, inputs: &[Var]) -> Var {
        debug_assert_ne!(inputs, []);
        let rows = self.nodes[inputs[0].0].rows;
        let total_cols: usize = inputs.iter().map(|v| self.nodes[v.0].cols).sum();
        let mut out = vec![0.0_f32; rows * total_cols];
        let mut col_off = 0_usize;
        let mut req = false;

        for &v in inputs {
            let (vr, vc) = self.shape(v);
            debug_assert_eq!(vr, rows);
            req |= self.nodes[v.0].requires_grad;
            let vd = &self.nodes[v.0].data;
            for r in 0..rows {
                out[r * total_cols + col_off..r * total_cols + col_off + vc]
                    .copy_from_slice(&vd[r * vc..(r + 1) * vc]);
            }
            col_off += vc;
        }
        self.push_node(
            rows,
            total_cols,
            out,
            req,
            Op::ConcatCols {
                inputs: inputs.to_vec(),
            },
        )
    }

    /// Mean absolute error (L1) loss reducing `pred` vs `target` to `[1, 1]`.
    pub fn l1_loss(&mut self, pred: Var, target: &[f32]) -> Var {
        let pd = &self.nodes[pred.0].data;
        debug_assert_eq!(pd.len(), target.len());
        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0_f32 / (pd.len().max(1) as f32);
        let loss: f32 = pd
            .iter()
            .zip(target)
            .map(|(&p, &t)| (p - t).abs())
            .sum::<f32>()
            * inv_n;
        let req = self.nodes[pred.0].requires_grad;
        let saved = if req { target.to_vec() } else { Vec::new() };
        self.push_node(1, 1, vec![loss], req, Op::L1Loss { pred, target: saved })
    }

    /// Mean squared error (L2) loss reducing `pred` vs `target` to `[1, 1]`.
    pub fn mse_loss(&mut self, pred: Var, target: &[f32]) -> Var {
        let pd = &self.nodes[pred.0].data;
        debug_assert_eq!(pd.len(), target.len());
        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0_f32 / (pd.len().max(1) as f32);
        let loss: f32 = pd
            .iter()
            .zip(target)
            .map(|(&p, &t)| {
                let d = p - t;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        let req = self.nodes[pred.0].requires_grad;
        let saved = if req { target.to_vec() } else { Vec::new() };
        self.push_node(1, 1, vec![loss], req, Op::MseLoss { pred, target: saved })
    }

    /// Smooth L1 (Huber) loss with transition threshold `delta`.
    pub fn huber_loss(&mut self, pred: Var, target: &[f32], delta: f32) -> Var {
        let pd = &self.nodes[pred.0].data;
        debug_assert_eq!(pd.len(), target.len());
        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0_f32 / (pd.len().max(1) as f32);
        let loss: f32 = pd
            .iter()
            .zip(target)
            .map(|(&p, &t)| {
                let a = (p - t).abs();
                if a <= delta {
                    0.5 * a * a
                } else {
                    delta * (a - 0.5 * delta)
                }
            })
            .sum::<f32>()
            * inv_n;
        let req = self.nodes[pred.0].requires_grad;
        let saved = if req { target.to_vec() } else { Vec::new() };
        self.push_node(
            1,
            1,
            vec![loss],
            req,
            Op::HuberLoss {
                pred,
                target: saved,
                delta,
            },
        )
    }

    /// Runs reverse-mode automatic differentiation starting from scalar `loss` (`[1, 1]`).
    #[allow(clippy::too_many_lines)]
    pub fn backward(&mut self, loss: Var) {
        if !self.grad_enabled {
            return;
        }
        debug_assert_eq!(self.shape(loss), (1, 1));
        for node in &mut self.nodes[..=loss.0] {
            if node.requires_grad {
                node.grad.clear();
                node.grad.resize(node.rows * node.cols, 0.0);
            }
        }
        if !self.nodes[loss.0].requires_grad {
            return;
        }
        self.nodes[loss.0].grad[0] = 1.0;

        for idx in (0..=loss.0).rev() {
            if !self.nodes[idx].requires_grad {
                continue;
            }
            let dy = self.nodes[idx].grad.clone();
            let rows = self.nodes[idx].rows;
            let cols = self.nodes[idx].cols;
            let op = self.nodes[idx].op.clone();

            match op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    if self.nodes[a.0].requires_grad {
                        add_into(&mut self.nodes[a.0].grad, &dy);
                    }
                    if self.nodes[b.0].requires_grad {
                        if self.nodes[b.0].rows == rows {
                            add_into(&mut self.nodes[b.0].grad, &dy);
                        } else {
                            let bg = &mut self.nodes[b.0].grad;
                            for r in 0..rows {
                                for c in 0..cols {
                                    bg[c] += dy[r * cols + c];
                                }
                            }
                        }
                    }
                }
                Op::Sub(a, b) => {
                    if self.nodes[a.0].requires_grad {
                        add_into(&mut self.nodes[a.0].grad, &dy);
                    }
                    if self.nodes[b.0].requires_grad {
                        if self.nodes[b.0].rows == rows {
                            for (dst, &v) in self.nodes[b.0].grad.iter_mut().zip(&dy) {
                                *dst -= v;
                            }
                        } else {
                            let bg = &mut self.nodes[b.0].grad;
                            for r in 0..rows {
                                for c in 0..cols {
                                    bg[c] -= dy[r * cols + c];
                                }
                            }
                        }
                    }
                }
                Op::Mul(a, b) => {
                    let b_cols = self.nodes[b.0].cols;
                    if self.nodes[a.0].requires_grad {
                        let bd = self.nodes[b.0].data.clone();
                        let ag = &mut self.nodes[a.0].grad;
                        if b_cols == cols {
                            for i in 0..dy.len() {
                                ag[i] += dy[i] * bd[i];
                            }
                        } else {
                            for r in 0..rows {
                                let scale = bd[r];
                                for c in 0..cols {
                                    ag[r * cols + c] += dy[r * cols + c] * scale;
                                }
                            }
                        }
                    }
                    if self.nodes[b.0].requires_grad {
                        let ad = self.nodes[a.0].data.clone();
                        let bg = &mut self.nodes[b.0].grad;
                        if b_cols == cols {
                            for i in 0..dy.len() {
                                bg[i] += dy[i] * ad[i];
                            }
                        } else {
                            for r in 0..rows {
                                let mut acc = 0.0_f32;
                                for c in 0..cols {
                                    acc += dy[r * cols + c] * ad[r * cols + c];
                                }
                                bg[r] += acc;
                            }
                        }
                    }
                }
                Op::Scale(x, factor) => {
                    if self.nodes[x.0].requires_grad {
                        let xg = &mut self.nodes[x.0].grad;
                        for (dst, &v) in xg.iter_mut().zip(&dy) {
                            *dst += v * factor;
                        }
                    }
                }
                Op::MatMul(a, b) => {
                    let k = self.nodes[a.0].cols;
                    if self.nodes[a.0].requires_grad {
                        let bd = self.nodes[b.0].data.clone();
                        let _ok = gemm(
                            false,
                            true,
                            rows,
                            k,
                            cols,
                            1.0,
                            &dy,
                            &bd,
                            1.0,
                            &mut self.nodes[a.0].grad,
                        );
                    }
                    if self.nodes[b.0].requires_grad {
                        let ad = self.nodes[a.0].data.clone();
                        let _ok = gemm(
                            true,
                            false,
                            k,
                            cols,
                            rows,
                            1.0,
                            &ad,
                            &dy,
                            1.0,
                            &mut self.nodes[b.0].grad,
                        );
                    }
                }
                Op::Relu(x) => {
                    if self.nodes[x.0].requires_grad {
                        let xd = self.nodes[x.0].data.clone();
                        let xg = &mut self.nodes[x.0].grad;
                        for i in 0..dy.len() {
                            if xd[i] > 0.0 {
                                xg[i] += dy[i];
                            }
                        }
                    }
                }
                Op::Silu(x) => {
                    if self.nodes[x.0].requires_grad {
                        let xd = self.nodes[x.0].data.clone();
                        let xg = &mut self.nodes[x.0].grad;
                        for i in 0..dy.len() {
                            let v = xd[i];
                            let s = sigmoid_f32(v);
                            xg[i] += dy[i] * s * (1.0 + v * (1.0 - s));
                        }
                    }
                }
                Op::Sigmoid(x) => {
                    if self.nodes[x.0].requires_grad {
                        let yd = self.nodes[idx].data.clone();
                        let xg = &mut self.nodes[x.0].grad;
                        for i in 0..dy.len() {
                            let s = yd[i];
                            xg[i] += dy[i] * s * (1.0 - s);
                        }
                    }
                }
                Op::Tanh(x) => {
                    if self.nodes[x.0].requires_grad {
                        let yd = self.nodes[idx].data.clone();
                        let xg = &mut self.nodes[x.0].grad;
                        for i in 0..dy.len() {
                            let t = yd[i];
                            xg[i] += dy[i] * (1.0 - t * t);
                        }
                    }
                }
                Op::LayerNorm {
                    x,
                    gamma,
                    beta,
                    x_hat,
                    inv_std,
                } => {
                    if self.nodes[beta.0].requires_grad {
                        let bg = &mut self.nodes[beta.0].grad;
                        for r in 0..rows {
                            for c in 0..cols {
                                bg[c] += dy[r * cols + c];
                            }
                        }
                    }
                    if self.nodes[gamma.0].requires_grad {
                        let gg = &mut self.nodes[gamma.0].grad;
                        for r in 0..rows {
                            for c in 0..cols {
                                gg[c] += dy[r * cols + c] * x_hat[r * cols + c];
                            }
                        }
                    }
                    if self.nodes[x.0].requires_grad {
                        let gd = self.nodes[gamma.0].data.clone();
                        let xg = &mut self.nodes[x.0].grad;
                        #[allow(clippy::cast_precision_loss)]
                        let cf = cols as f32;
                        let inv_c = 1.0_f32 / cf;
                        for (r, &istd) in inv_std.iter().enumerate().take(rows) {
                            let off = r * cols;
                            let mut sum_dxhat = 0.0_f32;
                            let mut sum_dxhat_xhat = 0.0_f32;
                            for c in 0..cols {
                                let dxh = dy[off + c] * gd[c];
                                sum_dxhat += dxh;
                                sum_dxhat_xhat += dxh * x_hat[off + c];
                            }
                            let scale = istd * inv_c;
                            for c in 0..cols {
                                let dxh = dy[off + c] * gd[c];
                                xg[off + c] += scale
                                    * (cf * dxh - sum_dxhat - x_hat[off + c] * sum_dxhat_xhat);
                            }
                        }
                    }
                }
                Op::Gather { src, indices } => {
                    if self.nodes[src.0].requires_grad {
                        let sg = &mut self.nodes[src.0].grad;
                        for (i, &src_row) in indices.iter().enumerate() {
                            for c in 0..cols {
                                sg[src_row * cols + c] += dy[i * cols + c];
                            }
                        }
                    }
                }
                Op::ScatterAdd { src, dst } => {
                    if self.nodes[src.0].requires_grad {
                        let sg = &mut self.nodes[src.0].grad;
                        for (i, &dst_row) in dst.iter().enumerate() {
                            for c in 0..cols {
                                sg[i * cols + c] += dy[dst_row * cols + c];
                            }
                        }
                    }
                }
                Op::SegmentSoftmax {
                    logits,
                    segments,
                    num_segments,
                } => {
                    if self.nodes[logits.0].requires_grad {
                        let p = self.nodes[idx].data.clone();
                        let mut dot = vec![0.0_f32; num_segments];
                        for (i, &seg) in segments.iter().enumerate() {
                            dot[seg] += dy[i] * p[i];
                        }
                        let lg = &mut self.nodes[logits.0].grad;
                        for (i, &seg) in segments.iter().enumerate() {
                            lg[i] += p[i] * (dy[i] - dot[seg]);
                        }
                    }
                }
                Op::SegmentSum { src, segments } => {
                    if self.nodes[src.0].requires_grad {
                        let sg = &mut self.nodes[src.0].grad;
                        for (i, &seg) in segments.iter().enumerate() {
                            for c in 0..cols {
                                sg[i * cols + c] += dy[seg * cols + c];
                            }
                        }
                    }
                }
                Op::ConcatCols { inputs } => {
                    let mut col_off = 0_usize;
                    for v in inputs {
                        let vc = self.nodes[v.0].cols;
                        if self.nodes[v.0].requires_grad {
                            let vg = &mut self.nodes[v.0].grad;
                            for r in 0..rows {
                                for c in 0..vc {
                                    vg[r * vc + c] += dy[r * cols + col_off + c];
                                }
                            }
                        }
                        col_off += vc;
                    }
                }
                Op::L1Loss { pred, target } => {
                    if self.nodes[pred.0].requires_grad {
                        let pd = self.nodes[pred.0].data.clone();
                        #[allow(clippy::cast_precision_loss)]
                        let scale = dy[0] / (pd.len().max(1) as f32);
                        let pg = &mut self.nodes[pred.0].grad;
                        for i in 0..pd.len() {
                            let diff = pd[i] - target[i];
                            if diff > 0.0 {
                                pg[i] += scale;
                            } else if diff < 0.0 {
                                pg[i] -= scale;
                            }
                        }
                    }
                }
                Op::MseLoss { pred, target } => {
                    if self.nodes[pred.0].requires_grad {
                        let pd = self.nodes[pred.0].data.clone();
                        #[allow(clippy::cast_precision_loss)]
                        let scale = 2.0 * dy[0] / (pd.len().max(1) as f32);
                        let pg = &mut self.nodes[pred.0].grad;
                        for i in 0..pd.len() {
                            pg[i] += scale * (pd[i] - target[i]);
                        }
                    }
                }
                Op::HuberLoss {
                    pred,
                    target,
                    delta,
                } => {
                    if self.nodes[pred.0].requires_grad {
                        let pd = self.nodes[pred.0].data.clone();
                        #[allow(clippy::cast_precision_loss)]
                        let scale = dy[0] / (pd.len().max(1) as f32);
                        let pg = &mut self.nodes[pred.0].grad;
                        for i in 0..pd.len() {
                            let r = pd[i] - target[i];
                            if r.abs() <= delta {
                                pg[i] += scale * r;
                            } else {
                                pg[i] += scale * delta * r.signum();
                            }
                        }
                    }
                }
            }
        }
    }
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

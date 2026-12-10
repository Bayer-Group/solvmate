//! Zero-dependency `AdamW` optimizer with global gradient-norm clipping.

use crate::autograd::Param;

/// Hyperparameters for [`AdamW`].
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Optional global L2 gradient norm clipping threshold (disabled if `<= 0.0`).
    pub max_grad_norm: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
            max_grad_norm: 5.0,
        }
    }
}

/// Decoupled weight-decay Adam (`AdamW`) optimizer.
#[derive(Debug, Clone)]
pub struct AdamW {
    pub config: AdamWConfig,
    step_count: u32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    /// Creates an `AdamW` optimizer for a model's parameter list.
    #[must_use]
    pub fn new(params: &[&Param], config: AdamWConfig) -> Self {
        let m = params.iter().map(|p| vec![0.0_f32; p.len()]).collect();
        let v = params.iter().map(|p| vec![0.0_f32; p.len()]).collect();
        Self {
            config,
            step_count: 0,
            m,
            v,
        }
    }

    /// Returns the number of completed optimizer steps.
    #[must_use]
    pub const fn step_count(&self) -> u32 {
        self.step_count
    }

    /// Updates all parameters in-place from their `.grad` buffers, then zeroes `.grad`.
    ///
    /// Returns the pre-clip global L2 gradient norm.
    pub fn step(&mut self, params: &mut [&mut Param]) -> f32 {
        debug_assert_eq!(params.len(), self.m.len());
        self.step_count = self.step_count.saturating_add(1);

        let grad_norm_sq: f64 = params
            .iter()
            .flat_map(|p| p.grad.iter())
            .map(|&g| f64::from(g) * f64::from(g))
            .sum();
        #[allow(clippy::cast_possible_truncation)]
        let grad_norm = grad_norm_sq.sqrt() as f32;
        let clip_scale = if self.config.max_grad_norm > 0.0 && grad_norm > self.config.max_grad_norm
        {
            self.config.max_grad_norm / (grad_norm + 1e-12)
        } else {
            1.0
        };

        let t = i32::try_from(self.step_count).unwrap_or(i32::MAX);
        let bc1 = 1.0_f32 - self.config.beta1.powi(t);
        let bc2 = 1.0_f32 - self.config.beta2.powi(t);
        let lr = self.config.lr;
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let eps = self.config.eps;

        for (p_idx, param) in params.iter_mut().enumerate() {
            // Apply decoupled weight decay to all weight matrices (`rows > 1`, including `(D, 1)`
            // output/gate weights), while exempting `(1, C)` bias and LayerNorm vectors.
            let apply_wd = param.rows > 1 && self.config.weight_decay > 0.0;
            let wd_factor = if apply_wd {
                1.0 - lr * self.config.weight_decay
            } else {
                1.0
            };

            let m_buf = &mut self.m[p_idx];
            let v_buf = &mut self.v[p_idx];

            for i in 0..param.data.len() {
                let g = param.grad[i] * clip_scale;
                m_buf[i] = b1 * m_buf[i] + (1.0 - b1) * g;
                v_buf[i] = b2 * v_buf[i] + (1.0 - b2) * g * g;
                let m_hat = m_buf[i] / bc1;
                let v_hat = v_buf[i] / bc2;
                param.data[i] = param.data[i] * wd_factor - lr * m_hat / (v_hat.sqrt() + eps);
                param.grad[i] = 0.0;
            }
        }

        grad_norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_decay_applies_to_column_weights_but_not_biases_or_layernorm() {
        let mut mat_w = Param::new(4, 3, vec![1.0; 12]);
        let mut col_w = Param::new(8, 1, vec![1.0; 8]);
        let mut bias = Param::new(1, 8, vec![1.0; 8]);

        let cfg = AdamWConfig {
            lr: 0.1,
            weight_decay: 0.5,
            ..AdamWConfig::default()
        };
        let mut opt = AdamW::new(&[&mat_w, &col_w, &bias], cfg);
        let gnorm = opt.step(&mut [&mut mat_w, &mut col_w, &mut bias]);
        assert!(gnorm.abs() < 1e-12);

        // Zero gradients -> pure decoupled decay: w <- w * (1 - lr * wd) = 0.95
        for &v in &mat_w.data {
            assert!((v - 0.95).abs() < 1e-6, "2D weight should decay: got {v}");
        }
        for &v in &col_w.data {
            assert!((v - 0.95).abs() < 1e-6, "(D, 1) weight should decay: got {v}");
        }
        for &v in &bias.data {
            assert!((v - 1.0).abs() < 1e-6, "(1, C) bias/LN should NOT decay: got {v}");
        }
    }

    #[test]
    fn global_grad_norm_clipping_caps_step_and_zeroes_grads() {
        let mut w = Param::new(2, 2, vec![0.0; 4]);
        w.grad.copy_from_slice(&[30.0, 40.0, 0.0, 0.0]); // L2 norm = 50.0
        let cfg = AdamWConfig {
            lr: 1e-2,
            weight_decay: 0.0,
            max_grad_norm: 5.0,
            ..AdamWConfig::default()
        };
        let mut opt = AdamW::new(&[&w], cfg);
        let pre_norm = opt.step(&mut [&mut w]);
        assert!((pre_norm - 50.0).abs() < 1e-4, "expected pre-clip norm 50, got {pre_norm}");
        assert!(w.grad.iter().all(|&g| g == 0.0));
        assert!(w.data.iter().all(|v| v.is_finite()));
        assert!(w.data[0] < 0.0 && w.data[1] < 0.0);
    }
}

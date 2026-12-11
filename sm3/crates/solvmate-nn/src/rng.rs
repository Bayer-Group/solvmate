//! Deterministic, zero-dependency PRNG (`SplitMix64`) for reproducible weight init and batch shuffling.

/// Deterministic 64-bit PRNG (`SplitMix64`) — identical output across platforms & Rust versions.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new PRNG seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next uniformly distributed `u64`.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        // Use top 24 bits for exact IEEE-754 `f32` mantissa spacing.
        let bits = u32::try_from(self.next_u64() >> 40).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        {
            (bits as f32) * (1.0_f32 / 16_777_216.0_f32)
        }
    }

    /// Returns a uniform `f32` in `[-bound, bound)`.
    pub fn uniform(&mut self, bound: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * bound
    }

    /// Returns a standard normal `N(0, 1)` sample via Box-Muller transform.
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = 2.0_f32 * std::f32::consts::PI * u2;
        r * theta.cos()
    }

    /// Shuffles `slice` in-place using Fisher-Yates.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let bound = u64::try_from(i + 1).unwrap_or(1);
            let j = usize::try_from(self.next_u64() % bound).unwrap_or(0);
            slice.swap(i, j);
        }
    }

    /// Allocates a Xavier/Glorot uniform-initialized weight matrix of shape `(rows, cols)`.
    #[must_use]
    pub fn xavier_uniform(&mut self, rows: usize, cols: usize) -> Vec<f32> {
        #[allow(clippy::cast_precision_loss)]
        let fan = (rows + cols).max(1) as f32;
        let bound = (6.0_f32 / fan).sqrt();
        (0..rows * cols).map(|_| self.uniform(bound)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_sequence() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }
}

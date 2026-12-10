//! Compact, zero-dependency binary checkpoint format (`SM3W`) with IEEE-754 `f16` weight packing.
//!
//! Works identically on native CLI (`std::fs`) and in browser WebAssembly (from `&[u8]`).

use std::fmt;

/// 4-byte file header magic (`"SM3W"`).
const MAGIC: [u8; 4] = *b"SM3W";
/// Checkpoint format version (v2 adds 1-byte `temp_head` tag; v1 remains readable as `temp_head = 0`).
const FORMAT_VERSION: u32 = 2;

/// Precision flag stored in the checkpoint header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WeightDtype {
    F32 = 0,
    F16 = 1,
}

/// Header metadata stored in an `SM3W` checkpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CheckpointHeader {
    pub hidden_dim: u32,
    pub num_layers: u32,
    pub node_dim: u32,
    pub edge_dim: u32,
    pub y_mean: f32,
    pub y_std: f32,
    pub dtype: WeightDtype,
    /// Temperature head architecture tag (`0 = Mlp`, `1 = VantHoff`, `2 = Apelblat`).
    pub temp_head: u8,
    pub num_params: u64,
}

/// Error returned when decoding an `SM3W` binary checkpoint fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointError {
    pub message: String,
}

impl CheckpointError {
    fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "checkpoint error: {}", self.message)
    }
}

impl std::error::Error for CheckpointError {}

/// Serializes header metadata and flat parameter weights into an `SM3W` byte vector.
#[must_use]
pub fn encode_checkpoint(header: &CheckpointHeader, weights: &[f32]) -> Vec<u8> {
    let payload_bytes = match header.dtype {
        WeightDtype::F32 => weights.len() * 4,
        WeightDtype::F16 => weights.len() * 2,
    };
    let mut buf = Vec::with_capacity(42 + payload_bytes);
    buf.extend_from_slice(&MAGIC);
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&header.hidden_dim.to_le_bytes());
    buf.extend_from_slice(&header.num_layers.to_le_bytes());
    buf.extend_from_slice(&header.node_dim.to_le_bytes());
    buf.extend_from_slice(&header.edge_dim.to_le_bytes());
    buf.extend_from_slice(&header.y_mean.to_le_bytes());
    buf.extend_from_slice(&header.y_std.to_le_bytes());
    buf.push(header.dtype as u8);
    buf.push(header.temp_head);
    let count = u64::try_from(weights.len()).unwrap_or(0);
    buf.extend_from_slice(&count.to_le_bytes());

    match header.dtype {
        WeightDtype::F32 => {
            for &w in weights {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        WeightDtype::F16 => {
            for &w in weights {
                buf.extend_from_slice(&f32_to_f16(w).to_le_bytes());
            }
        }
    }
    buf
}

/// Decodes an `SM3W` byte slice back into its [`CheckpointHeader`] and `Vec<f32>` weights.
///
/// # Errors
///
/// Returns [`CheckpointError`] if the magic header, version, dtype, or payload length is invalid.
pub fn decode_checkpoint(bytes: &[u8]) -> Result<(CheckpointHeader, Vec<f32>), CheckpointError> {
    if bytes.len() < 41 {
        return Err(CheckpointError::new("checkpoint truncated (header < 41 bytes)"));
    }
    if bytes[0..4] != MAGIC {
        return Err(CheckpointError::new("invalid checkpoint magic (expected SM3W)"));
    }
    let version = read_u32(bytes, 4)?;
    if version != 1 && version != FORMAT_VERSION {
        return Err(CheckpointError::new(format!(
            "unsupported checkpoint version {version} (expected 1 or {FORMAT_VERSION})"
        )));
    }
    let header_len = if version == 1 { 41 } else { 42 };
    if bytes.len() < header_len {
        return Err(CheckpointError::new(format!(
            "checkpoint truncated (header < {header_len} bytes)"
        )));
    }
    let hidden_dim = read_u32(bytes, 8)?;
    let num_layers = read_u32(bytes, 12)?;
    let node_dim = read_u32(bytes, 16)?;
    let edge_dim = read_u32(bytes, 20)?;
    let y_mean = f32::from_le_bytes(read_4(bytes, 24)?);
    let y_std = f32::from_le_bytes(read_4(bytes, 28)?);
    let dtype = match bytes[32] {
        0 => WeightDtype::F32,
        1 => WeightDtype::F16,
        other => {
            return Err(CheckpointError::new(format!(
                "unknown weight dtype tag {other}"
            )));
        }
    };
    let (temp_head, count_off) = if version == 1 {
        (0_u8, 33_usize)
    } else {
        (bytes[33], 34_usize)
    };
    let num_params = u64::from_le_bytes(
        bytes[count_off..count_off + 8]
            .try_into()
            .map_err(|_| CheckpointError::new("failed reading param count"))?,
    );
    let count = usize::try_from(num_params)
        .map_err(|_| CheckpointError::new("param count overflows usize"))?;

    let payload = &bytes[header_len..];
    let expected_bytes = match dtype {
        WeightDtype::F32 => count.checked_mul(4),
        WeightDtype::F16 => count.checked_mul(2),
    }
    .ok_or_else(|| CheckpointError::new("payload size overflow"))?;

    if payload.len() != expected_bytes {
        return Err(CheckpointError::new(format!(
            "payload length mismatch: got {} bytes, expected {expected_bytes}",
            payload.len()
        )));
    }

    let mut weights = Vec::with_capacity(count);
    match dtype {
        WeightDtype::F32 => {
            for chunk in payload.as_chunks::<4>().0 {
                weights.push(f32::from_le_bytes(*chunk));
            }
        }
        WeightDtype::F16 => {
            for chunk in payload.as_chunks::<2>().0 {
                weights.push(f16_to_f32(u16::from_le_bytes(*chunk)));
            }
        }
    }

    Ok((
        CheckpointHeader {
            hidden_dim,
            num_layers,
            node_dim,
            edge_dim,
            y_mean,
            y_std,
            dtype,
            temp_head,
            num_params,
        },
        weights,
    ))
}

fn read_4(bytes: &[u8], off: usize) -> Result<[u8; 4], CheckpointError> {
    bytes
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| CheckpointError::new("unexpected EOF in header"))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, CheckpointError> {
    Ok(u32::from_le_bytes(read_4(bytes, off)?))
}

/// Converts IEEE-754 `f32` to IEEE-754 `f16` (round-to-nearest-even) in pure Rust.
#[must_use]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = u16::try_from((bits >> 16) & 0x8000).unwrap_or(0);
    let exp = i32::try_from((bits >> 23) & 0xff).unwrap_or(0) - 127;
    let mant = bits & 0x007f_ffff;

    if exp == 128 {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00
        };
    }
    if exp > 15 {
        // Overflow -> clamp to finite f16 max (65504.0) to avoid Inf weights
        return sign | 0x7bff;
    }
    if exp < -14 {
        // Subnormal or underflow to zero (IEEE-754 round-to-nearest-even)
        if exp < -25 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = u32::try_from(-14 - exp + 13).unwrap_or(24);
        let base = full_mant >> shift;
        let round_bit = (full_mant >> (shift - 1)) & 1;
        let sticky = u32::from((full_mant & ((1_u32 << (shift - 1)) - 1)) != 0);
        let lsb = base & 1;
        let rounded = base + (round_bit & (sticky | lsb));
        // Note: if `rounded == 0x0400` (subnormal rounds up to smallest normal 2^-14),
        // keeping bit 10 yields the exact normal bit pattern `exp = 1, mant = 0`.
        return sign | u16::try_from(rounded).unwrap_or(0);
    }

    let h_exp = u16::try_from(exp + 15).unwrap_or(0);
    // Round-to-nearest-even on lower 13 mantissa bits
    let round_bit = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0fff) != 0);
    let lsb = (mant >> 13) & 1;
    let h_mant = (mant >> 13) + (round_bit & (sticky | lsb));
    if h_mant == 0x0400 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7bff;
        }
        return sign | (next_exp << 10);
    }
    sign | (h_exp << 10) | u16::try_from(h_mant & 0x03ff).unwrap_or(0)
}

/// Converts IEEE-754 `f16` bits back to `f32` in pure Rust.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        let f_exp = exp + (127 - 15);
        sign | (f_exp << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_accuracy() {
        let vals = [
            0.0_f32, -0.0, 1.0, -1.0, 0.5, -0.125, std::f32::consts::PI, -42.5, 1e-4, -1e-5, 100.25,
        ];
        for v in vals {
            let rt = f16_to_f32(f32_to_f16(v));
            let err = (rt - v).abs();
            let tol = v.abs() * 2e-3 + 1e-6;
            assert!(err <= tol, "f16 roundtrip for {v}: got {rt} (err={err})");
        }

        // Subnormal-to-normal boundary (must round up to 0x0400 = 2^-14, NOT zero!)
        let just_below_normal = f32::from_bits(0x387f_ffff);
        assert_eq!(f32_to_f16(just_below_normal), 0x0400);
        assert_eq!(f32_to_f16(-just_below_normal), 0x8400);

        // Smallest subnormal tie-to-even at 2^-25 vs strictly above 2^-25
        let half_min_sub = 2.0_f32.powi(-25);
        assert_eq!(f32_to_f16(half_min_sub), 0x0000);
        assert_eq!(f32_to_f16(f32::from_bits(half_min_sub.to_bits() + 1)), 0x0001);
        assert_eq!(f32_to_f16(2.0_f32.powi(-24)), 0x0001);

        // Overflow clamps cleanly to max finite f16 (65504.0 = 0x7bff)
        assert_eq!(f32_to_f16(1e6), 0x7bff);
        assert_eq!(f32_to_f16(-1e6), 0xfbff);
    }

    #[test]
    fn checkpoint_encode_decode_f16_and_f32() {
        let weights = vec![0.1_f32, -0.25, 1.5, -3.75, 0.0, 0.002];
        for dtype in [WeightDtype::F32, WeightDtype::F16] {
            let hdr = CheckpointHeader {
                hidden_dim: 64,
                num_layers: 3,
                node_dim: 67,
                edge_dim: 11,
                y_mean: -1.25,
                y_std: 1.45,
                dtype,
                temp_head: 2,
                num_params: 6,
            };
            let bytes = encode_checkpoint(&hdr, &weights);
            let (hdr2, w2) = decode_checkpoint(&bytes).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(hdr2, hdr);
            assert_eq!(w2.len(), weights.len());
            for (a, b) in weights.iter().zip(&w2) {
                assert!((a - b).abs() < 2e-3);
            }
        }
    }
}

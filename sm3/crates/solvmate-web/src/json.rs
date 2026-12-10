//! Minimal zero-dependency JSON string writer for the WASM boundary.

use std::fmt::Write as _;

/// Writes a properly escaped JSON string literal (including surrounding quotes) into `out`.
pub(crate) fn push_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Writes an `f64` as a JSON number, or `null` if non-finite.
///
/// Preserves precision for very small (`|v| < 1e-4`) and very large (`|v| >= 1e9`)
/// finite numbers using valid JSON scientific notation, normalizes `-0.0` to `0`,
/// and trims trailing decimal zeros only within the newly written slice.
pub(crate) fn push_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    if v == 0.0 {
        out.push('0');
        return;
    }
    let abs = v.abs();
    if !(1e-4..1e9).contains(&abs) {
        let _ = write!(out, "{v:.6e}");
        return;
    }
    let start = out.len();
    let _ = write!(out, "{v:.6}");
    if out[start..].contains('.') {
        while out.ends_with('0') {
            out.pop();
        }
        if out.ends_with('.') {
            out.pop();
        }
    }
    if &out[start..] == "-0" {
        out.truncate(start);
        out.push('0');
    }
}

/// Writes an `Option<f32>` as a JSON number or `null`.
pub(crate) fn push_opt_f32(out: &mut String, v: Option<f32>) {
    match v {
        Some(x) => push_f64(out, f64::from(x)),
        None => out.push_str("null"),
    }
}

/// Writes an `Option<f64>` as a JSON number or `null`.
pub(crate) fn push_opt_f64(out: &mut String, v: Option<f64>) {
    match v {
        Some(x) => push_f64(out, x),
        None => out.push_str("null"),
    }
}

/// Writes an `Option<&str>` as a JSON string or `null`.
pub(crate) fn push_opt_str(out: &mut String, v: Option<&str>) {
    match v {
        Some(s) => push_str(out, s),
        None => out.push_str("null"),
    }
}

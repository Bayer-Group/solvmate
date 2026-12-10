//! Zero-dependency WebAssembly C-ABI bridge for Solvmate 3.0.
//!
//! Instead of pulling in `wasm-bindgen` / `web-sys` / `serde` (dozens of crates
//! and compile-time proc-macros), this crate exports a minimal, auditable C-ABI
//! over raw WASM linear memory consumed by `sm3/web/app.js` and `sm3/web/worker.js`.
//!
//! All domain logic lives in pure-safe [`engine::WebEngine`]; the only `unsafe`
//! code in this crate is the C-ABI pointer/slice boundary below.

mod engine;
mod json;

use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;

pub use engine::WebEngine;

#[derive(Default)]
struct EngineCell {
    engine: WebEngine,
    output: Vec<u8>,
}

impl EngineCell {
    fn store_output(&mut self, text: String) -> usize {
        self.output = text.into_bytes();
        self.output.len()
    }
}

thread_local! {
    static STATE: RefCell<EngineCell> = RefCell::new(EngineCell::default());
}

fn with_state<R>(f: impl FnOnce(&mut EngineCell) -> R) -> R {
    STATE.with(|cell| f(&mut cell.borrow_mut()))
}

#[allow(unsafe_code)]
unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 || len > usize::try_from(isize::MAX).unwrap_or(0) {
        return &[];
    }
    // SAFETY: Caller passes a valid pointer & length (`<= isize::MAX`) allocated via `solvmate_alloc`.
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

#[allow(unsafe_code)]
unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> &'a str {
    // SAFETY: Caller passes a valid pointer & length allocated via `solvmate_alloc`.
    let bytes = unsafe { slice_from_raw(ptr, len) };
    std::str::from_utf8(bytes).unwrap_or("")
}

// --- Core Memory & Output ABI ---

/// Returns a pointer to the static UTF-8 version string in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_version_ptr() -> *const u8 {
    solvmate_chem::version().as_ptr()
}

/// Returns the byte length of the static UTF-8 version string.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_version_len() -> usize {
    solvmate_chem::version().len()
}

/// Allocates `len` bytes in WASM linear memory for JS -> Rust data transfer.
///
/// Returns null if `len == 0` or allocation fails.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 1) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `layout` has non-zero size and valid alignment (1).
    unsafe { alloc(layout) }
}

/// Frees a buffer previously allocated by [`solvmate_alloc`].
///
/// # Safety
///
/// `ptr` must either be null or be the exact pointer returned by [`solvmate_alloc`]
/// with the same `len`, and must not have been freed already.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solvmate_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 1) {
        // SAFETY: Caller guarantees `(ptr, len)` came from `solvmate_alloc` and is still live.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Returns the pointer to the last UTF-8 output payload written by any ABI function.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_output_ptr() -> *const u8 {
    with_state(|s| s.output.as_ptr())
}

/// Returns the byte length of the last UTF-8 output payload.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_output_len() -> usize {
    with_state(|s| s.output.len())
}

// --- Sketcher ABI ---

/// Returns the current sketcher canvas & molecular properties as JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_state() -> usize {
    with_state(|s| {
        let out = s.engine.sketcher_json(None);
        s.store_output(out)
    })
}

/// Sets the active sketcher tool (`kind`, `param`) and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_set_tool(kind: u32, param: u32) -> usize {
    with_state(|s| {
        let out = s.engine.set_tool(kind, param);
        s.store_output(out)
    })
}

/// Sends a pointer move event `(x, y)` in world coordinates and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_pointer_move(x: f64, y: f64) -> usize {
    with_state(|s| {
        let out = s.engine.pointer_move(x, y);
        s.store_output(out)
    })
}

/// Sends a pointer down event `(x, y, shift)` and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_pointer_down(x: f64, y: f64, shift: u32) -> usize {
    with_state(|s| {
        let out = s.engine.pointer_down(x, y, shift != 0);
        s.store_output(out)
    })
}

/// Sends a pointer up event `(x, y)` and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_pointer_up(x: f64, y: f64) -> usize {
    with_state(|s| {
        let out = s.engine.pointer_up(x, y);
        s.store_output(out)
    })
}

/// Sends a key down event (`code`, `ctrl`, `shift`) and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_key_down(code: u32, ctrl: u32, shift: u32) -> usize {
    with_state(|s| {
        let out = s.engine.key_down(code, ctrl != 0, shift != 0);
        s.store_output(out)
    })
}

/// Undoes one sketcher action and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_undo() -> usize {
    with_state(|s| {
        let out = s.engine.undo();
        s.store_output(out)
    })
}

/// Redoes one sketcher action and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_redo() -> usize {
    with_state(|s| {
        let out = s.engine.redo();
        s.store_output(out)
    })
}

/// Clears the sketcher canvas (undoable) and returns updated sketcher JSON.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_clear() -> usize {
    with_state(|s| {
        let out = s.engine.clear();
        s.store_output(out)
    })
}

/// Loads a UTF-8 SMILES string into the 2D sketcher and returns updated sketcher JSON.
///
/// # Safety
///
/// `(ptr, len)` must reference a valid UTF-8 byte slice in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sketcher_load_smiles(ptr: *const u8, len: usize) -> usize {
    // SAFETY: Caller guarantees `(ptr, len)` is valid for the duration of this call.
    let smi = unsafe { str_from_raw(ptr, len) };
    with_state(|s| {
        let out = s.engine.load_smiles(smi);
        s.store_output(out)
    })
}

/// Loads a UTF-8 MDL V2000 Molfile into the 2D sketcher and returns updated sketcher JSON.
///
/// # Safety
///
/// `(ptr, len)` must reference a valid UTF-8 byte slice in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sketcher_load_molfile(ptr: *const u8, len: usize) -> usize {
    // SAFETY: Caller guarantees `(ptr, len)` is valid for the duration of this call.
    let molfile = unsafe { str_from_raw(ptr, len) };
    with_state(|s| {
        let out = s.engine.load_molfile(molfile);
        s.store_output(out)
    })
}

/// Writes the current sketcher drawing as an MDL V2000 Molfile into the output buffer.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn sketcher_export_molfile() -> usize {
    with_state(|s| {
        let out = s.engine.export_molfile();
        s.store_output(out)
    })
}

// --- Chemistry & Neural Model ABI ---

/// Writes the embedded curated solvent catalog as JSON into the output buffer.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_catalog() -> usize {
    with_state(|s| {
        let out = WebEngine::catalog_json();
        s.store_output(out)
    })
}

/// Parses newline-separated solvent entries and returns per-line validation JSON.
///
/// # Safety
///
/// `(ptr, len)` must reference a valid UTF-8 byte slice in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solvmate_parse_solvents(ptr: *const u8, len: usize) -> usize {
    // SAFETY: Caller guarantees `(ptr, len)` is valid for the duration of this call.
    let text = unsafe { str_from_raw(ptr, len) };
    with_state(|s| {
        let out = WebEngine::parse_solvents_json(text);
        s.store_output(out)
    })
}

/// Loads `SM3W` (`f16`/`f32`) neural model weights from raw bytes and returns JSON status.
///
/// # Safety
///
/// `(ptr, len)` must reference a valid byte slice in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solvmate_load_model(ptr: *const u8, len: usize) -> usize {
    // SAFETY: Caller guarantees `(ptr, len)` is valid for the duration of this call.
    let bytes = unsafe { slice_from_raw(ptr, len) };
    with_state(|s| {
        let out = s.engine.load_model(bytes);
        s.store_output(out)
    })
}

/// Runs solvent ranking with optional experimental anchors and writes JSON into the output buffer.
///
/// # Safety
///
/// All `(ptr, len)` pairs must reference valid UTF-8 byte slices in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solvmate_rank(
    solute_ptr: *const u8,
    solute_len: usize,
    solvents_ptr: *const u8,
    solvents_len: usize,
    anchors_ptr: *const u8,
    anchors_len: usize,
) -> usize {
    // SAFETY: Caller guarantees all slices are valid for the duration of this call.
    let (solute, solvents, anchors) = unsafe {
        (
            str_from_raw(solute_ptr, solute_len),
            str_from_raw(solvents_ptr, solvents_len),
            str_from_raw(anchors_ptr, anchors_len),
        )
    };
    with_state(|s| {
        let out = s.engine.rank_json(solute, solvents, anchors);
        s.store_output(out)
    })
}

/// Runs temperature-dependent solubility curves and writes JSON into the output buffer.
///
/// # Safety
///
/// All `(ptr, len)` pairs must reference valid UTF-8 byte slices in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solvmate_t_curve(
    solute_ptr: *const u8,
    solute_len: usize,
    solvents_ptr: *const u8,
    solvents_len: usize,
    anchors_ptr: *const u8,
    anchors_len: usize,
    t_start_c: i32,
    t_end_c: i32,
    t_step_c: i32,
) -> usize {
    // SAFETY: Caller guarantees all slices are valid for the duration of this call.
    let (solute, solvents, anchors) = unsafe {
        (
            str_from_raw(solute_ptr, solute_len),
            str_from_raw(solvents_ptr, solvents_len),
            str_from_raw(anchors_ptr, anchors_len),
        )
    };
    with_state(|s| {
        let out =
            s.engine
                .t_curve_json(solute, solvents, anchors, t_start_c, t_end_c, t_step_c);
        s.store_output(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use solvmate_nn::{ModelConfig, Rng, SolvmateModel, WeightDtype};

    #[test]
    fn version_abi_matches_chem_crate() {
        assert_eq!(solvmate_version_len(), solvmate_chem::version().len());
        assert!(!solvmate_version_ptr().is_null());
    }

    #[test]
    fn sketcher_benzene_load_and_descriptors() {
        let mut eng = WebEngine::new();
        // Aspirin (acetylsalicylic acid, PubChem CID 2244, BigSolDB v2.2)
        let out = eng.load_smiles("CC(=O)Oc1ccccc1C(=O)O");
        assert!(out.contains("\"ok\":true"), "got {out}");
        assert!(out.contains("\"formula\":\"C9H8O4\""), "got {out}");
        assert!(out.contains("\"heavy_atoms\":13"), "got {out}");
        assert!(out.contains("\"cmds\":["), "got {out}");

        let molfile = eng.export_molfile();
        assert!(molfile.contains("V2000"));
        assert!(molfile.contains("M  END"));
    }

    #[test]
    fn solvent_parsing_reports_mixtures_and_boiling_warnings() {
        let out = WebEngine::parse_solvents_json(
            "Ethanol\nEtOH / Wasser 1:1\nEthanol 90C\nNotARealSolventXYZ\n",
        );
        assert!(out.contains("\"is_mixture\":true"), "got {out}");
        assert!(out.contains("Above boiling point"), "got {out}");
        assert!(out.contains("\"ok\":false"), "got {out}");
    }

    #[test]
    fn model_load_rank_with_anchors_and_t_curve() {
        let mut rng = Rng::new(7);
        let model = SolvmateModel::new(
            ModelConfig {
                hidden_dim: 16,
                num_layers: 1,
                ..ModelConfig::default()
            },
            -1.0,
            1.0,
            &mut rng,
        );
        let bytes = model.to_checkpoint_bytes(WeightDtype::F16);

        let mut eng = WebEngine::new();
        let load_res = eng.load_model(&bytes);
        assert!(load_res.contains("\"ok\":true"), "got {load_res}");

        // Caffeine (PubChem CID 2519, BigSolDB v2.2)
        let rank_res = eng.rank_json(
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "Ethanol\nWater\nDMSO\nEtOH / Wasser 1:1\n",
            "Ethanol = 15 mg/mL\n",
        );
        assert!(rank_res.contains("\"ok\":true"), "got {rank_res}");
        assert!(rank_res.contains("\"anchors_used\":1"), "got {rank_res}");
        assert!(rank_res.contains("\"anchored\":true"), "got {rank_res}");
        assert!(rank_res.contains("\"formula\":\"C8H10N4O2\""), "got {rank_res}");

        let tcurve_res = eng.t_curve_json(
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "Ethanol\nWater\n",
            "",
            0,
            60,
            20,
        );
        assert!(tcurve_res.contains("\"ok\":true"), "got {tcurve_res}");
        assert!(tcurve_res.contains("\"temps_c\":[0,20,40,60]"), "got {tcurve_res}");
        assert!(tcurve_res.contains("\"in_liquid_range\":true"), "got {tcurve_res}");

        // Documented `M` molarity anchor works; extreme anchor (`400`) is cleanly rejected in errors.
        let molar_res = eng.rank_json(
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "Ethanol\nWater\n",
            "Ethanol = 0.05 M\nWater = 400\n",
        );
        assert!(molar_res.contains("\"anchors_used\":1"), "got {molar_res}");
        assert!(molar_res.contains("out of physical bounds"), "got {molar_res}");

        // Temperature bounds & overflow safety
        let sub_abs_zero = eng.t_curve_json("CCO", "Water\n", "", -300, 20, 10);
        assert!(sub_abs_zero.contains("\"ok\":false"), "got {sub_abs_zero}");
        let near_max = eng.t_curve_json("CCO", "Water\n", "", i32::MAX - 5, i32::MAX, 10);
        assert!(near_max.contains("\"ok\":true"), "got {near_max}");
    }

    #[test]
    fn json_push_f64_preserves_small_values_and_ignores_prior_dots() {
        let mut buf = String::from("{\"prev\":1.5,\"small\":");
        json::push_f64(&mut buf, 1.23e-8);
        buf.push_str(",\"int\":");
        json::push_f64(&mut buf, 100.0);
        buf.push_str(",\"negzero\":");
        json::push_f64(&mut buf, -0.0);
        buf.push_str(",\"nan\":");
        json::push_f64(&mut buf, f64::NAN);
        buf.push('}');
        assert_eq!(
            buf,
            "{\"prev\":1.5,\"small\":1.230000e-8,\"int\":100,\"negzero\":0,\"nan\":null}"
        );
    }
}

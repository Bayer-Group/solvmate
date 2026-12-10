//! Pure-safe application engine backing the Solvmate 3.0 WebAssembly bridge.
//!
//! Keeps all business logic (sketcher state, molecular descriptors, solvent parsing,
//! experimental anchor calibration, ranking, and temperature curves) 100% safe and
//! testable on native hosts via `cargo test`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use solvmate_chem::{
    BondOrder, BondStereo, Element, KELVIN_OFFSET, Molecule, SOLVENT_CATALOG, SolventSpec,
    lookup_solvent, parse_smiles, parse_solvent_entry, to_canonical_smiles,
};
use solvmate_nn::{AnchorObs, SolvmateModel};
use solvmate_sketcher::{
    Color, DrawCmd, EditorState, InputEvent, Key, RingTemplate, TextAlign, Tool, Vec2, render,
};

use crate::json::{push_f64, push_opt_f32, push_opt_f64, push_opt_str, push_str};

/// Full in-browser Solvmate 3.0 engine state (sketcher + loaded neural model).
#[derive(Debug, Default)]
pub struct WebEngine {
    pub editor: EditorState,
    pub model: Option<SolvmateModel>,
}

impl WebEngine {
    /// Creates an empty engine with default single-bond sketcher and no loaded model.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads an `SM3W` (`f16` or `f32`) checkpoint from raw bytes and returns a JSON status payload.
    pub fn load_model(&mut self, bytes: &[u8]) -> String {
        match SolvmateModel::from_checkpoint_bytes(bytes) {
            Ok(model) => {
                let cfg = model.config;
                let params = model.num_params();
                self.model = Some(model);
                format!(
                    "{{\"ok\":true,\"hidden_dim\":{},\"num_layers\":{},\"temp_head\":\"{}\",\"params\":{},\"bytes\":{}}}",
                    cfg.hidden_dim,
                    cfg.num_layers,
                    cfg.temp_head.as_str(),
                    params,
                    bytes.len()
                )
            }
            Err(e) => error_json(&e.to_string()),
        }
    }

    /// Selects a sketcher tool from compact integer codes and returns updated sketcher JSON.
    pub fn set_tool(&mut self, kind: u32, param: u32) -> String {
        let Some(tool) = decode_tool(kind, param) else {
            return self.sketcher_json(Some(&format!("unknown tool code ({kind}, {param})")));
        };
        self.editor.set_tool(tool);
        self.sketcher_json(None)
    }

    /// Feeds a pointer move event into the sketcher and returns updated render JSON.
    pub fn pointer_move(&mut self, x: f64, y: f64) -> String {
        self.editor
            .handle(InputEvent::PointerMove { pos: Vec2::new(x, y) });
        self.sketcher_json(None)
    }

    /// Feeds a pointer down event into the sketcher and returns updated render JSON.
    pub fn pointer_down(&mut self, x: f64, y: f64, shift: bool) -> String {
        self.editor.handle(InputEvent::PointerDown {
            pos: Vec2::new(x, y),
            shift,
        });
        self.sketcher_json(None)
    }

    /// Feeds a pointer up event into the sketcher and returns updated render JSON.
    pub fn pointer_up(&mut self, x: f64, y: f64) -> String {
        self.editor
            .handle(InputEvent::PointerUp { pos: Vec2::new(x, y) });
        self.sketcher_json(None)
    }

    /// Feeds a keyboard event into the sketcher and returns updated render JSON.
    pub fn key_down(&mut self, code: u32, ctrl: bool, shift: bool) -> String {
        let key = match code {
            1 => Key::Delete,
            2 => Key::Backspace,
            3 => Key::Escape,
            other => match char::from_u32(other) {
                Some(ch) => Key::Char(ch),
                None => return self.sketcher_json(Some("invalid key code")),
            },
        };
        self.editor.handle(InputEvent::KeyDown { key, ctrl, shift });
        self.sketcher_json(None)
    }

    /// Undoes one sketcher action.
    pub fn undo(&mut self) -> String {
        self.editor.undo();
        self.sketcher_json(None)
    }

    /// Redoes one sketcher action.
    pub fn redo(&mut self) -> String {
        self.editor.redo();
        self.sketcher_json(None)
    }

    /// Clears the sketcher canvas (undoable).
    pub fn clear(&mut self) -> String {
        self.editor.clear();
        self.sketcher_json(None)
    }

    /// Loads a SMILES string into the 2D sketcher via the pure-Rust layout engine.
    pub fn load_smiles(&mut self, smiles: &str) -> String {
        match self.editor.load_smiles(smiles.trim()) {
            Ok(()) => self.sketcher_json(None),
            Err(e) => self.sketcher_json(Some(&e)),
        }
    }

    /// Loads an MDL V2000 Molfile into the 2D sketcher.
    pub fn load_molfile(&mut self, molfile: &str) -> String {
        match self.editor.load_molfile_v2000(molfile) {
            Ok(()) => self.sketcher_json(None),
            Err(e) => self.sketcher_json(Some(&e)),
        }
    }

    /// Exports the current drawing as an MDL V2000 Molfile.
    #[must_use]
    pub fn export_molfile(&self) -> String {
        self.editor.to_molfile_v2000("Solvmate3")
    }

    /// Serializes the current sketcher canvas, molecular properties, and [`DrawCmd`] list to JSON.
    #[must_use]
    pub fn sketcher_json(&self, err: Option<&str>) -> String {
        let mol = self.editor.to_molecule();
        let smiles = if mol.num_atoms() == 0 {
            String::new()
        } else {
            to_canonical_smiles(&mol)
        };
        let formula = hill_formula(&mol);
        let mw = mol.molecular_weight();
        let (hbd, hba) = hbond_counts(&mol);
        let cmds = render(&self.editor);

        let mut out = String::with_capacity(256 + cmds.len() * 64);
        out.push_str("{\"ok\":");
        out.push_str(if err.is_none() { "true" } else { "false" });
        out.push_str(",\"error\":");
        push_opt_str(&mut out, err);
        out.push_str(",\"smiles\":");
        push_str(&mut out, &smiles);
        out.push_str(",\"formula\":");
        push_str(&mut out, &formula);
        out.push_str(",\"mw\":");
        push_f64(&mut out, mw);
        let _ = write!(
            out,
            ",\"heavy_atoms\":{},\"bonds\":{},\"hbd\":{hbd},\"hba\":{hba},\"can_undo\":{},\"can_redo\":{},\"selected\":{}",
            self.editor.atom_count(),
            self.editor.bond_count(),
            self.editor.can_undo(),
            self.editor.can_redo(),
            self.editor.selected_count(),
        );

        // Bounding box of drawn atoms (or null when empty) for view centering / fit-to-canvas.
        out.push_str(",\"bounds\":");
        let atoms = self.editor.atoms();
        if atoms.is_empty() {
            out.push_str("null");
        } else {
            let mut min_x = f64::INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for a in atoms {
                min_x = min_x.min(a.pos.x);
                min_y = min_y.min(a.pos.y);
                max_x = max_x.max(a.pos.x);
                max_y = max_y.max(a.pos.y);
            }
            out.push('[');
            push_f64(&mut out, min_x);
            out.push(',');
            push_f64(&mut out, min_y);
            out.push(',');
            push_f64(&mut out, max_x);
            out.push(',');
            push_f64(&mut out, max_y);
            out.push(']');
        }

        out.push_str(",\"cmds\":[");
        for (i, cmd) in cmds.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_draw_cmd(&mut out, cmd);
        }
        out.push_str("]}");
        out
    }

    /// Returns the embedded curated solvent catalog as JSON for frontend autocomplete/reference.
    #[must_use]
    pub fn catalog_json() -> String {
        let mut out = String::with_capacity(SOLVENT_CATALOG.len() * 80);
        out.push('[');
        for (i, info) in SOLVENT_CATALOG.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_str(&mut out, info.name);
            out.push_str(",\"smiles\":");
            push_str(&mut out, info.smiles);
            out.push_str(",\"mp_c\":");
            push_opt_f32(&mut out, info.mp_c);
            out.push_str(",\"bp_c\":");
            push_opt_f32(&mut out, info.bp_c);
            out.push_str(",\"aliases\":[");
            for (j, alias) in info.aliases.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                push_str(&mut out, alias);
            }
            out.push_str("]}");
        }
        out.push(']');
        out
    }

    /// Parses a newline-separated list of solvent entries and returns per-line validation badges.
    #[must_use]
    pub fn parse_solvents_json(raw_lines: &str) -> String {
        let mut out = String::with_capacity(256);
        out.push('[');
        let mut first = true;
        for (idx, line) in raw_lines.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            match parse_solvent_entry(trimmed) {
                Ok(spec) => {
                    let (mp_c, bp_c) = spec_phase_bounds(&spec);
                    let warning = liquid_range_warning(spec.temp_c(), mp_c, bp_c);
                    let _ = write!(out, "{{\"ok\":true,\"line\":{},\"raw\":", idx + 1);
                    push_str(&mut out, trimmed);
                    out.push_str(",\"temp_c\":");
                    push_f64(&mut out, f64::from(spec.temp_c()));
                    let _ = write!(out, ",\"is_mixture\":{}", spec.is_mixture());
                    out.push_str(",\"mp_c\":");
                    push_opt_f32(&mut out, mp_c);
                    out.push_str(",\"bp_c\":");
                    push_opt_f32(&mut out, bp_c);
                    out.push_str(",\"liquid_warning\":");
                    push_opt_str(&mut out, warning.as_deref());
                    out.push_str(",\"components\":");
                    push_components_json(&mut out, &spec);
                    out.push('}');
                }
                Err(e) => {
                    let _ = write!(out, "{{\"ok\":false,\"line\":{},\"raw\":", idx + 1);
                    push_str(&mut out, trimmed);
                    out.push_str(",\"error\":");
                    push_str(&mut out, &e.reason);
                    out.push('}');
                }
            }
        }
        out.push(']');
        out
    }

    /// Ranks candidate solvents (newline-separated) for a solute SMILES, with optional
    /// experimental anchors (`<solvent>=<value> [logS|mg/mL|g/L|mol/L]`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn rank_json(&self, solute_smiles: &str, solvents_text: &str, anchors_text: &str) -> String {
        let Some(model) = &self.model else {
            return error_json("Model weights not loaded yet.");
        };

        let trimmed_solute = solute_smiles.trim();
        if trimmed_solute.is_empty() {
            return error_json("Please draw a molecule or enter a solute SMILES first.");
        }
        let solu_mol = match parse_smiles(trimmed_solute) {
            Ok(m) => m,
            Err(e) => return error_json(&format!("Invalid solute SMILES: {e}")),
        };
        let can_solute = to_canonical_smiles(&solu_mol);
        let mw = solu_mol.molecular_weight();
        let formula = hill_formula(&solu_mol);
        let (hbd, hba) = hbond_counts(&solu_mol);

        let (mut specs, mut line_errors) = parse_solvent_lines(solvents_text);
        if specs.is_empty() {
            return error_json("No valid solvents found. Enter at least one solvent name or SMILES.");
        }

        let (anchors, anchor_errors) = parse_anchor_lines(anchors_text, mw, &mut specs);
        line_errors.extend(anchor_errors);
        let anchored_indices: Vec<usize> = anchors.iter().map(|a| a.idx).collect();

        let ranked = match model.rank_solvents(&can_solute, &specs, &anchors) {
            Ok(r) => r,
            Err(e) => return error_json(&e),
        };

        // Keep original indices so we can look up metadata, then sort descending by predicted log S.
        let mut indexed: Vec<(usize, _)> = ranked.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.log_s.total_cmp(&a.1.log_s));

        let mut out = String::with_capacity(512 + indexed.len() * 180);
        out.push_str("{\"ok\":true,\"solute\":{\"smiles\":");
        push_str(&mut out, &can_solute);
        out.push_str(",\"formula\":");
        push_str(&mut out, &formula);
        out.push_str(",\"mw\":");
        push_f64(&mut out, mw);
        let _ = write!(
            out,
            ",\"hbd\":{hbd},\"hba\":{hba}}},\"anchors_used\":{},\"results\":[",
            anchors.len()
        );

        for (pos, (orig_idx, row)) in indexed.iter().enumerate() {
            if pos > 0 {
                out.push(',');
            }
            let spec = &specs[*orig_idx];
            let (mp_c, bp_c) = spec_phase_bounds(spec);
            let temp_c = f64::from(row.temp_k - KELVIN_OFFSET);
            #[allow(clippy::cast_possible_truncation)]
            let warning = liquid_range_warning(temp_c as f32, mp_c, bp_c);
            let mol_l = 10.0_f64.powf(row.log_s);
            let mg_ml = mol_l * mw;
            let anchored = anchored_indices.contains(orig_idx);

            let _ = write!(out, "{{\"rank\":{},\"raw\":", pos + 1);
            push_str(&mut out, &row.raw_input);
            out.push_str(",\"temp_c\":");
            push_f64(&mut out, temp_c);
            out.push_str(",\"log_s\":");
            push_f64(&mut out, row.log_s);
            out.push_str(",\"abs_log_s\":");
            push_f64(&mut out, row.abs_log_s);
            out.push_str(",\"mol_l\":");
            push_f64(&mut out, mol_l);
            out.push_str(",\"mg_ml\":");
            push_f64(&mut out, mg_ml);
            out.push_str(",\"dh_sol_kj\":");
            push_opt_f64(&mut out, row.dh_sol_kj);
            let _ = write!(
                out,
                ",\"is_mixture\":{},\"anchored\":{anchored},\"mp_c\":",
                spec.is_mixture()
            );
            push_opt_f32(&mut out, mp_c);
            out.push_str(",\"bp_c\":");
            push_opt_f32(&mut out, bp_c);
            out.push_str(",\"liquid_warning\":");
            push_opt_str(&mut out, warning.as_deref());
            out.push_str(",\"components\":");
            push_components_json(&mut out, spec);
            out.push('}');
        }

        out.push_str("],\"errors\":");
        push_errors_json(&mut out, &line_errors);
        out.push('}');
        out
    }

    /// Computes temperature solubility curves over `[t_start_c ..= t_end_c]` stepping by `t_step_c`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn t_curve_json(
        &self,
        solute_smiles: &str,
        solvents_text: &str,
        anchors_text: &str,
        t_start_c: i32,
        t_end_c: i32,
        t_step_c: i32,
    ) -> String {
        let Some(model) = &self.model else {
            return error_json("Model weights not loaded yet.");
        };
        if t_step_c <= 0 {
            return error_json("Temperature step must be > 0 °C.");
        }
        if t_start_c <= -273 {
            return error_json("Start temperature must be above absolute zero (> -273 °C).");
        }
        if t_end_c < t_start_c {
            return error_json("End temperature must be >= start temperature.");
        }

        let trimmed_solute = solute_smiles.trim();
        if trimmed_solute.is_empty() {
            return error_json("Please draw a molecule or enter a solute SMILES first.");
        }
        let solu_mol = match parse_smiles(trimmed_solute) {
            Ok(m) => m,
            Err(e) => return error_json(&format!("Invalid solute SMILES: {e}")),
        };
        let can_solute = to_canonical_smiles(&solu_mol);
        let mw = solu_mol.molecular_weight();
        let formula = hill_formula(&solu_mol);

        let (base_specs, mut line_errors) = parse_solvent_lines(solvents_text);
        if base_specs.is_empty() {
            return error_json("No valid solvents found for temperature curve.");
        }

        let mut temps_c = Vec::new();
        let mut tc = t_start_c;
        while tc <= t_end_c && temps_c.len() < 40 {
            temps_c.push(tc);
            let Some(next_tc) = tc.checked_add(t_step_c) else {
                break;
            };
            tc = next_tc;
        }
        if temps_c.is_empty() {
            return error_json("Temperature range produced no evaluation points.");
        }

        let (anchor_specs, anchor_errors) = parse_anchor_specs(anchors_text, mw);
        line_errors.extend(anchor_errors);

        let series = match model.predict_t_curves(&can_solute, &base_specs, &temps_c, &anchor_specs) {
            Ok(s) => s,
            Err(e) => return error_json(&e),
        };

        let mut out = String::with_capacity(512 + base_specs.len() * temps_c.len() * 64);
        out.push_str("{\"ok\":true,\"solute\":{\"smiles\":");
        push_str(&mut out, &can_solute);
        out.push_str(",\"formula\":");
        push_str(&mut out, &formula);
        out.push_str(",\"mw\":");
        push_f64(&mut out, mw);
        out.push_str("},\"temps_c\":[");
        for (i, &t) in temps_c.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{t}");
        }
        out.push_str("],\"series\":[");

        for (s_idx, (base, curve)) in base_specs.iter().zip(&series).enumerate() {
            if s_idx > 0 {
                out.push(',');
            }
            let (mp_c, bp_c) = spec_phase_bounds(base);
            out.push_str("{\"raw\":");
            push_str(&mut out, &base.raw_input);
            out.push_str(",\"mp_c\":");
            push_opt_f32(&mut out, mp_c);
            out.push_str(",\"bp_c\":");
            push_opt_f32(&mut out, bp_c);
            out.push_str(",\"dh_sol_kj\":");
            push_opt_f64(&mut out, curve.dh_sol_kj);
            out.push_str(",\"points\":[");
            for (t_idx, (&t, &log_s)) in temps_c.iter().zip(&curve.log_s).enumerate() {
                if t_idx > 0 {
                    out.push(',');
                }
                let mol_l = 10.0_f64.powf(log_s);
                let mg_ml = mol_l * mw;
                #[allow(clippy::cast_precision_loss)]
                let in_liquid = liquid_range_warning(t as f32, mp_c, bp_c).is_none();
                let _ = write!(out, "{{\"temp_c\":{t},\"log_s\":");
                push_f64(&mut out, log_s);
                out.push_str(",\"mg_ml\":");
                push_f64(&mut out, mg_ml);
                let _ = write!(out, ",\"in_liquid_range\":{in_liquid}}}");
            }
            out.push_str("]}");
        }

        out.push_str("],\"errors\":");
        push_errors_json(&mut out, &line_errors);
        out.push('}');
        out
    }
}

// --- Helpers ---

fn error_json(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 32);
    out.push_str("{\"ok\":false,\"error\":");
    push_str(&mut out, msg);
    out.push('}');
    out
}

fn decode_tool(kind: u32, param: u32) -> Option<Tool> {
    match kind {
        0 => Some(Tool::Select),
        1 => match param {
            1 => Some(Tool::Bond(BondOrder::Single)),
            2 => Some(Tool::Bond(BondOrder::Double)),
            3 => Some(Tool::Bond(BondOrder::Triple)),
            _ => None,
        },
        2 => match param {
            1 => Some(Tool::StereoBond(BondStereo::Wedge)),
            2 => Some(Tool::StereoBond(BondStereo::Hash)),
            _ => None,
        },
        3 => match param {
            3 => Some(Tool::Ring(RingTemplate::Cyclopropane)),
            4 => Some(Tool::Ring(RingTemplate::Cyclobutane)),
            5 => Some(Tool::Ring(RingTemplate::Cyclopentane)),
            6 => Some(Tool::Ring(RingTemplate::Cyclohexane)),
            7 => Some(Tool::Ring(RingTemplate::Cycloheptane)),
            8 => Some(Tool::Ring(RingTemplate::Cyclooctane)),
            60 => Some(Tool::Ring(RingTemplate::Benzene)),
            _ => None,
        },
        4 => u8::try_from(param)
            .ok()
            .and_then(Element::from_atomic_number)
            .map(Tool::Atom),
        5 => Some(Tool::ChargePlus),
        6 => Some(Tool::ChargeMinus),
        7 => Some(Tool::Erase),
        _ => None,
    }
}

fn color_token(c: Color) -> &'static str {
    match c {
        Color::Bond => "bond",
        Color::AtomC => "C",
        Color::AtomN => "N",
        Color::AtomO => "O",
        Color::AtomS => "S",
        Color::AtomP => "P",
        Color::AtomHalogen => "hal",
        Color::AtomOther => "other",
        Color::Hover => "hover",
        Color::Selection => "sel",
        Color::Ghost => "ghost",
    }
}

fn align_token(a: TextAlign) -> &'static str {
    match a {
        TextAlign::Center => "center",
        TextAlign::Left => "left",
        TextAlign::Right => "right",
    }
}

#[allow(clippy::too_many_lines)]
fn push_draw_cmd(out: &mut String, cmd: &DrawCmd) {
    match cmd {
        DrawCmd::Line {
            x1,
            y1,
            x2,
            y2,
            width,
            color,
        } => {
            out.push_str("{\"t\":\"line\",\"x1\":");
            push_f64(out, *x1);
            out.push_str(",\"y1\":");
            push_f64(out, *y1);
            out.push_str(",\"x2\":");
            push_f64(out, *x2);
            out.push_str(",\"y2\":");
            push_f64(out, *y2);
            out.push_str(",\"w\":");
            push_f64(out, *width);
            out.push_str(",\"c\":");
            push_str(out, color_token(*color));
            out.push('}');
        }
        DrawCmd::Wedge {
            x1,
            y1,
            x2,
            y2,
            half_width,
            color,
        } => {
            out.push_str("{\"t\":\"wedge\",\"x1\":");
            push_f64(out, *x1);
            out.push_str(",\"y1\":");
            push_f64(out, *y1);
            out.push_str(",\"x2\":");
            push_f64(out, *x2);
            out.push_str(",\"y2\":");
            push_f64(out, *y2);
            out.push_str(",\"hw\":");
            push_f64(out, *half_width);
            out.push_str(",\"c\":");
            push_str(out, color_token(*color));
            out.push('}');
        }
        DrawCmd::HashWedge {
            x1,
            y1,
            x2,
            y2,
            half_width,
            steps,
            color,
        } => {
            out.push_str("{\"t\":\"hash\",\"x1\":");
            push_f64(out, *x1);
            out.push_str(",\"y1\":");
            push_f64(out, *y1);
            out.push_str(",\"x2\":");
            push_f64(out, *x2);
            out.push_str(",\"y2\":");
            push_f64(out, *y2);
            out.push_str(",\"hw\":");
            push_f64(out, *half_width);
            let _ = write!(out, ",\"steps\":{steps},\"c\":");
            push_str(out, color_token(*color));
            out.push('}');
        }
        DrawCmd::Circle {
            cx,
            cy,
            r,
            fill,
            stroke,
            width,
        } => {
            out.push_str("{\"t\":\"circle\",\"cx\":");
            push_f64(out, *cx);
            out.push_str(",\"cy\":");
            push_f64(out, *cy);
            out.push_str(",\"r\":");
            push_f64(out, *r);
            out.push_str(",\"fill\":");
            push_opt_str(out, fill.map(color_token));
            out.push_str(",\"stroke\":");
            push_opt_str(out, stroke.map(color_token));
            out.push_str(",\"w\":");
            push_f64(out, *width);
            out.push('}');
        }
        DrawCmd::Rect {
            x,
            y,
            w,
            h,
            fill,
            stroke,
            width,
        } => {
            out.push_str("{\"t\":\"rect\",\"x\":");
            push_f64(out, *x);
            out.push_str(",\"y\":");
            push_f64(out, *y);
            out.push_str(",\"w\":");
            push_f64(out, *w);
            out.push_str(",\"h\":");
            push_f64(out, *h);
            out.push_str(",\"fill\":");
            push_opt_str(out, fill.map(color_token));
            out.push_str(",\"stroke\":");
            push_opt_str(out, stroke.map(color_token));
            out.push_str(",\"lw\":");
            push_f64(out, *width);
            out.push('}');
        }
        DrawCmd::Text {
            x,
            y,
            text,
            size,
            align,
            color,
        } => {
            out.push_str("{\"t\":\"text\",\"x\":");
            push_f64(out, *x);
            out.push_str(",\"y\":");
            push_f64(out, *y);
            out.push_str(",\"text\":");
            push_str(out, text);
            out.push_str(",\"size\":");
            push_f64(out, *size);
            out.push_str(",\"align\":");
            push_str(out, align_token(*align));
            out.push_str(",\"c\":");
            push_str(out, color_token(*color));
            out.push('}');
        }
    }
}

/// Computes standard Hill-system molecular formula (C first, then H, then alphabetical).
fn hill_formula(mol: &Molecule) -> String {
    if mol.num_atoms() == 0 {
        return String::new();
    }
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut total_h = 0_usize;
    for a in &mol.atoms {
        if a.element == Element::H {
            total_h += 1;
        } else {
            *counts.entry(a.element.symbol()).or_insert(0) += 1;
            total_h += usize::from(a.implicit_hs);
        }
    }

    let mut formula = String::new();
    let has_c = counts.contains_key("C");
    if has_c {
        if let Some(c_cnt) = counts.remove("C") {
            push_elem_count(&mut formula, "C", c_cnt);
        }
        if total_h > 0 {
            push_elem_count(&mut formula, "H", total_h);
        }
    } else if total_h > 0 {
        *counts.entry("H").or_insert(0) += total_h;
    }
    for (sym, cnt) in counts {
        push_elem_count(&mut formula, sym, cnt);
    }
    formula
}

fn push_elem_count(out: &mut String, sym: &str, cnt: usize) {
    out.push_str(sym);
    if cnt > 1 {
        let _ = write!(out, "{cnt}");
    }
}

fn hbond_counts(mol: &Molecule) -> (usize, usize) {
    let mut hbd = 0_usize;
    let mut hba = 0_usize;
    for a in &mol.atoms {
        if a.is_hbond_donor {
            hbd += 1;
        }
        if a.is_hbond_acceptor {
            hba += 1;
        }
    }
    (hbd, hba)
}

fn spec_phase_bounds(spec: &SolventSpec) -> (Option<f32>, Option<f32>) {
    if spec.components.len() == 1
        && let Some(info) = lookup_solvent(&spec.components[0].name)
            .or_else(|| lookup_solvent(&spec.components[0].smiles))
    {
        return (info.mp_c, info.bp_c);
    }
    (None, None)
}

fn liquid_range_warning(temp_c: f32, mp_c: Option<f32>, bp_c: Option<f32>) -> Option<String> {
    if let Some(mp) = mp_c
        && temp_c < mp
    {
        return Some(format!("Below freezing point ({mp:.1} °C)"));
    }
    if let Some(bp) = bp_c
        && temp_c > bp
    {
        return Some(format!("Above boiling point ({bp:.1} °C)"));
    }
    None
}

fn push_components_json(out: &mut String, spec: &SolventSpec) {
    out.push('[');
    for (i, comp) in spec.components.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let info = lookup_solvent(&comp.name).or_else(|| lookup_solvent(&comp.smiles));
        out.push_str("{\"name\":");
        push_str(out, &comp.name);
        out.push_str(",\"smiles\":");
        push_str(out, &comp.smiles);
        out.push_str(",\"fraction\":");
        push_f64(out, f64::from(comp.fraction));
        out.push_str(",\"mp_c\":");
        push_opt_f32(out, info.and_then(|x| x.mp_c));
        out.push_str(",\"bp_c\":");
        push_opt_f32(out, info.and_then(|x| x.bp_c));
        out.push('}');
    }
    out.push(']');
}

type LineError = (usize, String, String);

fn parse_solvent_lines(text: &str) -> (Vec<SolventSpec>, Vec<LineError>) {
    let mut specs = Vec::new();
    let mut errors = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match parse_solvent_entry(trimmed) {
            Ok(spec) => specs.push(spec),
            Err(e) => errors.push((idx + 1, trimmed.to_string(), e.reason)),
        }
    }
    (specs, errors)
}

fn parse_anchor_specs(text: &str, mw: f64) -> (Vec<(SolventSpec, f64)>, Vec<LineError>) {
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((solv_str, val_str)) = trimmed.rsplit_once('=') else {
            errors.push((
                idx + 1,
                trimmed.to_string(),
                "Anchor must use '<solvent> = <value> [logS|mg/mL|g/L|mol/L]'".to_string(),
            ));
            continue;
        };
        let target_spec = match parse_solvent_entry(solv_str.trim()) {
            Ok(s) => s,
            Err(e) => {
                errors.push((
                    idx + 1,
                    trimmed.to_string(),
                    format!("Anchor solvent: {}", e.reason),
                ));
                continue;
            }
        };
        let log_s = match parse_anchor_value(val_str.trim(), mw) {
            Ok(v) => v,
            Err(reason) => {
                errors.push((idx + 1, trimmed.to_string(), reason));
                continue;
            }
        };
        out.push((target_spec, log_s));
    }
    (out, errors)
}

/// Parses optional experimental anchor lines of the form:
/// - `Ethanol = -1.2` (log10 mol/L)
/// - `Ethanol = 15 mg/mL` or `15 g/L` (converted via `mw`)
/// - `Ethanol = 0.05 mol/L` (or `M`)
fn parse_anchor_lines(
    text: &str,
    mw: f64,
    specs: &mut Vec<SolventSpec>,
) -> (Vec<AnchorObs>, Vec<LineError>) {
    let (parsed, errors) = parse_anchor_specs(text, mw);
    let mut anchors = Vec::with_capacity(parsed.len());
    for (target_spec, log_s) in parsed {
        let target_idx = specs
            .iter()
            .position(|s| {
                s.components == target_spec.components
                    && (s.temp_k - target_spec.temp_k).abs() < 0.5
            })
            .unwrap_or_else(|| {
                let next = specs.len();
                specs.push(target_spec);
                next
            });
        anchors.push(AnchorObs {
            idx: target_idx,
            log_s,
            weight: 100.0,
        });
    }
    (anchors, errors)
}

fn parse_anchor_value(raw: &str, mw: f64) -> Result<f64, String> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let (num_str, unit) = if let Some(s) = lower.strip_suffix("mg/ml") {
        (s.trim(), "mg/ml")
    } else if let Some(s) = lower.strip_suffix("g/l") {
        (s.trim(), "g/l")
    } else if let Some(s) = lower.strip_suffix("mol/l") {
        (s.trim(), "mol/l")
    } else if let Some(s) = lower.strip_suffix("logs") {
        (s.trim(), "logs")
    } else if let Some(s) = lower.strip_suffix("log s") {
        (s.trim(), "logs")
    } else if let Some(s) = trimmed.strip_suffix('M') {
        (s.trim(), "mol/l")
    } else {
        (lower.as_str(), "logs")
    };

    let val: f64 = num_str
        .parse()
        .map_err(|_| format!("Invalid anchor number '{raw}'"))?;
    if !val.is_finite() {
        return Err(format!("Non-finite anchor value '{raw}'"));
    }

    let log_s = match unit {
        "mg/ml" | "g/l" => {
            if val <= 0.0 || mw <= 0.0 {
                return Err("Concentration anchor must be > 0".to_string());
            }
            (val / mw).log10()
        }
        "mol/l" => {
            if val <= 0.0 {
                return Err("Molarity anchor must be > 0".to_string());
            }
            val.log10()
        }
        _ => val,
    };
    if !log_s.is_finite() || !(-30.0..=30.0).contains(&log_s) {
        return Err(format!(
            "Anchor log S ({log_s:.2}) is out of physical bounds [-30, 30]"
        ));
    }
    Ok(log_s)
}

fn push_errors_json(out: &mut String, errors: &[LineError]) {
    out.push('[');
    for (i, (line, raw, msg)) in errors.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"line\":{line},\"raw\":");
        push_str(out, raw);
        out.push_str(",\"error\":");
        push_str(out, msg);
        out.push('}');
    }
    out.push(']');
}

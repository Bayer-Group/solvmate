//! Pure-Rust skeletal 2D renderer producing platform-agnostic [`DrawCmd`] primitives.
//!
//! Enforces skeletal 2D rendering rules **R21–R24**:
//! - Implicit carbons on neutral degree >= 2 non-collinear vertices
//! - Left/right implicit hydrogen orientation (`HO` vs `OH`, `H2N` vs `NH2`)
//! - Inward-offset, shortened ring double bonds
//! - Solid wedges, dashed hashes, hover highlights, selection box, and ghost previews

use solvmate_chem::{BondOrder, BondStereo, Element, Molecule};

use crate::editor::{EditorState, HoverTarget};
use crate::geometry::Vec2;

/// Semantic color token mapped to concrete CSS/hex colors by the thin frontend renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    Bond,
    AtomC,
    AtomN,
    AtomO,
    AtomS,
    AtomP,
    AtomHalogen,
    AtomOther,
    Hover,
    Selection,
    Ghost,
}

/// Horizontal text alignment hint for [`DrawCmd::Text`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextAlign {
    Center,
    Left,
    Right,
}

/// Platform-agnostic 2D drawing command executed by `Canvas2D`, SVG, or headless tests.
#[derive(Debug, Clone, PartialEq)]
pub enum DrawCmd {
    Line {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        width: f64,
        color: Color,
    },
    /// Filled triangular wedge bond from narrow apex `(x1, y1)` to wide end `(x2, y2)`.
    Wedge {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        half_width: f64,
        color: Color,
    },
    /// Hashed stereo bond (parallel bars growing from `(x1, y1)` to `(x2, y2)`).
    HashWedge {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        half_width: f64,
        steps: u8,
        color: Color,
    },
    Circle {
        cx: f64,
        cy: f64,
        r: f64,
        fill: Option<Color>,
        stroke: Option<Color>,
        width: f64,
    },
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        fill: Option<Color>,
        stroke: Option<Color>,
        width: f64,
    },
    Text {
        x: f64,
        y: f64,
        text: String,
        size: f64,
        align: TextAlign,
        color: Color,
    },
}

/// Renders the full [`EditorState`] (highlights, bonds, atom labels, ghost previews, selection box)
/// into a deterministic list of [`DrawCmd`]s.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn render(state: &EditorState) -> Vec<DrawCmd> {
    let mut cmds = Vec::new();
    let mol = state.to_molecule();
    let atoms = state.atoms();
    let bonds = state.bonds();

    // 1. Selection & hover halos (drawn underneath bonds/labels)
    for (idx, atom) in atoms.iter().enumerate() {
        if state.is_atom_selected(idx) {
            cmds.push(DrawCmd::Circle {
                cx: atom.pos.x,
                cy: atom.pos.y,
                r: 13.0,
                fill: Some(Color::Selection),
                stroke: None,
                width: 0.0,
            });
        }
    }
    match state.hover() {
        HoverTarget::Atom(idx) if idx < atoms.len() => {
            let p = atoms[idx].pos;
            cmds.push(DrawCmd::Circle {
                cx: p.x,
                cy: p.y,
                r: 12.0,
                fill: Some(Color::Hover),
                stroke: None,
                width: 0.0,
            });
        }
        HoverTarget::Bond(b_idx) if b_idx < bonds.len() => {
            let b = bonds[b_idx];
            let pu = atoms[b.u].pos;
            let pv = atoms[b.v].pos;
            cmds.push(DrawCmd::Line {
                x1: pu.x,
                y1: pu.y,
                x2: pv.x,
                y2: pv.y,
                width: 8.0,
                color: Color::Hover,
            });
        }
        _ => {}
    }

    // Precompute which atoms show visible text labels (for bond-endpoint trimming, R21)
    let visible_labels: Vec<Option<(String, TextAlign)>> = (0..atoms.len())
        .map(|i| compute_atom_label(state, &mol, i))
        .collect();

    // Precompute ring centroids for inward ring double-bond placement (R23)
    let ring_centroids = compute_bond_ring_centroids(&mol, atoms);

    // 2. Draw bonds
    for (b_idx, bond) in bonds.iter().enumerate() {
        let pu = atoms[bond.u].pos;
        let pv = atoms[bond.v].pos;
        let dir = pv.sub(pu).normalized();
        let len = pu.dist(pv);
        if len < 1e-3 {
            continue;
        }

        let trim_u = if visible_labels[bond.u].is_some() { 10.5 } else { 0.0 };
        let trim_v = if visible_labels[bond.v].is_some() { 10.5 } else { 0.0 };
        if trim_u + trim_v >= len - 2.0 {
            continue;
        }
        let p1 = pu.add(dir.scale(trim_u));
        let p2 = pv.sub(dir.scale(trim_v));

        match bond.stereo {
            BondStereo::Wedge if bond.order == BondOrder::Single => {
                cmds.push(DrawCmd::Wedge {
                    x1: p1.x,
                    y1: p1.y,
                    x2: p2.x,
                    y2: p2.y,
                    half_width: 4.5,
                    color: Color::Bond,
                });
                continue;
            }
            BondStereo::Hash if bond.order == BondOrder::Single => {
                cmds.push(DrawCmd::HashWedge {
                    x1: p1.x,
                    y1: p1.y,
                    x2: p2.x,
                    y2: p2.y,
                    half_width: 4.5,
                    steps: 6,
                    color: Color::Bond,
                });
                continue;
            }
            _ => {}
        }

        let perp = dir.perp();
        match bond.order {
            BondOrder::Single => {
                cmds.push(DrawCmd::Line {
                    x1: p1.x,
                    y1: p1.y,
                    x2: p2.x,
                    y2: p2.y,
                    width: 2.0,
                    color: Color::Bond,
                });
            }
            BondOrder::Double | BondOrder::Aromatic => {
                if let Some(centroid) = ring_centroids[b_idx] {
                    // R23: Ring double bond -> primary on axis, secondary offset inward & shortened
                    cmds.push(DrawCmd::Line {
                        x1: p1.x,
                        y1: p1.y,
                        x2: p2.x,
                        y2: p2.y,
                        width: 2.0,
                        color: Color::Bond,
                    });
                    let mid = pu.add(pv).scale(0.5);
                    let to_center = centroid.sub(mid);
                    let sign = if to_center.dot(perp) >= 0.0 { 1.0 } else { -1.0 };
                    let off = perp.scale(sign * 5.0);
                    let trimmed_len = p1.dist(p2);
                    let inset = (len * 0.14).max(3.0).min((trimmed_len * 0.25).max(0.0));
                    let q1 = p1.add(dir.scale(inset)).add(off);
                    let q2 = p2.sub(dir.scale(inset)).add(off);
                    cmds.push(DrawCmd::Line {
                        x1: q1.x,
                        y1: q1.y,
                        x2: q2.x,
                        y2: q2.y,
                        width: 1.8,
                        color: Color::Bond,
                    });
                } else {
                    // Acyclic double bond -> symmetric parallel strokes
                    let off = perp.scale(2.6);
                    for s in [-1.0_f64, 1.0] {
                        let a = p1.add(off.scale(s));
                        let b = p2.add(off.scale(s));
                        cmds.push(DrawCmd::Line {
                            x1: a.x,
                            y1: a.y,
                            x2: b.x,
                            y2: b.y,
                            width: 1.9,
                            color: Color::Bond,
                        });
                    }
                }
            }
            BondOrder::Triple | BondOrder::Quadruple => {
                let off = perp.scale(3.8);
                for s in [-1.0_f64, 0.0, 1.0] {
                    let a = p1.add(off.scale(s));
                    let b = p2.add(off.scale(s));
                    cmds.push(DrawCmd::Line {
                        x1: a.x,
                        y1: a.y,
                        x2: b.x,
                        y2: b.y,
                        width: 1.8,
                        color: Color::Bond,
                    });
                }
            }
        }
    }

    // 3. Draw visible atom labels (R21, R22)
    for (idx, label_opt) in visible_labels.iter().enumerate() {
        if let Some((text, align)) = label_opt {
            let atom = &atoms[idx];
            cmds.push(DrawCmd::Text {
                x: atom.pos.x,
                y: atom.pos.y,
                text: text.clone(),
                size: 14.0,
                align: *align,
                color: element_color(atom.element),
            });
        }
    }

    // 4. Ghost preview on hover / drag (R24)
    for (a, b) in state.ghost_segments() {
        cmds.push(DrawCmd::Line {
            x1: a.x,
            y1: a.y,
            x2: b.x,
            y2: b.y,
            width: 2.0,
            color: Color::Ghost,
        });
    }

    // 5. Box selection marquee (R18)
    if let Some((x, y, w, h)) = state.selection_box() {
        cmds.push(DrawCmd::Rect {
            x,
            y,
            w,
            h,
            fill: Some(Color::Selection),
            stroke: Some(Color::Hover),
            width: 1.0,
        });
    }

    cmds
}

/// Determines whether atom `idx` displays a skeletal text label and its left/right H alignment (R21, R22).
fn compute_atom_label(
    state: &EditorState,
    mol: &Molecule,
    idx: usize,
) -> Option<(String, TextAlign)> {
    let atom = &state.atoms()[idx];
    let deg = mol.degree(idx);
    let implicit_hs = mol.atoms.get(idx).map_or(0, |a| a.implicit_hs);

    // R21: Neutral carbon with >= 1 bond omits its label unless it is a linear allene `=C=`
    if atom.element == Element::C && atom.formal_charge == 0 && deg >= 1 {
        let is_allene = deg == 2
            && mol.adj[idx]
                .iter()
                .all(|&(_, b)| mol.bonds[b].order == BondOrder::Double);
        if !is_allene {
            return None;
        }
    }

    let sym = atom.element.symbol();
    let charge_str = format_charge(atom.formal_charge);

    // R22: Determine left vs right hydrogen placement from mean incoming bond direction
    let put_h_on_left = if deg == 1 {
        let nbr = mol.adj[idx][0].0;
        let dx = state.atoms()[nbr].pos.x - atom.pos.x;
        dx > 4.0 // neighbor is to the right -> atom points left -> render "HO" / "H2N"
    } else {
        false
    };

    let h_str = match implicit_hs {
        0 => String::new(),
        1 => "H".to_string(),
        n => format!("H{n}"),
    };

    let text = if put_h_on_left && !h_str.is_empty() {
        format!("{h_str}{sym}{charge_str}")
    } else {
        format!("{sym}{h_str}{charge_str}")
    };

    let align = if deg == 1 && !h_str.is_empty() {
        if put_h_on_left {
            TextAlign::Right
        } else {
            TextAlign::Left
        }
    } else {
        TextAlign::Center
    };

    Some((text, align))
}

fn format_charge(chg: i8) -> String {
    match chg {
        0 => String::new(),
        1 => "+".to_string(),
        -1 => "-".to_string(),
        n if n > 1 => format!("{n}+"),
        n => format!("{}-", n.unsigned_abs()),
    }
}

const fn element_color(el: Element) -> Color {
    match el {
        Element::C => Color::AtomC,
        Element::N => Color::AtomN,
        Element::O => Color::AtomO,
        Element::S => Color::AtomS,
        Element::P => Color::AtomP,
        Element::F | Element::CL | Element::BR | Element::I => Color::AtomHalogen,
        _ => Color::AtomOther,
    }
}

/// For each bond lying in a small ring (`3..=8`), returns the centroid of that ring (for R23).
fn compute_bond_ring_centroids(mol: &Molecule, atoms: &[crate::editor::Atom2D]) -> Vec<Option<Vec2>> {
    let n = mol.num_atoms();
    let m = mol.num_bonds();
    let mut centroids = vec![None; m];
    if n < 3 || m < 3 {
        return centroids;
    }

    let mut visited = vec![false; n];
    let mut path = Vec::with_capacity(8);
    let mut rings = Vec::new();
    for start in 0..n {
        if !mol.atoms[start].is_in_ring {
            continue;
        }
        visited[start] = true;
        path.clear();
        path.push(start);
        dfs_render_rings(mol, start, start, &mut visited, &mut path, &mut rings);
        visited[start] = false;
    }
    rings.sort_by_key(Vec::len);

    for ring in rings {
        #[allow(clippy::cast_precision_loss)]
        let inv = 1.0 / (ring.len() as f64);
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        for &a in &ring {
            cx += atoms[a].pos.x;
            cy += atoms[a].pos.y;
        }
        let c = Vec2::new(cx * inv, cy * inv);
        for i in 0..ring.len() {
            if let Some(b_idx) = mol.find_bond(ring[i], ring[(i + 1) % ring.len()])
                && centroids[b_idx].is_none()
            {
                centroids[b_idx] = Some(c);
            }
        }
    }
    centroids
}

fn dfs_render_rings(
    mol: &Molecule,
    start: usize,
    curr: usize,
    visited: &mut [bool],
    path: &mut Vec<usize>,
    rings: &mut Vec<Vec<usize>>,
) {
    let depth = path.len();
    for &(next, b_idx) in &mol.adj[curr] {
        if !mol.bonds[b_idx].is_in_ring {
            continue;
        }
        if next == start && (3..=8).contains(&depth) {
            if path.len() >= 2 && path[1] < *path.last().unwrap_or(&0) {
                rings.push(path.clone());
            }
        } else if next > start && !visited[next] && depth < 8 {
            visited[next] = true;
            path.push(next);
            dfs_render_rings(mol, start, next, visited, path, rings);
            path.pop();
            visited[next] = false;
        }
    }
}

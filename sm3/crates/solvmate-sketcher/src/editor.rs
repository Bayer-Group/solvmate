//! Headless 2D small-molecule editor state machine implementing specification rules **R1–R27**.

use std::f64::consts::PI;

use solvmate_chem::{
    Atom, Bond, BondOrder, BondStereo, Chirality, Element, Hybridization, Molecule, kekulize,
    parse_molfile_v2000, parse_smiles, perceive, to_canonical_smiles, to_molfile_v2000,
};

use crate::geometry::{
    ATOM_HIT_RADIUS, BOND_HIT_RADIUS, BOND_LEN, SNAP_RADIUS, Vec2, chiral_sign_from_2d,
    choose_fusion_side, point_to_segment_dist, regular_polygon_centered,
    regular_polygon_from_edge, regular_polygon_from_vertex, smart_sprout_angle,
    snapped_bond_endpoint,
};
use crate::layout::generate_2d_coords;

const MAX_UNDO_HISTORY: usize = 100;
const DRAG_CLICK_THRESHOLD: f64 = 5.0;

/// Supported ring templates (rule **R10**).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RingTemplate {
    Cyclopropane,
    Cyclobutane,
    Cyclopentane,
    Cyclohexane,
    Benzene,
    Cycloheptane,
    Cyclooctane,
}

impl RingTemplate {
    /// Number of ring vertices.
    #[must_use]
    pub const fn sides(self) -> usize {
        match self {
            Self::Cyclopropane => 3,
            Self::Cyclobutane => 4,
            Self::Cyclopentane => 5,
            Self::Cyclohexane | Self::Benzene => 6,
            Self::Cycloheptane => 7,
            Self::Cyclooctane => 8,
        }
    }

    /// Returns true if this template is Kekulé benzene (alternating double bonds).
    #[must_use]
    pub const fn is_benzene(self) -> bool {
        matches!(self, Self::Benzene)
    }
}

/// Active editing tool in [`EditorState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tool {
    Select,
    Bond(BondOrder),
    StereoBond(BondStereo),
    Ring(RingTemplate),
    Atom(Element),
    ChargePlus,
    ChargeMinus,
    Erase,
}

impl Default for Tool {
    fn default() -> Self {
        Self::Bond(BondOrder::Single)
    }
}

/// Keyboard input key abstraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    Char(char),
    Delete,
    Backspace,
    Escape,
}

/// Platform-agnostic pointer / keyboard event fed into [`EditorState::handle`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InputEvent {
    PointerMove { pos: Vec2 },
    PointerDown { pos: Vec2, shift: bool },
    PointerUp { pos: Vec2 },
    KeyDown { key: Key, ctrl: bool, shift: bool },
}

/// Element currently under the mouse pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HoverTarget {
    #[default]
    None,
    Atom(usize),
    Bond(usize),
}

/// 2D atom stored on the sketcher canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atom2D {
    pub pos: Vec2,
    pub element: Element,
    pub formal_charge: i8,
}

/// 2D bond stored on the sketcher canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bond2D {
    pub u: usize,
    pub v: usize,
    pub order: BondOrder,
    pub stereo: BondStereo,
}

#[derive(Debug, Clone)]
struct Snapshot {
    atoms: Vec<Atom2D>,
    bonds: Vec<Bond2D>,
}

#[derive(Debug, Clone, Copy, Default)]
enum DragState {
    #[default]
    None,
    BondFromAtom {
        atom: usize,
        origin: Vec2,
        current: Vec2,
        moved: bool,
    },
    BondFromEmpty {
        origin: Vec2,
        current: Vec2,
        moved: bool,
    },
    MoveSelection {
        last_pos: Vec2,
        snapshot_pushed: bool,
    },
    BoxSelect {
        origin: Vec2,
        current: Vec2,
    },
}

/// Pure headless 2D small-molecule sketcher state machine.
#[derive(Debug, Clone, Default)]
pub struct EditorState {
    atoms: Vec<Atom2D>,
    bonds: Vec<Bond2D>,
    tool: Tool,
    hover: HoverTarget,
    cursor: Option<Vec2>,
    selected: Vec<bool>,
    drag: DragState,
    undo_stack: Vec<Snapshot>,
    redo_stack: Vec<Snapshot>,
}

impl EditorState {
    /// Creates an empty sketcher initialized to the Single Bond tool.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of drawn heavy atoms.
    #[must_use]
    pub const fn atom_count(&self) -> usize {
        self.atoms.len()
    }

    /// Returns the number of drawn bonds.
    #[must_use]
    pub const fn bond_count(&self) -> usize {
        self.bonds.len()
    }

    /// Read-only access to all canvas atoms.
    #[must_use]
    pub fn atoms(&self) -> &[Atom2D] {
        &self.atoms
    }

    /// Read-only access to all canvas bonds.
    #[must_use]
    pub fn bonds(&self) -> &[Bond2D] {
        &self.bonds
    }

    /// Current active tool.
    #[must_use]
    pub const fn tool(&self) -> Tool {
        self.tool
    }

    /// Switches the active tool (cancelling any active drag).
    pub fn set_tool(&mut self, tool: Tool) {
        self.tool = tool;
        self.drag = DragState::None;
    }

    /// Current hovered atom or bond.
    #[must_use]
    pub const fn hover(&self) -> HoverTarget {
        self.hover
    }

    /// Returns `true` if atom `idx` is currently selected.
    #[must_use]
    pub fn is_atom_selected(&self, idx: usize) -> bool {
        self.selected.get(idx).copied().unwrap_or(false)
    }

    /// Returns the number of currently selected atoms.
    #[must_use]
    pub fn selected_count(&self) -> usize {
        self.selected.iter().filter(|&&s| s).count()
    }

    /// Returns `true` if an undo step is available.
    #[must_use]
    pub const fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns `true` if a redo step is available.
    #[must_use]
    pub const fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Undoes the most recent mutating operation (rule **R19**).
    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(self.snapshot());
        self.restore(prev);
        true
    }

    /// Redoes the most recently undone operation (rule **R19**).
    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack.push(self.snapshot());
        self.restore(next);
        true
    }

    /// Clears the canvas as an undoable operation (rule **R20**).
    pub fn clear(&mut self) {
        if self.atoms.is_empty() && self.bonds.is_empty() {
            return;
        }
        self.push_undo();
        self.atoms.clear();
        self.bonds.clear();
        self.selected.clear();
        self.hover = HoverTarget::None;
        self.drag = DragState::None;
    }

    /// Handles a single [`InputEvent`] and returns `true` if visual state changed.
    pub fn handle(&mut self, event: InputEvent) -> bool {
        match event {
            InputEvent::PointerMove { pos } => self.on_pointer_move(pos),
            InputEvent::PointerDown { pos, shift } => self.on_pointer_down(pos, shift),
            InputEvent::PointerUp { pos } => self.on_pointer_up(pos),
            InputEvent::KeyDown { key, ctrl, shift } => self.on_key_down(key, ctrl, shift),
        }
    }

    /// Computes ghost preview line segments for hover/drag visual feedback (rule **R24**).
    #[must_use]
    pub fn ghost_segments(&self) -> Vec<(Vec2, Vec2)> {
        match self.drag {
            DragState::BondFromAtom {
                atom,
                current,
                moved: true,
                ..
            } if atom < self.atoms.len() => {
                let start = self.atoms[atom].pos;
                let end = self
                    .hit_atom_within(current, SNAP_RADIUS, Some(atom))
                    .map_or_else(|| snapped_bond_endpoint(start, current), |t| self.atoms[t].pos);
                return vec![(start, end)];
            }
            DragState::BondFromEmpty {
                origin,
                current,
                moved: true,
            } => {
                let end = self
                    .hit_atom_within(current, SNAP_RADIUS, None)
                    .map_or_else(|| snapped_bond_endpoint(origin, current), |t| self.atoms[t].pos);
                return vec![(origin, end)];
            }
            _ => {}
        }

        let Some(cursor) = self.cursor else {
            return Vec::new();
        };

        match self.tool {
            Tool::Bond(_) | Tool::StereoBond(_) => match self.hover {
                HoverTarget::Atom(a) if a < self.atoms.len() => {
                    let start = self.atoms[a].pos;
                    let ang = self.sprout_angle_for_atom(a);
                    let end = start.add(Vec2::from_angle(ang).scale(BOND_LEN));
                    vec![(start, end)]
                }
                _ => Vec::new(),
            },
            Tool::Ring(tpl) => {
                let verts = self.preview_ring_vertices(tpl, cursor);
                let mut segs = Vec::with_capacity(verts.len());
                for i in 0..verts.len() {
                    segs.push((verts[i], verts[(i + 1) % verts.len()]));
                }
                segs
            }
            _ => Vec::new(),
        }
    }

    /// Active selection marquee `(x, y, w, h)` during box-select drag (rule **R18**).
    #[must_use]
    pub fn selection_box(&self) -> Option<(f64, f64, f64, f64)> {
        if let DragState::BoxSelect { origin, current } = self.drag {
            let x = origin.x.min(current.x);
            let y = origin.y.min(current.y);
            let w = (current.x - origin.x).abs();
            let h = (current.y - origin.y).abs();
            Some((x, y, w, h))
        } else {
            None
        }
    }

    /// Converts the drawn 2D graph to a perceived `solvmate_chem::Molecule` (rule **R25**),
    /// translating 2D wedge/hash stereo bonds into `OpenSMILES` `@`/`@@` chirality.
    #[must_use]
    pub fn to_molecule(&self) -> Molecule {
        let mut mol = Molecule::new();
        for a in &self.atoms {
            let mut atom = Atom::new(a.element);
            atom.formal_charge = a.formal_charge;
            atom.coords_2d = Some([a.pos.x, a.pos.y]);
            mol.add_atom(atom);
        }
        for b in &self.bonds {
            let mut bond = Bond::new(b.u, b.v, b.order);
            bond.stereo = b.stereo;
            let _ = mol.add_bond(bond);
        }
        perceive(&mut mol);

        // Perceive tetrahedral chirality from 2D wedge/hash bonds originating at sp3 centers (R25).
        // Stored in canonical ascending neighbor atom-ID order (with implicit H = usize::MAX)
        // so `to_canonical_smiles()` is 100% invariant to bond drawing order.
        for center in 0..mol.num_atoms() {
            if mol.atoms[center].hybridization != Hybridization::Sp3 {
                continue;
            }
            let deg = mol.degree(center);
            let has_single_h = deg == 3 && mol.atoms[center].implicit_hs == 1;
            if deg != 4 && !has_single_h {
                continue;
            }
            let mut stereo_bond: Option<(usize, f64)> = None;
            for &(nbr, b_idx) in &mol.adj[center] {
                let b = &mol.bonds[b_idx];
                if b.u == center && b.order == BondOrder::Single {
                    match b.stereo {
                        BondStereo::Wedge => {
                            stereo_bond = Some((nbr, 1.0));
                            break;
                        }
                        BondStereo::Hash => {
                            stereo_bond = Some((nbr, -1.0));
                            break;
                        }
                        _ => {}
                    }
                }
            }
            if let Some((stereo_nbr, wedge_sign)) = stereo_bond {
                let other_ids: Vec<usize> = mol.adj[center]
                    .iter()
                    .filter(|&&(nbr, _)| nbr != stereo_nbr)
                    .map(|&(nbr, _)| nbr)
                    .collect();

                if deg == 4 && other_ids.len() == 3 {
                    // Viewer looks FROM `stereo_nbr` (n0) TOWARD `center`.
                    // Wedge (+1) is in front of screen -> CW iff det(o0, o1, o2) > 0.
                    let mut cw = chiral_sign_from_2d(
                        self.atoms[center].pos,
                        self.atoms[other_ids[0]].pos,
                        self.atoms[other_ids[1]].pos,
                        self.atoms[other_ids[2]].pos,
                        wedge_sign,
                    );
                    let seq = [stereo_nbr, other_ids[0], other_ids[1], other_ids[2]];
                    if is_odd_perm4(seq) {
                        cw = !cw;
                    }
                    mol.atoms[center].chirality = if cw { Chirality::Cw } else { Chirality::Ccw };
                } else if has_single_h && other_ids.len() == 2 {
                    // Viewer looks FROM implicit `H` (n0 = usize::MAX) TOWARD `center`.
                    // A wedged `stereo_nbr` (+1) pushes implicit H BEHIND the screen (-1),
                    // reversing the viewing direction relative to screen-front CW!
                    let mut cw = chiral_sign_from_2d(
                        self.atoms[center].pos,
                        self.atoms[other_ids[0]].pos,
                        self.atoms[other_ids[1]].pos,
                        self.atoms[stereo_nbr].pos,
                        -wedge_sign,
                    );
                    let seq = [usize::MAX, other_ids[0], other_ids[1], stereo_nbr];
                    if is_odd_perm4(seq) {
                        cw = !cw;
                    }
                    mol.atoms[center].chirality = if cw { Chirality::Cw } else { Chirality::Ccw };
                }
            }
        }

        mol
    }

    /// Exports the current drawing as a canonical SMILES string (rule **R25**).
    #[must_use]
    pub fn to_smiles(&self) -> String {
        let mol = self.to_molecule();
        to_canonical_smiles(&mol)
    }

    /// Exports the current drawing as an MDL Molfile V2000 string (rule **R26**).
    #[must_use]
    pub fn to_molfile_v2000(&self, title: &str) -> String {
        let mut mol = self.to_molecule();
        let scale = 1.5 / BOND_LEN;
        for (i, a) in self.atoms.iter().enumerate() {
            mol.atoms[i].coords_2d = Some([a.pos.x * scale, -a.pos.y * scale]);
        }
        to_molfile_v2000(&mol, title)
    }

    /// Replaces the canvas with a molecule parsed from an MDL Molfile V2000 string (rule **R26**),
    /// auto-scaling coordinates to [`BOND_LEN`] and centering at `(0, 0)`.
    ///
    /// # Errors
    ///
    /// Returns an error message if V2000 parsing fails.
    pub fn load_molfile_v2000(&mut self, input: &str) -> Result<(), String> {
        let mol = parse_molfile_v2000(input).map_err(|e| e.to_string())?;
        self.push_undo();

        let has_nonzero_coords = mol
            .atoms
            .iter()
            .any(|a| a.coords_2d.is_some_and(|[x, y]| x.abs() > 1e-6 || y.abs() > 1e-6));

        let coords = if has_nonzero_coords {
            let mut raw: Vec<Vec2> = mol
                .atoms
                .iter()
                .map(|a| {
                    let [x, y] = a.coords_2d.unwrap_or([0.0, 0.0]);
                    Vec2::new(x, -y) // Molfile +y up -> screen +y down
                })
                .collect();
            rescale_and_center(&mol, &mut raw);
            raw
        } else {
            generate_2d_coords(&mol)
        };

        self.load_from_molecule_and_coords(&mol, &coords);
        Ok(())
    }

    /// Replaces the canvas with a 2D-laid-out molecule parsed from SMILES (rule **R27**).
    ///
    /// # Errors
    ///
    /// Returns an error message if SMILES parsing fails.
    pub fn load_smiles(&mut self, smi: &str) -> Result<(), String> {
        let mol = parse_smiles(smi).map_err(|e| e.to_string())?;
        self.push_undo();
        let coords = generate_2d_coords(&mol);
        self.load_from_molecule_and_coords(&mol, &coords);
        Ok(())
    }

    fn load_from_molecule_and_coords(&mut self, mol: &Molecule, coords: &[Vec2]) {
        self.atoms = mol
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| Atom2D {
                pos: coords.get(i).copied().unwrap_or_default(),
                element: a.element,
                formal_charge: a.formal_charge,
            })
            .collect();
        let kekule_orders = kekulize(mol);
        self.bonds = mol
            .bonds
            .iter()
            .enumerate()
            .map(|(i, b)| Bond2D {
                u: b.u,
                v: b.v,
                order: kekule_orders.as_ref().map_or(b.order, |ko| ko[i]),
                stereo: b.stereo,
            })
            .collect();
        self.selected = vec![false; self.atoms.len()];
        self.hover = HoverTarget::None;
        self.drag = DragState::None;
    }

    // --- Event handlers ---

    fn on_pointer_move(&mut self, pos: Vec2) -> bool {
        self.cursor = Some(pos);
        self.hover = self.hit_test(pos);

        match self.drag {
            DragState::None => true,
            DragState::BondFromAtom {
                atom,
                origin,
                moved,
                ..
            } => {
                let now_moved = moved || pos.dist(origin) > DRAG_CLICK_THRESHOLD;
                self.drag = DragState::BondFromAtom {
                    atom,
                    origin,
                    current: pos,
                    moved: now_moved,
                };
                true
            }
            DragState::BondFromEmpty { origin, moved, .. } => {
                let now_moved = moved || pos.dist(origin) > DRAG_CLICK_THRESHOLD;
                self.drag = DragState::BondFromEmpty {
                    origin,
                    current: pos,
                    moved: now_moved,
                };
                true
            }
            DragState::MoveSelection {
                last_pos,
                snapshot_pushed,
            } => {
                let delta = pos.sub(last_pos);
                if delta.len() > 1e-4 {
                    if !snapshot_pushed {
                        self.push_undo();
                    }
                    for (i, atom) in self.atoms.iter_mut().enumerate() {
                        if self.selected.get(i).copied().unwrap_or(false) {
                            atom.pos = atom.pos.add(delta);
                        }
                    }
                    self.drag = DragState::MoveSelection {
                        last_pos: pos,
                        snapshot_pushed: true,
                    };
                }
                true
            }
            DragState::BoxSelect { origin, .. } => {
                self.drag = DragState::BoxSelect {
                    origin,
                    current: pos,
                };
                true
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn on_pointer_down(&mut self, pos: Vec2, shift: bool) -> bool {
        self.cursor = Some(pos);
        let target = self.hit_test(pos);
        self.hover = target;

        match self.tool {
            Tool::Select => match target {
                HoverTarget::Atom(a) => {
                    if shift {
                        self.selected[a] = !self.selected[a];
                    } else if !self.is_atom_selected(a) {
                        self.selected.fill(false);
                        self.selected[a] = true;
                    }
                    self.drag = DragState::MoveSelection {
                        last_pos: pos,
                        snapshot_pushed: false,
                    };
                    true
                }
                HoverTarget::Bond(b_idx) => {
                    let b = self.bonds[b_idx];
                    if !shift {
                        self.selected.fill(false);
                    }
                    self.selected[b.u] = true;
                    self.selected[b.v] = true;
                    self.drag = DragState::MoveSelection {
                        last_pos: pos,
                        snapshot_pushed: false,
                    };
                    true
                }
                HoverTarget::None => {
                    if !shift {
                        self.selected.fill(false);
                    }
                    self.drag = DragState::BoxSelect {
                        origin: pos,
                        current: pos,
                    };
                    true
                }
            },
            Tool::Bond(order) => match target {
                HoverTarget::Bond(b_idx) => {
                    // R7 / R8: cycle bond order on Single tool, or set explicit Double/Triple
                    self.push_undo();
                    let bond = &mut self.bonds[b_idx];
                    bond.order = if order == BondOrder::Single {
                        match bond.order {
                            BondOrder::Single => BondOrder::Double,
                            BondOrder::Double => BondOrder::Triple,
                            _ => BondOrder::Single,
                        }
                    } else {
                        order
                    };
                    bond.stereo = BondStereo::None;
                    true
                }
                HoverTarget::Atom(a) => {
                    self.drag = DragState::BondFromAtom {
                        atom: a,
                        origin: pos,
                        current: pos,
                        moved: false,
                    };
                    true
                }
                HoverTarget::None => {
                    self.drag = DragState::BondFromEmpty {
                        origin: pos,
                        current: pos,
                        moved: false,
                    };
                    true
                }
            },
            Tool::StereoBond(stereo) => match target {
                HoverTarget::Bond(b_idx) => {
                    // R8: set wedge/hash, or flip orientation u <-> v if already same stereo
                    self.push_undo();
                    let bond = &mut self.bonds[b_idx];
                    bond.order = BondOrder::Single;
                    if bond.stereo == stereo {
                        std::mem::swap(&mut bond.u, &mut bond.v);
                    } else {
                        bond.stereo = stereo;
                    }
                    true
                }
                HoverTarget::Atom(a) => {
                    self.drag = DragState::BondFromAtom {
                        atom: a,
                        origin: pos,
                        current: pos,
                        moved: false,
                    };
                    true
                }
                HoverTarget::None => {
                    self.drag = DragState::BondFromEmpty {
                        origin: pos,
                        current: pos,
                        moved: false,
                    };
                    true
                }
            },
            Tool::Ring(tpl) => {
                self.place_ring(tpl, pos);
                true
            }
            Tool::Atom(el) => {
                // R14: click existing atom -> change element; empty -> place isolated atom
                if let HoverTarget::Atom(a) = target {
                    if self.atoms[a].element == el {
                        return false;
                    }
                    self.push_undo();
                    self.atoms[a].element = el;
                } else {
                    self.push_undo();
                    self.add_atom(pos, el);
                }
                true
            }
            Tool::ChargePlus => {
                if let HoverTarget::Atom(a) = target {
                    let next = self.atoms[a].formal_charge.saturating_add(1).min(4);
                    if next == self.atoms[a].formal_charge {
                        return false;
                    }
                    self.push_undo();
                    self.atoms[a].formal_charge = next;
                    return true;
                }
                false
            }
            Tool::ChargeMinus => {
                if let HoverTarget::Atom(a) = target {
                    let next = self.atoms[a].formal_charge.saturating_sub(1).max(-4);
                    if next == self.atoms[a].formal_charge {
                        return false;
                    }
                    self.push_undo();
                    self.atoms[a].formal_charge = next;
                    return true;
                }
                false
            }
            Tool::Erase => match target {
                HoverTarget::Atom(a) => {
                    self.delete_atom(a);
                    true
                }
                HoverTarget::Bond(b) => {
                    self.delete_bond(b);
                    true
                }
                HoverTarget::None => false,
            },
        }
    }

    fn on_pointer_up(&mut self, pos: Vec2) -> bool {
        self.cursor = Some(pos);
        let drag = std::mem::take(&mut self.drag);

        match drag {
            DragState::BondFromAtom {
                atom,
                moved,
                ..
            } if atom < self.atoms.len() => {
                let (order, stereo) = self.current_bond_style();
                let start = self.atoms[atom].pos;
                self.push_undo();
                if moved {
                    // R3: connect to snapped existing atom or create new carbon at 30°-snapped end
                    if let Some(target_atom) = self.hit_atom_within(pos, SNAP_RADIUS, Some(atom)) {
                        self.add_or_update_bond(atom, target_atom, order, stereo);
                    } else {
                        let end = snapped_bond_endpoint(start, pos);
                        if let Some(existing) =
                            self.hit_atom_within(end, SNAP_RADIUS * 0.75, Some(atom))
                        {
                            self.add_or_update_bond(atom, existing, order, stereo);
                        } else {
                            let new_a = self.add_atom(end, Element::C);
                            self.add_or_update_bond(atom, new_a, order, stereo);
                        }
                    }
                } else {
                    // R4–R6 / R9: simple click on atom -> sprout at smart angle
                    let ang = self.sprout_angle_for_atom(atom);
                    let end = start.add(Vec2::from_angle(ang).scale(BOND_LEN));
                    if let Some(existing) = self.hit_atom_within(end, SNAP_RADIUS * 0.7, Some(atom)) {
                        self.add_or_update_bond(atom, existing, order, stereo);
                    } else {
                        let new_a = self.add_atom(end, Element::C);
                        self.add_or_update_bond(atom, new_a, order, stereo);
                    }
                }
                self.hover = self.hit_test(pos);
                true
            }
            DragState::BondFromEmpty {
                origin,
                moved,
                ..
            } => {
                // R2 / R3: click empty canvas -> C-C at -30°; drag -> snapped bond
                let (order, stereo) = self.current_bond_style();
                self.push_undo();
                let a = self.add_atom(origin, Element::C);
                if moved {
                    if let Some(existing) = self.hit_atom_within(pos, SNAP_RADIUS, Some(a)) {
                        self.add_or_update_bond(a, existing, order, stereo);
                    } else {
                        let end = snapped_bond_endpoint(origin, pos);
                        if let Some(existing) =
                            self.hit_atom_within(end, SNAP_RADIUS * 0.75, Some(a))
                        {
                            self.add_or_update_bond(a, existing, order, stereo);
                        } else {
                            let b = self.add_atom(end, Element::C);
                            self.add_or_update_bond(a, b, order, stereo);
                        }
                    }
                } else {
                    let end = origin.add(Vec2::from_angle(-PI / 6.0).scale(BOND_LEN));
                    let b = self.add_atom(end, Element::C);
                    self.add_or_update_bond(a, b, order, stereo);
                }
                self.hover = self.hit_test(pos);
                true
            }
            DragState::BoxSelect { origin, .. } => {
                // R18: select all atoms inside the marquee rectangle
                let min_x = origin.x.min(pos.x);
                let max_x = origin.x.max(pos.x);
                let min_y = origin.y.min(pos.y);
                let max_y = origin.y.max(pos.y);
                for (i, a) in self.atoms.iter().enumerate() {
                    if a.pos.x >= min_x && a.pos.x <= max_x && a.pos.y >= min_y && a.pos.y <= max_y
                    {
                        self.selected[i] = true;
                    }
                }
                true
            }
            DragState::MoveSelection { .. } => {
                self.hover = self.hit_test(pos);
                true
            }
            DragState::None | DragState::BondFromAtom { .. } => false,
        }
    }

    fn on_key_down(&mut self, key: Key, ctrl: bool, shift: bool) -> bool {
        // R19: Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z
        if ctrl {
            if let Key::Char(ch) = key {
                match ch.to_ascii_lowercase() {
                    'z' if shift => return self.redo(),
                    'z' => return self.undo(),
                    'y' => return self.redo(),
                    _ => {}
                }
            }
            return false;
        }

        match key {
            Key::Escape => {
                self.drag = DragState::None;
                self.selected.fill(false);
                true
            }
            // R17: Delete / Backspace removes selection or hovered item
            Key::Delete | Key::Backspace => {
                if self.selected_count() > 0 {
                    self.delete_selected_atoms();
                    return true;
                }
                match self.hover {
                    HoverTarget::Atom(a) => {
                        self.delete_atom(a);
                        true
                    }
                    HoverTarget::Bond(b) => {
                        self.delete_bond(b);
                        true
                    }
                    HoverTarget::None => false,
                }
            }
            // R15 / R16: Hover-key element & charge shortcuts
            Key::Char(ch) => {
                let HoverTarget::Atom(a) = self.hover else {
                    return false;
                };
                if a >= self.atoms.len() {
                    return false;
                }
                if ch == '+' {
                    let next = self.atoms[a].formal_charge.saturating_add(1).min(4);
                    if next == self.atoms[a].formal_charge {
                        return false;
                    }
                    self.push_undo();
                    self.atoms[a].formal_charge = next;
                    return true;
                }
                if ch == '-' {
                    let next = self.atoms[a].formal_charge.saturating_sub(1).max(-4);
                    if next == self.atoms[a].formal_charge {
                        return false;
                    }
                    self.push_undo();
                    self.atoms[a].formal_charge = next;
                    return true;
                }
                let elem = match ch.to_ascii_lowercase() {
                    'c' => Some(Element::C),
                    'n' => Some(Element::N),
                    'o' => Some(Element::O),
                    'f' => Some(Element::F),
                    'p' => Some(Element::P),
                    's' => Some(Element::S),
                    'b' => Some(Element::B),
                    'i' => Some(Element::I),
                    'l' => Some(Element::CL),
                    'r' => Some(Element::BR),
                    _ => None,
                };
                if let Some(el) = elem {
                    if self.atoms[a].element == el {
                        return false;
                    }
                    self.push_undo();
                    self.atoms[a].element = el;
                    return true;
                }
                false
            }
        }
    }

    // --- Ring placement & fusion (R10–R13) ---

    fn preview_ring_vertices(&self, tpl: RingTemplate, cursor: Vec2) -> Vec<Vec2> {
        let sides = tpl.sides();
        match self.hover {
            HoverTarget::Bond(b_idx) if b_idx < self.bonds.len() => {
                let b = self.bonds[b_idx];
                let pu = self.atoms[b.u].pos;
                let pv = self.atoms[b.v].pos;
                let others: Vec<Vec2> = self
                    .atoms
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != b.u && i != b.v)
                    .map(|(_, a)| a.pos)
                    .collect();
                let side = choose_fusion_side(pu, pv, cursor, &others);
                regular_polygon_from_edge(pu, pv, sides, side)
            }
            HoverTarget::Atom(a) if a < self.atoms.len() => {
                let ang = self.sprout_angle_for_atom(a);
                regular_polygon_from_vertex(self.atoms[a].pos, ang, sides)
            }
            _ => regular_polygon_centered(cursor, sides),
        }
    }

    fn place_ring(&mut self, tpl: RingTemplate, cursor: Vec2) {
        let verts = self.preview_ring_vertices(tpl, cursor);
        let n = verts.len();
        self.push_undo();

        let mut ring_atom_ids = Vec::with_capacity(n);
        for &vpos in &verts {
            if let Some(existing) = self.hit_atom_within(vpos, SNAP_RADIUS * 0.75, None) {
                ring_atom_ids.push(existing);
            } else {
                let id = self.add_atom(vpos, Element::C);
                ring_atom_ids.push(id);
            }
        }

        // When fusing Benzene onto a non-aromatic single bond whose endpoints have no existing
        // double bonds (e.g. cyclohexane -> tetralin, cyclopentane -> indane, acyclic C-C),
        // upgrade the fused edge `i = 0` to Double so the new 6-ring gets 3 alternating double bonds.
        if tpl.is_benzene() && n == 6 {
            let u0 = ring_atom_ids[0];
            let v0 = ring_atom_ids[1];
            if let Some(b0) = self.find_bond(u0, v0)
                && self.bonds[b0].order == BondOrder::Single
                && !self.atom_has_double_bond(u0)
                && !self.atom_has_double_bond(v0)
            {
                self.bonds[b0].order = BondOrder::Double;
            }
        }

        for i in 0..n {
            let u = ring_atom_ids[i];
            let v = ring_atom_ids[(i + 1) % n];
            if self.find_bond(u, v).is_some() {
                continue;
            }
            let order = if tpl.is_benzene()
                && i.is_multiple_of(2)
                && !self.atom_has_double_bond(u)
                && !self.atom_has_double_bond(v)
            {
                BondOrder::Double
            } else {
                BondOrder::Single
            };
            self.add_or_update_bond(u, v, order, BondStereo::None);
        }
        self.hover = self.hit_test(cursor);
    }

    // --- Graph mutation helpers ---

    const fn current_bond_style(&self) -> (BondOrder, BondStereo) {
        match self.tool {
            Tool::Bond(order) => (order, BondStereo::None),
            Tool::StereoBond(stereo) => (BondOrder::Single, stereo),
            _ => (BondOrder::Single, BondStereo::None),
        }
    }

    fn add_atom(&mut self, pos: Vec2, element: Element) -> usize {
        let id = self.atoms.len();
        self.atoms.push(Atom2D {
            pos,
            element,
            formal_charge: 0,
        });
        self.selected.push(false);
        id
    }

    fn add_or_update_bond(
        &mut self,
        u: usize,
        v: usize,
        order: BondOrder,
        stereo: BondStereo,
    ) {
        if u == v || u >= self.atoms.len() || v >= self.atoms.len() {
            return;
        }
        if let Some(b_idx) = self.find_bond(u, v) {
            self.bonds[b_idx].order = order;
            self.bonds[b_idx].stereo = stereo;
            self.bonds[b_idx].u = u;
            self.bonds[b_idx].v = v;
        } else {
            self.bonds.push(Bond2D {
                u,
                v,
                order,
                stereo,
            });
        }
    }

    fn find_bond(&self, u: usize, v: usize) -> Option<usize> {
        self.bonds
            .iter()
            .position(|b| (b.u == u && b.v == v) || (b.u == v && b.v == u))
    }

    fn atom_has_double_bond(&self, atom: usize) -> bool {
        self.bonds.iter().any(|b| {
            (b.u == atom || b.v == atom)
                && matches!(b.order, BondOrder::Double | BondOrder::Triple)
        })
    }

    fn delete_bond(&mut self, b_idx: usize) {
        if b_idx < self.bonds.len() {
            self.push_undo();
            self.bonds.remove(b_idx);
            self.hover = HoverTarget::None;
            self.drag = DragState::None;
        }
    }

    fn delete_atom(&mut self, a_idx: usize) {
        if a_idx >= self.atoms.len() {
            return;
        }
        self.push_undo();
        self.remove_atoms_mask(&vec_single_mask(self.atoms.len(), a_idx));
    }

    fn delete_selected_atoms(&mut self) {
        self.push_undo();
        let mask = self.selected.clone();
        self.remove_atoms_mask(&mask);
    }

    fn remove_atoms_mask(&mut self, remove: &[bool]) {
        let mut old_to_new = vec![None; self.atoms.len()];
        let mut new_atoms = Vec::new();
        for (old, &atom) in self.atoms.iter().enumerate() {
            if !remove.get(old).copied().unwrap_or(false) {
                old_to_new[old] = Some(new_atoms.len());
                new_atoms.push(atom);
            }
        }
        let mut new_bonds = Vec::new();
        for b in &self.bonds {
            if let (Some(nu), Some(nv)) = (old_to_new[b.u], old_to_new[b.v]) {
                new_bonds.push(Bond2D {
                    u: nu,
                    v: nv,
                    order: b.order,
                    stereo: b.stereo,
                });
            }
        }
        self.atoms = new_atoms;
        self.bonds = new_bonds;
        self.selected = vec![false; self.atoms.len()];
        self.hover = HoverTarget::None;
        self.drag = DragState::None;
    }

    fn sprout_angle_for_atom(&self, a: usize) -> f64 {
        let pa = self.atoms[a].pos;
        let angles: Vec<f64> = self
            .bonds
            .iter()
            .filter_map(|b| {
                if b.u == a {
                    Some(self.atoms[b.v].pos.sub(pa).angle())
                } else if b.v == a {
                    Some(self.atoms[b.u].pos.sub(pa).angle())
                } else {
                    None
                }
            })
            .collect();
        smart_sprout_angle(&angles)
    }

    fn hit_test(&self, pos: Vec2) -> HoverTarget {
        if let Some(a) = self.hit_atom_within(pos, ATOM_HIT_RADIUS, None) {
            return HoverTarget::Atom(a);
        }
        let mut best_bond: Option<(usize, f64)> = None;
        for (i, b) in self.bonds.iter().enumerate() {
            let d = point_to_segment_dist(pos, self.atoms[b.u].pos, self.atoms[b.v].pos);
            if d <= BOND_HIT_RADIUS && best_bond.is_none_or(|(_, bd)| d < bd) {
                best_bond = Some((i, d));
            }
        }
        best_bond.map_or(HoverTarget::None, |(idx, _)| HoverTarget::Bond(idx))
    }

    fn hit_atom_within(&self, pos: Vec2, radius: f64, exclude: Option<usize>) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (i, a) in self.atoms.iter().enumerate() {
            if exclude == Some(i) {
                continue;
            }
            let d = a.pos.dist(pos);
            if d <= radius && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best.map(|(idx, _)| idx)
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            atoms: self.atoms.clone(),
            bonds: self.bonds.clone(),
        }
    }

    fn push_undo(&mut self) {
        self.undo_stack.push(self.snapshot());
        if self.undo_stack.len() > MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn restore(&mut self, snap: Snapshot) {
        self.atoms = snap.atoms;
        self.bonds = snap.bonds;
        self.selected = vec![false; self.atoms.len()];
        self.hover = HoverTarget::None;
        self.drag = DragState::None;
    }
}

fn vec_single_mask(len: usize, idx: usize) -> Vec<bool> {
    let mut m = vec![false; len];
    if idx < len {
        m[idx] = true;
    }
    m
}

fn rescale_and_center(mol: &Molecule, coords: &mut [Vec2]) {
    if coords.is_empty() {
        return;
    }
    let mut lens: Vec<f64> = mol
        .bonds
        .iter()
        .map(|b| coords[b.u].dist(coords[b.v]))
        .filter(|&d| d > 1e-4)
        .collect();
    if !lens.is_empty() {
        lens.sort_by(f64::total_cmp);
        let median = lens[lens.len() / 2];
        let scale = BOND_LEN / median;
        for p in coords.iter_mut() {
            *p = p.scale(scale);
        }
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &p in coords.iter() {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    let cx = f64::midpoint(min_x, max_x);
    let cy = f64::midpoint(min_y, max_y);
    for p in coords.iter_mut() {
        p.x -= cx;
        p.y -= cy;
    }
}

/// Returns `true` if sorting a 4-element atom-ID list into ascending order requires an odd number of swaps.
fn is_odd_perm4(seq: [usize; 4]) -> bool {
    let mut inv = 0_usize;
    for i in 0..4 {
        for j in (i + 1)..4 {
            if seq[i] > seq[j] {
                inv += 1;
            }
        }
    }
    inv % 2 == 1
}

//! Pure-Rust 2D coordinate layout generator (`Molecule` -> 2D coordinates).
//!
//! Handles acyclic chains, branched functional groups, fused rings (naphthalene, indole,
//! carbamazepine), spiro rings, and disconnected fragments (salts).

use std::f64::consts::PI;

use solvmate_chem::{BondOrder, Molecule};

use crate::geometry::{
    BOND_LEN, Vec2, choose_fusion_side, regular_polygon_centered, regular_polygon_from_edge,
    regular_polygon_from_vertex, smart_sprout_angle,
};

/// Computes clean 2D coordinates for all atoms of `mol`, centered at `(0.0, 0.0)`.
#[must_use]
pub fn generate_2d_coords(mol: &Molecule) -> Vec<Vec2> {
    let n = mol.num_atoms();
    if n == 0 {
        return Vec::new();
    }

    let rings = find_cycle_basis_rings(mol);
    let comps = mol.connected_components();
    let mut coords = vec![Vec2::default(); n];
    let mut comp_x_offset = 0.0_f64;

    for comp in &comps {
        let comp_coords = layout_component(mol, comp, &rings);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &p in &comp_coords {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
        let mid_y = f64::midpoint(min_y, max_y);
        for (&atom_idx, &p) in comp.iter().zip(&comp_coords) {
            coords[atom_idx] = Vec2::new(p.x - min_x + comp_x_offset, p.y - mid_y);
        }
        comp_x_offset += (max_x - min_x).max(BOND_LEN) + BOND_LEN * 1.8;
    }

    // Center the whole molecule at (0, 0)
    center_coords(&mut coords);
    coords
}

fn center_coords(coords: &mut [Vec2]) {
    if coords.is_empty() {
        return;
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

#[allow(clippy::too_many_lines)]
fn layout_component(mol: &Molecule, comp: &[usize], all_rings: &[Vec<usize>]) -> Vec<Vec2> {
    let n = mol.num_atoms();
    let mut in_comp = vec![false; n];
    for &a in comp {
        in_comp[a] = true;
    }

    // Filter rings belonging to this component, sorted largest-first (up to size 8, then others)
    let mut comp_rings: Vec<&Vec<usize>> = all_rings
        .iter()
        .filter(|r| r.iter().all(|&a| in_comp[a]))
        .collect();
    comp_rings.sort_by_key(|r| std::cmp::Reverse(r.len()));

    let mut pos: Vec<Option<Vec2>> = vec![None; n];
    let mut ring_placed = vec![false; comp_rings.len()];

    // Seed placement: largest ring if any, else first atom in component
    if let Some((r_idx, first_ring)) = comp_rings.iter().enumerate().next() {
        let verts = regular_polygon_centered(Vec2::new(0.0, 0.0), first_ring.len());
        for (&a, &v) in first_ring.iter().zip(&verts) {
            pos[a] = Some(v);
        }
        ring_placed[r_idx] = true;
    } else if let Some(&first) = comp.first() {
        pos[first] = Some(Vec2::new(0.0, 0.0));
    }

    // Iteratively place fused rings, spiro rings, and unplaced BFS neighbors
    for _ in 0..(comp.len() + comp_rings.len() + 4) {
        let mut progress = false;

        // 1. Place any unplaced ring sharing an already-placed bond (fused ring)
        for (r_idx, ring) in comp_rings.iter().enumerate() {
            if ring_placed[r_idx] {
                continue;
            }
            if let Some((start_pos, u, v)) = find_placed_ring_edge(ring, &pos) {
                let pu = pos[u].unwrap_or_default();
                let pv = pos[v].unwrap_or_default();
                let existing_pts: Vec<Vec2> = pos
                    .iter()
                    .enumerate()
                    .filter(|&(idx, p)| idx != u && idx != v && p.is_some())
                    .filter_map(|(_, &p)| p)
                    .collect();
                let side = choose_fusion_side(pu, pv, pu.add(pv).scale(0.5), &existing_pts);
                let verts = regular_polygon_from_edge(pu, pv, ring.len(), side);

                // Walk ring starting at `start_pos` (u -> v -> ...)
                let k = ring.len();
                for step in 2..k {
                    let atom_idx = ring[(start_pos + step) % k];
                    if pos[atom_idx].is_none() {
                        pos[atom_idx] = Some(verts[step]);
                    }
                }
                ring_placed[r_idx] = true;
                progress = true;
            }
        }

        // 2. Place any unplaced ring sharing a single placed atom (spiro or chain-attached ring)
        for (r_idx, ring) in comp_rings.iter().enumerate() {
            if ring_placed[r_idx] {
                continue;
            }
            if let Some(anchor_pos) = ring.iter().position(|&a| pos[a].is_some()) {
                let anchor = ring[anchor_pos];
                let p_anchor = pos[anchor].unwrap_or_default();
                let placed_angles = placed_neighbor_angles(mol, anchor, &pos);
                let out_angle = smart_sprout_angle(&placed_angles);
                let verts = regular_polygon_from_vertex(p_anchor, out_angle, ring.len());
                let k = ring.len();
                for step in 1..k {
                    let atom_idx = ring[(anchor_pos + step) % k];
                    if pos[atom_idx].is_none() {
                        pos[atom_idx] = Some(verts[step]);
                    }
                }
                ring_placed[r_idx] = true;
                progress = true;
            }
        }

        // 3. Place unplaced neighbors of already-placed atoms (chains & substituents)
        let placed_atoms: Vec<usize> = comp.iter().copied().filter(|&a| pos[a].is_some()).collect();
        for u in placed_atoms {
            let unplaced_nbrs: Vec<usize> = mol.adj[u]
                .iter()
                .map(|&(v, _)| v)
                .filter(|&v| in_comp[v] && pos[v].is_none())
                .collect();
            if unplaced_nbrs.is_empty() {
                continue;
            }
            let pu = pos[u].unwrap_or_default();
            let existing_angles = placed_neighbor_angles(mol, u, &pos);
            let angles = assign_substituent_angles(mol, u, &existing_angles, &unplaced_nbrs);
            for (v, ang) in unplaced_nbrs.into_iter().zip(angles) {
                if pos[v].is_none() {
                    pos[v] = Some(pu.add(Vec2::from_angle(ang).scale(BOND_LEN)));
                    progress = true;
                }
            }
        }

        if !progress {
            break;
        }
    }

    let mut out: Vec<Vec2> = comp.iter().map(|&a| pos[a].unwrap_or_default()).collect();
    relax_overlaps(mol, comp, &mut out);
    out
}

fn find_placed_ring_edge(ring: &[usize], pos: &[Option<Vec2>]) -> Option<(usize, usize, usize)> {
    let k = ring.len();
    for i in 0..k {
        let u = ring[i];
        let v = ring[(i + 1) % k];
        if pos[u].is_some() && pos[v].is_some() {
            return Some((i, u, v));
        }
    }
    None
}

fn placed_neighbor_angles(mol: &Molecule, u: usize, pos: &[Option<Vec2>]) -> Vec<f64> {
    let Some(pu) = pos[u] else {
        return Vec::new();
    };
    mol.adj[u]
        .iter()
        .filter_map(|&(v, _)| pos[v].map(|pv| pv.sub(pu).angle()))
        .collect()
}

fn assign_substituent_angles(
    mol: &Molecule,
    u: usize,
    existing_angles: &[f64],
    unplaced_nbrs: &[usize],
) -> Vec<f64> {
    let count = unplaced_nbrs.len();
    if count == 1 {
        // Linear triple-bond continuation (e.g., R-C#N, R-C#C-R)
        let is_linear = existing_angles.len() == 1
            && mol.adj[u]
                .iter()
                .any(|&(_, b)| mol.bonds[b].order == BondOrder::Triple);
        let ang = if is_linear {
            existing_angles[0] + PI
        } else {
            smart_sprout_angle(existing_angles)
        };
        return vec![ang];
    }

    // Multiple unplaced substituents: spread symmetrically around the primary sprout direction
    let base = smart_sprout_angle(existing_angles);
    if existing_angles.is_empty() {
        #[allow(clippy::cast_precision_loss)]
        let step = (2.0 * PI) / (count as f64);
        return (0..count)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let f = i as f64;
                base + f * step
            })
            .collect();
    }
    if existing_angles.len() == 1 {
        let back = existing_angles[0] + PI;
        if count == 2 {
            return vec![back - PI / 3.0, back + PI / 3.0];
        }
        if count == 3 {
            return vec![back - PI / 2.0, back, back + PI / 2.0];
        }
    }

    // General fan around `base`
    let spread = (2.0 * PI / 3.0).min(PI);
    (0..count)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let frac = if count <= 1 {
                0.0
            } else {
                (i as f64) / ((count - 1) as f64) - 0.5
            };
            base + frac * spread
        })
        .collect()
}

/// Gentle non-bonded overlap relaxation preserving bond lengths.
fn relax_overlaps(mol: &Molecule, comp: &[usize], coords: &mut [Vec2]) {
    let k = comp.len();
    if k < 4 {
        return;
    }
    let min_dist = BOND_LEN * 0.65;
    let mut global_to_local = vec![None; mol.num_atoms()];
    for (local, &g) in comp.iter().enumerate() {
        global_to_local[g] = Some(local);
    }

    let mut disp = vec![Vec2::default(); k];
    for _ in 0..12 {
        for d in &mut disp {
            *d = Vec2::default();
        }
        let mut any_overlap = false;
        for i in 0..k {
            for j in (i + 1)..k {
                if mol.find_bond(comp[i], comp[j]).is_some() {
                    continue;
                }
                let delta = coords[j].sub(coords[i]);
                let dist = delta.len();
                if dist < min_dist {
                    any_overlap = true;
                    let push = (min_dist - dist) * 0.25;
                    let dir = if dist < 1e-4 {
                        Vec2::new(1.0, 0.3).normalized()
                    } else {
                        delta.scale(1.0 / dist)
                    };
                    disp[i] = disp[i].sub(dir.scale(push));
                    disp[j] = disp[j].add(dir.scale(push));
                }
            }
        }
        if !any_overlap {
            break;
        }
        // Soft spring back toward BOND_LEN for bonded pairs
        for bond in &mol.bonds {
            if let (Some(i), Some(j)) = (global_to_local[bond.u], global_to_local[bond.v]) {
                let delta = coords[j].sub(coords[i]);
                let dist = delta.len().max(1e-3);
                let err = (dist - BOND_LEN) * 0.15;
                let dir = delta.scale(1.0 / dist);
                disp[i] = disp[i].add(dir.scale(err));
                disp[j] = disp[j].sub(dir.scale(err));
            }
        }
        for i in 0..k {
            coords[i] = coords[i].add(disp[i]);
        }
    }
}

/// Finds a compact set of small simple rings (`3..=8`) covering all ring bonds for 2D layout.
fn find_cycle_basis_rings(mol: &Molecule) -> Vec<Vec<usize>> {
    let n = mol.num_atoms();
    let mut rings: Vec<Vec<usize>> = Vec::new();
    let mut visited = vec![false; n];
    let mut path = Vec::with_capacity(8);

    for start in 0..n {
        if !mol.atoms[start].is_in_ring {
            continue;
        }
        visited[start] = true;
        path.clear();
        path.push(start);
        dfs_layout_rings(mol, start, start, &mut visited, &mut path, &mut rings);
        visited[start] = false;
    }

    // Deduplicate chorded super-cycles: keep smallest rings first until every ring bond is covered
    rings.sort_by_key(Vec::len);
    let mut covered_bond = vec![false; mol.num_bonds()];
    let mut selected = Vec::new();
    for ring in rings {
        let mut covers_new = false;
        for i in 0..ring.len() {
            if let Some(b) = mol.find_bond(ring[i], ring[(i + 1) % ring.len()])
                && !covered_bond[b]
            {
                covers_new = true;
            }
        }
        if covers_new {
            for i in 0..ring.len() {
                if let Some(b) = mol.find_bond(ring[i], ring[(i + 1) % ring.len()]) {
                    covered_bond[b] = true;
                }
            }
            selected.push(ring);
        }
    }
    selected
}

fn dfs_layout_rings(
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
            dfs_layout_rings(mol, start, next, visited, path, rings);
            path.pop();
            visited[next] = false;
        }
    }
}

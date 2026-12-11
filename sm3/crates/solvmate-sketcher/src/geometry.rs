//! 2D geometry helpers: hit-testing, 30° angle snapping, smart sprout angles,
//! regular polygon construction, mouse-side ring fusion, and 2D stereo parity.

use std::f64::consts::{PI, TAU};

/// Default skeletal bond length in editor world coordinates.
pub const BOND_LEN: f64 = 40.0;
/// Atom click/hover hit radius in world units.
pub const ATOM_HIT_RADIUS: f64 = 14.0;
/// Bond click/hover hit radius in world units.
pub const BOND_HIT_RADIUS: f64 = 9.0;
/// Vertex merge snap radius during drag or ring fusion.
pub const SNAP_RADIUS: f64 = 15.0;

/// 2D point / vector in editor world space (screen coordinates: +x right, +y down).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    /// Creates a 2D vector `(x, y)`.
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Vector addition.
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }

    /// Vector subtraction (`self - other`).
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }

    /// Scalar multiplication.
    #[must_use]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    /// Dot product.
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    /// 2D scalar cross product (`self.x * other.y - self.y * other.x`).
    #[must_use]
    pub fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }

    /// Euclidean norm.
    #[must_use]
    pub fn len(self) -> f64 {
        self.x.hypot(self.y)
    }

    /// Euclidean distance between two points.
    #[must_use]
    pub fn dist(self, other: Self) -> f64 {
        self.sub(other).len()
    }

    /// Unit vector (or `(1, 0)` if zero-length).
    #[must_use]
    pub fn normalized(self) -> Self {
        let l = self.len();
        if l < 1e-9 {
            Self::new(1.0, 0.0)
        } else {
            Self::new(self.x / l, self.y / l)
        }
    }

    /// Perpendicular vector rotated +90° (`(-y, x)`).
    #[must_use]
    pub fn perp(self) -> Self {
        Self::new(-self.y, self.x)
    }

    /// Polar angle `atan2(y, x)` in `[-PI, PI]`.
    #[must_use]
    pub fn angle(self) -> f64 {
        self.y.atan2(self.x)
    }

    /// Unit vector from polar angle `theta`.
    #[must_use]
    pub fn from_angle(theta: f64) -> Self {
        Self::new(theta.cos(), theta.sin())
    }
}

/// Shortest distance from point `p` to line segment `a--b`.
#[must_use]
pub fn point_to_segment_dist(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = b.sub(a);
    let len_sq = ab.dot(ab);
    if len_sq < 1e-12 {
        return p.dist(a);
    }
    let t = (p.sub(a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a.add(ab.scale(t));
    p.dist(proj)
}

/// Snaps an angle to the nearest multiple of `30°` (`PI / 6`).
#[must_use]
pub fn snap_angle_30(theta: f64) -> f64 {
    let step = PI / 6.0;
    (theta / step).round() * step
}

/// Computes the snapped endpoint at distance [`BOND_LEN`] from `origin` toward `cursor`.
#[must_use]
pub fn snapped_bond_endpoint(origin: Vec2, cursor: Vec2) -> Vec2 {
    let d = cursor.sub(origin);
    if d.len() < 4.0 {
        return origin.add(Vec2::from_angle(-PI / 6.0).scale(BOND_LEN));
    }
    let snapped = snap_angle_30(d.angle());
    origin.add(Vec2::from_angle(snapped).scale(BOND_LEN))
}

/// Computes the ideal smart sprout angle (in radians) for adding a new bond to an atom
/// given the angles of its existing incident bonds (rules **R4–R6**).
#[must_use]
pub fn smart_sprout_angle(existing_angles: &[f64]) -> f64 {
    match existing_angles.len() {
        // R4: Isolated atom -> up-right 30° (-PI/6 in screen coords)
        0 => -PI / 6.0,
        // R5: Terminal atom -> 120° zig-zag continuation (preferring horizontal/upward balance)
        1 => {
            let a = existing_angles[0];
            let cand_plus = normalize_angle(a + 2.0 * PI / 3.0);
            let cand_minus = normalize_angle(a - 2.0 * PI / 3.0);
            // Prefer the candidate pointing more toward +x (classic left-to-right chain drawing),
            // breaking ties by pointing upward (-y in screen coords).
            if cand_plus.cos() > cand_minus.cos() + 1e-6 {
                cand_plus
            } else if cand_minus.cos() > cand_plus.cos() + 1e-6 {
                cand_minus
            } else if cand_plus.sin() < cand_minus.sin() {
                cand_plus
            } else {
                cand_minus
            }
        }
        // R6: Degree >= 2 -> bisect the largest angular gap between consecutive sorted angles
        _ => {
            let mut sorted: Vec<f64> = existing_angles
                .iter()
                .map(|&a| normalize_angle(a))
                .collect();
            sorted.sort_by(f64::total_cmp);

            let mut best_gap = -1.0_f64;
            let mut best_mid = 0.0_f64;
            let n = sorted.len();
            for i in 0..n {
                let a = sorted[i];
                let b = if i + 1 < n {
                    sorted[i + 1]
                } else {
                    sorted[0] + TAU
                };
                let gap = b - a;
                if gap > best_gap {
                    best_gap = gap;
                    best_mid = normalize_angle(a + 0.5 * gap);
                }
            }
            best_mid
        }
    }
}

/// Normalizes an angle to `[0, TAU)`.
#[must_use]
pub fn normalize_angle(theta: f64) -> f64 {
    theta.rem_euclid(TAU)
}

/// Generates vertices of a regular `sides`-gon centered at `center` with edge length [`BOND_LEN`]
/// (rule **R11**: pointy-top orientation for 6-rings, flat-bottom for 3/5-rings).
#[must_use]
pub fn regular_polygon_centered(center: Vec2, sides: usize) -> Vec<Vec2> {
    let n = sides.max(3);
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    let radius = BOND_LEN / (2.0 * (PI / nf).sin());
    // Pointy top (-PI/2) for 6-rings and odd rings, square upright for 4-rings.
    let start_angle = if n == 4 { -3.0 * PI / 4.0 } else { -PI / 2.0 };
    (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let theta = start_angle + TAU * (i as f64) / nf;
            center.add(Vec2::from_angle(theta).scale(radius))
        })
        .collect()
}

/// Generates vertices of a regular `sides`-gon attached at vertex `anchor` pointing outward
/// along `outward_angle` (rule **R12**: vertex `0` equals `anchor`).
#[must_use]
pub fn regular_polygon_from_vertex(anchor: Vec2, outward_angle: f64, sides: usize) -> Vec<Vec2> {
    let n = sides.max(3);
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    let radius = BOND_LEN / (2.0 * (PI / nf).sin());
    let center = anchor.add(Vec2::from_angle(outward_angle).scale(radius));
    let start_angle = outward_angle + PI; // vertex 0 sits exactly on `anchor`
    (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let theta = start_angle + TAU * (i as f64) / nf;
            center.add(Vec2::from_angle(theta).scale(radius))
        })
        .collect()
}

/// Generates vertices of a regular `sides`-gon fused onto edge `p_u -- p_v` on the side
/// determined by `side_sign` (`+1.0` = left normal `perp(p_v - p_u)`, `-1.0` = right normal).
///
/// Returned vertices are ordered `[p_u, p_v, new_2, ..., new_{n-1}]` so the fused edge is `(0, 1)`.
#[must_use]
pub fn regular_polygon_from_edge(p_u: Vec2, p_v: Vec2, sides: usize, side_sign: f64) -> Vec<Vec2> {
    let n = sides.max(3);
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    let edge = p_v.sub(p_u);
    let edge_len = edge.len().max(1.0);
    let dir = edge.scale(1.0 / edge_len);
    let normal = dir.perp().scale(if side_sign >= 0.0 { 1.0 } else { -1.0 });

    // Apothem from edge midpoint to polygon center: h = (L / 2) / tan(PI / n)
    let apothem = (0.5 * edge_len) / (PI / nf).tan();
    let mid = p_u.add(p_v).scale(0.5);
    let center = mid.add(normal.scale(apothem));

    // Walk around `center` from `p_u` -> `p_v` -> remaining vertices
    let a_u = p_u.sub(center).angle();
    let a_v = p_v.sub(center).angle();
    let mut step = a_v - a_u;
    while step <= -PI {
        step += TAU;
    }
    while step > PI {
        step -= TAU;
    }
    let radius = p_u.dist(center);

    let mut verts = Vec::with_capacity(n);
    verts.push(p_u);
    verts.push(p_v);
    for i in 2..n {
        #[allow(clippy::cast_precision_loss)]
        let theta = a_u + step * (i as f64);
        verts.push(center.add(Vec2::from_angle(theta).scale(radius)));
    }
    verts
}

/// Chooses the side (`+1.0` or `-1.0`) for fusing a ring onto edge `p_u -- p_v`:
/// - If `cursor` is noticeably off the edge axis (`> 4.0` units), follows the cursor side (**R13**).
/// - Otherwise picks the less-crowded side (larger minimum distance to `other_points`).
#[must_use]
pub fn choose_fusion_side(p_u: Vec2, p_v: Vec2, cursor: Vec2, other_points: &[Vec2]) -> f64 {
    let dir = p_v.sub(p_u).normalized();
    let normal = dir.perp();
    let signed_dist = cursor.sub(p_u).dot(normal);
    if signed_dist.abs() > 4.0 {
        return if signed_dist >= 0.0 { 1.0 } else { -1.0 };
    }

    let mid = p_u.add(p_v).scale(0.5);
    let probe_pos = mid.add(normal.scale(BOND_LEN));
    let probe_neg = mid.add(normal.scale(-BOND_LEN));

    let crowd_pos: f64 = other_points
        .iter()
        .map(|&pt| 1.0 / (pt.dist(probe_pos).max(5.0)))
        .sum();
    let crowd_neg: f64 = other_points
        .iter()
        .map(|&pt| 1.0 / (pt.dist(probe_neg).max(5.0)))
        .sum();

    if crowd_pos <= crowd_neg { 1.0 } else { -1.0 }
}

/// Computes the 2D signed orientation of three neighbors `(n1, n2, n3)` around `center`,
/// combined with a wedged (`+1`) or hashed (`-1`) fourth/reference bond, to determine
/// `OpenSMILES` clockwise vs counter-clockwise chirality (`true` = `Cw`, `false` = `Ccw`).
#[must_use]
pub fn chiral_sign_from_2d(center: Vec2, n1: Vec2, n2: Vec2, n3: Vec2, wedge_sign: f64) -> bool {
    let v1 = n1.sub(center);
    let v2 = n2.sub(center);
    let v3 = n3.sub(center);
    // 2D triangle signed area of (v1, v2, v3) in screen coordinates (+y down)
    let det = v2.sub(v1).cross(v3.sub(v1));
    (det * wedge_sign) > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_sprout_angles_follow_r4_r5_r6() {
        // R4: degree 0 -> -30°
        let a0 = smart_sprout_angle(&[]);
        assert!((a0 - (-PI / 6.0)).abs() < 1e-9);

        // R5: degree 1 along 180° (pointing left) -> 60° or -60° (pointing right)
        let a1 = smart_sprout_angle(&[PI]);
        assert!(a1.cos() > 0.4, "expected rightward 120° sprout, got {a1}");

        // R6: degree 2 at 0° and 120° -> reflex gap is 120°..360°, midpoint is 240° (4*PI/3)
        let a2 = smart_sprout_angle(&[0.0, 2.0 * PI / 3.0]);
        assert!((a2 - 4.0 * PI / 3.0).abs() < 1e-6, "got {a2}");
    }

    #[test]
    fn fused_hexagon_has_exact_bond_lengths() {
        let u = Vec2::new(0.0, 0.0);
        let v = Vec2::new(BOND_LEN, 0.0);
        let verts = regular_polygon_from_edge(u, v, 6, 1.0);
        assert_eq!(verts.len(), 6);
        for i in 0..6 {
            let d = verts[i].dist(verts[(i + 1) % 6]);
            assert!((d - BOND_LEN).abs() < 1e-6, "edge {i} len={d}");
        }
    }
}

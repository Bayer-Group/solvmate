#![forbid(unsafe_code)]

//! Zero-dependency headless 2D small-molecule sketcher for Solvmate 3.0.
//!
//! Architecture:
//! - [`geometry`]: 2D vectors, hit-testing, 30° snapping, smart sprout angles, ring fusion, 2D stereo parity
//! - [`layout`]: Pure-Rust SMILES → 2D coordinate layout generator
//! - [`editor`]: Pure headless state machine (`EditorState::handle(InputEvent)`) + V2000 & SMILES I/O
//! - [`render`]: Skeletal 2D renderer emitting platform-agnostic `Vec<DrawCmd>`

pub mod editor;
pub mod geometry;
pub mod layout;
pub mod render;

pub use editor::{Atom2D, Bond2D, EditorState, HoverTarget, InputEvent, Key, RingTemplate, Tool};
pub use geometry::{ATOM_HIT_RADIUS, BOND_HIT_RADIUS, BOND_LEN, SNAP_RADIUS, Vec2};
pub use layout::generate_2d_coords;
pub use render::{Color, DrawCmd, TextAlign, render};

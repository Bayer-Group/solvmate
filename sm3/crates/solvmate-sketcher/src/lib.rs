#![forbid(unsafe_code)]

//! Headless 2D small-molecule sketcher state machine for Solvmate 3.0.
//!
//! Decoupled from DOM/Canvas so all Ketcher-derived editing rules can be
//! verified deterministically via `cargo test` (Phase 4).

/// Minimal placeholder state for the 2D sketcher.
#[derive(Debug, Default)]
pub struct EditorState {
    atom_count: usize,
}

impl EditorState {
    /// Creates an empty sketcher canvas.
    #[must_use]
    pub const fn new() -> Self {
        Self { atom_count: 0 }
    }

    /// Returns the number of drawn heavy atoms.
    #[must_use]
    pub const fn atom_count(&self) -> usize {
        self.atom_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_empty() {
        let state = EditorState::new();
        assert_eq!(state.atom_count(), 0);
    }
}

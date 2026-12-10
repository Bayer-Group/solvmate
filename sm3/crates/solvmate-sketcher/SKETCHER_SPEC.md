# Solvmate 3.0 2D Molecule Sketcher — Behavioral Specification

This specification defines the small-molecule editing rules for `solvmate-sketcher`, derived from standard Ketcher / ChemDraw workflows and verified deterministically via headless tests in `tests/ketcher_rules.rs`.

## Coordinate & Snapping Rules
* **R1 — Standard bond length:** Default bond length is `40.0` world units; atom hit radius `14.0`, bond hit radius `9.0`.
* **R2 — Empty canvas bond click:** Clicking empty canvas with the Bond tool places a `C–C` single bond at `-30°` (up-right).
* **R3 — Drag-to-bond & angle snapping:** Dragging from empty canvas or an existing atom previews and places a bond snapped to `30°` increments; releasing within atom hit radius of an existing atom connects to it (ring closure) without self-loops or duplicate parallel bonds.

## Smart Sprout Angles
* **R4 — Degree-0 sprout:** Clicking an isolated atom sprouts a bond at `-30°` (up-right).
* **R5 — Degree-1 sprout:** Clicking a terminal atom sprouts at `±120°` from the existing bond (clean zig-zag chain continuation).
* **R6 — Degree-2+ sprout:** Clicking a degree-2 atom bisects the larger (reflex) angular gap outward; clicking a degree-≥3 atom bisects the largest angular gap between adjacent bonds.

## Bond Editing & Stereochemistry
* **R7 — Bond order cycling:** Clicking an existing bond with the Single Bond tool cycles `Single → Double → Triple → Single`.
* **R8 — Explicit bond tools:** Clicking an existing bond with Double/Triple sets that order; clicking with Wedge/Hash sets stereo (or flips wedge/hash orientation `u ↔ v` if already set).
* **R9 — Wedge/Hash sprouting:** Clicking an atom with Wedge or Hash sprouts a new stereo bond at the smart sprout angle.

## Ring Templates & Mouse-Side Ring Fusion
* **R10 — Supported ring templates:** Cyclopropane (3), Cyclobutane (4), Cyclopentane (5), Cyclohexane (6), Benzene (6, Kekulé alternating double bonds), Cycloheptane (7), Cyclooctane (8).
* **R11 — Empty canvas placement:** Places a regular $n$-gon centered at the cursor with standard vertical/pointy-top orientation.
* **R12 — Atom attachment (spiro/exocyclic):** Clicking an existing atom attaches the ring pointing outward along the atom's smart sprout angle.
* **R13 — Bond fusion (mouse-side & less-crowded default):** Hovering/clicking an existing bond fuses a regular $n$-gon onto that edge on the cursor's side of the bond (or the less-crowded side when hovering on the bond axis), merging any new vertices that land within snap distance of existing atoms.

## Atom Editing, Charges & Hover Shortcuts
* **R14 — Element tool click:** Clicking empty canvas places an isolated atom of that element; clicking an existing atom changes its element while keeping bonds and coordinates.
* **R15 — Hover-key shortcuts:** Hovering over an atom and pressing `c`, `n`, `o`, `f`, `p`, `s`, `b`, `i`, `l` (`Cl`), or `r` (`Br`) immediately changes that atom's element.
* **R16 — Formal charge editing:** Charge `+`/`-` tools (or `+`/`-` keys while hovering) adjust formal charge within `[-4, +4]`.

## Eraser, Selection, Movement & History
* **R17 — Eraser & Delete key:** Erasing an atom removes it and all incident bonds; erasing a bond removes only the bond (preserving its endpoints). Pressing `Delete`/`Backspace` deletes the hovered item or active selection.
* **R18 — Selection & Drag-Move:** Select tool supports click-select, Shift-click toggle, drag-to-move selected atoms, and empty-canvas box selection.
* **R19 — Undo / Redo:** Every mutating action pushes a snapshot; `Ctrl+Z` undoes and `Ctrl+Y` / `Ctrl+Shift+Z` redoes cleanly.
* **R20 — Clear canvas:** Clears all atoms and bonds as an undoable operation.

## Skeletal 2D Rendering (`DrawCmd`)
* **R21 — Implicit carbons:** Neutral carbon vertices with ≥ 2 non-collinear bonds omit the `"C"` text label; isolated/charged/heteroatoms display labels with implicit hydrogens.
* **R22 — Left/Right hydrogen alignment:** Terminal heteroatoms render `HO`/`H2N`/`HS` when pointing left and `OH`/`NH2`/`SH` when pointing right.
* **R23 — Inward ring double bonds:** Double bonds inside a ring offset the second stroke toward the ring centroid and shorten its ends; acyclic double bonds straddle symmetrically.
* **R24 — Ghost hover preview:** Hovering with Bond or Ring tools emits translucent preview draw commands showing exact placement before click.

## Chemistry Interop
* **R25 — Export to `Molecule` & SMILES:** Exports a perceived `solvmate_chem::Molecule` and canonical SMILES (including 2D wedge/hash → `@`/`@@` chirality).
* **R26 — Molfile V2000 import/export:** Imports ChemDraw/PubChem V2000 files (auto-scaling/centering to `BOND_LEN`) and exports V2000 with exact 2D coordinates.
* **R27 — SMILES → 2D coordinate layout:** Pasting a SMILES string lays out chains, branches, and fused/spiro ring systems cleanly onto the canvas for interactive editing.

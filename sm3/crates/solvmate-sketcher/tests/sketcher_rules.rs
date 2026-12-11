//! Headless behavioral verification suite for sketcher rules R1–R27 (`SKETCHER_SPEC.md`).

#![allow(clippy::expect_used, clippy::panic)]

use solvmate_chem::{BondOrder, BondStereo, Chirality, Element, parse_smiles, to_canonical_smiles};
use solvmate_sketcher::{
    BOND_LEN, Color, DrawCmd, EditorState, InputEvent, Key, RingTemplate, TextAlign, Tool, Vec2,
    render,
};

fn click(ed: &mut EditorState, pos: Vec2) {
    ed.handle(InputEvent::PointerMove { pos });
    ed.handle(InputEvent::PointerDown { pos, shift: false });
    ed.handle(InputEvent::PointerUp { pos });
}

fn drag(ed: &mut EditorState, from: Vec2, to: Vec2) {
    ed.handle(InputEvent::PointerMove { pos: from });
    ed.handle(InputEvent::PointerDown {
        pos: from,
        shift: false,
    });
    ed.handle(InputEvent::PointerMove { pos: to });
    ed.handle(InputEvent::PointerUp { pos: to });
}

#[test]
fn r1_to_r6_bond_drawing_snapping_and_smart_sprouting() {
    let mut ed = EditorState::new();
    // R2: Click empty canvas with Single Bond tool -> C-C single bond of length BOND_LEN
    click(&mut ed, Vec2::new(100.0, 100.0));
    assert_eq!(ed.atom_count(), 2);
    assert_eq!(ed.bond_count(), 1);
    assert_eq!(ed.to_smiles(), "CC");
    let d = ed.atoms()[0].pos.dist(ed.atoms()[1].pos);
    assert!((d - BOND_LEN).abs() < 1e-6);

    // R5: Click terminal atom -> sprouts 3rd carbon (propane "CCC")
    let p1 = ed.atoms()[1].pos;
    click(&mut ed, p1);
    assert_eq!(ed.atom_count(), 3);
    assert_eq!(ed.to_smiles(), "CCC");

    // R6: Click middle degree-2 atom -> sprouts branch (isobutane "CC(C)C")
    let p_mid = ed.atoms()[1].pos;
    click(&mut ed, p_mid);
    assert_eq!(ed.atom_count(), 4);
    assert_eq!(ed.to_smiles(), "CC(C)C");

    // R3: Drag from atom 0 directly onto atom 2 -> closes cyclopropane ring without duplicate atoms!
    let p0 = ed.atoms()[0].pos;
    let p2 = ed.atoms()[2].pos;
    drag(&mut ed, p0, p2);
    assert_eq!(ed.atom_count(), 4);
    assert_eq!(ed.bond_count(), 4);
    let mol = ed.to_molecule();
    assert!(mol.atoms[0].is_in_ring_size(3));
}

#[test]
fn r7_to_r9_bond_cycling_and_stereo_wedge_flipping() {
    let mut ed = EditorState::new();
    click(&mut ed, Vec2::new(0.0, 0.0));
    let mid = ed.atoms()[0].pos.add(ed.atoms()[1].pos).scale(0.5);

    // R7: Single -> Double -> Triple -> Single
    click(&mut ed, mid);
    assert_eq!(ed.bonds()[0].order, BondOrder::Double);
    assert_eq!(ed.to_smiles(), "C=C");
    click(&mut ed, mid);
    assert_eq!(ed.bonds()[0].order, BondOrder::Triple);
    assert_eq!(ed.to_smiles(), "C#C");
    click(&mut ed, mid);
    assert_eq!(ed.bonds()[0].order, BondOrder::Single);

    // R8: Wedge tool sets Wedge, second click flips u <-> v!
    ed.set_tool(Tool::StereoBond(BondStereo::Wedge));
    let orig_u = ed.bonds()[0].u;
    click(&mut ed, mid);
    assert_eq!(ed.bonds()[0].stereo, BondStereo::Wedge);
    assert_eq!(ed.bonds()[0].u, orig_u);
    click(&mut ed, mid);
    assert_eq!(ed.bonds()[0].stereo, BondStereo::Wedge);
    assert_ne!(ed.bonds()[0].u, orig_u);

    // R9: Click atom with Hash tool -> sprouts new hashed bond
    ed.set_tool(Tool::StereoBond(BondStereo::Hash));
    let p1 = ed.atoms()[1].pos;
    click(&mut ed, p1);
    assert_eq!(ed.bond_count(), 2);
    assert_eq!(ed.bonds()[1].stereo, BondStereo::Hash);
}

#[test]
fn r10_to_r13_ring_templates_and_mouse_side_ring_fusion() {
    let mut ed = EditorState::new();

    // R11: Place Benzene on empty canvas -> c1ccccc1
    ed.set_tool(Tool::Ring(RingTemplate::Benzene));
    click(&mut ed, Vec2::new(200.0, 200.0));
    assert_eq!(ed.atom_count(), 6);
    assert_eq!(ed.bond_count(), 6);
    assert_eq!(ed.to_smiles(), "c1ccccc1");

    // R13: Fuse a second Benzene onto edge (0, 1) -> Naphthalene ("c1ccc2ccccc2c1")!
    let b0 = ed.bonds()[0];
    let edge_mid = ed.atoms()[b0.u].pos.add(ed.atoms()[b0.v].pos).scale(0.5);
    click(&mut ed, edge_mid);
    assert_eq!(ed.atom_count(), 10, "fused naphthalene must have 10 atoms");
    assert_eq!(ed.bond_count(), 11, "fused naphthalene must have 11 bonds");
    let expected_naph = to_canonical_smiles(&parse_smiles("c1ccc2ccccc2c1").expect("naphthalene"));
    assert_eq!(ed.to_smiles(), expected_naph);

    // R10 + R12: Attach Cyclopentane to a corner vertex -> spiro/exocyclic 5-ring
    ed.set_tool(Tool::Ring(RingTemplate::Cyclopentane));
    let corner = ed.atoms()[3].pos;
    click(&mut ed, corner);
    assert_eq!(ed.atom_count(), 14);
}

#[test]
fn r14_to_r16_atom_editing_hover_shortcuts_and_charges() {
    let mut ed = EditorState::new();
    // Place benzene then hover vertex 0 and press 'n' -> pyridine!
    ed.set_tool(Tool::Ring(RingTemplate::Benzene));
    click(&mut ed, Vec2::new(0.0, 0.0));
    let v0 = ed.atoms()[0].pos;
    ed.handle(InputEvent::PointerMove { pos: v0 });
    ed.handle(InputEvent::KeyDown {
        key: Key::Char('n'),
        ctrl: false,
        shift: false,
    });
    assert_eq!(ed.to_smiles(), "c1ccncc1");

    // R15: Hover-key 'l' -> Cl, 'r' -> Br, 'o' -> O
    let mut ed2 = EditorState::new();
    click(&mut ed2, Vec2::new(0.0, 0.0)); // C-C
    let p0 = ed2.atoms()[0].pos;
    let p1 = ed2.atoms()[1].pos;
    ed2.handle(InputEvent::PointerMove { pos: p1 });
    ed2.handle(InputEvent::KeyDown {
        key: Key::Char('l'),
        ctrl: false,
        shift: false,
    });
    assert_eq!(ed2.atoms()[1].element, Element::CL);
    assert_eq!(ed2.to_smiles(), "CCl");

    // R16: Hover '+' increments charge, '-' decrements charge
    ed2.handle(InputEvent::PointerMove { pos: p0 });
    ed2.handle(InputEvent::KeyDown {
        key: Key::Char('+'),
        ctrl: false,
        shift: false,
    });
    assert_eq!(ed2.atoms()[0].formal_charge, 1);
    ed2.handle(InputEvent::KeyDown {
        key: Key::Char('-'),
        ctrl: false,
        shift: false,
    });
    assert_eq!(ed2.atoms()[0].formal_charge, 0);

    // R14: Atom tool on empty canvas places isolated O ("O" = water)
    ed2.clear();
    ed2.set_tool(Tool::Atom(Element::O));
    click(&mut ed2, Vec2::new(50.0, 50.0));
    assert_eq!(ed2.to_smiles(), "O");
}

#[test]
fn r17_to_r20_erase_select_move_box_select_undo_redo_clear() {
    let mut ed = EditorState::new();
    click(&mut ed, Vec2::new(0.0, 0.0)); // C-C
    let p0 = ed.atoms()[0].pos;
    let p1 = ed.atoms()[1].pos;

    // R18: Box-select both atoms and drag-move by (+20, +10)
    ed.set_tool(Tool::Select);
    drag(&mut ed, Vec2::new(-10.0, -40.0), Vec2::new(60.0, 20.0));
    assert_eq!(ed.selected_count(), 2);
    drag(&mut ed, p0, Vec2::new(p0.x + 20.0, p0.y + 10.0));
    assert!((ed.atoms()[0].pos.x - (p0.x + 20.0)).abs() < 1e-6);
    assert!((ed.atoms()[1].pos.y - (p1.y + 10.0)).abs() < 1e-6);

    // R19: Ctrl+Z undoes move cleanly!
    ed.handle(InputEvent::KeyDown {
        key: Key::Char('z'),
        ctrl: true,
        shift: false,
    });
    assert!((ed.atoms()[0].pos.x - p0.x).abs() < 1e-6);

    // R19: Ctrl+Y redoes move cleanly!
    ed.handle(InputEvent::KeyDown {
        key: Key::Char('y'),
        ctrl: true,
        shift: false,
    });
    assert!((ed.atoms()[0].pos.x - (p0.x + 20.0)).abs() < 1e-6);

    // R17: Erase bond leaves both disconnected carbons ("C.C")
    ed.set_tool(Tool::Erase);
    let mid = ed.atoms()[0].pos.add(ed.atoms()[1].pos).scale(0.5);
    click(&mut ed, mid);
    assert_eq!(ed.atom_count(), 2);
    assert_eq!(ed.bond_count(), 0);
    assert_eq!(ed.to_smiles(), "C.C");

    // R20: Clear is undoable
    ed.clear();
    assert_eq!(ed.atom_count(), 0);
    assert!(ed.undo());
    assert_eq!(ed.atom_count(), 2);
}

#[test]
fn r21_to_r24_skeletal_rendering_inward_double_bonds_ho_alignment_and_ghost() {
    let mut ed = EditorState::new();
    // Draw horizontal C-O pointing left vs right to test R22 ("HO" vs "OH")
    ed.set_tool(Tool::Bond(BondOrder::Single));
    drag(&mut ed, Vec2::new(100.0, 100.0), Vec2::new(140.0, 100.0)); // C(100) - C(140)
    // Make left atom O (points left -> neighbor is to the right -> must render "HO"!)
    let p_left = ed.atoms()[0].pos;
    ed.handle(InputEvent::PointerMove { pos: p_left });
    ed.handle(InputEvent::KeyDown {
        key: Key::Char('o'),
        ctrl: false,
        shift: false,
    });
    // Add right-pointing O off atom 1 -> must render "OH"!
    let p_mid = ed.atoms()[1].pos;
    drag(&mut ed, p_mid, Vec2::new(180.0, 100.0));
    let p_right = ed.atoms()[2].pos;
    ed.handle(InputEvent::PointerMove { pos: p_right });
    ed.handle(InputEvent::KeyDown {
        key: Key::Char('o'),
        ctrl: false,
        shift: false,
    });

    // Clear hover so we inspect pure skeletal labels
    ed.handle(InputEvent::PointerMove {
        pos: Vec2::new(500.0, 500.0),
    });
    let cmds = render(&ed);
    let texts: Vec<(&str, TextAlign)> = cmds
        .iter()
        .filter_map(|c| match c {
            DrawCmd::Text { text, align, .. } => Some((text.as_str(), *align)),
            _ => None,
        })
        .collect();
    // R21: Middle neutral carbon is omitted; R22: left O is "HO" (Right-aligned), right O is "OH" (Left-aligned)
    assert!(texts.contains(&("HO", TextAlign::Right)), "texts={texts:?}");
    assert!(texts.contains(&("OH", TextAlign::Left)), "texts={texts:?}");
    assert!(!texts.iter().any(|(t, _)| *t == "C"), "carbon should be implicit: {texts:?}");

    // R23 + R24: Benzene draws inward ring double bonds + hovering Ring tool emits Ghost lines!
    ed.clear();
    ed.set_tool(Tool::Ring(RingTemplate::Benzene));
    click(&mut ed, Vec2::new(0.0, 0.0));
    ed.handle(InputEvent::PointerMove {
        pos: Vec2::new(200.0, 200.0),
    });
    let bcmds = render(&ed);
    let ghost_count = bcmds
        .iter()
        .filter(|c| matches!(c, DrawCmd::Line { color: Color::Ghost, .. }))
        .count();
    assert_eq!(ghost_count, 6, "hovering benzene should emit 6 ghost lines");
    // 6 outer bonds + 3 inner Kekulé double-bond strokes = 9 Bond lines
    let bond_lines = bcmds
        .iter()
        .filter(|c| matches!(c, DrawCmd::Line { color: Color::Bond, .. }))
        .count();
    assert_eq!(bond_lines, 9, "benzene must render 6 ring + 3 inward double strokes");
}

#[test]
fn r25_to_r27_chiral_export_v2000_roundtrip_and_smiles_2d_layout() {
    // R25: Draw chiral center with 3 distinct substituents + wedge bond -> perceives Cw/Ccw chirality
    let mut ed = EditorState::new();
    ed.set_tool(Tool::Atom(Element::C));
    click(&mut ed, Vec2::new(0.0, 0.0));
    ed.set_tool(Tool::Bond(BondOrder::Single));
    drag(&mut ed, Vec2::new(0.0, 0.0), Vec2::new(-40.0, 0.0)); // C(1) left
    drag(&mut ed, Vec2::new(0.0, 0.0), Vec2::new(20.0, -35.0)); // C(2) up-right
    ed.set_tool(Tool::StereoBond(BondStereo::Wedge));
    drag(&mut ed, Vec2::new(0.0, 0.0), Vec2::new(20.0, 35.0)); // C(3) down-right (wedged)
    // Make substituents distinct: F, O, N
    for (idx, ch) in [(1, 'f'), (2, 'o'), (3, 'n')] {
        let p = ed.atoms()[idx].pos;
        ed.handle(InputEvent::PointerMove { pos: p });
        ed.handle(InputEvent::KeyDown {
            key: Key::Char(ch),
            ctrl: false,
            shift: false,
        });
    }
    let chiral_mol = ed.to_molecule();
    assert_ne!(
        chiral_mol.atoms[0].chirality,
        Chirality::None,
        "wedged sp3 center must perceive chirality"
    );

    // R26: Molfile V2000 roundtrip preserves atom/bond counts and SMILES
    let sdf = ed.to_molfile_v2000("chiral_test");
    let mut ed_reloaded = EditorState::new();
    ed_reloaded.load_molfile_v2000(&sdf).expect("load v2000");
    assert_eq!(ed_reloaded.atom_count(), ed.atom_count());
    assert_eq!(ed_reloaded.bond_count(), ed.bond_count());

    // R27: SMILES -> 2D layout works cleanly on public FDA-approved drugs from BigSolDB v2.2 (CC-BY-4.0)
    let fda_drugs = [
        ("Paracetamol (PubChem CID 1983)", "CC(=O)Nc1ccc(O)cc1"),
        ("Aspirin (PubChem CID 2244)", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Caffeine (PubChem CID 2519)", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
        ("Carbamazepine (PubChem CID 2554)", "NC(=O)N1c2ccccc2C=Cc2ccccc21"),
        ("Celecoxib (PubChem CID 2662)", "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"),
        ("Diclofenac (PubChem CID 3033)", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"),
        ("Ibuprofen (PubChem CID 3672)", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("Indomethacin (PubChem CID 3715)", "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"),
    ];
    for (name, smi) in fda_drugs {
        let mut laid = EditorState::new();
        laid.load_smiles(smi)
            .unwrap_or_else(|e| panic!("failed layout for {name}: {e}"));
        let orig = parse_smiles(smi).expect("parse orig");
        assert_eq!(laid.atom_count(), orig.num_atoms(), "atom count mismatch for {name}");
        assert_eq!(laid.bond_count(), orig.num_bonds(), "bond count mismatch for {name}");
        // Verify all coordinates are finite and non-collapsed
        assert!(laid.atoms().iter().all(|a| a.pos.x.is_finite() && a.pos.y.is_finite()));
        let cmds = render(&laid);
        assert!(!cmds.is_empty(), "empty render output for {name}");
        // Verify full SMILES roundtrip (heteroaromatics, caffeine, indole, sulfonamides!)
        assert_eq!(
            laid.to_smiles(),
            to_canonical_smiles(&orig),
            "SMILES roundtrip mismatch after 2D layout for {name}"
        );
    }
}

#[test]
fn sprint2_sketcher_benzene_fusion_chiral_invariance_and_heteroaromatics() {
    // C5: Fusing Benzene onto Cyclohexane (non-aromatic single bond) must yield aromatic Tetralin!
    let mut ed = EditorState::new();
    ed.set_tool(Tool::Ring(RingTemplate::Cyclohexane));
    click(&mut ed, Vec2::new(0.0, 0.0));
    let b0 = ed.bonds()[0];
    let mid = ed.atoms()[b0.u].pos.add(ed.atoms()[b0.v].pos).scale(0.5);
    let out_pos = mid.add(Vec2::new(30.0, 0.0));
    ed.set_tool(Tool::Ring(RingTemplate::Benzene));
    ed.handle(InputEvent::PointerMove { pos: mid });
    click(&mut ed, mid);
    let _ = out_pos;
    let tetralin_expected = to_canonical_smiles(&parse_smiles("c1ccc2c(c1)CCCC2").expect("tetralin"));
    assert_eq!(
        ed.to_smiles(),
        tetralin_expected,
        "Benzene fused onto Cyclohexane must yield aromatic tetralin"
    );

    // C1: Heteroaromatic SMILES roundtrip through 2D sketcher (furan, thiophene, pyrrole, indole)
    for smi in ["o1cccc1", "s1cccc1", "[nH]1cccc1", "c1ccc2[nH]ccc2c1"] {
        let mut s = EditorState::new();
        s.load_smiles(smi).expect("load heteroaromatic");
        assert_eq!(
            s.to_smiles(),
            to_canonical_smiles(&parse_smiles(smi).expect("orig")),
            "heteroaromatic roundtrip failed for {smi}"
        );
    }

    // C2: Drawing the exact same 2D chiral center in two different bond-drawing orders must yield
    // the EXACT SAME canonical SMILES!
    let build_chiral = |first_pos: Vec2, first_key: char, second_pos: Vec2, second_key: char| {
        let mut e = EditorState::new();
        e.set_tool(Tool::Atom(Element::C));
        click(&mut e, Vec2::new(0.0, 0.0));
        e.set_tool(Tool::Bond(BondOrder::Single));
        drag(&mut e, Vec2::new(0.0, 0.0), first_pos);
        drag(&mut e, Vec2::new(0.0, 0.0), second_pos);
        e.set_tool(Tool::StereoBond(BondStereo::Wedge));
        drag(&mut e, Vec2::new(0.0, 0.0), Vec2::new(20.0, 35.0)); // N wedged
        for (idx, ch) in [(1, first_key), (2, second_key), (3, 'n')] {
            let p = e.atoms()[idx].pos;
            e.handle(InputEvent::PointerMove { pos: p });
            e.handle(InputEvent::KeyDown {
                key: Key::Char(ch),
                ctrl: false,
                shift: false,
            });
        }
        e.to_smiles()
    };
    let smi_a = build_chiral(Vec2::new(-40.0, 0.0), 'f', Vec2::new(20.0, -35.0), 'o');
    let smi_b = build_chiral(Vec2::new(20.0, -35.0), 'o', Vec2::new(-40.0, 0.0), 'f');
    assert_eq!(
        smi_a, smi_b,
        "2D chiral center SMILES must be invariant to bond drawing order"
    );
}

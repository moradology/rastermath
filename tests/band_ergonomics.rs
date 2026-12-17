//! Band ergonomics: `Program::compile_named`, `Program::eval_plane_from`,
//! `CompileError::display_in`.

// `&[..]` call sites are deliberate: they exercise the `IntoIterator<Item = &&str>` flavour.
#![allow(clippy::needless_borrows_for_generic_args)]

use rastermath::{Band, CompileErrorKind, EvalError, PlaneScratch, PlaneSize, Program};

fn plane(w: usize, h: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..w * h)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            if i % 97 == 13 {
                f32::NAN
            } else {
                (s >> 8) as f32 / (1u32 << 24) as f32
            }
        })
        .collect()
}

fn wire_of(p: &Program) -> Vec<Option<u32>> {
    p.as_pointwise()
        .map(|p| p.ops().iter().map(|o| o.wire_opcode()).collect())
        .unwrap_or_default()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn ndvi_named_is_identical_to_plain() {
    let named = Program::compile_named("(nir - red) / (nir + red)", ["red", "nir"]).unwrap();
    let plain = Program::compile("(b2 - b1) / (b2 + b1)").unwrap();
    assert_eq!(named, plain, "whole Program (bytecode + bands + depth)");
    assert_eq!(named.bands(), plain.bands());
    assert_eq!(
        named.as_pointwise().unwrap().ops(),
        plain.as_pointwise().unwrap().ops()
    );
    assert_eq!(wire_of(&named), wire_of(&plain));
    assert!(wire_of(&named).iter().all(Option::is_some));
    assert_eq!(
        named.as_pointwise().unwrap().check_gpu(),
        plain.as_pointwise().unwrap().check_gpu()
    );
    assert_eq!(named.op_count(), plain.op_count());
    assert_eq!(named.nan_strict(), plain.nan_strict());

    let (w, h) = (37, 29);
    let (red, nir) = (plane(w, h, 1), plane(w, h, 2));
    let mut a = vec![0.0; w * h];
    let mut b = vec![0.0; w * h];
    let mut c = vec![0.0; w * h];
    named
        .eval_plane(&[&red, &nir], PlaneSize::new(w, h), &mut a)
        .unwrap();
    plain
        .eval_plane(&[&red, &nir], PlaneSize::new(w, h), &mut b)
        .unwrap();
    let mut sc = PlaneScratch::default();
    let size = named
        .eval_plane_from(
            PlaneSize::new(w, h),
            |band| match band.number() {
                1 => Some(&red[..]),
                2 => Some(&nir[..]),
                _ => None,
            },
            &mut sc,
            &mut c,
        )
        .unwrap();
    assert_eq!(size, PlaneSize::new(w, h));
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&a), bits(&c));
}

#[test]
fn input_flavours_and_case() {
    let plain = Program::compile("b2 - b1").unwrap();
    // arrays (by value), array refs, slices, Vec<String>, &[String], iterators
    assert_eq!(
        Program::compile_named("NIR - Red", ["red", "nir"]).unwrap(),
        plain
    );
    assert_eq!(
        Program::compile_named("nir - red", &["red", "nir"]).unwrap(),
        plain
    );
    assert_eq!(
        Program::compile_named("nir - red", &["red", "nir"][..]).unwrap(),
        plain
    );
    let owned: Vec<String> = vec!["red".into(), "nir".into()];
    assert_eq!(Program::compile_named("nir - red", &owned).unwrap(), plain);
    assert_eq!(
        Program::compile_named("nir - red", owned.clone()).unwrap(),
        plain
    );
    assert_eq!(
        Program::compile_named("nir - red", "red nir".split(' ')).unwrap(),
        plain
    );
    // mixing alias with literal bN is allowed (same band)
    assert_eq!(
        Program::compile_named("b2 - red", ["red", "nir"]).unwrap(),
        plain
    );
    // declared-but-unused alias does not appear in bands()
    let only_nir = Program::compile_named("nir * 2", ["red", "nir"]).unwrap();
    assert_eq!(only_nir, Program::compile("b2 * 2").unwrap());
    assert_eq!(only_nir.bands(), &[Band::new(2).unwrap()]);
    // declaration order, not appearance order, decides the number; slots stay sorted
    let swapped = Program::compile_named("red - nir", ["nir", "red"]).unwrap();
    assert_eq!(swapped, Program::compile("b2 - b1").unwrap());
    // alias past MAX_EXPR_BANDS declared names is fine if few are used
    let names: Vec<String> = (1..=40).map(|i| format!("ch{i}")).collect();
    let p = Program::compile_named("ch40 + ch20", &names).unwrap();
    assert_eq!(p, Program::compile("b40 + b20").unwrap());
    // no aliases == plain compile
    assert_eq!(
        Program::compile_named("b1 + 1", std::iter::empty::<&str>()).unwrap(),
        Program::compile("b1 + 1").unwrap()
    );
    assert_eq!(
        Program::compile_named("1 + 2", Vec::<String>::new()).unwrap(),
        Program::compile("1 + 2").unwrap()
    );
}

#[test]
fn alias_name_validation() {
    let reject = |names: &[&str], why: &str| {
        let err = Program::compile_named("1", names.iter().copied()).unwrap_err();
        assert_eq!(
            *err.kind(),
            CompileErrorKind::InvalidBandName,
            "{names:?}: {err}"
        );
        assert_eq!(err.span(), None);
        println!("{why:<22} {names:?} -> {err}");
    };
    reject(&["red", "red"], "duplicate");
    reject(&["red", "RED"], "duplicate (case)");
    reject(&[""], "empty");
    reject(&["1red"], "leading digit");
    reject(&["re d"], "space");
    reject(&["re-d"], "punctuation");
    reject(&[" red"], "leading space");
    reject(&["réd"], "non-ascii");
    reject(&["nan"], "constant");
    reject(&["NaN"], "constant (case)");
    reject(&["b1"], "band syntax");
    reject(&["B12"], "band syntax (case)");
    reject(&["b0"], "band syntax b0");
    reject(&["b99999"], "band syntax huge");
    for f in [
        "sqrt",
        "focal_mean",
        "focal_max",
        "grad",
        "dx",
        "where",
        "in",
        "median",
        "std",
        "var",
        "clip",
        "min",
        "max",
        "abs",
        "isnan",
        "xor",
        "log",
        "SQRT",
    ] {
        reject(&[f], "function");
    }
    // ok-ish edge cases
    for ok in [
        "b",
        "bx",
        "b1x",
        "_",
        "_b1",
        "r",
        "NIR_2",
        "nan_mask",
        "fmod",
        "real",
        "ones_like",
    ] {
        Program::compile_named("1", [ok]).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    // too many aliases for a u16 band number
    let many: Vec<String> = (0..=u16::MAX as usize).map(|i| format!("a{i}")).collect();
    assert_eq!(
        *Program::compile_named("1", &many).unwrap_err().kind(),
        CompileErrorKind::InvalidBandName
    );
}

#[test]
fn alias_not_callable_and_unknowns_still_error() {
    let e = Program::compile_named("red(1)", ["red"]).unwrap_err();
    assert_eq!(*e.kind(), CompileErrorKind::UnknownFunction);
    let e = Program::compile_named("red + foo", ["red"]).unwrap_err();
    assert_eq!(*e.kind(), CompileErrorKind::UnknownIdentifier);
    assert_eq!(e.span(), Some(6..9));
    // an alias hitting the distinct-band limit reports a span in the source
    let names: Vec<String> = (1..=20).map(|i| format!("c{i}")).collect();
    let src = (1..=17)
        .map(|i| format!("c{i}"))
        .collect::<Vec<_>>()
        .join(" + ");
    let e = Program::compile_named(&src, &names).unwrap_err();
    assert!(
        matches!(e.kind(), CompileErrorKind::LimitExceeded { .. }),
        "{e}"
    );
    assert!(e.span().is_some());
}

#[test]
fn focal_mean_named_equals_plain() {
    let named = Program::compile_named("focal_mean(dem, 1)", ["dem"]).unwrap();
    let plain = Program::compile("focal_mean(b1, 1)").unwrap();
    assert_eq!(named, plain);
    assert_eq!(named.halo(), 1);
    let (pw, ph) = (20, 14);
    let dem = plane(pw, ph, 7);
    let mut a = vec![0.0; 18 * 12];
    let mut b = vec![0.0; 18 * 12];
    named
        .eval_plane(&[&dem], PlaneSize::new(pw, ph), &mut a)
        .unwrap();
    let size = plain
        .eval_plane_from(
            PlaneSize::new(pw, ph),
            |band| (band.number() == 1).then_some(&dem[..]),
            &mut PlaneScratch::default(),
            &mut b,
        )
        .unwrap();
    assert_eq!(size, PlaneSize::new(18, 12), "interior, not padded");
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn eval_plane_from_sparse_bands() {
    let prog = Program::compile("b8 - b4").unwrap();
    assert_eq!(
        prog.bands().iter().map(|b| b.number()).collect::<Vec<_>>(),
        [4, 8]
    );
    let (b4, b8) = (plane(5, 3, 4), plane(5, 3, 8));
    let mut asked = Vec::new();
    let mut out = vec![0.0; 15];
    let size = prog
        .eval_plane_from(
            PlaneSize::new(5, 3),
            |b| {
                asked.push(b.number());
                match b.number() {
                    4 => Some(&b4[..]),
                    8 => Some(&b8[..]),
                    _ => None,
                }
            },
            &mut PlaneScratch::default(),
            &mut out,
        )
        .unwrap();
    assert_eq!(size, PlaneSize::new(5, 3));
    assert_eq!(
        asked,
        [4, 8],
        "each program band asked exactly once, in slot order"
    );
    let mut expect = vec![0.0; 15];
    prog.eval_plane(&[&b4, &b8], PlaneSize::new(5, 3), &mut expect)
        .unwrap();
    assert_eq!(bits(&out), bits(&expect));
}

#[test]
fn eval_plane_from_errors() {
    let prog = Program::compile("b8 - b4").unwrap();
    let b4 = [1.0f32; 6];
    let mut out = vec![0.0f32; 6];
    let mut sc = PlaneScratch::default();
    let err = prog
        .eval_plane_from(
            PlaneSize::new(3, 2),
            |b| (b.number() == 4).then_some(&b4[..]),
            &mut sc,
            &mut out,
        )
        .unwrap_err();
    assert_eq!(err, EvalError::MissingBand(Band::new(8).unwrap()));
    println!("missing band -> {err}");

    // short plane / short out still reported
    let b8 = [1.0f32; 5];
    let err = prog
        .eval_plane_from(
            PlaneSize::new(3, 2),
            |b| Some(if b.number() == 4 { &b4[..] } else { &b8[..] }),
            &mut sc,
            &mut out,
        )
        .unwrap_err();
    assert!(matches!(err, EvalError::BufferLen { .. }), "{err:?}");

    // halo too large for the plane
    let sp = Program::compile("focal_mean(b1, 2)").unwrap();
    let p = [0.0f32; 16];
    let err = sp
        .eval_plane_from(PlaneSize::new(3, 3), |_| Some(&p[..]), &mut sc, &mut out)
        .unwrap_err();
    assert!(
        matches!(err, EvalError::PlaneTooSmall { halo: 2, .. }),
        "{err:?}"
    );

    // constant program: resolver never consulted
    let c = Program::compile("1 + 2").unwrap();
    let size = c
        .eval_plane_from(
            PlaneSize::new(3, 2),
            |_| panic!("no bands"),
            &mut sc,
            &mut out,
        )
        .unwrap();
    assert_eq!(size, PlaneSize::new(3, 2));
    assert_eq!(out, [3.0; 6]);
}

#[test]
fn spatial_halo_returns_interior_size() {
    let p = Program::compile("focal_mean(b4, 3) - b4").unwrap();
    assert_eq!(p.halo(), 3);
    let padded = PlaneSize::new(16, 12);
    let src = vec![1.0f32; 16 * 12];
    let mut out = vec![9.0f32; 10 * 6];
    let size = p
        .eval_plane_from(
            padded,
            |_| Some(&src[..]),
            &mut PlaneScratch::default(),
            &mut out,
        )
        .unwrap();
    assert_eq!(size, PlaneSize::new(10, 6));
    assert_eq!(size, p.output_size(padded).unwrap());
}

#[test]
fn display_in_samples() {
    let show = |src: &str, names: &[&str]| {
        let e = Program::compile_named(src, names.iter().copied()).unwrap_err();
        let s = e.display_in(src).to_string();
        println!("--- {src:?}\n{s}");
        s
    };
    let s = show("(nir - red) / (nir + gren)", &["red", "nir"]);
    assert!(s.contains("unknown identifier 'gren'"));
    assert!(s.contains(" --> 1:22\n"));
    assert!(s.ends_with("                     ^^^^\n"), "{s:?}");
    show("focal_mean(dem)", &["dem"]);
    show("focal_mean(dem, 1) +", &["dem"]);
    show("red + ?", &["red"]);
    show("red +\n  nir *\n  zzz", &["red", "nir"]);
    show("\tred + zzz", &["red"]);
    show("é + zzz", &[]);
    // no span / wrong source: falls back to the message
    let e = Program::compile_named("1", ["nan"]).unwrap_err();
    assert_eq!(
        e.display_in("1").to_string(),
        format!("error: {}\n", e.message())
    );
    let e = Program::compile("b1 + foo").unwrap_err();
    assert_eq!(
        e.display_in("").to_string(),
        format!("error: {}\n", e.message())
    );
    // span splitting a multibyte char in a *different* source must not panic
    let _ = e.display_in("éé").to_string();
}

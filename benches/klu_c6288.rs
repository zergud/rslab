//! KLU solve on a synthetic c6288-shaped circuit pattern: thousands of
//! one-column BTF blocks and one wide sparse block.
//!
//! The matrix is not the c6288 circuit itself but a deterministic pattern of
//! its shape: the BTF block widths are those of the c6288 circuit matrix
//! (10 112 one-column blocks, two two-column blocks and one 20 096-column
//! block, n = 30 212), the wide block is tridiagonal and every narrow block is
//! diagonal or a full 2x2.  The solve work is the same two parts as on the
//! real matrix: the per-block overhead of the narrow blocks and the sweeps of
//! the wide block.
//!
//! Run: `cargo bench --bench klu_c6288`

use std::time::Instant;

use rslab::{GeneralCsc, KluSymbolic, Settings};

/// One-column blocks: the c6288 pattern has 10 112 of them.
const SINGLETONS: usize = 10_112;
/// Two-column blocks: the c6288 pattern has 2 of them.
const PAIRS: usize = 2;
/// The wide block: 20 096 columns.
const WIDE: usize = 20_096;
/// Solves timed after the warm-up.
const REPS: usize = 200;

/// The synthetic c6288-shaped pattern: block diagonal, with `SINGLETONS`
/// diagonal entries, `PAIRS` dense 2x2 blocks and one tridiagonal block of
/// `WIDE` columns, all diagonally dominant.
fn c6288() -> GeneralCsc<f64> {
    let n = SINGLETONS + 2 * PAIRS + WIDE;
    let mut r = Vec::with_capacity(2 * n);
    let mut c = Vec::with_capacity(2 * n);
    let mut v = Vec::with_capacity(2 * n);
    for i in 0..SINGLETONS {
        r.push(i);
        c.push(i);
        v.push(4.0);
    }
    for p in 0..PAIRS {
        let base = SINGLETONS + 2 * p;
        for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            r.push(base + i);
            c.push(base + j);
            v.push(if i == j { 4.0 } else { -1.0 });
        }
    }
    let base = SINGLETONS + 2 * PAIRS;
    for i in 0..WIDE {
        r.push(base + i);
        c.push(base + i);
        v.push(4.0);
    }
    for i in 1..WIDE {
        r.push(base + i);
        c.push(base + i - 1);
        v.push(-1.0);
        r.push(base + i - 1);
        c.push(base + i);
        v.push(-1.0);
    }
    GeneralCsc::from_triplets(n, &r, &c, &v).unwrap()
}

fn resid(a: &GeneralCsc<f64>, x: &[f64], b: &[f64]) -> f64 {
    let mut ax = vec![0.0; a.n];
    a.matvec(x, &mut ax);
    let num = (0..a.n).fold(0.0f64, |m, i| m.max((b[i] - ax[i]).abs()));
    let den = b.iter().fold(0.0f64, |m, &bi| m.max(bi.abs()));
    num / den.max(f64::MIN_POSITIVE)
}

/// FNV-1a over the bits of `x`, to compare the solution between runs.
fn digest(x: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in x {
        for b in v.to_bits().to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn main() {
    let a = c6288();
    let s = Settings::default();
    let t = Instant::now();
    let sym = KluSymbolic::analyze(&a, &s).unwrap();
    let ana = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let klu = sym.factor(&a, &s).unwrap();
    let fac = t.elapsed().as_secs_f64() * 1e3;

    let mut widths = std::collections::BTreeMap::new();
    for w in klu.block_ptr().windows(2) {
        *widths.entry(w[1] - w[0]).or_insert(0usize) += 1;
    }
    println!(
        "matrix: synthetic c6288-shaped pattern  n={}  nnz={}  blocks={}  factor_nnz={}  widths {widths:?}",
        a.n,
        a.nnz(),
        klu.n_blocks(),
        klu.factor_nnz()
    );
    println!("analyze_ms: {ana:.2}  factor_ms: {fac:.2}");

    let b: Vec<f64> = (0..a.n)
        .map(|i| 1.0 + ((i * 7) % 13) as f64 / 13.0)
        .collect();
    let x = klu.solve(&b).unwrap();
    println!(
        "resid: {:.1e}  solution digest: {:016x}",
        resid(&a, &x, &b),
        digest(&x)
    );

    let _ = klu.solve(&b).unwrap();
    let mut times = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let t = Instant::now();
        let x = klu.solve(&b).unwrap();
        std::hint::black_box(&x);
        times.push(t.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(|p, q| p.partial_cmp(q).unwrap());
    println!(
        "solve_us: median {:.1}  min {:.1}  max {:.1}  (reps {REPS})",
        times[times.len() / 2],
        times[0],
        times[times.len() - 1]
    );
}

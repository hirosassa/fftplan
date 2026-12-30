//! Experiment: gen740's "reflect" FFT (<https://zenn.dev/genf740/articles/ef51af57052140>),
//! a faithful port of the numeric reference `dft_numpy.py`, compared with the crate's
//! Stockham plan and rustfft. Not part of the library API.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::needless_range_loop,
    reason = "experimental benchmark code"
)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fftplan::{Complex, Direction, Plan};
use rustfft::{FftPlanner, num_complex::Complex64};
use std::hint::black_box;

type C = Complex<f64>;

const I: C = Complex::new(0.0, 1.0);
const ONE: C = Complex::new(1.0, 0.0);

fn cs(c: C, k: f64) -> C {
    c.scale(k)
}

/// Rows of `FFT(a) ± phase * FFT(b)`.
fn paired(a: &[f64], b: &[f64], phase: C) -> [Vec<C>; 2] {
    let n = a.len();
    if n <= 2 {
        let plus: Vec<C> = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| Complex::new(x, 0.0) + phase * Complex::new(y, 0.0))
            .collect();
        let minus: Vec<C> = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| Complex::new(x, 0.0) - phase * Complex::new(y, 0.0))
            .collect();
        if n == 1 {
            return [plus, minus];
        }
        let (u0, v0, u1, v1) = (plus[0], plus[1], minus[0], minus[1]);
        return [vec![u0 + v0, u0 - v0], vec![u1 + v1, u1 - v1]];
    }

    let r = n / 4;
    let m = r / 2 + 1;
    let a_even: Vec<f64> = a.iter().step_by(2).copied().collect();
    let b_even: Vec<f64> = b.iter().step_by(2).copied().collect();
    let even = paired(&a_even, &b_even, phase);

    let split = |s: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let one: Vec<f64> = s.iter().skip(1).step_by(4).copied().collect();
        let three: Vec<f64> = s.iter().skip(3).step_by(4).copied().collect();
        // np.roll(three, 1)
        let rolled: Vec<f64> = (0..r).map(|i| three[(i + r - 1) % r]).collect();
        (one, rolled)
    };
    let (a1, a3) = split(a);
    let (b1, b3) = split(b);
    let [bb1, cc1] = paired(&a1, &a3, ONE);
    let [bb2, cc2] = paired(&b1, &b3, ONE);

    let mut p = [vec![C::ZERO; m], vec![C::ZERO; m]];
    let mut q = [vec![C::ZERO; m], vec![C::ZERO; m]];
    p[0][0] = bb1[0] + phase * bb2[0];
    p[1][0] = bb1[0] - phase * bb2[0];
    q[0][0] = I * (cc1[0] + phase * cc2[0]);
    q[1][0] = I * (cc1[0] - phase * cc2[0]);

    for k in 1..m {
        let angle = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
        let (t, scale) = (angle.tan(), angle.cos());
        let (x1, y1) = (bb1[k], I * cc1[k]);
        let (x2, y2) = (phase * bb2[k], phase * I * cc2[k]);
        let c = 1.0 + t * t;
        let p1 = x1 + cs(y1, t);
        let q2 = y2 - cs(x2, t);
        let d = p1 - cs(q2, t);
        let dp = d - cs(x2, c);
        let dq = cs(d - cs(x1, c), 1.0 / t);
        p[0][k] = cs(cs(p1, 2.0) - dp, scale);
        p[1][k] = cs(dp, scale);
        q[0][k] = cs(cs(q2, 2.0) + dq, scale);
        q[1][k] = cs(dq, scale);
    }

    let mut out = [vec![C::ZERO; n], vec![C::ZERO; n]];
    for (start, odd) in [(0, &p), (r, &q)] {
        for ki in 0..m {
            let k = start + ki;
            for j in 0..2 {
                out[j][k] = even[j][k] + odd[j][ki];
                out[j][k + 2 * r] = even[j][k] - odd[j][ki];
            }
        }
    }

    // `mirror` aliases `out` in the reference (rows swapped when phase is i),
    // and the writes land before later iterations read, so keep that order.
    let swap = phase != ONE;
    for start in (0..n).step_by(r) {
        let vals: Vec<(usize, usize, C)> = (1..r / 2)
            .flat_map(|ki| {
                let k = start + ki;
                (0..2).map(move |j| (j, k, j))
            })
            .map(|(j, k, _)| {
                let src_row = if swap { 1 - j } else { j };
                (j, k, out[src_row][k].conj())
            })
            .collect();
        for (j, k, v) in vals {
            out[j][n - k] = v;
        }
    }
    out
}

fn fft_reflect(x: &[C]) -> Vec<C> {
    let re: Vec<f64> = x.iter().map(|c| c.re).collect();
    let im: Vec<f64> = x.iter().map(|c| c.im).collect();
    let [row0, _] = paired(&re, &im, I);
    row0
}

fn signal(n: usize) -> Vec<C> {
    (0..n)
        .map(|i| Complex::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
        .collect()
}

/// Positive-exponent transform, so compare with our `Backward` plan.
fn assert_matches_backward_plan(n: usize) {
    let x = signal(n);
    let got = fft_reflect(&x);
    let mut want = vec![Complex::ZERO; n];
    Plan::<f64>::new(n, Direction::Backward)
        .unwrap()
        .execute(&x, &mut want)
        .unwrap();
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
        .fold(0.0, f64::max);
    assert!(err < 1e-9, "reflect port wrong at n={n}: err={err}");
}

fn bench_reflect(c: &mut Criterion) {
    for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096] {
        assert_matches_backward_plan(n);
    }
    let mut group = c.benchmark_group("reflect_vs_stockham");
    for n in [64_usize, 256, 1024, 4096] {
        let input = signal(n);
        group.bench_with_input(BenchmarkId::new("reflect_port", n), &n, |b, _| {
            b.iter(|| black_box(fft_reflect(black_box(&input))));
        });
        let plan = Plan::<f64>::new(n, Direction::Backward).unwrap();
        let mut out = vec![Complex::ZERO; n];
        group.bench_with_input(BenchmarkId::new("fftplan", n), &n, |b, _| {
            b.iter(|| plan.execute(black_box(&input), &mut out).unwrap());
        });
        let fft = FftPlanner::<f64>::new().plan_fft_inverse(n);
        let source: Vec<Complex64> = input.iter().map(|c| Complex64::new(c.re, c.im)).collect();
        let mut buf = source.clone();
        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| {
                buf.copy_from_slice(black_box(&source));
                fft.process(&mut buf);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_reflect);
criterion_main!(benches);

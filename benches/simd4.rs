//! Kernel-only comparison for one radix-4 Stockham row group: interleaved
//! complex (current scalar kernel) versus planar re/im slices (autovectorisable).
//!
//! Results (Apple aarch64/NEON, f64): the planar kernel is ~30% faster for
//! g >= 64 columns (276 ns vs 387 ns at g=256) and ~15% slower at g=16. Wired
//! into the whole Stockham pipeline for radix-2/4 plans (deinterleave, planar
//! stages, interleave), it was a wash up to n=4096 and 1.4-1.6x slower from
//! n=16384 up (65536: 528 us vs 338 us), so it was not kept. An explicit
//! `wide::f64x2` version that packed two interleaved columns per vector was
//! also slightly slower than the autovectorised scalar kernel (n=1024: 3.72 us
//! vs 3.57 us). Both variants use no `unsafe`.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::type_complexity,
    reason = "benchmark code"
)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fftplan::Complex;
use std::hint::black_box;

type C = Complex<f64>;

fn dft4(x: [C; 4]) -> [C; 4] {
    let [a, b, c, d] = x;
    let (s0, s1) = (a + c, a - c);
    let (t0, t1) = (b + d, (b - d).times_neg_i());
    [s0 + t0, s1 + t1, s0 - t0, s1 - t1]
}

/// Interleaved: what `ct.rs` does today.
fn aos(ins: [&[C]; 4], outs: [&mut [C]; 4], w: [C; 3]) {
    let [i0, i1, i2, i3] = ins;
    let [o0, o1, o2, o3] = outs;
    for ((((a, b), (c, d)), (y0, y1)), (y2, y3)) in i0
        .iter()
        .zip(i1)
        .zip(i2.iter().zip(i3))
        .zip(o0.iter_mut().zip(o1.iter_mut()))
        .zip(o2.iter_mut().zip(o3.iter_mut()))
    {
        let [r0, r1, r2, r3] = dft4([*a, *b * w[0], *c * w[1], *d * w[2]]);
        (*y0, *y1, *y2, *y3) = (r0, r1, r2, r3);
    }
}

fn z4<'a>(
    a: &'a [f64],
    b: &'a [f64],
    c: &'a [f64],
    d: &'a [f64],
) -> impl Iterator<Item = (&'a f64, &'a f64, &'a f64, &'a f64)> {
    a.iter()
        .zip(b)
        .zip(c.iter().zip(d))
        .map(|((a, b), (c, d))| (a, b, c, d))
}

fn z4m<'a>(
    a: &'a mut [f64],
    b: &'a mut [f64],
    c: &'a mut [f64],
    d: &'a mut [f64],
) -> impl Iterator<Item = (&'a mut f64, &'a mut f64, &'a mut f64, &'a mut f64)> {
    a.iter_mut()
        .zip(b.iter_mut())
        .zip(c.iter_mut().zip(d.iter_mut()))
        .map(|((a, b), (c, d))| (a, b, c, d))
}

struct Planar {
    re: [Vec<f64>; 4],
    im: [Vec<f64>; 4],
}

fn planar(i: &Planar, o: &mut Planar, w: [C; 3]) {
    let [ir0, ir1, ir2, ir3] = &i.re;
    let [ii0, ii1, ii2, ii3] = &i.im;
    let [or0, or1, or2, or3] = &mut o.re;
    let [oi0, oi1, oi2, oi3] = &mut o.im;
    let rows = z4(ir0, ir1, ir2, ir3)
        .zip(z4(ii0, ii1, ii2, ii3))
        .zip(z4m(or0, or1, or2, or3).zip(z4m(oi0, oi1, oi2, oi3)));
    for (
        ((xr0, xr1, xr2, xr3), (xi0, xi1, xi2, xi3)),
        ((yr0, yr1, yr2, yr3), (yi0, yi1, yi2, yi3)),
    ) in rows
    {
        let (b_re, b_im) = (xr1 * w[0].re - xi1 * w[0].im, xr1 * w[0].im + xi1 * w[0].re);
        let (c_re, c_im) = (xr2 * w[1].re - xi2 * w[1].im, xr2 * w[1].im + xi2 * w[1].re);
        let (d_re, d_im) = (xr3 * w[2].re - xi3 * w[2].im, xr3 * w[2].im + xi3 * w[2].re);
        let (s0r, s0i, s1r, s1i) = (xr0 + c_re, xi0 + c_im, xr0 - c_re, xi0 - c_im);
        let (t0r, t0i) = (b_re + d_re, b_im + d_im);
        // -i * (b - d)
        let (t1r, t1i) = (b_im - d_im, -(b_re - d_re));
        *yr0 = s0r + t0r;
        *yi0 = s0i + t0i;
        *yr1 = s1r + t1r;
        *yi1 = s1i + t1i;
        *yr2 = s0r - t0r;
        *yi2 = s0i - t0i;
        *yr3 = s1r - t1r;
        *yi3 = s1i - t1i;
    }
}

fn bench_kernels(c: &mut Criterion) {
    let w = [
        Complex::new(0.8, -0.6),
        Complex::new(0.28, -0.96),
        Complex::new(-0.352, -0.936),
    ];
    let mut group = c.benchmark_group("radix4_row_group");
    for g in [16_usize, 64, 256, 1024] {
        let rows: [Vec<C>; 4] = std::array::from_fn(|r| {
            (0..g)
                .map(|i| {
                    Complex::new(
                        ((i + r) as f64 * 0.37).sin(),
                        ((i * 3 + r) as f64 * 0.11).cos(),
                    )
                })
                .collect()
        });
        let mut outs: [Vec<C>; 4] = std::array::from_fn(|_| vec![C::ZERO; g]);
        let pin = Planar {
            re: std::array::from_fn(|r| rows[r].iter().map(|c| c.re).collect()),
            im: std::array::from_fn(|r| rows[r].iter().map(|c| c.im).collect()),
        };
        let mut pout = Planar {
            re: std::array::from_fn(|_| vec![0.0; g]),
            im: std::array::from_fn(|_| vec![0.0; g]),
        };

        let [o0, o1, o2, o3] = &mut outs;
        aos(
            [&rows[0], &rows[1], &rows[2], &rows[3]],
            [o0, o1, o2, o3],
            w,
        );
        planar(&pin, &mut pout, w);
        for r in 0..4 {
            for i in 0..g {
                let (a, p) = (outs[r][i], Complex::new(pout.re[r][i], pout.im[r][i]));
                assert!(
                    (a.re - p.re).abs() < 1e-12 && (a.im - p.im).abs() < 1e-12,
                    "g={g} r={r} i={i}"
                );
            }
        }

        group.bench_with_input(BenchmarkId::new("interleaved", g), &g, |b, _| {
            b.iter(|| {
                let [o0, o1, o2, o3] = &mut outs;
                aos(
                    black_box([&rows[0], &rows[1], &rows[2], &rows[3]]),
                    [o0, o1, o2, o3],
                    w,
                );
            });
        });
        group.bench_with_input(BenchmarkId::new("planar", g), &g, |b, _| {
            b.iter(|| planar(black_box(&pin), &mut pout, w));
        });
    }
    group.finish();
}

criterion_group!(benches, bench_kernels);
criterion_main!(benches);

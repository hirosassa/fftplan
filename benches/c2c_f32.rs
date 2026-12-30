//! Complex-to-complex throughput against `rustfft` (comparison only; it is a dev-dependency).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "benchmark code"
)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fftplan::{Complex, Direction, Plan};
use rustfft::{FftPlanner, num_complex::Complex32};
use std::hint::black_box;

const SIZES: [usize; 11] = [64, 256, 1024, 4096, 65536, 360, 1000, 1009, 143, 1001, 2197];

fn bench_c2c(c: &mut Criterion) {
    let mut group = c.benchmark_group("c2c_f32");
    for n in SIZES {
        let input: Vec<Complex<f32>> = (0..n)
            .map(|i| Complex::new((i as f32 * 0.37).sin(), (i as f32 * 0.11).cos()))
            .collect();
        let plan = Plan::<f32>::new(n, Direction::Forward).unwrap();
        let mut out = vec![Complex::ZERO; n];
        group.bench_with_input(BenchmarkId::new("fftplan", n), &n, |b, _| {
            b.iter(|| plan.execute(black_box(&input), &mut out).unwrap());
        });

        let mut scratch = vec![Complex::ZERO; plan.scratch_len()];
        group.bench_with_input(BenchmarkId::new("fftplan_scratch", n), &n, |b, _| {
            b.iter(|| {
                plan.execute_with_scratch(black_box(&input), &mut out, &mut scratch)
                    .unwrap();
            });
        });

        let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
        let source: Vec<Complex32> = input.iter().map(|c| Complex32::new(c.re, c.im)).collect();
        let mut buf = source.clone();
        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| {
                buf.copy_from_slice(black_box(&source));
                fft.process(&mut buf);
            });
        });
        let mut fft_scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        group.bench_with_input(BenchmarkId::new("rustfft_scratch", n), &n, |b, _| {
            b.iter(|| {
                buf.copy_from_slice(black_box(&source));
                fft.process_with_scratch(&mut buf, &mut fft_scratch);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_c2c);
criterion_main!(benches);

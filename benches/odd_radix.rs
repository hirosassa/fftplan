//! Direct radix-11/13 codelets versus Rader for the same lengths (strategy forced).
#![allow(
    clippy::unwrap_used,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "benchmark code"
)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fftplan::{Complex, Direction, Plan, Strategy};
use std::hint::black_box;

fn bench_odd(c: &mut Criterion) {
    let mut group = c.benchmark_group("odd_radix");
    let cases: [(usize, Vec<Strategy>); 6] = [
        (11, vec![Strategy::CooleyTukey(vec![11]), Strategy::Rader]),
        (13, vec![Strategy::CooleyTukey(vec![13]), Strategy::Rader]),
        (
            143,
            vec![
                Strategy::CooleyTukey(vec![11, 13]),
                Strategy::CooleyTukey(vec![13, 11]),
                Strategy::Bluestein,
            ],
        ),
        (
            1001,
            vec![Strategy::CooleyTukey(vec![7, 11, 13]), Strategy::Bluestein],
        ),
        (
            1331,
            vec![Strategy::CooleyTukey(vec![11, 11, 11]), Strategy::Bluestein],
        ),
        (
            2197,
            vec![Strategy::CooleyTukey(vec![13, 13, 13]), Strategy::Bluestein],
        ),
    ];
    for (n, strategies) in cases {
        let input: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
            .collect();
        for strategy in strategies {
            let plan = Plan::<f64>::with_strategy(n, Direction::Forward, &strategy).unwrap();
            let mut out = vec![Complex::ZERO; n];
            group.bench_with_input(BenchmarkId::new(strategy.to_string(), n), &n, |b, _| {
                b.iter(|| plan.execute(black_box(&input), &mut out).unwrap());
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_odd);
criterion_main!(benches);

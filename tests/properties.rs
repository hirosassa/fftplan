//! Public-API properties checked against closed forms that share no code with the crate.
//!
//! The in-crate tests compare against `reference::dft`, which is built on the same
//! `twiddle()` as the fast paths. A wrong sign or angle convention there would pass
//! those tests, so the oracles here are computed directly with `f64::sin_cos`.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "test code"
)]

use fftplan::{Complex, Direction, Error, Float, Plan, Strategy};

/// Lengths covering every kernel: radix 2/3/4/5/7/11/13 stages, mixed radices,
/// Rader (17, 97, 509), Bluestein (47, 1009's neighbours via large prime factors).
const SIZES: [usize; 24] = [
    1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 16, 17, 30, 47, 64, 97, 143, 210, 360, 509, 512, 1001, 1009,
    2197,
];

/// `exp(sign * 2*pi*i * (num mod n) / n)`, evaluated independently of the crate.
fn root(num: usize, n: usize, sign: f64) -> Complex<f64> {
    let (s, c) = (sign * std::f64::consts::TAU * (num % n) as f64 / n as f64).sin_cos();
    Complex::new(c, s)
}

fn sign(dir: Direction) -> f64 {
    match dir {
        Direction::Forward => -1.0,
        Direction::Backward => 1.0,
    }
}

/// Deterministic pseudo-random complex signal (xorshift64*), so failures reproduce.
fn noise(n: usize, seed: u64) -> Vec<Complex<f64>> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    (0..n).map(|_| Complex::new(next(), next())).collect()
}

fn run(x: &[Complex<f64>], dir: Direction) -> Vec<Complex<f64>> {
    let mut out = vec![Complex::ZERO; x.len()];
    Plan::<f64>::new(x.len(), dir)
        .unwrap()
        .execute(x, &mut out)
        .unwrap();
    out
}

fn max_diff(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
        .fold(0.0, f64::max)
}

fn norm_sq(x: &[Complex<f64>]) -> f64 {
    x.iter().map(|c| c.re * c.re + c.im * c.im).sum()
}

#[test]
fn a_unit_impulse_transforms_to_the_phase_ramp_of_the_stated_convention() {
    for dir in [Direction::Forward, Direction::Backward] {
        for n in SIZES {
            for j in [0, 1 % n, n / 2, n - 1] {
                let mut x = vec![Complex::ZERO; n];
                x[j] = Complex::new(1.0, 0.0);
                let got = run(&x, dir);
                let want: Vec<_> = (0..n).map(|k| root(j * k, n, sign(dir))).collect();
                assert!(max_diff(&got, &want) < 1e-10, "n={n} j={j} dir={dir:?}");
            }
        }
    }
}

#[test]
fn a_pure_tone_lands_in_exactly_the_bin_whose_sign_convention_matches() {
    for n in SIZES {
        for m in [0, 1 % n, n / 3, n - 1] {
            // exp(+2*pi*i*m*j/n) is picked out by the forward (negative-exponent) transform.
            let tone: Vec<_> = (0..n).map(|j| root(m * j, n, 1.0)).collect();
            let spectrum = run(&tone, Direction::Forward);
            let nf = n as f64;
            for (k, bin) in spectrum.iter().enumerate() {
                let want = if k == m { nf } else { 0.0 };
                assert!(
                    (bin.re - want).abs() < 1e-9 * nf && bin.im.abs() < 1e-9 * nf,
                    "forward n={n} m={m} k={k}: {bin:?}"
                );
            }
            // ...and the mirrored tone by the backward transform.
            let mirrored: Vec<_> = tone.iter().map(|c| c.conj()).collect();
            let back = run(&mirrored, Direction::Backward);
            assert!((back[m].re - nf).abs() < 1e-9 * nf, "backward n={n} m={m}");
        }
    }
}

#[test]
fn parseval_energy_is_preserved_up_to_the_factor_n() {
    for dir in [Direction::Forward, Direction::Backward] {
        for n in SIZES {
            let x = noise(n, n as u64 + 1);
            let y = run(&x, dir);
            let (ex, ey) = (norm_sq(&x), norm_sq(&y));
            assert!(
                (ey - n as f64 * ex).abs() <= 1e-9 * n as f64 * ex.max(1e-12),
                "n={n} dir={dir:?}"
            );
        }
    }
}

#[test]
fn the_transform_is_linear() {
    let (a, b) = (Complex::new(0.7, -0.2), Complex::new(-1.3, 0.5));
    for n in SIZES {
        let (x, y) = (noise(n, 11), noise(n, 23));
        let combined: Vec<_> = x.iter().zip(&y).map(|(p, q)| *p * a + *q * b).collect();
        let lhs = run(&combined, Direction::Forward);
        let (fx, fy) = (run(&x, Direction::Forward), run(&y, Direction::Forward));
        let rhs: Vec<_> = fx.iter().zip(&fy).map(|(p, q)| *p * a + *q * b).collect();
        assert!(
            max_diff(&lhs, &rhs) < 1e-9 * (n as f64).sqrt().max(1.0),
            "n={n}"
        );
    }
}

#[test]
fn a_circular_shift_multiplies_the_spectrum_by_a_linear_phase() {
    for n in SIZES {
        let s = n / 3 + 1;
        let x = noise(n, 5);
        // y[j] = x[(j - s) mod n]  =>  Y[k] = X[k] * exp(-2*pi*i*k*s/n)
        let shifted: Vec<_> = (0..n).map(|j| x[(j + n - s % n) % n]).collect();
        let (fx, fy) = (
            run(&x, Direction::Forward),
            run(&shifted, Direction::Forward),
        );
        let want: Vec<_> = fx
            .iter()
            .enumerate()
            .map(|(k, v)| *v * root(k * s, n, -1.0))
            .collect();
        assert!(
            max_diff(&fy, &want) < 1e-9 * (n as f64).sqrt().max(1.0),
            "n={n} s={s}"
        );
    }
}

#[test]
fn f32_plans_agree_with_f64_plans_for_every_codelet_radix() {
    // f32 reaches the radix 5/7/11/13 kernels through the scalar default hooks, which the
    // f64 tests never touch; sizes below use each of those radices alone and combined.
    for n in [5, 7, 11, 13, 25, 35, 49, 77, 91, 121, 143, 169, 1001, 2197] {
        for dir in [Direction::Forward, Direction::Backward] {
            let x = noise(n, 99);
            let want = run(&x, dir);
            let x32: Vec<Complex<f32>> = x
                .iter()
                .map(|c| Complex::new(c.re as f32, c.im as f32))
                .collect();
            let mut got = vec![Complex::ZERO; n];
            Plan::<f32>::new(n, dir)
                .unwrap()
                .execute(&x32, &mut got)
                .unwrap();
            let scale = norm_sq(&want).sqrt().max(1.0);
            let err = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (f64::from(g.re) - w.re).hypot(f64::from(g.im) - w.im))
                .fold(0.0, f64::max);
            assert!(
                err < 2e-6 * scale,
                "n={n} dir={dir:?}: err={err} scale={scale}"
            );
        }
    }
}

#[test]
fn every_candidate_strategy_agrees_for_each_codelet_radix_in_f32() {
    for n in [5, 7, 11, 13, 143] {
        let x = noise(n, 3);
        let want = run(&x, Direction::Forward);
        let x32: Vec<Complex<f32>> = x
            .iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        for strategy in [Strategy::CooleyTukey(vec![n]), Strategy::Bluestein] {
            let plan = Plan::<f32>::with_strategy(n, Direction::Forward, &strategy);
            // A single radix-143 stage has no codelet and takes the generic path; it must
            // still be correct, not merely allowed.
            let plan = plan.unwrap();
            let mut got = vec![Complex::ZERO; n];
            plan.execute(&x32, &mut got).unwrap();
            let err = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (f64::from(g.re) - w.re).hypot(f64::from(g.im) - w.im))
                .fold(0.0, f64::max);
            assert!(err < 1e-4, "n={n} {strategy}: {err}");
        }
    }
}

#[test]
fn error_messages_state_the_problem_and_errors_implement_std_error() {
    fn assert_std_error<E: std::error::Error>(_: &E) {}
    let cases = [
        (Error::InvalidLength, "non-zero"),
        (
            Error::LengthMismatch {
                expected: 4,
                actual: 3,
            },
            "expected 4, got 3",
        ),
        (Error::Overflow, "overflow"),
        (Error::InvalidStrategy, "strategy"),
        (Error::WorkerFailed, "worker"),
    ];
    for (error, needle) in cases {
        assert_std_error(&error);
        let text = error.to_string();
        assert!(
            text.contains(needle),
            "{error:?} -> {text:?} lacks {needle:?}"
        );
    }
}

#[test]
fn zero_length_and_inapplicable_strategies_are_reported_not_silently_accepted() {
    let dir = Direction::Forward;
    for strategy in [
        Strategy::Bluestein,
        Strategy::Rader,
        Strategy::CooleyTukey(vec![]),
    ] {
        assert_eq!(
            Plan::<f64>::with_strategy(0, dir, &strategy).unwrap_err(),
            Error::InvalidLength,
            "{strategy}"
        );
    }
    // The empty radix list is only the identity for length 1.
    assert!(Plan::<f64>::with_strategy(1, dir, &Strategy::CooleyTukey(vec![])).is_ok());
    assert_eq!(
        Plan::<f64>::with_strategy(6, dir, &Strategy::CooleyTukey(vec![])).unwrap_err(),
        Error::InvalidStrategy
    );
}

#[test]
fn planned_lengths_are_reported_and_plans_are_never_empty() {
    let plan = Plan::<f64>::new(12, Direction::Forward).unwrap();
    assert_eq!((plan.len(), plan.is_empty()), (12, false));
    let r2c = fftplan::R2cPlan::<f64>::new(10).unwrap();
    assert_eq!((r2c.len(), r2c.is_empty()), (10, false));
    let c2r = fftplan::C2rPlan::<f64>::new(9).unwrap();
    assert_eq!((c2r.len(), c2r.is_empty()), (9, false));
    let r2r = fftplan::R2rPlan::<f64>::new(7, fftplan::R2rKind::Redft10).unwrap();
    assert_eq!((r2r.len(), r2r.is_empty()), (7, false));
    let nd = fftplan::PlanNd::<f64>::new(&[3, 4, 5], Direction::Forward).unwrap();
    assert_eq!((nd.len(), nd.is_empty()), (60, false));
}

#[test]
fn float_trait_is_usable_generically() {
    fn double<T: Float>(x: T) -> T {
        x.mul_add(T::from_f64(1.0), x)
    }
    assert_eq!(double(2.5_f64), 5.0);
    assert_eq!(double(2.5_f32), 5.0);
}

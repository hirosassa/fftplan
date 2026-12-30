//! Public plan type and kernel selection.

use crate::bluestein::Bluestein;
use crate::ct::{CooleyTukey, factorize};
use crate::error::check_len;
use crate::rader::Rader;
use crate::strategy::{self, Strategy};
use crate::{Complex, Direction, Error, Float};

#[derive(Debug, Clone)]
enum Kernel<T> {
    CooleyTukey(CooleyTukey<T>),
    Rader(Box<Rader<T>>),
    Bluestein(Box<Bluestein<T>>),
}

/// A reusable plan for a 1D complex DFT of fixed length and direction.
///
/// The transform is unnormalised, matching FFTW: a forward followed by a
/// backward transform scales the data by `n`.
#[derive(Debug, Clone)]
pub struct Plan<T> {
    n: usize,
    strategy: Strategy,
    kernel: Kernel<T>,
}

impl<T: Float> Plan<T> {
    /// Plans a transform of length `n`, picking the strategy with the lowest
    /// estimated cost (FFTW's `FFTW_ESTIMATE`). Use [`crate::Planner`] to
    /// measure instead.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `n == 0`, [`Error::Overflow`] if `n` is too
    /// large to plan.
    pub fn new(n: usize, dir: Direction) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        Self::with_strategy(n, dir, &strategy::estimate(n)?)
    }

    /// Plans a transform of length `n` with an explicit strategy.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidStrategy`] if `strategy` does not apply to `n` (radices
    /// that do not multiply to `n`, or Rader on a composite length).
    pub fn with_strategy(n: usize, dir: Direction, strategy: &Strategy) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let kernel = match strategy {
            Strategy::CooleyTukey(radices) => {
                Kernel::CooleyTukey(CooleyTukey::with_radices(n, dir, radices)?)
            }
            Strategy::Rader => {
                let is_odd_prime = factorize(n)? == [n] && n > 2;
                if !is_odd_prime {
                    return Err(Error::InvalidStrategy);
                }
                Kernel::Rader(Box::new(Rader::new(n, dir)?))
            }
            Strategy::Bluestein => Kernel::Bluestein(Box::new(Bluestein::new(n, dir)?)),
        };
        Ok(Self {
            n,
            strategy: strategy.clone(),
            kernel,
        })
    }

    /// The strategy this plan was built with.
    #[must_use]
    pub fn strategy(&self) -> &Strategy {
        &self.strategy
    }

    /// Transform length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false`: plans have non-zero length.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Scratch elements [`Self::execute_with_scratch`] needs (0 for plans that need none).
    #[must_use]
    pub fn scratch_len(&self) -> usize {
        match &self.kernel {
            Kernel::CooleyTukey(k) => k.scratch_len(),
            Kernel::Rader(_) | Kernel::Bluestein(_) => 0,
        }
    }

    /// Computes the DFT of `input` into `output`, allocating scratch space internally.
    ///
    /// Prefer [`Self::execute_with_scratch`] in loops: it reuses one buffer across calls.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if either buffer differs from the planned length.
    pub fn execute(&self, input: &[Complex<T>], output: &mut [Complex<T>]) -> Result<(), Error> {
        let mut scratch = vec![Complex::ZERO; self.scratch_len()];
        self.execute_with_scratch(input, output, &mut scratch)
    }

    /// Like [`Self::execute`], but uses the caller's scratch buffer instead of allocating.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if `input` or `output` differs from the planned length, or
    /// `scratch` is shorter than [`Self::scratch_len`].
    pub fn execute_with_scratch(
        &self,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) -> Result<(), Error> {
        check_len(self.n, input.len())?;
        check_len(self.n, output.len())?;
        match &self.kernel {
            Kernel::CooleyTukey(k) => k.execute(input, output, scratch),
            Kernel::Rader(k) => k.execute(input, output),
            Kernel::Bluestein(k) => k.execute(input, output),
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use crate::reference;

    fn signal(n: usize) -> Vec<Complex<f64>> {
        (0..n)
            .map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                Complex::new((t * 0.37).sin() + 0.25 * t, (t * 1.3).cos() - 0.1 * t)
            })
            .collect()
    }

    fn max_err(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
            .fold(0.0, f64::max)
    }

    fn check(plan: &Plan<f64>, n: usize, dir: Direction, tol: f64) {
        let input = signal(n);
        let mut out = vec![Complex::ZERO; n];
        plan.execute(&input, &mut out).unwrap();
        let expected = reference::dft(&input, dir).unwrap();
        assert!(max_err(&out, &expected) < tol, "n={n} dir={dir:?}");
    }

    #[test]
    fn default_selection_matches_reference_for_every_length_up_to_300() {
        for n in 1..=300 {
            for dir in [Direction::Forward, Direction::Backward] {
                check(&Plan::new(n, dir).unwrap(), n, dir, 1e-7);
            }
        }
    }

    #[test]
    fn default_selection_uses_the_estimated_strategy() {
        let strategy = |n| {
            Plan::<f64>::new(n, Direction::Forward)
                .unwrap()
                .strategy()
                .clone()
        };
        assert_eq!(strategy(360), Strategy::CooleyTukey(vec![4, 2, 3, 3, 5]));
        assert_eq!(strategy(7), Strategy::CooleyTukey(vec![7]));
        assert_eq!(strategy(13), Strategy::CooleyTukey(vec![13]));
        assert_eq!(strategy(17), Strategy::Rader);
        assert_eq!(strategy(10_007), Strategy::Bluestein);
    }

    #[test]
    fn inapplicable_strategies_are_rejected() {
        let dir = Direction::Forward;
        assert_eq!(
            Plan::<f64>::with_strategy(12, dir, &Strategy::CooleyTukey(vec![2, 3])).unwrap_err(),
            Error::InvalidStrategy
        );
        assert_eq!(
            Plan::<f64>::with_strategy(12, dir, &Strategy::CooleyTukey(vec![1, 12])).unwrap_err(),
            Error::InvalidStrategy
        );
        assert_eq!(
            Plan::<f64>::with_strategy(12, dir, &Strategy::Rader).unwrap_err(),
            Error::InvalidStrategy
        );
        assert_eq!(
            Plan::<f64>::with_strategy(2, dir, &Strategy::Rader).unwrap_err(),
            Error::InvalidStrategy
        );
    }

    #[test]
    fn every_candidate_strategy_computes_the_same_transform() {
        for n in [1, 11, 12, 13, 30, 64, 97, 143, 210, 1001] {
            for strategy in crate::strategy::candidates(n).unwrap() {
                let plan = Plan::with_strategy(n, Direction::Forward, &strategy).unwrap();
                check(&plan, n, Direction::Forward, 1e-7);
            }
        }
    }

    #[test]
    fn rader_matches_reference_for_primes() {
        for n in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 97, 101, 257] {
            for dir in [Direction::Forward, Direction::Backward] {
                check(
                    &Plan::with_strategy(n, dir, &Strategy::Rader).unwrap(),
                    n,
                    dir,
                    1e-8,
                );
            }
        }
    }

    #[test]
    fn bluestein_matches_reference_for_arbitrary_lengths() {
        for n in [1, 2, 3, 7, 12, 30, 47, 100, 211, 509, 1000] {
            for dir in [Direction::Forward, Direction::Backward] {
                check(
                    &Plan::with_strategy(n, dir, &Strategy::Bluestein).unwrap(),
                    n,
                    dir,
                    1e-7,
                );
            }
        }
    }

    #[test]
    fn large_prime_round_trip_scales_by_n() {
        let n = 10_007;
        let input = signal(n);
        let mut freq = vec![Complex::ZERO; n];
        let mut back = vec![Complex::ZERO; n];
        Plan::new(n, Direction::Forward)
            .unwrap()
            .execute(&input, &mut freq)
            .unwrap();
        Plan::new(n, Direction::Backward)
            .unwrap()
            .execute(&freq, &mut back)
            .unwrap();
        let scale = f64::from(u32::try_from(n).unwrap());
        let expected: Vec<_> = input
            .iter()
            .map(|c| Complex::new(c.re * scale, c.im * scale))
            .collect();
        assert!(max_err(&back, &expected) < 1e-5);
    }

    #[test]
    fn f32_plan_is_accurate_to_single_precision() {
        let n = 61;
        let input: Vec<Complex<f32>> = signal(n)
            .iter()
            .map(|c| Complex::new(f32::from_f64(c.re), f32::from_f64(c.im)))
            .collect();
        let mut out = vec![Complex::ZERO; n];
        Plan::new(n, Direction::Forward)
            .unwrap()
            .execute(&input, &mut out)
            .unwrap();
        let wide: Vec<_> = input
            .iter()
            .map(|c| Complex::new(f64::from(c.re), f64::from(c.im)))
            .collect();
        let expected = reference::dft(&wide, Direction::Forward).unwrap();
        let err = out
            .iter()
            .zip(&expected)
            .map(|(x, y)| {
                (f64::from(x.re) - y.re)
                    .abs()
                    .max((f64::from(x.im) - y.im).abs())
            })
            .fold(0.0, f64::max);
        assert!(err < 1e-2, "err={err}");
    }

    #[test]
    fn scratch_api_matches_execute_and_validates_the_buffer() {
        for n in [1, 4, 12, 17, 64, 143, 360] {
            let plan = Plan::<f64>::new(n, Direction::Forward).unwrap();
            let input = signal(n);
            let mut expected = vec![Complex::ZERO; n];
            plan.execute(&input, &mut expected).unwrap();
            let mut scratch = vec![Complex::ZERO; plan.scratch_len()];
            let mut out = vec![Complex::ZERO; n];
            // Reusing the buffer across calls must not leak state between transforms.
            for _ in 0..3 {
                plan.execute_with_scratch(&input, &mut out, &mut scratch)
                    .unwrap();
                assert!(max_err(&out, &expected) < 1e-12, "n={n}");
            }
        }
        let plan = Plan::<f64>::new(64, Direction::Forward).unwrap();
        assert!(plan.scratch_len() > 0);
        let mut short = vec![Complex::ZERO; plan.scratch_len() - 1];
        let mut out = vec![Complex::ZERO; 64];
        assert_eq!(
            plan.execute_with_scratch(&signal(64), &mut out, &mut short)
                .unwrap_err(),
            Error::LengthMismatch {
                expected: 64,
                actual: 63
            }
        );
        let single = Plan::<f64>::new(5, Direction::Forward).unwrap();
        assert_eq!(single.scratch_len(), 0);
    }

    #[test]
    fn zero_length_is_rejected() {
        assert_eq!(
            Plan::<f64>::new(0, Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
    }

    #[test]
    fn mismatched_buffers_are_rejected() {
        let plan = Plan::<f64>::new(4, Direction::Forward).unwrap();
        let mut out = vec![Complex::ZERO; 4];
        assert_eq!(
            plan.execute(&signal(3), &mut out).unwrap_err(),
            Error::LengthMismatch {
                expected: 4,
                actual: 3
            }
        );
        let mut short = vec![Complex::ZERO; 2];
        assert_eq!(
            plan.execute(&signal(4), &mut short).unwrap_err(),
            Error::LengthMismatch {
                expected: 4,
                actual: 2
            }
        );
    }
}

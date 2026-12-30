//! Public plan type and kernel selection.

use crate::bluestein::Bluestein;
use crate::ct::{CooleyTukey, factorize};
use crate::rader::Rader;
use crate::{Complex, Direction, Error, Float};

/// Largest prime factor that the Cooley–Tukey kernel handles directly; its
/// generic butterfly is `O(p²)`, so larger primes use Rader or Bluestein.
const MAX_DIRECT_RADIX: usize = 13;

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
    kernel: Kernel<T>,
}

impl<T: Float> Plan<T> {
    /// Plans a transform of length `n`, choosing the kernel from its factorisation.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `n == 0`, [`Error::Overflow`] if `n` is too
    /// large to plan.
    pub fn new(n: usize, dir: Direction) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let factors = factorize(n)?;
        let kernel = if factors.last().is_none_or(|&p| p <= MAX_DIRECT_RADIX) {
            Kernel::CooleyTukey(CooleyTukey::new(n, dir)?)
        } else if factors.len() == 1 && is_smooth(n.saturating_sub(1))? {
            Kernel::Rader(Box::new(Rader::new(n, dir)?))
        } else {
            Kernel::Bluestein(Box::new(Bluestein::new(n, dir)?))
        };
        Ok(Self { n, kernel })
    }

    /// Plans with Bluestein's algorithm regardless of size (exposed for tests).
    #[cfg(test)]
    fn bluestein(n: usize, dir: Direction) -> Result<Self, Error> {
        Ok(Self {
            n,
            kernel: Kernel::Bluestein(Box::new(Bluestein::new(n, dir)?)),
        })
    }

    /// Plans with Rader's algorithm; `n` must be an odd prime (exposed for tests).
    #[cfg(test)]
    fn rader(n: usize, dir: Direction) -> Result<Self, Error> {
        Ok(Self {
            n,
            kernel: Kernel::Rader(Box::new(Rader::new(n, dir)?)),
        })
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

    /// Computes the DFT of `input` into `output`.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if either buffer differs from the planned length.
    pub fn execute(&self, input: &[Complex<T>], output: &mut [Complex<T>]) -> Result<(), Error> {
        for len in [input.len(), output.len()] {
            if len != self.n {
                return Err(Error::LengthMismatch {
                    expected: self.n,
                    actual: len,
                });
            }
        }
        match &self.kernel {
            Kernel::CooleyTukey(k) => k.execute(input, output),
            Kernel::Rader(k) => k.execute(input, output),
            Kernel::Bluestein(k) => k.execute(input, output),
        }
    }
}

/// Whether every prime factor of `n` is handled by the direct kernel.
fn is_smooth(n: usize) -> Result<bool, Error> {
    Ok(factorize(n)?.last().is_none_or(|&p| p <= MAX_DIRECT_RADIX))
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
    fn selection_picks_expected_kernels() {
        let kind = |n| match Plan::<f64>::new(n, Direction::Forward).unwrap().kernel {
            Kernel::CooleyTukey(_) => "ct",
            Kernel::Rader(_) => "rader",
            Kernel::Bluestein(_) => "bluestein",
        };
        assert_eq!(kind(360), "ct");
        assert_eq!(kind(13), "ct");
        assert_eq!(kind(17), "rader"); // 16 is smooth
        assert_eq!(kind(47), "bluestein"); // 46 = 2·23
        assert_eq!(kind(2 * 17), "bluestein"); // composite with a large prime
    }

    #[test]
    fn rader_matches_reference_for_primes() {
        for n in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 97, 101, 257] {
            for dir in [Direction::Forward, Direction::Backward] {
                check(&Plan::rader(n, dir).unwrap(), n, dir, 1e-8);
            }
        }
    }

    #[test]
    fn bluestein_matches_reference_for_arbitrary_lengths() {
        for n in [1, 2, 3, 7, 12, 30, 47, 100, 211, 509, 1000] {
            for dir in [Direction::Forward, Direction::Backward] {
                check(&Plan::bluestein(n, dir).unwrap(), n, dir, 1e-7);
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

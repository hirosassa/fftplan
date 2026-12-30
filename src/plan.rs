//! Mixed-radix Cooley–Tukey complex-to-complex plans.

use crate::codelet;
use crate::twiddle::twiddle;
use crate::{Complex, Direction, Error, Float};

/// A reusable plan for a 1D complex DFT of fixed length and direction.
///
/// The transform is unnormalised, matching FFTW: a forward followed by a
/// backward transform scales the data by `n`.
#[derive(Debug, Clone)]
pub struct Plan<T> {
    n: usize,
    dir: Direction,
    factors: Vec<usize>,
    /// `exp(±2πi j/n)` for `j` in `0..n`.
    twiddles: Vec<Complex<T>>,
}

impl<T: Float> Plan<T> {
    /// Plans a transform of length `n`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `n == 0`, [`Error::Overflow`] if `n` is too
    /// large to build twiddles for.
    pub fn new(n: usize, dir: Direction) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let twiddles = (0..n)
            .map(|j| twiddle(j, n, dir))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            n,
            dir,
            factors: radices(factorize(n)?),
            twiddles,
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
        self.transform(input, output, &self.factors, 1)
    }

    fn twiddle_at(&self, index: usize) -> Result<Complex<T>, Error> {
        let index = index.checked_rem(self.n).ok_or(Error::InvalidLength)?;
        self.twiddles.get(index).copied().ok_or(Error::Overflow)
    }

    /// `p`-point DFT of `x` into `y`, via a codelet when one exists and a
    /// direct `O(p²)` sum otherwise. `p_stride` steps the twiddle table by `n/p`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    fn butterfly(
        &self,
        x: &[Complex<T>],
        y: &mut [Complex<T>],
        p_stride: usize,
    ) -> Result<(), Error> {
        if codelet::apply(x, y, self.dir) {
            return Ok(());
        }
        let p = x.len();
        for (q, out) in y.iter_mut().enumerate() {
            let mut sum = Complex::ZERO;
            for (r, &t) in x.iter().enumerate() {
                let rq = r.checked_mul(q).ok_or(Error::Overflow)?;
                let rq = rq.checked_rem(p).ok_or(Error::InvalidLength)?;
                let index = rq.checked_mul(p_stride).ok_or(Error::Overflow)?;
                sum = sum + t * self.twiddle_at(index)?;
            }
            *out = sum;
        }
        Ok(())
    }

    /// Decimation-in-time step: split `input` into `p` interleaved
    /// subsequences, transform each, then combine with a `p`-point DFT per
    /// output column. `stride` is `self.n / input.len()`, the step through the
    /// twiddle table that yields roots of unity of the current length.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    fn transform(
        &self,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
        factors: &[usize],
        stride: usize,
    ) -> Result<(), Error> {
        let Some((&p, rest)) = factors.split_first() else {
            for (o, &i) in output.iter_mut().zip(input) {
                *o = i;
            }
            return Ok(());
        };
        let m = input
            .len()
            .checked_div(p)
            .filter(|&m| m > 0)
            .ok_or(Error::InvalidLength)?;
        let sub_stride = stride.checked_mul(p).ok_or(Error::Overflow)?;
        for (r, chunk) in output.chunks_exact_mut(m).enumerate() {
            let gathered: Vec<_> = input.iter().skip(r).step_by(p).copied().collect();
            self.transform(&gathered, chunk, rest, sub_stride)?;
        }

        // Root-of-unity step for the p-point butterfly: W_p^j = W_n^{j * n/p}.
        let p_stride = stride.checked_mul(m).ok_or(Error::Overflow)?;
        let mut scaled = Vec::with_capacity(p);
        let mut spread = vec![Complex::ZERO; p];
        for k in 0..m {
            scaled.clear();
            for (r, chunk) in output.chunks_exact(m).enumerate() {
                let y = chunk.get(k).copied().ok_or(Error::Overflow)?;
                let index = r
                    .checked_mul(k)
                    .and_then(|rk| rk.checked_mul(stride))
                    .ok_or(Error::Overflow)?;
                scaled.push(y * self.twiddle_at(index)?);
            }
            self.butterfly(&scaled, &mut spread, p_stride)?;
            for (chunk, &v) in output.chunks_exact_mut(m).zip(&spread) {
                *chunk.get_mut(k).ok_or(Error::Overflow)? = v;
            }
        }
        Ok(())
    }
}

/// Merges pairs of factors 2 into radix-4 stages (fewer passes, cheaper butterflies).
fn radices(primes: Vec<usize>) -> Vec<usize> {
    let twos = primes.iter().filter(|&&p| p == 2).count();
    let fours = twos.checked_div(2).unwrap_or(0);
    let leftover_two = twos.checked_rem(2).unwrap_or(0);
    let mut out = vec![4; fours];
    out.extend(core::iter::repeat_n(2, leftover_two));
    out.extend(primes.into_iter().filter(|&p| p != 2));
    out
}

/// Prime factors of `n` in ascending order.
fn factorize(n: usize) -> Result<Vec<usize>, Error> {
    let mut factors = Vec::new();
    let mut rest = n;
    let mut p = 2_usize;
    while p.checked_mul(p).ok_or(Error::Overflow)? <= rest {
        if rest.checked_rem(p).ok_or(Error::InvalidLength)? == 0 {
            factors.push(p);
            rest = rest.checked_div(p).ok_or(Error::InvalidLength)?;
        } else {
            p = p.checked_add(1).ok_or(Error::Overflow)?;
        }
    }
    if rest > 1 {
        factors.push(rest);
    }
    Ok(factors)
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

    #[test]
    fn matches_reference_for_all_small_lengths_both_directions() {
        for n in 1..=130 {
            for dir in [Direction::Forward, Direction::Backward] {
                let input = signal(n);
                let mut out = vec![Complex::ZERO; n];
                Plan::new(n, dir)
                    .unwrap()
                    .execute(&input, &mut out)
                    .unwrap();
                let expected = reference::dft(&input, dir).unwrap();
                assert!(max_err(&out, &expected) < 1e-8, "n={n} dir={dir:?}");
            }
        }
    }

    #[test]
    fn matches_reference_for_composite_and_prime_lengths() {
        for n in [210, 256, 343, 360, 509] {
            let input = signal(n);
            let mut out = vec![Complex::ZERO; n];
            Plan::new(n, Direction::Forward)
                .unwrap()
                .execute(&input, &mut out)
                .unwrap();
            let expected = reference::dft(&input, Direction::Forward).unwrap();
            assert!(max_err(&out, &expected) < 1e-7, "n={n}");
        }
    }

    #[test]
    fn f32_plan_is_accurate_to_single_precision() {
        let n = 64;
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
        assert!(err < 1e-3, "err={err}");
    }

    #[test]
    fn forward_then_backward_scales_by_n() {
        let n = 96;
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
        assert!(max_err(&back, &expected) < 1e-8);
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

    #[test]
    fn radix_grouping_merges_pairs_of_twos() {
        assert_eq!(radices(vec![2, 2, 2, 3, 3, 5]), vec![4, 2, 3, 3, 5]);
        assert_eq!(radices(vec![2, 2, 2, 2]), vec![4, 4]);
        assert_eq!(radices(vec![97]), vec![97]);
    }

    #[test]
    fn factorization_is_ascending_prime_decomposition() {
        assert_eq!(factorize(360).unwrap(), vec![2, 2, 2, 3, 3, 5]);
        assert_eq!(factorize(97).unwrap(), vec![97]);
        assert_eq!(factorize(1).unwrap(), Vec::<usize>::new());
    }
}

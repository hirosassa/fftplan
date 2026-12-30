//! Slow `O(n²)` reference DFT used as the correctness oracle for every fast path.

use crate::twiddle::twiddle;
use crate::{Complex, Direction, Error, Float};

/// Unnormalised DFT of `input`; applying both directions scales by `n`, as in FFTW.
///
/// # Errors
///
/// Returns [`Error::InvalidLength`] for empty input and [`Error::Overflow`] if
/// the length cannot be indexed.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
pub(crate) fn dft<T: Float>(
    input: &[Complex<T>],
    dir: Direction,
) -> Result<Vec<Complex<T>>, Error> {
    let n = input.len();
    if n == 0 {
        return Err(Error::InvalidLength);
    }
    (0..n)
        .map(|k| {
            input
                .iter()
                .enumerate()
                .try_fold(Complex::ZERO, |acc, (j, &x)| {
                    let jk = j.checked_mul(k).ok_or(Error::Overflow)?;
                    Ok(acc + x * twiddle(jk, n, dir)?)
                })
        })
        .collect()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex<f64> {
        Complex::new(re, im)
    }

    fn assert_close(actual: &[Complex<f64>], expected: &[Complex<f64>]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a.re - e.re).abs() < 1e-12 && (a.im - e.im).abs() < 1e-12,
                "{a:?} != {e:?}"
            );
        }
    }

    #[test]
    fn length_one_is_identity() {
        let out = dft(&[c(3.0, -2.0)], Direction::Forward).unwrap();
        assert_close(&out, &[c(3.0, -2.0)]);
    }

    #[test]
    fn length_two_is_sum_and_difference() {
        let out = dft(&[c(1.0, 0.0), c(2.0, 0.0)], Direction::Forward).unwrap();
        assert_close(&out, &[c(3.0, 0.0), c(-1.0, 0.0)]);
    }

    #[test]
    fn length_four_forward_matches_hand_computation() {
        let input = [c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0), c(4.0, 0.0)];
        let out = dft(&input, Direction::Forward).unwrap();
        assert_close(
            &out,
            &[c(10.0, 0.0), c(-2.0, 2.0), c(-2.0, 0.0), c(-2.0, -2.0)],
        );
    }

    #[test]
    fn backward_flips_the_sign_of_the_exponent() {
        let input = [c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0), c(4.0, 0.0)];
        let out = dft(&input, Direction::Backward).unwrap();
        assert_close(
            &out,
            &[c(10.0, 0.0), c(-2.0, -2.0), c(-2.0, 0.0), c(-2.0, 2.0)],
        );
    }

    #[test]
    fn forward_then_backward_scales_by_n() {
        let input: Vec<_> = (0..7)
            .map(|i| c(f64::from(i), f64::from(i * i % 5)))
            .collect();
        let back = dft(
            &dft(&input, Direction::Forward).unwrap(),
            Direction::Backward,
        )
        .unwrap();
        let expected: Vec<_> = input.iter().map(|x| c(x.re * 7.0, x.im * 7.0)).collect();
        assert_close(&back, &expected);
    }

    #[test]
    fn empty_input_is_rejected() {
        assert_eq!(
            dft::<f64>(&[], Direction::Forward),
            Err(Error::InvalidLength)
        );
    }
}

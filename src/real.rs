//! Real-input transforms: `r2c` (real to half-spectrum) and `c2r` (its inverse).
//!
//! For even `n` the real signal is packed into a complex signal of length
//! `n/2` (even samples as real parts, odd samples as imaginary parts) and
//! untangled afterwards, halving the work. Odd `n` falls back to a full
//! complex transform.

use crate::error::check_len;
use crate::twiddle::twiddle;
use crate::{Complex, Direction, Error, Float, Plan};

/// Number of complex outputs of an `n`-point real transform: `n/2 + 1`.
fn half_len(n: usize) -> Result<usize, Error> {
    n.checked_div(2)
        .and_then(|h| h.checked_add(1))
        .ok_or(Error::Overflow)
}

/// `exp(-2πi k/n)` for `k` in `0..=n/2`.
fn forward_roots<T: Float>(n: usize) -> Result<Vec<Complex<T>>, Error> {
    (0..half_len(n)?)
        .map(|k| twiddle(k, n, Direction::Forward))
        .collect()
}

#[derive(Debug, Clone)]
enum Layout<T> {
    /// Even `n`: a length-`n/2` complex plan plus the untangling roots.
    Packed {
        half: Plan<T>,
        roots: Vec<Complex<T>>,
    },
    /// Odd `n`: a full-length complex plan.
    Full(Plan<T>),
}

/// Plan for a real-to-complex forward DFT producing `n/2 + 1` bins.
#[derive(Debug, Clone)]
pub struct R2cPlan<T> {
    n: usize,
    layout: Layout<T>,
}

impl<T: Float> R2cPlan<T> {
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `n == 0`.
    pub fn new(n: usize) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let layout = if n.checked_rem(2) == Some(0) {
            let h = n.checked_div(2).ok_or(Error::InvalidLength)?;
            Layout::Packed {
                half: Plan::new(h, Direction::Forward)?,
                roots: forward_roots(n)?,
            }
        } else {
            Layout::Full(Plan::new(n, Direction::Forward)?)
        };
        Ok(Self { n, layout })
    }

    /// Number of real inputs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false`: plans have non-zero length.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Computes bins `0..=n/2` of the forward DFT of `input`.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] unless `input.len() == n` and
    /// `output.len() == n/2 + 1`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    pub fn execute(&self, input: &[T], output: &mut [Complex<T>]) -> Result<(), Error> {
        check_len(self.n, input.len())?;
        check_len(half_len(self.n)?, output.len())?;
        match &self.layout {
            Layout::Full(plan) => {
                let x: Vec<_> = input.iter().map(|&r| Complex::new(r, T::ZERO)).collect();
                let mut full = vec![Complex::ZERO; self.n];
                plan.execute(&x, &mut full)?;
                for (o, v) in output.iter_mut().zip(full) {
                    *o = v;
                }
            }
            Layout::Packed { half, roots } => {
                let h = self.n.checked_div(2).ok_or(Error::InvalidLength)?;
                let packed: Vec<_> = input
                    .chunks_exact(2)
                    .filter_map(|c| match c {
                        &[re, im] => Some(Complex::new(re, im)),
                        _ => None,
                    })
                    .collect();
                let mut z = vec![Complex::ZERO; h];
                half.execute(&packed, &mut z)?;
                let half_scale = T::from_f64(0.5);
                for ((k, o), &w) in output.iter_mut().enumerate().zip(roots) {
                    let zk = z.get(k.checked_rem(h).ok_or(Error::InvalidLength)?);
                    let mirror = h.checked_sub(k).ok_or(Error::Overflow)?;
                    let zm = z.get(mirror.checked_rem(h).ok_or(Error::InvalidLength)?);
                    let (Some(&zk), Some(&zm)) = (zk, zm) else {
                        return Err(Error::Overflow);
                    };
                    let zm = zm.conj();
                    let even = (zk + zm).scale(half_scale);
                    let odd = (zk - zm).scale(half_scale).times_neg_i();
                    *o = even + w * odd;
                }
            }
        }
        Ok(())
    }
}

/// Plan for the unnormalised inverse of [`R2cPlan`]: `n/2 + 1` Hermitian bins to `n` reals.
///
/// Like FFTW's `c2r`, the imaginary parts of the DC (and, for even `n`,
/// Nyquist) bins are assumed zero, and `r2c` followed by `c2r` scales by `n`.
#[derive(Debug, Clone)]
pub struct C2rPlan<T> {
    n: usize,
    layout: Layout<T>,
}

impl<T: Float> C2rPlan<T> {
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `n == 0`.
    pub fn new(n: usize) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let layout = if n.checked_rem(2) == Some(0) {
            let h = n.checked_div(2).ok_or(Error::InvalidLength)?;
            Layout::Packed {
                half: Plan::new(h, Direction::Backward)?,
                roots: forward_roots(n)?,
            }
        } else {
            Layout::Full(Plan::new(n, Direction::Backward)?)
        };
        Ok(Self { n, layout })
    }

    /// Number of real outputs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false`: plans have non-zero length.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Reconstructs `n` reals (scaled by `n`) from bins `0..=n/2`.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] unless `input.len() == n/2 + 1` and
    /// `output.len() == n`.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    pub fn execute(&self, input: &[Complex<T>], output: &mut [T]) -> Result<(), Error> {
        check_len(half_len(self.n)?, input.len())?;
        check_len(self.n, output.len())?;
        match &self.layout {
            Layout::Full(plan) => {
                // Rebuild the conjugate-symmetric upper half of the spectrum.
                let full = (0..self.n)
                    .map(|j| {
                        let upper = j.checked_mul(2).ok_or(Error::Overflow)? >= self.n;
                        let idx = if upper {
                            self.n.checked_sub(j).ok_or(Error::Overflow)?
                        } else {
                            j
                        };
                        let v = input.get(idx).copied().ok_or(Error::Overflow)?;
                        Ok(if upper { v.conj() } else { v })
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                let mut x = vec![Complex::ZERO; self.n];
                plan.execute(&full, &mut x)?;
                for (o, v) in output.iter_mut().zip(x) {
                    *o = v.re;
                }
            }
            Layout::Packed { half, roots } => {
                let h = self.n.checked_div(2).ok_or(Error::InvalidLength)?;
                let half_scale = T::from_f64(0.5);
                let z = (0..h)
                    .map(|k| {
                        let mirror = h.checked_sub(k).ok_or(Error::Overflow)?;
                        let (Some(&xk), Some(&xm), Some(&w)) =
                            (input.get(k), input.get(mirror), roots.get(k))
                        else {
                            return Err(Error::Overflow);
                        };
                        // Like FFTW, treat the DC and Nyquist bins as purely real.
                        let xk = if k == 0 {
                            Complex::new(xk.re, T::ZERO)
                        } else {
                            xk
                        };
                        let xm = if mirror == h {
                            Complex::new(xm.re, T::ZERO)
                        } else {
                            xm
                        };
                        let xm = xm.conj();
                        let even = (xk + xm).scale(half_scale);
                        let odd = ((xk - xm) * w.conj()).scale(half_scale);
                        Ok(even + odd.times_i())
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                let mut packed = vec![Complex::ZERO; h];
                half.execute(&z, &mut packed)?;
                let two = T::from_f64(2.0);
                for (pair, v) in output.chunks_exact_mut(2).zip(packed) {
                    if let [even, odd] = pair {
                        *even = v.re * two;
                        *odd = v.im * two;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use crate::reference;

    fn real_signal(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                (t * 0.41).sin() + 0.3 * (t * 2.9).cos() - 0.05 * t
            })
            .collect()
    }

    #[test]
    fn r2c_matches_the_lower_half_of_the_complex_dft() {
        for n in (1..=70).chain([97, 128, 210, 509, 1000]) {
            let x = real_signal(n);
            let mut out = vec![Complex::ZERO; n / 2 + 1];
            R2cPlan::new(n).unwrap().execute(&x, &mut out).unwrap();
            let as_complex: Vec<_> = x.iter().map(|&r| Complex::new(r, 0.0)).collect();
            let expected = reference::dft(&as_complex, Direction::Forward).unwrap();
            for (k, (a, e)) in out.iter().zip(&expected).enumerate() {
                assert!(
                    (a.re - e.re).abs() < 1e-8 && (a.im - e.im).abs() < 1e-8,
                    "n={n} k={k}: {a:?} vs {e:?}"
                );
            }
        }
    }

    #[test]
    fn c2r_after_r2c_scales_by_n() {
        for n in (1..=70).chain([97, 128, 210, 509, 1000]) {
            let x = real_signal(n);
            let mut spec = vec![Complex::ZERO; n / 2 + 1];
            R2cPlan::new(n).unwrap().execute(&x, &mut spec).unwrap();
            let mut back = vec![0.0; n];
            C2rPlan::new(n).unwrap().execute(&spec, &mut back).unwrap();
            let scale = f64::from(u32::try_from(n).unwrap());
            for (i, (b, r)) in back.iter().zip(&x).enumerate() {
                assert!(
                    (b - r * scale).abs() < 1e-7 * scale,
                    "n={n} i={i}: {b} vs {}",
                    r * scale
                );
            }
        }
    }

    #[test]
    fn c2r_ignores_imaginary_parts_of_dc_and_nyquist_for_both_parities() {
        for n in [4, 5, 8, 9] {
            let h = n / 2;
            let mut spec = vec![Complex::ZERO; h + 1];
            if let Some(dc) = spec.first_mut() {
                *dc = Complex::new(0.0, 1.0);
            }
            if n % 2 == 0 {
                if let Some(nyquist) = spec.last_mut() {
                    *nyquist = Complex::new(0.0, 1.0);
                }
            }
            let mut out = vec![1.0_f64; n];
            C2rPlan::new(n).unwrap().execute(&spec, &mut out).unwrap();
            assert!(out.iter().all(|v| v.abs() < 1e-12), "n={n}: {out:?}");
        }
    }

    #[test]
    fn f32_round_trip() {
        let n = 64;
        let x: Vec<f32> = real_signal(n).iter().map(|&v| f32::from_f64(v)).collect();
        let mut spec = vec![Complex::ZERO; n / 2 + 1];
        R2cPlan::new(n).unwrap().execute(&x, &mut spec).unwrap();
        let mut back = vec![0.0_f32; n];
        C2rPlan::new(n).unwrap().execute(&spec, &mut back).unwrap();
        for (b, r) in back.iter().zip(&x) {
            assert!((b - r * 64.0).abs() < 1e-2);
        }
    }

    #[test]
    fn invalid_sizes_are_rejected() {
        assert_eq!(R2cPlan::<f64>::new(0).unwrap_err(), Error::InvalidLength);
        assert_eq!(C2rPlan::<f64>::new(0).unwrap_err(), Error::InvalidLength);
        let plan = R2cPlan::<f64>::new(8).unwrap();
        let mut out = vec![Complex::ZERO; 5];
        assert_eq!(
            plan.execute(&[0.0; 7], &mut out).unwrap_err(),
            Error::LengthMismatch {
                expected: 8,
                actual: 7
            }
        );
        let mut short = vec![Complex::ZERO; 4];
        assert_eq!(
            plan.execute(&[0.0; 8], &mut short).unwrap_err(),
            Error::LengthMismatch {
                expected: 5,
                actual: 4
            }
        );
        let inverse = C2rPlan::<f64>::new(8).unwrap();
        let mut reals = vec![0.0; 8];
        assert_eq!(
            inverse
                .execute(&[Complex::ZERO; 4], &mut reals)
                .unwrap_err(),
            Error::LengthMismatch {
                expected: 5,
                actual: 4
            }
        );
    }
}

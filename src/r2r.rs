//! Real-to-real transforms: the DCT-II/III (`REDFT10`/`REDFT01`) and DST-II/III
//! (`RODFT10`/`RODFT01`) in FFTW's unnormalised convention.
//!
//! All four reduce to a length-`n` complex FFT of a reordered signal (Makhoul's
//! algorithm); the DSTs reuse the DCTs through sign/reversal identities.

use crate::twiddle::twiddle;
use crate::{Complex, Direction, Error, Float, Plan};

/// Which real-to-real transform to compute. With `x` the input of length `n`:
///
/// * `Redft10` (DCT-II): `Y[k] = 2 Σ x[j] cos(π (j + ½) k / n)`
/// * `Redft01` (DCT-III): `Y[k] = x[0] + 2 Σ_{j≥1} x[j] cos(π j (k + ½) / n)`
/// * `Rodft10` (DST-II): `Y[k] = 2 Σ x[j] sin(π (j + ½) (k + 1) / n)`
/// * `Rodft01` (DST-III): `Y[k] = (-1)^k x[n-1] + 2 Σ_{j<n-1} x[j] sin(π (j + 1) (k + ½) / n)`
///
/// `Redft10` followed by `Redft01` (and `Rodft10` by `Rodft01`) scales by `2n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum R2rKind {
    Redft10,
    Redft01,
    Rodft10,
    Rodft01,
}

/// Plan for a real-to-real transform of fixed length and kind.
#[derive(Debug, Clone)]
pub struct R2rPlan<T> {
    n: usize,
    kind: R2rKind,
    plan: Plan<T>,
    /// `exp(-iπk/(2n))` for `k` in `0..n`.
    phases: Vec<Complex<T>>,
}

impl<T: Float> R2rPlan<T> {
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `n == 0`.
    pub fn new(n: usize, kind: R2rKind) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let dir = match kind {
            R2rKind::Redft10 | R2rKind::Rodft10 => Direction::Forward,
            R2rKind::Redft01 | R2rKind::Rodft01 => Direction::Backward,
        };
        let quarter = n.checked_mul(4).ok_or(Error::Overflow)?;
        let phases = (0..n)
            .map(|k| twiddle(k, quarter, Direction::Forward))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            n,
            kind,
            plan: Plan::new(n, dir)?,
            phases,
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

    /// Computes the transform of `input` into `output`.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if either buffer differs from the planned length.
    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    pub fn execute(&self, input: &[T], output: &mut [T]) -> Result<(), Error> {
        for len in [input.len(), output.len()] {
            if len != self.n {
                return Err(Error::LengthMismatch {
                    expected: self.n,
                    actual: len,
                });
            }
        }
        let x: Vec<Complex<T>> = input.iter().map(|&r| Complex::new(r, T::ZERO)).collect();
        let y = match self.kind {
            R2rKind::Redft10 => self.dct2(&x)?,
            R2rKind::Redft01 => self.dct3(&x)?,
            R2rKind::Rodft10 => {
                // DST-II(x)[k] = DCT-II((-1)^j x[j])[n-1-k]
                let signed: Vec<_> = x
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| if j % 2 == 1 { -v } else { v })
                    .collect();
                let mut y = self.dct2(&signed)?;
                y.reverse();
                y
            }
            R2rKind::Rodft01 => {
                // DST-III(x)[k] = (-1)^k DCT-III(reverse x)[k]
                let reversed: Vec<_> = x.iter().rev().copied().collect();
                let mut y = self.dct3(&reversed)?;
                for (k, v) in y.iter_mut().enumerate() {
                    if k % 2 == 1 {
                        *v = -*v;
                    }
                }
                y
            }
        };
        for (o, v) in output.iter_mut().zip(y) {
            *o = v.re;
        }
        Ok(())
    }

    /// `2 Re(e^{-iπk/2n} FFT(v)[k])` where `v` interleaves the even samples
    /// forwards and the odd samples backwards.
    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    fn dct2(&self, x: &[Complex<T>]) -> Result<Vec<Complex<T>>, Error> {
        let mut v = vec![Complex::ZERO; self.n];
        for (j, &s) in x.iter().step_by(2).enumerate() {
            *v.get_mut(j).ok_or(Error::Overflow)? = s;
        }
        for (j, &s) in x.iter().skip(1).step_by(2).enumerate() {
            let at = self
                .n
                .checked_sub(1)
                .and_then(|last| last.checked_sub(j))
                .ok_or(Error::Overflow)?;
            *v.get_mut(at).ok_or(Error::Overflow)? = s;
        }
        let mut spectrum = vec![Complex::ZERO; self.n];
        self.plan.execute(&v, &mut spectrum)?;
        let two = T::from_f64(2.0);
        Ok(spectrum
            .iter()
            .zip(&self.phases)
            .map(|(&s, &w)| Complex::new((s * w).re * two, T::ZERO))
            .collect())
    }

    /// Inverse of [`Self::dct2`] up to the factor `2n`: rebuilds the spectrum
    /// from `c[k] - i·c[n-k]`, runs a backward FFT and undoes the interleaving.
    #[expect(clippy::arithmetic_side_effects, reason = "float math cannot overflow")]
    fn dct3(&self, c: &[Complex<T>]) -> Result<Vec<Complex<T>>, Error> {
        let mut w = Vec::with_capacity(self.n);
        for (k, (&ck, &phase)) in c.iter().zip(&self.phases).enumerate() {
            if k == 0 {
                w.push(ck);
                continue;
            }
            let mirror = self.n.checked_sub(k).ok_or(Error::Overflow)?;
            let cm = c.get(mirror).copied().ok_or(Error::Overflow)?;
            w.push(Complex::new(ck.re, -cm.re) * phase.conj());
        }
        let mut v = vec![Complex::ZERO; self.n];
        self.plan.execute(&w, &mut v)?;
        let mut y = vec![Complex::ZERO; self.n];
        for (j, slot) in y.iter_mut().step_by(2).enumerate() {
            *slot = v.get(j).copied().ok_or(Error::Overflow)?;
        }
        for (j, slot) in y.iter_mut().skip(1).step_by(2).enumerate() {
            let at = self
                .n
                .checked_sub(1)
                .and_then(|last| last.checked_sub(j))
                .ok_or(Error::Overflow)?;
            *slot = v.get(at).copied().ok_or(Error::Overflow)?;
        }
        Ok(y)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "test code"
)]
mod tests {
    use super::*;

    fn real_signal(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                (t * 0.53).sin() + 0.2 * (t * 1.7).cos() - 0.03 * t
            })
            .collect()
    }

    /// The textbook definitions from the [`R2rKind`] docs.
    fn definition(x: &[f64], kind: R2rKind) -> Vec<f64> {
        let n = x.len();
        let nf = f64::from(u32::try_from(n).unwrap());
        let pi = core::f64::consts::PI;
        let f = |v: usize| f64::from(u32::try_from(v).unwrap());
        (0..n)
            .map(|k| match kind {
                R2rKind::Redft10 => {
                    2.0 * (0..n)
                        .map(|j| x[j] * (pi * (f(j) + 0.5) * f(k) / nf).cos())
                        .sum::<f64>()
                }
                R2rKind::Redft01 => {
                    x[0] + 2.0
                        * (1..n)
                            .map(|j| x[j] * (pi * f(j) * (f(k) + 0.5) / nf).cos())
                            .sum::<f64>()
                }
                R2rKind::Rodft10 => {
                    2.0 * (0..n)
                        .map(|j| x[j] * (pi * (f(j) + 0.5) * (f(k) + 1.0) / nf).sin())
                        .sum::<f64>()
                }
                R2rKind::Rodft01 => {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    sign * x[n - 1]
                        + 2.0
                            * (0..n - 1)
                                .map(|j| x[j] * (pi * (f(j) + 1.0) * (f(k) + 0.5) / nf).sin())
                                .sum::<f64>()
                }
            })
            .collect()
    }

    const KINDS: [R2rKind; 4] = [
        R2rKind::Redft10,
        R2rKind::Redft01,
        R2rKind::Rodft10,
        R2rKind::Rodft01,
    ];

    #[test]
    fn all_kinds_match_their_definitions() {
        for n in (1..=40).chain([64, 97, 210]) {
            for kind in KINDS {
                let x = real_signal(n);
                let mut y = vec![0.0; n];
                R2rPlan::new(n, kind).unwrap().execute(&x, &mut y).unwrap();
                for (k, (a, e)) in y.iter().zip(definition(&x, kind)).enumerate() {
                    assert!((a - e).abs() < 1e-8, "{kind:?} n={n} k={k}: {a} vs {e}");
                }
            }
        }
    }

    #[test]
    fn type_two_followed_by_type_three_scales_by_two_n() {
        for (forward, backward) in [
            (R2rKind::Redft10, R2rKind::Redft01),
            (R2rKind::Rodft10, R2rKind::Rodft01),
        ] {
            for n in [1, 2, 7, 16, 33, 100] {
                let x = real_signal(n);
                let mut freq = vec![0.0; n];
                let mut back = vec![0.0; n];
                R2rPlan::new(n, forward)
                    .unwrap()
                    .execute(&x, &mut freq)
                    .unwrap();
                R2rPlan::new(n, backward)
                    .unwrap()
                    .execute(&freq, &mut back)
                    .unwrap();
                let scale = 2.0 * f64::from(u32::try_from(n).unwrap());
                for (b, r) in back.iter().zip(&x) {
                    assert!((b - r * scale).abs() < 1e-8 * scale, "{forward:?} n={n}");
                }
            }
        }
    }

    #[test]
    fn f32_dct_is_accurate_to_single_precision() {
        let n = 32;
        let x64 = real_signal(n);
        let x: Vec<f32> = x64.iter().map(|&v| f32::from_f64(v)).collect();
        let mut y = vec![0.0_f32; n];
        R2rPlan::new(n, R2rKind::Redft10)
            .unwrap()
            .execute(&x, &mut y)
            .unwrap();
        for (a, e) in y.iter().zip(definition(&x64, R2rKind::Redft10)) {
            assert!((f64::from(*a) - e).abs() < 1e-3);
        }
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert_eq!(
            R2rPlan::<f64>::new(0, R2rKind::Redft10).unwrap_err(),
            Error::InvalidLength
        );
        let plan = R2rPlan::<f64>::new(4, R2rKind::Redft10).unwrap();
        assert_eq!(
            plan.execute(&[0.0; 3], &mut [0.0; 4]).unwrap_err(),
            Error::LengthMismatch {
                expected: 4,
                actual: 3
            }
        );
        assert_eq!(
            plan.execute(&[0.0; 4], &mut [0.0; 5]).unwrap_err(),
            Error::LengthMismatch {
                expected: 4,
                actual: 5
            }
        );
    }
}

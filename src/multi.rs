//! Strided/batched ("guru"-style) and multi-dimensional complex transforms.

use crate::{Complex, Direction, Error, Float, Plan};

/// Transforms one strided line of `data` in place through the scratch buffers.
fn transform_line<T: Float>(
    plan: &Plan<T>,
    data: &mut [Complex<T>],
    base: usize,
    stride: usize,
    gathered: &mut [Complex<T>],
    transformed: &mut [Complex<T>],
) -> Result<(), Error> {
    for (i, slot) in gathered.iter_mut().enumerate() {
        let at = i
            .checked_mul(stride)
            .and_then(|o| o.checked_add(base))
            .ok_or(Error::Overflow)?;
        *slot = data.get(at).copied().ok_or(Error::Overflow)?;
    }
    plan.execute(gathered, transformed)?;
    for (i, &v) in transformed.iter().enumerate() {
        let at = i
            .checked_mul(stride)
            .and_then(|o| o.checked_add(base))
            .ok_or(Error::Overflow)?;
        *data.get_mut(at).ok_or(Error::Overflow)? = v;
    }
    Ok(())
}

/// Many identical 1D transforms over a strided in-memory layout, as in FFTW's
/// `fftw_plan_many_dft`: element `i` of transform `b` lives at `b*dist + i*stride`.
#[derive(Debug, Clone)]
pub struct PlanMany<T> {
    plan: Plan<T>,
    stride: usize,
    dist: usize,
    howmany: usize,
    required: usize,
}

impl<T: Float> PlanMany<T> {
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `n`, `stride`, or `howmany` is zero;
    /// [`Error::Overflow`] if the layout does not fit in `usize`.
    pub fn new(
        n: usize,
        stride: usize,
        dist: usize,
        howmany: usize,
        dir: Direction,
    ) -> Result<Self, Error> {
        if stride == 0 || howmany == 0 {
            return Err(Error::InvalidLength);
        }
        let last_line = howmany
            .checked_sub(1)
            .and_then(|b| b.checked_mul(dist))
            .ok_or(Error::Overflow)?;
        let last_elem = n
            .checked_sub(1)
            .and_then(|i| i.checked_mul(stride))
            .ok_or(Error::InvalidLength)?;
        let required = last_line
            .checked_add(last_elem)
            .and_then(|e| e.checked_add(1))
            .ok_or(Error::Overflow)?;
        Ok(Self {
            plan: Plan::new(n, dir)?,
            stride,
            dist,
            howmany,
            required,
        })
    }

    /// Smallest buffer length the layout addresses.
    #[must_use]
    pub fn required_len(&self) -> usize {
        self.required
    }

    /// Transforms every line of `data` in place.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if `data` is shorter than [`Self::required_len`].
    pub fn execute_inplace(&self, data: &mut [Complex<T>]) -> Result<(), Error> {
        if data.len() < self.required {
            return Err(Error::LengthMismatch {
                expected: self.required,
                actual: data.len(),
            });
        }
        let n = self.plan.len();
        let mut gathered = vec![Complex::ZERO; n];
        let mut transformed = vec![Complex::ZERO; n];
        for b in 0..self.howmany {
            let base = b.checked_mul(self.dist).ok_or(Error::Overflow)?;
            transform_line(
                &self.plan,
                data,
                base,
                self.stride,
                &mut gathered,
                &mut transformed,
            )?;
        }
        Ok(())
    }
}

/// Row-major N-dimensional complex DFT (the last dimension is contiguous).
#[derive(Debug, Clone)]
pub struct PlanNd<T> {
    dims: Vec<usize>,
    total: usize,
    axes: Vec<Plan<T>>,
}

impl<T: Float> PlanNd<T> {
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `dims` is empty or contains a zero;
    /// [`Error::Overflow`] if the element count does not fit in `usize`.
    pub fn new(dims: &[usize], dir: Direction) -> Result<Self, Error> {
        if dims.is_empty() {
            return Err(Error::InvalidLength);
        }
        let total = dims
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or(Error::Overflow)?;
        let axes = dims
            .iter()
            .map(|&d| Plan::new(d, dir))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            dims: dims.to_vec(),
            total,
            axes,
        })
    }

    /// Total number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.total
    }

    /// Always `false`: plans have non-zero size.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Out-of-place transform.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if either buffer differs from the element count.
    pub fn execute(&self, input: &[Complex<T>], output: &mut [Complex<T>]) -> Result<(), Error> {
        if input.len() != self.total {
            return Err(Error::LengthMismatch {
                expected: self.total,
                actual: input.len(),
            });
        }
        if output.len() != self.total {
            return Err(Error::LengthMismatch {
                expected: self.total,
                actual: output.len(),
            });
        }
        output.copy_from_slice(input);
        self.execute_inplace(output)
    }

    /// In-place transform.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if `data` differs from the element count.
    pub fn execute_inplace(&self, data: &mut [Complex<T>]) -> Result<(), Error> {
        if data.len() != self.total {
            return Err(Error::LengthMismatch {
                expected: self.total,
                actual: data.len(),
            });
        }
        for (axis, plan) in self.axes.iter().enumerate() {
            let dim = *self.dims.get(axis).ok_or(Error::Overflow)?;
            let inner = self
                .dims
                .iter()
                .skip(axis.checked_add(1).ok_or(Error::Overflow)?)
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or(Error::Overflow)?;
            let outer = self
                .total
                .checked_div(dim.checked_mul(inner).ok_or(Error::Overflow)?)
                .ok_or(Error::InvalidLength)?;
            let block = dim.checked_mul(inner).ok_or(Error::Overflow)?;
            let mut gathered = vec![Complex::ZERO; dim];
            let mut transformed = vec![Complex::ZERO; dim];
            for o in 0..outer {
                for i in 0..inner {
                    let base = o
                        .checked_mul(block)
                        .and_then(|v| v.checked_add(i))
                        .ok_or(Error::Overflow)?;
                    transform_line(plan, data, base, inner, &mut gathered, &mut transformed)?;
                }
            }
        }
        Ok(())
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
    use crate::reference;
    use crate::twiddle::twiddle;

    fn signal(n: usize, phase: f64) -> Vec<Complex<f64>> {
        (0..n)
            .map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                Complex::new((t * 0.37 + phase).sin() + 0.1 * t, (t * 1.3 - phase).cos())
            })
            .collect()
    }

    fn close(a: &[Complex<f64>], b: &[Complex<f64>], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!(
                (x.re - y.re).abs() < tol && (x.im - y.im).abs() < tol,
                "{x:?} vs {y:?}"
            );
        }
    }

    /// Direct multi-dimensional DFT from the definition.
    fn naive_nd(x: &[Complex<f64>], dims: &[usize], dir: Direction) -> Vec<Complex<f64>> {
        let total: usize = dims.iter().product();
        let unravel = |mut flat: usize| {
            let mut idx = vec![0; dims.len()];
            for (slot, &d) in idx.iter_mut().zip(dims).rev() {
                *slot = flat % d;
                flat /= d;
            }
            idx
        };
        (0..total)
            .map(|k| {
                let kk = unravel(k);
                (0..total).fold(Complex::ZERO, |acc, j| {
                    let jj = unravel(j);
                    let w = (0..dims.len()).fold(Complex::new(1.0, 0.0), |w, a| {
                        w * twiddle::<f64>(jj[a] * kk[a], dims[a], dir).unwrap()
                    });
                    acc + x[j] * w
                })
            })
            .collect()
    }

    #[test]
    fn nd_matches_the_definition_in_2d_and_3d() {
        for dims in [
            vec![4, 6],
            vec![5, 3],
            vec![1, 7],
            vec![2, 3, 5],
            vec![3, 1, 4],
        ] {
            for dir in [Direction::Forward, Direction::Backward] {
                let total: usize = dims.iter().product();
                let x = signal(total, 0.4);
                let mut out = vec![Complex::ZERO; total];
                PlanNd::new(&dims, dir)
                    .unwrap()
                    .execute(&x, &mut out)
                    .unwrap();
                close(&out, &naive_nd(&x, &dims, dir), 1e-9);
            }
        }
    }

    #[test]
    fn one_dimensional_nd_equals_plain_plan() {
        let x = signal(30, 0.1);
        let mut a = vec![Complex::ZERO; 30];
        PlanNd::new(&[30], Direction::Forward)
            .unwrap()
            .execute(&x, &mut a)
            .unwrap();
        close(&a, &reference::dft(&x, Direction::Forward).unwrap(), 1e-9);
    }

    #[test]
    fn nd_inplace_matches_out_of_place() {
        let dims = [4, 5];
        let x = signal(20, 0.9);
        let plan = PlanNd::new(&dims, Direction::Forward).unwrap();
        let mut out = vec![Complex::ZERO; 20];
        plan.execute(&x, &mut out).unwrap();
        let mut inplace = x.clone();
        plan.execute_inplace(&mut inplace).unwrap();
        close(&inplace, &out, 1e-12);
    }

    #[test]
    fn many_contiguous_batches_match_individual_transforms() {
        let (n, batches) = (12, 3);
        let x = signal(n * batches, 0.2);
        let mut data = x.clone();
        PlanMany::new(n, 1, n, batches, Direction::Forward)
            .unwrap()
            .execute_inplace(&mut data)
            .unwrap();
        for (line, src) in data.chunks(n).zip(x.chunks(n)) {
            close(
                line,
                &reference::dft(src, Direction::Forward).unwrap(),
                1e-9,
            );
        }
    }

    #[test]
    fn many_interleaved_channels_use_stride_and_distance() {
        let n = 10;
        let left = signal(n, 0.0);
        let right = signal(n, 2.0);
        let mut data: Vec<_> = left
            .iter()
            .zip(&right)
            .flat_map(|(l, r)| [*l, *r])
            .collect();
        let plan = PlanMany::new(n, 2, 1, 2, Direction::Backward).unwrap();
        assert_eq!(plan.required_len(), 2 * n);
        plan.execute_inplace(&mut data).unwrap();
        let got_left: Vec<_> = data.iter().step_by(2).copied().collect();
        let got_right: Vec<_> = data.iter().skip(1).step_by(2).copied().collect();
        close(
            &got_left,
            &reference::dft(&left, Direction::Backward).unwrap(),
            1e-9,
        );
        close(
            &got_right,
            &reference::dft(&right, Direction::Backward).unwrap(),
            1e-9,
        );
    }

    #[test]
    fn invalid_layouts_and_buffers_are_rejected() {
        assert_eq!(
            PlanMany::<f64>::new(8, 0, 8, 1, Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
        assert_eq!(
            PlanMany::<f64>::new(8, 1, 8, 0, Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
        let plan = PlanMany::<f64>::new(8, 1, 8, 2, Direction::Forward).unwrap();
        assert_eq!(
            plan.execute_inplace(&mut vec![Complex::ZERO; 15])
                .unwrap_err(),
            Error::LengthMismatch {
                expected: 16,
                actual: 15
            }
        );
        assert_eq!(
            PlanNd::<f64>::new(&[], Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
        assert_eq!(
            PlanNd::<f64>::new(&[3, 0], Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
        let nd = PlanNd::<f64>::new(&[2, 3], Direction::Forward).unwrap();
        assert_eq!(
            nd.execute(&[Complex::ZERO; 5], &mut [Complex::ZERO; 6])
                .unwrap_err(),
            Error::LengthMismatch {
                expected: 6,
                actual: 5
            }
        );
    }
}

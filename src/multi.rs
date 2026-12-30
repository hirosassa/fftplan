//! Strided/batched ("guru"-style) and multi-dimensional complex transforms.

use crate::error::check_len;
use crate::{Complex, Direction, Error, Float, Plan};

fn line_index(i: usize, base: usize, stride: usize) -> Result<usize, Error> {
    i.checked_mul(stride)
        .and_then(|o| o.checked_add(base))
        .ok_or(Error::Overflow)
}

fn gather_line<T: Float>(
    data: &[Complex<T>],
    base: usize,
    stride: usize,
    out: &mut [Complex<T>],
) -> Result<(), Error> {
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = data
            .get(line_index(i, base, stride)?)
            .copied()
            .ok_or(Error::Overflow)?;
    }
    Ok(())
}

fn scatter_line<T: Float>(
    data: &mut [Complex<T>],
    base: usize,
    stride: usize,
    src: &[Complex<T>],
) -> Result<(), Error> {
    for (i, &v) in src.iter().enumerate() {
        *data
            .get_mut(line_index(i, base, stride)?)
            .ok_or(Error::Overflow)? = v;
    }
    Ok(())
}

/// Transforms one strided line of `data` in place through the scratch buffers.
fn transform_line<T: Float>(
    plan: &Plan<T>,
    data: &mut [Complex<T>],
    base: usize,
    stride: usize,
    gathered: &mut [Complex<T>],
    transformed: &mut [Complex<T>],
) -> Result<(), Error> {
    gather_line(data, base, stride, gathered)?;
    plan.execute(gathered, transformed)?;
    scatter_line(data, base, stride, transformed)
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
        // Zero distance would transform the same line repeatedly. Other overlapping
        // layouts are accepted but unspecified, as in FFTW.
        if stride == 0 || howmany == 0 || (dist == 0 && howmany > 1) {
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
        self.check_len(input.len())?;
        self.check_len(output.len())?;
        output.copy_from_slice(input);
        self.execute_inplace(output)
    }

    /// In-place transform.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if `data` differs from the element count.
    pub fn execute_inplace(&self, data: &mut [Complex<T>]) -> Result<(), Error> {
        self.check_len(data.len())?;
        for (axis, plan) in self.axes.iter().enumerate() {
            let geometry = self.geometry(axis)?;
            let mut gathered = vec![Complex::ZERO; geometry.dim];
            let mut transformed = vec![Complex::ZERO; geometry.dim];
            for line in 0..geometry.lines {
                let base = geometry.base(line)?;
                transform_line(
                    plan,
                    data,
                    base,
                    geometry.inner,
                    &mut gathered,
                    &mut transformed,
                )?;
            }
        }
        Ok(())
    }

    /// In-place transform that spreads each axis pass over `threads` scoped
    /// threads (`0` and `1` both mean a single worker).
    ///
    /// Workers read the current data, transform their share of lines into
    /// private buffers, and the results are written back after the join, so no
    /// shared mutable state is needed.
    ///
    /// # Errors
    ///
    /// [`Error::LengthMismatch`] if `data` differs from the element count,
    /// [`Error::WorkerFailed`] if a worker thread panics.
    pub fn execute_inplace_parallel(
        &self,
        data: &mut [Complex<T>],
        threads: usize,
    ) -> Result<(), Error> {
        self.check_len(data.len())?;
        let threads = threads.max(1);
        for (axis, plan) in self.axes.iter().enumerate() {
            let geometry = self.geometry(axis)?;
            let per_worker = geometry.lines.div_ceil(threads);
            let shared: &[Complex<T>] = data;
            let results = std::thread::scope(|scope| {
                // Spawn failures are recorded, not propagated early, so every
                // worker already started is still joined (an unjoined panicking
                // worker would make `scope` itself panic).
                let mut spawn_error = None;
                let mut workers = Vec::new();
                for worker in 0..threads {
                    let start = worker.checked_mul(per_worker).ok_or(Error::Overflow)?;
                    let end = start
                        .checked_add(per_worker)
                        .ok_or(Error::Overflow)?
                        .min(geometry.lines);
                    if start >= end {
                        break;
                    }
                    let job = move || -> Result<Vec<Complex<T>>, Error> {
                        let mut out = Vec::new();
                        let mut gathered = vec![Complex::ZERO; geometry.dim];
                        let mut transformed = vec![Complex::ZERO; geometry.dim];
                        for line in start..end {
                            gather_line(
                                shared,
                                geometry.base(line)?,
                                geometry.inner,
                                &mut gathered,
                            )?;
                            plan.execute(&gathered, &mut transformed)?;
                            out.extend_from_slice(&transformed);
                        }
                        Ok(out)
                    };
                    if let Ok(handle) = std::thread::Builder::new().spawn_scoped(scope, job) {
                        workers.push((start, handle));
                    } else {
                        spawn_error = Some(Error::WorkerFailed);
                        break;
                    }
                }
                let joined: Vec<_> = workers
                    .into_iter()
                    .map(|(start, handle)| (start, handle.join()))
                    .collect();
                if let Some(e) = spawn_error {
                    return Err(e);
                }
                joined
                    .into_iter()
                    .map(|(start, outcome)| {
                        let lines = outcome.map_err(|_| Error::WorkerFailed)??;
                        Ok((start, lines))
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })?;
            for (start, lines) in results {
                for (offset, line) in lines.chunks_exact(geometry.dim).enumerate() {
                    let index = start.checked_add(offset).ok_or(Error::Overflow)?;
                    scatter_line(data, geometry.base(index)?, geometry.inner, line)?;
                }
            }
        }
        Ok(())
    }

    fn check_len(&self, actual: usize) -> Result<(), Error> {
        check_len(self.total, actual)
    }

    fn geometry(&self, axis: usize) -> Result<AxisGeometry, Error> {
        let dim = *self.dims.get(axis).ok_or(Error::Overflow)?;
        let inner = self
            .dims
            .iter()
            .skip(axis.checked_add(1).ok_or(Error::Overflow)?)
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or(Error::Overflow)?;
        let block = dim.checked_mul(inner).ok_or(Error::Overflow)?;
        let outer = self.total.checked_div(block).ok_or(Error::InvalidLength)?;
        Ok(AxisGeometry {
            dim,
            inner,
            block,
            lines: outer.checked_mul(inner).ok_or(Error::Overflow)?,
        })
    }
}

/// Layout of the 1D lines along one axis of a row-major array.
#[derive(Debug, Clone, Copy)]
struct AxisGeometry {
    dim: usize,
    /// Distance between consecutive elements of a line.
    inner: usize,
    /// Elements spanned by one outer index: `dim * inner`.
    block: usize,
    /// Number of lines along this axis.
    lines: usize,
}

impl AxisGeometry {
    /// Offset of the first element of line number `line`.
    fn base(&self, line: usize) -> Result<usize, Error> {
        let outer_index = line.checked_div(self.inner).ok_or(Error::InvalidLength)?;
        let inner_index = line.checked_rem(self.inner).ok_or(Error::InvalidLength)?;
        outer_index
            .checked_mul(self.block)
            .and_then(|o| o.checked_add(inner_index))
            .ok_or(Error::Overflow)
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
    fn parallel_execution_matches_serial_for_any_thread_count() {
        for dims in [
            vec![8, 6, 5],
            vec![4, 5],
            vec![30],
            vec![1, 9],
            vec![7, 2, 2, 3],
        ] {
            let total: usize = dims.iter().product();
            let x = signal(total, 1.1);
            let plan = PlanNd::new(&dims, Direction::Forward).unwrap();
            let mut serial = x.clone();
            plan.execute_inplace(&mut serial).unwrap();
            for threads in [0, 1, 2, 3, 64] {
                let mut parallel = x.clone();
                plan.execute_inplace_parallel(&mut parallel, threads)
                    .unwrap();
                close(&parallel, &serial, 1e-12);
            }
        }
    }

    #[test]
    fn parallel_execution_rejects_wrong_buffer_length() {
        let plan = PlanNd::<f64>::new(&[3, 4], Direction::Forward).unwrap();
        assert_eq!(
            plan.execute_inplace_parallel(&mut [Complex::ZERO; 11], 4)
                .unwrap_err(),
            Error::LengthMismatch {
                expected: 12,
                actual: 11
            }
        );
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
        assert_eq!(
            PlanMany::<f64>::new(4, 1, 0, 2, Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
        assert!(PlanMany::<f64>::new(4, 1, 0, 1, Direction::Forward).is_ok());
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

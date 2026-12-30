//! Mixed-radix Cooley–Tukey complex-to-complex kernel (Stockham autosort).
//!
//! Stages run innermost radix first, ping-ponging between the output and a
//! scratch buffer so no digit-reversal pass is needed. At a stage with
//! sub-transform length `l`, radix `q` and `g = n / (l·q)`, the data is laid out
//! as `rows[k·(n/l)/g + …]`: element `c` of row `k·q + u` feeds the `q`-point
//! butterfly for output rows `k + l·v`, so every butterfly sweeps `g`
//! contiguous elements per row.

use core::array;
use core::mem;

use crate::codelet;
use crate::twiddle::twiddle;
use crate::{Complex, Direction, Error, Float};

type C<T> = Complex<T>;

#[derive(Debug, Clone)]
struct Stage<T> {
    q: usize,
    l: usize,
    g: usize,
    /// `exp(±2πi·u·k/(l·q))` at index `k·q + u`.
    tw: Vec<C<T>>,
    /// `exp(±2πi·v/q)`, used by the generic (non-codelet) radix path.
    roots: Vec<C<T>>,
}

/// Decimation-in-time kernel whose stages are fixed at plan time.
#[derive(Debug, Clone)]
pub(crate) struct CooleyTukey<T> {
    n: usize,
    dir: Direction,
    stages: Vec<Stage<T>>,
}

impl<T: Float> CooleyTukey<T> {
    /// Plans with an explicit stage order, outermost radix first; each radix
    /// must be `>= 2` and they must multiply to `n`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] for `n == 0`, [`Error::InvalidStrategy`] if the
    /// radices do not multiply to `n`.
    pub(crate) fn with_radices(n: usize, dir: Direction, factors: &[usize]) -> Result<Self, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let product =
            factors.iter().try_fold(
                1_usize,
                |acc, &f| if f >= 2 { acc.checked_mul(f) } else { None },
            );
        if product != Some(n) {
            return Err(Error::InvalidStrategy);
        }
        let mut stages = Vec::with_capacity(factors.len());
        let mut l = 1_usize;
        for &q in factors.iter().rev() {
            let span = l.checked_mul(q).ok_or(Error::Overflow)?;
            let g = n.checked_div(span).ok_or(Error::InvalidLength)?;
            let mut tw = Vec::with_capacity(span);
            for k in 0..l {
                for u in 0..q {
                    let ku = k.checked_mul(u).ok_or(Error::Overflow)?;
                    tw.push(twiddle(ku, span, dir)?);
                }
            }
            let roots = (0..q)
                .map(|v| twiddle(v, q, dir))
                .collect::<Result<Vec<_>, _>>()?;
            stages.push(Stage { q, l, g, tw, roots });
            l = span;
        }
        Ok(Self { n, dir, stages })
    }

    /// Computes the DFT of `input` into `output`; both must have the planned length.
    /// Elements of scratch space `execute` needs: a single stage writes straight to the
    /// output, anything longer ping-pongs through a second buffer.
    pub(crate) fn scratch_len(&self) -> usize {
        if self.stages.len() > 1 { self.n } else { 0 }
    }

    pub(crate) fn execute(
        &self,
        input: &[C<T>],
        output: &mut [C<T>],
        scratch: &mut [C<T>],
    ) -> Result<(), Error> {
        let stage_count = self.stages.len();
        if stage_count == 0 {
            for (o, &i) in output.iter_mut().zip(input) {
                *o = i;
            }
            return Ok(());
        }
        let scratch = if stage_count > 1 {
            let available = scratch.len();
            scratch.get_mut(..self.n).ok_or(Error::LengthMismatch {
                expected: self.n,
                actual: available,
            })?
        } else {
            Default::default()
        };
        for (t, stage) in self.stages.iter().enumerate() {
            // The last stage must land in `output`; earlier ones alternate backwards.
            let remaining = stage_count.checked_sub(t).ok_or(Error::Overflow)?;
            let to_output = remaining.checked_rem(2) == Some(1);
            if t == 0 {
                let dst = if to_output {
                    &mut *output
                } else {
                    &mut *scratch
                };
                self.run(stage, input, dst)?;
            } else if to_output {
                self.run(stage, &*scratch, &mut *output)?;
            } else {
                self.run(stage, &*output, &mut *scratch)?;
            }
        }
        Ok(())
    }

    fn run(&self, stage: &Stage<T>, src: &[C<T>], dst: &mut [C<T>]) -> Result<(), Error> {
        if src.len() != self.n || dst.len() != self.n || stage.g == 0 || stage.l == 0 {
            return Err(Error::Overflow);
        }
        if stage.g == 1 && (2..=5).contains(&stage.q) {
            return match self.dir {
                Direction::Forward => Self::run_single_column::<true>(stage, src, dst),
                Direction::Backward => Self::run_single_column::<false>(stage, src, dst),
            };
        }
        if stage.g == 1 {
            match stage.q {
                7 => return self.run_single_column_odd::<7>(stage, src, dst),
                11 => return self.run_single_column_odd::<11>(stage, src, dst),
                13 => return self.run_single_column_odd::<13>(stage, src, dst),
                _ => {}
            }
        }
        match stage.q {
            2 => self.run_rows::<2>(stage, src, dst),
            3 => self.run_rows::<3>(stage, src, dst),
            4 => self.run_rows::<4>(stage, src, dst),
            5 => self.run_rows::<5>(stage, src, dst),
            7 => self.run_rows::<7>(stage, src, dst),
            11 => self.run_rows::<11>(stage, src, dst),
            13 => self.run_rows::<13>(stage, src, dst),
            _ => Self::run_generic(stage, src, dst),
        }
    }

    /// Final stage (`g == 1`): butterfly `k` reads `src[Q·k..][..Q]` and writes element
    /// `k` of each of the `Q` output blocks, so no row slices are rebuilt per `k`.
    /// `FWD` is a const generic so the direction folds into each loop body.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    fn run_single_column<const FWD: bool>(
        stage: &Stage<T>,
        src: &[C<T>],
        dst: &mut [C<T>],
    ) -> Result<(), Error> {
        let dir = if FWD {
            Direction::Forward
        } else {
            Direction::Backward
        };
        let mut blocks = dst.chunks_exact_mut(stage.l);
        let (mut b0, mut b1, mut b2, mut b3, mut b4) = (
            blocks.next(),
            blocks.next(),
            blocks.next(),
            blocks.next(),
            blocks.next(),
        );
        let (inputs, twiddles) = (src.chunks_exact(stage.q), stage.tw.chunks_exact(stage.q));
        match (
            stage.q,
            b0.take(),
            b1.take(),
            b2.take(),
            b3.take(),
            b4.take(),
        ) {
            (2, Some(o0), Some(o1), None, None, None) => {
                for ((x, tw), (y0, y1)) in
                    inputs.zip(twiddles).zip(o0.iter_mut().zip(o1.iter_mut()))
                {
                    let ([a, b], [_, w1]) = (x, tw) else {
                        return Err(Error::Overflow);
                    };
                    let b = *b * *w1;
                    (*y0, *y1) = (*a + b, *a - b);
                }
            }
            (3, Some(o0), Some(o1), Some(o2), None, None) => {
                for ((x, tw), ((y0, y1), y2)) in inputs
                    .zip(twiddles)
                    .zip(o0.iter_mut().zip(o1.iter_mut()).zip(o2.iter_mut()))
                {
                    let ([a, b, c], [_, w1, w2]) = (x, tw) else {
                        return Err(Error::Overflow);
                    };
                    let [r0, r1, r2] = codelet::dft3([*a, *b * *w1, *c * *w2], dir);
                    (*y0, *y1, *y2) = (r0, r1, r2);
                }
            }
            (4, Some(o0), Some(o1), Some(o2), Some(o3), None) => {
                for ((x, tw), ((y0, y1), (y2, y3))) in inputs.zip(twiddles).zip(
                    o0.iter_mut()
                        .zip(o1.iter_mut())
                        .zip(o2.iter_mut().zip(o3.iter_mut())),
                ) {
                    let ([a, b, c, d], [_, w1, w2, w3]) = (x, tw) else {
                        return Err(Error::Overflow);
                    };
                    let [r0, r1, r2, r3] = codelet::dft4([*a, *b * *w1, *c * *w2, *d * *w3], dir);
                    (*y0, *y1, *y2, *y3) = (r0, r1, r2, r3);
                }
            }
            (5, Some(o0), Some(o1), Some(o2), Some(o3), Some(o4)) => {
                for ((x, tw), (((y0, y1), y2), (y3, y4))) in inputs.zip(twiddles).zip(
                    o0.iter_mut()
                        .zip(o1.iter_mut())
                        .zip(o2.iter_mut())
                        .zip(o3.iter_mut().zip(o4.iter_mut())),
                ) {
                    let ([x0, x1, x2, x3, x4], [_, w1, w2, w3, w4]) = (x, tw) else {
                        return Err(Error::Overflow);
                    };
                    let [r0, r1, r2, r3, r4] =
                        T::dft5([*x0, *x1 * *w1, *x2 * *w2, *x3 * *w3, *x4 * *w4], dir);
                    (*y0, *y1, *y2, *y3, *y4) = (r0, r1, r2, r3, r4);
                }
            }
            _ => return Err(Error::InvalidStrategy),
        }
        Ok(())
    }

    /// `g == 1` stage for the 7/11/13-point codelets (outputs tracked by one iterator per block).
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    fn run_single_column_odd<const Q: usize>(
        &self,
        stage: &Stage<T>,
        src: &[C<T>],
        dst: &mut [C<T>],
    ) -> Result<(), Error>
    where
        [C<T>; Q]: OddCodelet,
    {
        // Output blocks are re-sliced to exactly `l` elements and `k` comes from `0..l`, so the
        // compiler can prove every `get_mut(k)` in range and drop the checks.
        let l = stage.l;
        let mut blocks = dst.chunks_exact_mut(l);
        let mut cols: [&mut [C<T>]; Q] = array::from_fn(|_| {
            blocks
                .next()
                .and_then(|b| b.get_mut(..l))
                .unwrap_or_default()
        });
        let inputs = src.chunks_exact(Q).zip(stage.tw.chunks_exact(Q));
        for (k, (chunk, tw)) in (0..l).zip(inputs) {
            let mut x: [C<T>; Q] = chunk.try_into().map_err(|_| Error::Overflow)?;
            for (v, &w) in x.iter_mut().zip(tw).skip(1) {
                *v = *v * w;
            }
            for (col, v) in cols.iter_mut().zip(x.dft(self.dir)) {
                *col.get_mut(k).ok_or(Error::Overflow)? = v;
            }
        }
        Ok(())
    }

    /// Codelet path: for each `k`, the `Q` input rows are contiguous and the `Q`
    /// output rows live in `Q` equally spaced blocks of `dst`.
    fn run_rows<const Q: usize>(
        &self,
        stage: &Stage<T>,
        src: &[C<T>],
        dst: &mut [C<T>],
    ) -> Result<(), Error>
    where
        [C<T>; Q]: OddCodelet,
    {
        let g = stage.g;
        let block_len = stage.l.checked_mul(g).ok_or(Error::Overflow)?;
        let in_block_len = Q.checked_mul(g).ok_or(Error::Overflow)?;
        let mut block_iter = dst.chunks_exact_mut(block_len);
        let mut blocks: [&mut [C<T>]; Q] =
            array::from_fn(|_| block_iter.next().unwrap_or_default());
        for (in_block, tw) in src.chunks_exact(in_block_len).zip(stage.tw.chunks_exact(Q)) {
            let mut row_iter = in_block.chunks_exact(g);
            let ins: [&[C<T>]; Q] = array::from_fn(|_| row_iter.next().unwrap_or_default());
            let mut outs: [&mut [C<T>]; Q] = array::from_fn(|_| <&mut [C<T>]>::default());
            for (out, block) in outs.iter_mut().zip(blocks.iter_mut()) {
                let (head, tail) = mem::take(block)
                    .split_at_mut_checked(g)
                    .ok_or(Error::Overflow)?;
                *out = head;
                *block = tail;
            }
            let tw: [C<T>; Q] = tw.try_into().map_err(|_| Error::Overflow)?;
            self.butterfly_rows(&ins, &mut outs, &tw, stage.l == 1)?;
        }
        Ok(())
    }

    /// Applies twiddles and a `Q`-point codelet down `g` columns, for `Q` in `2..=5`.
    fn butterfly_rows<const Q: usize>(
        &self,
        ins: &[&[C<T>]; Q],
        outs: &mut [&mut [C<T>]; Q],
        tw: &[C<T>; Q],
        unit: bool,
    ) -> Result<(), Error>
    where
        [C<T>; Q]: OddCodelet,
    {
        match (self.dir, unit) {
            (Direction::Forward, false) => {
                Self::butterfly_rows_dir::<Q, true, false>(ins, outs, tw)
            }
            (Direction::Forward, true) => Self::butterfly_rows_dir::<Q, true, true>(ins, outs, tw),
            (Direction::Backward, false) => {
                Self::butterfly_rows_dir::<Q, false, false>(ins, outs, tw)
            }
            (Direction::Backward, true) => {
                Self::butterfly_rows_dir::<Q, false, true>(ins, outs, tw)
            }
        }
    }

    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    fn butterfly_rows_dir<const Q: usize, const FWD: bool, const UNIT: bool>(
        ins: &[&[C<T>]; Q],
        outs: &mut [&mut [C<T>]; Q],
        tw: &[C<T>; Q],
    ) -> Result<(), Error>
    where
        [C<T>; Q]: OddCodelet,
    {
        let dir = if FWD {
            Direction::Forward
        } else {
            Direction::Backward
        };
        let g = ins.first().map_or(0, |row| row.len());
        if ins.iter().any(|r| r.len() != g) || outs.iter().any(|r| r.len() != g) {
            return Err(Error::Overflow);
        }
        // Radix 2 and 4 dominate power-of-two sizes; zipped iterators let the
        // compiler drop per-element bounds checks and vectorise.
        if let ([i0, i1], [o0, o1], [_, w1]) = (ins.as_slice(), outs.as_mut_slice(), tw.as_slice())
        {
            for (((a, b), y0), y1) in i0.iter().zip(*i1).zip(o0.iter_mut()).zip(o1.iter_mut()) {
                let b = twid::<T, UNIT>(*b, *w1);
                *y0 = *a + b;
                *y1 = *a - b;
            }
            return Ok(());
        }
        if let ([i0, i1, i2, i3], [o0, o1, o2, o3], [_, w1, w2, w3]) =
            (ins.as_slice(), outs.as_mut_slice(), tw.as_slice())
        {
            radix4_pass::<T, UNIT>(i0, i1, i2, i3, o0, o1, o2, o3, [*w1, *w2, *w3], dir);
            return Ok(());
        }
        if let ([i0, i1, i2], [o0, o1, o2], [_, w1, w2]) =
            (ins.as_slice(), outs.as_mut_slice(), tw.as_slice())
        {
            for (((a, b), c), ((y0, y1), y2)) in i0
                .iter()
                .zip(*i1)
                .zip(*i2)
                .zip(o0.iter_mut().zip(o1.iter_mut()).zip(o2.iter_mut()))
            {
                let [r0, r1, r2] = codelet::dft3(
                    [*a, twid::<T, UNIT>(*b, *w1), twid::<T, UNIT>(*c, *w2)],
                    dir,
                );
                (*y0, *y1, *y2) = (r0, r1, r2);
            }
            return Ok(());
        }
        if let ([i0, i1, i2, i3, i4], [o0, o1, o2, o3, o4], [_, w1, w2, w3, w4]) =
            (ins.as_slice(), outs.as_mut_slice(), tw.as_slice())
        {
            for (((((a, b), c), (d, e)), ((y0, y1), y2)), (y3, y4)) in i0
                .iter()
                .zip(*i1)
                .zip(*i2)
                .zip(i3.iter().zip(*i4))
                .zip(o0.iter_mut().zip(o1.iter_mut()).zip(o2.iter_mut()))
                .zip(o3.iter_mut().zip(o4.iter_mut()))
            {
                let [r0, r1, r2, r3, r4] = T::dft5(
                    [
                        *a,
                        twid::<T, UNIT>(*b, *w1),
                        twid::<T, UNIT>(*c, *w2),
                        twid::<T, UNIT>(*d, *w3),
                        twid::<T, UNIT>(*e, *w4),
                    ],
                    dir,
                );
                (*y0, *y1, *y2, *y3, *y4) = (r0, r1, r2, r3, r4);
            }
            return Ok(());
        }
        if matches!(Q, 7 | 11 | 13) {
            // Re-slicing every row to exactly `g` elements lets the compiler prove `c < len`
            // below, so the `get` calls compile to plain loads and stores.
            let rows: [&[C<T>]; Q] = ins.map(|row| row.get(..g).unwrap_or_default());
            let mut cols: [&mut [C<T>]; Q] = outs
                .each_mut()
                .map(|row| row.get_mut(..g).unwrap_or_default());
            let mut x = [C::ZERO; Q];
            for c in 0..g {
                for ((slot, row), (u, &w)) in x.iter_mut().zip(rows).zip(tw.iter().enumerate()) {
                    let v = *row.get(c).ok_or(Error::Overflow)?;
                    *slot = if u == 0 { v } else { twid::<T, UNIT>(v, w) };
                }
                for (col, v) in cols.iter_mut().zip(x.dft(dir)) {
                    *col.get_mut(c).ok_or(Error::Overflow)? = v;
                }
            }
            return Ok(());
        }
        // `run_rows` is only instantiated for radices that have a kernel above.
        Err(Error::InvalidStrategy)
    }

    /// Direct `O(q²)` butterfly for radices without a codelet.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    fn run_generic(stage: &Stage<T>, src: &[C<T>], dst: &mut [C<T>]) -> Result<(), Error> {
        let Stage { q, l, g, tw, roots } = stage;
        let mut x = vec![C::ZERO; *q];
        for k in 0..*l {
            let row0 = k.checked_mul(*q).ok_or(Error::Overflow)?;
            for c in 0..*g {
                for (u, slot) in x.iter_mut().enumerate() {
                    let row = row0.checked_add(u).ok_or(Error::Overflow)?;
                    let at = row
                        .checked_mul(*g)
                        .and_then(|b| b.checked_add(c))
                        .ok_or(Error::Overflow)?;
                    let w = tw.get(row).copied().ok_or(Error::Overflow)?;
                    *slot = src.get(at).copied().ok_or(Error::Overflow)? * w;
                }
                for v in 0..*q {
                    let mut sum = C::ZERO;
                    for (u, &xu) in x.iter().enumerate() {
                        let uv = u.checked_mul(v).ok_or(Error::Overflow)?;
                        let root_index = uv.checked_rem(*q).ok_or(Error::InvalidLength)?;
                        sum = sum + xu * roots.get(root_index).copied().ok_or(Error::Overflow)?;
                    }
                    let at = v
                        .checked_mul(*l)
                        .and_then(|b| b.checked_add(k))
                        .and_then(|row| row.checked_mul(*g))
                        .and_then(|b| b.checked_add(c))
                        .ok_or(Error::Overflow)?;
                    *dst.get_mut(at).ok_or(Error::Overflow)? = sum;
                }
            }
        }
        Ok(())
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "eight row slices plus twiddles and direction"
)]
fn radix4_pass<T: Float, const UNIT: bool>(
    i0: &[C<T>],
    i1: &[C<T>],
    i2: &[C<T>],
    i3: &[C<T>],
    o0: &mut [C<T>],
    o1: &mut [C<T>],
    o2: &mut [C<T>],
    o3: &mut [C<T>],
    [w1, w2, w3]: [C<T>; 3],
    dir: Direction,
) {
    for ((((a, b), (c, d)), (y0, y1)), (y2, y3)) in i0
        .iter()
        .zip(i1)
        .zip(i2.iter().zip(i3))
        .zip(o0.iter_mut().zip(o1.iter_mut()))
        .zip(o2.iter_mut().zip(o3.iter_mut()))
    {
        let [r0, r1, r2, r3] = codelet::dft4(
            [
                *a,
                twid::<T, UNIT>(*b, w1),
                twid::<T, UNIT>(*c, w2),
                twid::<T, UNIT>(*d, w3),
            ],
            dir,
        );
        (*y0, *y1, *y2, *y3) = (r0, r1, r2, r3);
    }
}

/// Fixed-size codelet selected by array length, so the call monomorphises without copies.
/// Implemented for every radix that has a codelet.
trait OddCodelet: Sized {
    fn dft(self, dir: Direction) -> Self;
}

impl<T: Float> OddCodelet for [C<T>; 2] {
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    fn dft(self, _dir: Direction) -> Self {
        let [a, b] = self;
        [a + b, a - b]
    }
}

impl<T: Float> OddCodelet for [C<T>; 3] {
    fn dft(self, dir: Direction) -> Self {
        codelet::dft3(self, dir)
    }
}

impl<T: Float> OddCodelet for [C<T>; 4] {
    fn dft(self, dir: Direction) -> Self {
        codelet::dft4(self, dir)
    }
}

impl<T: Float> OddCodelet for [C<T>; 5] {
    fn dft(self, dir: Direction) -> Self {
        T::dft5(self, dir)
    }
}

impl<T: Float> OddCodelet for [C<T>; 7] {
    fn dft(self, dir: Direction) -> Self {
        T::dft7(self, dir)
    }
}

impl<T: Float> OddCodelet for [C<T>; 11] {
    fn dft(self, dir: Direction) -> Self {
        T::dft11(self, dir)
    }
}

impl<T: Float> OddCodelet for [C<T>; 13] {
    fn dft(self, dir: Direction) -> Self {
        T::dft13(self, dir)
    }
}

/// `v * w`, or `v` unchanged when the stage's twiddles are all the identity (`UNIT`, i.e. `l == 1`).
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
fn twid<T: Float, const UNIT: bool>(v: C<T>, w: C<T>) -> C<T> {
    if UNIT { v } else { v * w }
}

/// Merges pairs of factors 2 into radix-4 stages (fewer passes, cheaper butterflies).
pub(crate) fn radices(primes: Vec<usize>) -> Vec<usize> {
    let twos = primes.iter().filter(|&&p| p == 2).count();
    let fours = twos / 2;
    let leftover_two = twos % 2;
    let mut out = vec![4; fours];
    out.extend(core::iter::repeat_n(2, leftover_two));
    out.extend(primes.into_iter().filter(|&p| p != 2));
    out
}

/// Prime factors of `n` in ascending order.
pub(crate) fn factorize(n: usize) -> Result<Vec<usize>, Error> {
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

    trait Run<T: Float> {
        fn run_all(&self, input: &[C<T>], output: &mut [C<T>]) -> Result<(), Error>;
    }

    impl<T: Float> Run<T> for CooleyTukey<T> {
        fn run_all(&self, input: &[C<T>], output: &mut [C<T>]) -> Result<(), Error> {
            let mut scratch = vec![C::ZERO; self.scratch_len()];
            self.execute(input, output, &mut scratch)
        }
    }

    #[test]
    fn execute_rejects_buffers_that_do_not_match_the_planned_length() {
        let p = plan::<f64>(8, Direction::Forward).unwrap();
        let mut scratch = vec![C::ZERO; p.scratch_len()];
        let good = vec![C::ZERO; 8];
        let short = vec![C::ZERO; 7];
        assert_eq!(
            p.execute(&short, &mut good.clone(), &mut scratch)
                .unwrap_err(),
            Error::Overflow,
            "short input"
        );
        assert_eq!(
            p.execute(&good, &mut short.clone(), &mut scratch)
                .unwrap_err(),
            Error::Overflow,
            "short output"
        );
    }

    #[test]
    fn a_short_scratch_buffer_is_reported_with_its_actual_length() {
        let p = plan::<f64>(16, Direction::Forward).unwrap();
        let mut scratch = vec![C::ZERO; 15];
        let input = vec![C::ZERO; 16];
        let mut out = vec![C::ZERO; 16];
        assert_eq!(
            p.execute(&input, &mut out, &mut scratch).unwrap_err(),
            Error::LengthMismatch {
                expected: 16,
                actual: 15
            }
        );
    }

    fn check_codelet_impl<const N: usize>()
    where
        [C<f64>; N]: OddCodelet,
    {
        for dir in [Direction::Forward, Direction::Backward] {
            let x: [C<f64>; N] = core::array::from_fn(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                Complex::new((t * 0.9).sin() + 0.5, (t * 1.7).cos() - 0.2 * t)
            });
            let want = reference::dft(&x, dir).unwrap();
            let got = x.dft(dir);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g.re - w.re).abs() < 1e-12 && (g.im - w.im).abs() < 1e-12,
                    "N={N} {dir:?}"
                );
            }
        }
    }

    #[test]
    fn every_codelet_trait_impl_computes_the_dft_of_its_length() {
        check_codelet_impl::<2>();
        check_codelet_impl::<3>();
        check_codelet_impl::<4>();
        check_codelet_impl::<5>();
        check_codelet_impl::<7>();
        check_codelet_impl::<11>();
        check_codelet_impl::<13>();
    }

    fn plan<T: Float>(n: usize, dir: Direction) -> Result<CooleyTukey<T>, Error> {
        CooleyTukey::with_radices(n, dir, &radices(factorize(n)?))
    }

    #[test]
    fn matches_reference_for_all_small_lengths_both_directions() {
        for n in 1..=130 {
            for dir in [Direction::Forward, Direction::Backward] {
                let input = signal(n);
                let mut out = vec![Complex::ZERO; n];
                plan(n, dir).unwrap().run_all(&input, &mut out).unwrap();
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
            plan(n, Direction::Forward)
                .unwrap()
                .run_all(&input, &mut out)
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
        plan(n, Direction::Forward)
            .unwrap()
            .run_all(&input, &mut out)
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
        plan(n, Direction::Forward)
            .unwrap()
            .run_all(&input, &mut freq)
            .unwrap();
        plan(n, Direction::Backward)
            .unwrap()
            .run_all(&freq, &mut back)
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
            plan::<f64>(0, Direction::Forward).unwrap_err(),
            Error::InvalidLength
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

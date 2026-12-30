//! Straight-line DFT kernels ("codelets") for small radices.
//!
//! Each kernel is a fully unrolled `p`-point DFT on a fixed-size array, which
//! removes loops, twiddle lookups and bounds checks from the hot butterfly.

use crate::{Complex, Direction, Float};

type C<T> = Complex<T>;

/// Multiplies by `exp(∓iπ/2)` (`-i` forward, `+i` backward): one step of the 4th
/// root of unity, which is also the odd-part rotation of the radix-3/5 kernels.
#[inline]
fn quarter_turn<T: Float>(z: C<T>, dir: Direction) -> C<T> {
    match dir {
        Direction::Forward => z.times_neg_i(),
        Direction::Backward => z.times_i(),
    }
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
pub(crate) fn dft3<T: Float>([a, b, c]: [C<T>; 3], dir: Direction) -> [C<T>; 3] {
    let half = T::from_f64(-0.5);
    let sin = T::from_f64(0.5 * 3.0_f64.sqrt());
    let sum = b + c;
    let mid = a + sum.scale(half);
    // ∓i·(√3/2)·(b - c): forward W₃ has a negative imaginary part.
    let rot = quarter_turn((b - c).scale(sin), dir);
    [a + sum, mid + rot, mid - rot]
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
#[inline]
pub(crate) fn dft4<T: Float>([a, b, c, d]: [C<T>; 4], dir: Direction) -> [C<T>; 4] {
    let (s0, s1) = (a + c, a - c);
    let (t0, t1) = (b + d, quarter_turn(b - d, dir));
    [s0 + t0, s1 + t1, s0 - t0, s1 - t1]
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
pub(crate) fn dft5<T: Float>([x0, x1, x2, x3, x4]: [C<T>; 5], dir: Direction) -> [C<T>; 5] {
    let tau = core::f64::consts::TAU;
    let c1 = T::from_f64((tau / 5.0).cos());
    let c2 = T::from_f64((2.0 * tau / 5.0).cos());
    let s1 = T::from_f64((tau / 5.0).sin());
    let s2 = T::from_f64((2.0 * tau / 5.0).sin());
    let (t1, t2) = (x1 + x4, x2 + x3);
    let (t3, t4) = (x1 - x4, x2 - x3);
    let m1 = x0 + t1.scale(c1) + t2.scale(c2);
    let m2 = x0 + t1.scale(c2) + t2.scale(c1);
    let n1 = quarter_turn(t3.scale(s1) + t4.scale(s2), dir);
    let n2 = quarter_turn(t3.scale(s2) - t4.scale(s1), dir);
    [x0 + t1 + t2, m1 + n1, m2 + n2, m2 - n2, m1 - n1]
}

/// 7-point DFT using the real/odd pairing `x_j ± x_{7-j}` (3 cosine and 3 sine constants).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
pub(crate) fn dft7<T: Float>([x0, x1, x2, x3, x4, x5, x6]: [C<T>; 7], dir: Direction) -> [C<T>; 7] {
    let [c1, c2, c3] = [
        0.623_489_801_858_733_6,
        -0.222_520_933_956_314_34,
        -0.900_968_867_902_419,
    ]
    .map(T::from_f64);
    let [s1, s2, s3] = [
        0.781_831_482_468_029_8,
        0.974_927_912_181_823_6,
        0.433_883_739_117_558_23,
    ]
    .map(T::from_f64);
    let (t1, t2, t3) = (x1 + x6, x2 + x5, x3 + x4);
    let (d1, d2, d3) = (x1 - x6, x2 - x5, x3 - x4);
    let re1 = x0 + t1.scale(c1) + t2.scale(c2) + t3.scale(c3);
    let re2 = x0 + t1.scale(c2) + t2.scale(c3) + t3.scale(c1);
    let re3 = x0 + t1.scale(c3) + t2.scale(c1) + t3.scale(c2);
    let im1 = quarter_turn(d1.scale(s1) + d2.scale(s2) + d3.scale(s3), dir);
    let im2 = quarter_turn(d1.scale(s2) - d2.scale(s3) - d3.scale(s1), dir);
    let im3 = quarter_turn(d1.scale(s3) - d2.scale(s1) + d3.scale(s2), dir);
    [
        x0 + t1 + t2 + t3,
        re1 + im1,
        re2 + im2,
        re3 + im3,
        re3 - im3,
        re2 - im2,
        re1 - im1,
    ]
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use crate::reference;

    fn input(n: usize) -> Vec<C<f64>> {
        (0..n)
            .map(|i| {
                let t = f64::from(u32::try_from(i).unwrap());
                Complex::new((t * 0.7).sin() + 1.0, (t * 1.9).cos() - 0.5 * t)
            })
            .collect()
    }

    fn check<const N: usize>(f: impl Fn([C<f64>; N], Direction) -> [C<f64>; N]) {
        for dir in [Direction::Forward, Direction::Backward] {
            let x = input(N);
            let arr = <[C<f64>; N]>::try_from(x.as_slice()).unwrap();
            let y = f(arr, dir);
            let expected = reference::dft(&x, dir).unwrap();
            for (a, e) in y.iter().zip(&expected) {
                assert!(
                    (a.re - e.re).abs() < 1e-12 && (a.im - e.im).abs() < 1e-12,
                    "n={N} dir={dir:?}: {a:?} vs {e:?}"
                );
            }
        }
    }

    #[test]
    fn codelets_match_reference_dft() {
        check::<3>(dft3);
        check::<4>(dft4);
        check::<5>(dft5);
        check::<7>(dft7);
    }
}

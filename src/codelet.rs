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

/// 7-point DFT using the real/odd pairing `x_j ± x_{7-j}` (3 cosine and 3 sine constants),
/// accumulated with fused multiply-adds.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow; straight-line kernel"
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
    let (t1, d1) = (x1 + x6, x1 - x6);
    let (t2, d2) = (x2 + x5, x2 - x5);
    let (t3, d3) = (x3 + x4, x3 - x4);
    let re1 = t3.scale_add(c3, t2.scale_add(c2, t1.scale_add(c1, x0)));
    let im1 = quarter_turn(d3.scale_add(s3, d2.scale_add(s2, d1.scale(s1))), dir);
    let re2 = t3.scale_add(c1, t2.scale_add(c3, t1.scale_add(c2, x0)));
    let im2 = quarter_turn(d3.scale_add(-s1, d2.scale_add(-s3, d1.scale(s2))), dir);
    let re3 = t3.scale_add(c2, t2.scale_add(c1, t1.scale_add(c3, x0)));
    let im3 = quarter_turn(d3.scale_add(s2, d2.scale_add(-s1, d1.scale(s3))), dir);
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

/// 11-point DFT using the real/odd pairing `x_j ± x_{11-j}` (5 cosine and 5 sine constants),
/// accumulated with fused multiply-adds.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow; straight-line kernel"
)]
pub(crate) fn dft11<T: Float>(
    [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10]: [C<T>; 11],
    dir: Direction,
) -> [C<T>; 11] {
    let [c1, c2, c3, c4, c5] = [
        0.841_253_532_831_181_2,
        0.415_415_013_001_886_44,
        -0.142_314_838_273_285,
        -0.654_860_733_945_285_1,
        -0.959_492_973_614_497_4,
    ]
    .map(T::from_f64);
    let [s1, s2, s3, s4, s5] = [
        0.540_640_817_455_597_6,
        0.909_631_995_354_518_3,
        0.989_821_441_880_932_8,
        0.755_749_574_354_258_3,
        0.281_732_556_841_429_67,
    ]
    .map(T::from_f64);
    let (t1, d1) = (x1 + x10, x1 - x10);
    let (t2, d2) = (x2 + x9, x2 - x9);
    let (t3, d3) = (x3 + x8, x3 - x8);
    let (t4, d4) = (x4 + x7, x4 - x7);
    let (t5, d5) = (x5 + x6, x5 - x6);
    let re1 = t5.scale_add(
        c5,
        t4.scale_add(c4, t3.scale_add(c3, t2.scale_add(c2, t1.scale_add(c1, x0)))),
    );
    let im1 = quarter_turn(
        d5.scale_add(
            s5,
            d4.scale_add(s4, d3.scale_add(s3, d2.scale_add(s2, d1.scale(s1)))),
        ),
        dir,
    );
    let re2 = t5.scale_add(
        c1,
        t4.scale_add(c3, t3.scale_add(c5, t2.scale_add(c4, t1.scale_add(c2, x0)))),
    );
    let im2 = quarter_turn(
        d5.scale_add(
            -s1,
            d4.scale_add(-s3, d3.scale_add(-s5, d2.scale_add(s4, d1.scale(s2)))),
        ),
        dir,
    );
    let re3 = t5.scale_add(
        c4,
        t4.scale_add(c1, t3.scale_add(c2, t2.scale_add(c5, t1.scale_add(c3, x0)))),
    );
    let im3 = quarter_turn(
        d5.scale_add(
            s4,
            d4.scale_add(s1, d3.scale_add(-s2, d2.scale_add(-s5, d1.scale(s3)))),
        ),
        dir,
    );
    let re4 = t5.scale_add(
        c2,
        t4.scale_add(c5, t3.scale_add(c1, t2.scale_add(c3, t1.scale_add(c4, x0)))),
    );
    let im4 = quarter_turn(
        d5.scale_add(
            -s2,
            d4.scale_add(s5, d3.scale_add(s1, d2.scale_add(-s3, d1.scale(s4)))),
        ),
        dir,
    );
    let re5 = t5.scale_add(
        c3,
        t4.scale_add(c2, t3.scale_add(c4, t2.scale_add(c1, t1.scale_add(c5, x0)))),
    );
    let im5 = quarter_turn(
        d5.scale_add(
            s3,
            d4.scale_add(-s2, d3.scale_add(s4, d2.scale_add(-s1, d1.scale(s5)))),
        ),
        dir,
    );
    [
        x0 + t1 + t2 + t3 + t4 + t5,
        re1 + im1,
        re2 + im2,
        re3 + im3,
        re4 + im4,
        re5 + im5,
        re5 - im5,
        re4 - im4,
        re3 - im3,
        re2 - im2,
        re1 - im1,
    ]
}

/// 13-point DFT using the real/odd pairing `x_j ± x_{13-j}` (6 cosine and 6 sine constants),
/// accumulated with fused multiply-adds.
#[expect(
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "complex float math cannot overflow; straight-line kernel"
)]
pub(crate) fn dft13<T: Float>(
    [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12]: [C<T>; 13],
    dir: Direction,
) -> [C<T>; 13] {
    let [c1, c2, c3, c4, c5, c6] = [
        0.885_456_025_653_209_9,
        0.568_064_746_731_155_8,
        0.120_536_680_255_323,
        -0.354_604_887_042_535_45,
        -0.748_510_748_171_101_2,
        -0.970_941_817_426_052,
    ]
    .map(T::from_f64);
    let [s1, s2, s3, s4, s5, s6] = [
        0.464_723_172_043_768_5,
        0.822_983_865_893_656_4,
        0.992_708_874_098_054,
        0.935_016_242_685_414_8,
        0.663_122_658_240_795_2,
        0.239_315_664_287_557_68,
    ]
    .map(T::from_f64);
    let (t1, d1) = (x1 + x12, x1 - x12);
    let (t2, d2) = (x2 + x11, x2 - x11);
    let (t3, d3) = (x3 + x10, x3 - x10);
    let (t4, d4) = (x4 + x9, x4 - x9);
    let (t5, d5) = (x5 + x8, x5 - x8);
    let (t6, d6) = (x6 + x7, x6 - x7);
    let re1 = t6.scale_add(
        c6,
        t5.scale_add(
            c5,
            t4.scale_add(c4, t3.scale_add(c3, t2.scale_add(c2, t1.scale_add(c1, x0)))),
        ),
    );
    let im1 = quarter_turn(
        d6.scale_add(
            s6,
            d5.scale_add(
                s5,
                d4.scale_add(s4, d3.scale_add(s3, d2.scale_add(s2, d1.scale(s1)))),
            ),
        ),
        dir,
    );
    let re2 = t6.scale_add(
        c1,
        t5.scale_add(
            c3,
            t4.scale_add(c5, t3.scale_add(c6, t2.scale_add(c4, t1.scale_add(c2, x0)))),
        ),
    );
    let im2 = quarter_turn(
        d6.scale_add(
            -s1,
            d5.scale_add(
                -s3,
                d4.scale_add(-s5, d3.scale_add(s6, d2.scale_add(s4, d1.scale(s2)))),
            ),
        ),
        dir,
    );
    let re3 = t6.scale_add(
        c5,
        t5.scale_add(
            c2,
            t4.scale_add(c1, t3.scale_add(c4, t2.scale_add(c6, t1.scale_add(c3, x0)))),
        ),
    );
    let im3 = quarter_turn(
        d6.scale_add(
            s5,
            d5.scale_add(
                s2,
                d4.scale_add(-s1, d3.scale_add(-s4, d2.scale_add(s6, d1.scale(s3)))),
            ),
        ),
        dir,
    );
    let re4 = t6.scale_add(
        c2,
        t5.scale_add(
            c6,
            t4.scale_add(c3, t3.scale_add(c1, t2.scale_add(c5, t1.scale_add(c4, x0)))),
        ),
    );
    let im4 = quarter_turn(
        d6.scale_add(
            -s2,
            d5.scale_add(
                -s6,
                d4.scale_add(s3, d3.scale_add(-s1, d2.scale_add(-s5, d1.scale(s4)))),
            ),
        ),
        dir,
    );
    let re5 = t6.scale_add(
        c4,
        t5.scale_add(
            c1,
            t4.scale_add(c6, t3.scale_add(c2, t2.scale_add(c3, t1.scale_add(c5, x0)))),
        ),
    );
    let im5 = quarter_turn(
        d6.scale_add(
            s4,
            d5.scale_add(
                -s1,
                d4.scale_add(-s6, d3.scale_add(s2, d2.scale_add(-s3, d1.scale(s5)))),
            ),
        ),
        dir,
    );
    let re6 = t6.scale_add(
        c3,
        t5.scale_add(
            c4,
            t4.scale_add(c2, t3.scale_add(c5, t2.scale_add(c1, t1.scale_add(c6, x0)))),
        ),
    );
    let im6 = quarter_turn(
        d6.scale_add(
            -s3,
            d5.scale_add(
                s4,
                d4.scale_add(-s2, d3.scale_add(s5, d2.scale_add(-s1, d1.scale(s6)))),
            ),
        ),
        dir,
    );
    [
        x0 + t1 + t2 + t3 + t4 + t5 + t6,
        re1 + im1,
        re2 + im2,
        re3 + im3,
        re4 + im4,
        re5 + im5,
        re6 + im6,
        re6 - im6,
        re5 - im5,
        re4 - im4,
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
        check::<11>(dft11);
        check::<13>(dft13);
    }
}

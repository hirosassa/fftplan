//! Two-lane SIMD codelets for `f64`: one complex number per `wide::f64x2` register.
//!
//! The scalar codelets treat real and imaginary parts as separate values and the
//! compiler does not pair them into vectors; here every add and fused multiply-add
//! handles both parts at once, halving the instruction count. `wide` exposes a safe
//! API, so this module contains no `unsafe`.

use wide::f64x2;

use crate::{Complex, Direction};

type C = Complex<f64>;

#[inline]
fn load(c: C) -> f64x2 {
    f64x2::new([c.re, c.im])
}

#[inline]
fn store(v: f64x2) -> C {
    let [re, im] = v.to_array();
    Complex::new(re, im)
}

/// Multiplies by `-i` (forward) or `+i` (backward).
#[inline]
fn quarter_turn(v: f64x2, dir: Direction) -> f64x2 {
    let [re, im] = v.to_array();
    match dir {
        Direction::Forward => f64x2::new([im, -re]),
        Direction::Backward => f64x2::new([-im, re]),
    }
}

/// 5-point DFT with each complex number held in one `f64x2` (real, imaginary).
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "float vector math cannot overflow; straight-line kernel"
)]
pub(crate) fn dft5(input: [C; 5], dir: Direction) -> [C; 5] {
    let [x0, x1, x2, x3, x4] = input.map(load);
    let [c1, c2] = [0.309_016_994_374_947_45, -0.809_016_994_374_947_3].map(f64x2::splat);
    let [s1, s2] = [0.951_056_516_295_153_5, 0.587_785_252_292_473_2].map(f64x2::splat);
    let (t1, d1) = (x1 + x4, x1 - x4);
    let (t2, d2) = (x2 + x3, x2 - x3);
    let re1 = t2.mul_add(c2, t1.mul_add(c1, x0));
    let im1 = quarter_turn(d2.mul_add(s2, d1 * s1), dir);
    let re2 = t2.mul_add(c1, t1.mul_add(c2, x0));
    let im2 = quarter_turn(d2.mul_neg_add(s1, d1 * s2), dir);
    [
        store(x0 + t1 + t2),
        store(re1 + im1),
        store(re2 + im2),
        store(re2 - im2),
        store(re1 - im1),
    ]
}

/// 7-point DFT with each complex number held in one `f64x2` (real, imaginary).
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "float vector math cannot overflow; straight-line kernel"
)]
pub(crate) fn dft7(input: [C; 7], dir: Direction) -> [C; 7] {
    let [x0, x1, x2, x3, x4, x5, x6] = input.map(load);
    let [c1, c2, c3] = [
        0.623_489_801_858_733_6,
        -0.222_520_933_956_314_34,
        -0.900_968_867_902_419,
    ]
    .map(f64x2::splat);
    let [s1, s2, s3] = [
        0.781_831_482_468_029_8,
        0.974_927_912_181_823_6,
        0.433_883_739_117_558_23,
    ]
    .map(f64x2::splat);
    let (t1, d1) = (x1 + x6, x1 - x6);
    let (t2, d2) = (x2 + x5, x2 - x5);
    let (t3, d3) = (x3 + x4, x3 - x4);
    let re1 = t3.mul_add(c3, t2.mul_add(c2, t1.mul_add(c1, x0)));
    let im1 = quarter_turn(d3.mul_add(s3, d2.mul_add(s2, d1 * s1)), dir);
    let re2 = t3.mul_add(c1, t2.mul_add(c3, t1.mul_add(c2, x0)));
    let im2 = quarter_turn(d3.mul_neg_add(s1, d2.mul_neg_add(s3, d1 * s2)), dir);
    let re3 = t3.mul_add(c2, t2.mul_add(c1, t1.mul_add(c3, x0)));
    let im3 = quarter_turn(d3.mul_add(s2, d2.mul_neg_add(s1, d1 * s3)), dir);
    [
        store(x0 + t1 + t2 + t3),
        store(re1 + im1),
        store(re2 + im2),
        store(re3 + im3),
        store(re3 - im3),
        store(re2 - im2),
        store(re1 - im1),
    ]
}

/// 11-point DFT with each complex number held in one `f64x2` (real, imaginary).
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "float vector math cannot overflow; straight-line kernel"
)]
pub(crate) fn dft11(input: [C; 11], dir: Direction) -> [C; 11] {
    let [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10] = input.map(load);
    let [c1, c2, c3, c4, c5] = [
        0.841_253_532_831_181_2,
        0.415_415_013_001_886_44,
        -0.142_314_838_273_285,
        -0.654_860_733_945_285_1,
        -0.959_492_973_614_497_4,
    ]
    .map(f64x2::splat);
    let [s1, s2, s3, s4, s5] = [
        0.540_640_817_455_597_6,
        0.909_631_995_354_518_3,
        0.989_821_441_880_932_8,
        0.755_749_574_354_258_3,
        0.281_732_556_841_429_67,
    ]
    .map(f64x2::splat);
    let (t1, d1) = (x1 + x10, x1 - x10);
    let (t2, d2) = (x2 + x9, x2 - x9);
    let (t3, d3) = (x3 + x8, x3 - x8);
    let (t4, d4) = (x4 + x7, x4 - x7);
    let (t5, d5) = (x5 + x6, x5 - x6);
    let re1 = t5.mul_add(
        c5,
        t4.mul_add(c4, t3.mul_add(c3, t2.mul_add(c2, t1.mul_add(c1, x0)))),
    );
    let im1 = quarter_turn(
        d5.mul_add(s5, d4.mul_add(s4, d3.mul_add(s3, d2.mul_add(s2, d1 * s1)))),
        dir,
    );
    let re2 = t5.mul_add(
        c1,
        t4.mul_add(c3, t3.mul_add(c5, t2.mul_add(c4, t1.mul_add(c2, x0)))),
    );
    let im2 = quarter_turn(
        d5.mul_neg_add(
            s1,
            d4.mul_neg_add(s3, d3.mul_neg_add(s5, d2.mul_add(s4, d1 * s2))),
        ),
        dir,
    );
    let re3 = t5.mul_add(
        c4,
        t4.mul_add(c1, t3.mul_add(c2, t2.mul_add(c5, t1.mul_add(c3, x0)))),
    );
    let im3 = quarter_turn(
        d5.mul_add(
            s4,
            d4.mul_add(s1, d3.mul_neg_add(s2, d2.mul_neg_add(s5, d1 * s3))),
        ),
        dir,
    );
    let re4 = t5.mul_add(
        c2,
        t4.mul_add(c5, t3.mul_add(c1, t2.mul_add(c3, t1.mul_add(c4, x0)))),
    );
    let im4 = quarter_turn(
        d5.mul_neg_add(
            s2,
            d4.mul_add(s5, d3.mul_add(s1, d2.mul_neg_add(s3, d1 * s4))),
        ),
        dir,
    );
    let re5 = t5.mul_add(
        c3,
        t4.mul_add(c2, t3.mul_add(c4, t2.mul_add(c1, t1.mul_add(c5, x0)))),
    );
    let im5 = quarter_turn(
        d5.mul_add(
            s3,
            d4.mul_neg_add(s2, d3.mul_add(s4, d2.mul_neg_add(s1, d1 * s5))),
        ),
        dir,
    );
    [
        store(x0 + t1 + t2 + t3 + t4 + t5),
        store(re1 + im1),
        store(re2 + im2),
        store(re3 + im3),
        store(re4 + im4),
        store(re5 + im5),
        store(re5 - im5),
        store(re4 - im4),
        store(re3 - im3),
        store(re2 - im2),
        store(re1 - im1),
    ]
}

/// 13-point DFT with each complex number held in one `f64x2` (real, imaginary).
#[inline]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "float vector math cannot overflow; straight-line kernel"
)]
pub(crate) fn dft13(input: [C; 13], dir: Direction) -> [C; 13] {
    let [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12] = input.map(load);
    let [c1, c2, c3, c4, c5, c6] = [
        0.885_456_025_653_209_9,
        0.568_064_746_731_155_8,
        0.120_536_680_255_323,
        -0.354_604_887_042_535_45,
        -0.748_510_748_171_101_2,
        -0.970_941_817_426_052,
    ]
    .map(f64x2::splat);
    let [s1, s2, s3, s4, s5, s6] = [
        0.464_723_172_043_768_5,
        0.822_983_865_893_656_4,
        0.992_708_874_098_054,
        0.935_016_242_685_414_8,
        0.663_122_658_240_795_2,
        0.239_315_664_287_557_68,
    ]
    .map(f64x2::splat);
    let (t1, d1) = (x1 + x12, x1 - x12);
    let (t2, d2) = (x2 + x11, x2 - x11);
    let (t3, d3) = (x3 + x10, x3 - x10);
    let (t4, d4) = (x4 + x9, x4 - x9);
    let (t5, d5) = (x5 + x8, x5 - x8);
    let (t6, d6) = (x6 + x7, x6 - x7);
    let re1 = t6.mul_add(
        c6,
        t5.mul_add(
            c5,
            t4.mul_add(c4, t3.mul_add(c3, t2.mul_add(c2, t1.mul_add(c1, x0)))),
        ),
    );
    let im1 = quarter_turn(
        d6.mul_add(
            s6,
            d5.mul_add(s5, d4.mul_add(s4, d3.mul_add(s3, d2.mul_add(s2, d1 * s1)))),
        ),
        dir,
    );
    let re2 = t6.mul_add(
        c1,
        t5.mul_add(
            c3,
            t4.mul_add(c5, t3.mul_add(c6, t2.mul_add(c4, t1.mul_add(c2, x0)))),
        ),
    );
    let im2 = quarter_turn(
        d6.mul_neg_add(
            s1,
            d5.mul_neg_add(
                s3,
                d4.mul_neg_add(s5, d3.mul_add(s6, d2.mul_add(s4, d1 * s2))),
            ),
        ),
        dir,
    );
    let re3 = t6.mul_add(
        c5,
        t5.mul_add(
            c2,
            t4.mul_add(c1, t3.mul_add(c4, t2.mul_add(c6, t1.mul_add(c3, x0)))),
        ),
    );
    let im3 = quarter_turn(
        d6.mul_add(
            s5,
            d5.mul_add(
                s2,
                d4.mul_neg_add(s1, d3.mul_neg_add(s4, d2.mul_add(s6, d1 * s3))),
            ),
        ),
        dir,
    );
    let re4 = t6.mul_add(
        c2,
        t5.mul_add(
            c6,
            t4.mul_add(c3, t3.mul_add(c1, t2.mul_add(c5, t1.mul_add(c4, x0)))),
        ),
    );
    let im4 = quarter_turn(
        d6.mul_neg_add(
            s2,
            d5.mul_neg_add(
                s6,
                d4.mul_add(s3, d3.mul_neg_add(s1, d2.mul_neg_add(s5, d1 * s4))),
            ),
        ),
        dir,
    );
    let re5 = t6.mul_add(
        c4,
        t5.mul_add(
            c1,
            t4.mul_add(c6, t3.mul_add(c2, t2.mul_add(c3, t1.mul_add(c5, x0)))),
        ),
    );
    let im5 = quarter_turn(
        d6.mul_add(
            s4,
            d5.mul_neg_add(
                s1,
                d4.mul_neg_add(s6, d3.mul_add(s2, d2.mul_neg_add(s3, d1 * s5))),
            ),
        ),
        dir,
    );
    let re6 = t6.mul_add(
        c3,
        t5.mul_add(
            c4,
            t4.mul_add(c2, t3.mul_add(c5, t2.mul_add(c1, t1.mul_add(c6, x0)))),
        ),
    );
    let im6 = quarter_turn(
        d6.mul_neg_add(
            s3,
            d5.mul_add(
                s4,
                d4.mul_neg_add(s2, d3.mul_add(s5, d2.mul_neg_add(s1, d1 * s6))),
            ),
        ),
        dir,
    );
    [
        store(x0 + t1 + t2 + t3 + t4 + t5 + t6),
        store(re1 + im1),
        store(re2 + im2),
        store(re3 + im3),
        store(re4 + im4),
        store(re5 + im5),
        store(re6 + im6),
        store(re6 - im6),
        store(re5 - im5),
        store(re4 - im4),
        store(re3 - im3),
        store(re2 - im2),
        store(re1 - im1),
    ]
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use crate::codelet;

    fn input<const N: usize>() -> [C; N] {
        core::array::from_fn(|i| {
            let t = f64::from(u32::try_from(i).unwrap());
            Complex::new((t * 0.7).sin() + 1.0, (t * 1.9).cos() - 0.3 * t)
        })
    }

    fn close<const N: usize>(a: [C; N], b: [C; N], what: &str) {
        for (x, y) in a.iter().zip(&b) {
            assert!(
                (x.re - y.re).abs() < 1e-12 && (x.im - y.im).abs() < 1e-12,
                "{what}: {x:?} vs {y:?}"
            );
        }
    }

    #[test]
    fn vector_codelets_match_scalar_codelets() {
        for dir in [Direction::Forward, Direction::Backward] {
            close(
                dft5(input::<5>(), dir),
                codelet::dft5(input::<5>(), dir),
                "dft5",
            );
            close(
                dft7(input::<7>(), dir),
                codelet::dft7(input::<7>(), dir),
                "dft7",
            );
            close(
                dft11(input::<11>(), dir),
                codelet::dft11(input::<11>(), dir),
                "dft11",
            );
            close(
                dft13(input::<13>(), dir),
                codelet::dft13(input::<13>(), dir),
                "dft13",
            );
        }
    }
}

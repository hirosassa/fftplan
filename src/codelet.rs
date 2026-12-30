//! Straight-line DFT kernels ("codelets") for small radices.
//!
//! Each kernel is a fully unrolled `p`-point DFT on a fixed-size array, which
//! removes loops, twiddle lookups and bounds checks from the hot butterfly.

use crate::{Complex, Direction, Float};

type C<T> = Complex<T>;

/// Multiplies by `exp(∓iπ/2)` (`-i` forward, `+i` backward): one step of the 4th
/// root of unity, which is also the odd-part rotation of the radix-3/5 kernels.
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
fn dft2<T: Float>([a, b]: [C<T>; 2]) -> [C<T>; 2] {
    [a + b, a - b]
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
fn dft3<T: Float>([a, b, c]: [C<T>; 3], dir: Direction) -> [C<T>; 3] {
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
fn dft4<T: Float>([a, b, c, d]: [C<T>; 4], dir: Direction) -> [C<T>; 4] {
    let (s0, s1) = (a + c, a - c);
    let (t0, t1) = (b + d, quarter_turn(b - d, dir));
    [s0 + t0, s1 + t1, s0 - t0, s1 - t1]
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "complex float math cannot overflow"
)]
fn dft5<T: Float>([x0, x1, x2, x3, x4]: [C<T>; 5], dir: Direction) -> [C<T>; 5] {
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

/// Writes the `x.len()`-point DFT of `x` into `y` using a codelet.
///
/// Returns `false`, leaving `y` untouched, when no codelet exists for that
/// length or `y` has the wrong length.
pub(crate) fn apply<T: Float>(x: &[C<T>], y: &mut [C<T>], dir: Direction) -> bool {
    fn store<T: Float, const N: usize>(y: &mut [C<T>], r: [C<T>; N]) -> bool {
        if y.len() != N {
            return false;
        }
        for (o, v) in y.iter_mut().zip(r) {
            *o = v;
        }
        true
    }
    match x.len() {
        2 => <[C<T>; 2]>::try_from(x).is_ok_and(|a| store(y, dft2(a))),
        3 => <[C<T>; 3]>::try_from(x).is_ok_and(|a| store(y, dft3(a, dir))),
        4 => <[C<T>; 4]>::try_from(x).is_ok_and(|a| store(y, dft4(a, dir))),
        5 => <[C<T>; 5]>::try_from(x).is_ok_and(|a| store(y, dft5(a, dir))),
        _ => false,
    }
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

    #[test]
    fn codelets_match_reference_dft() {
        for n in 2..=5 {
            for dir in [Direction::Forward, Direction::Backward] {
                let x = input(n);
                let mut y = vec![Complex::ZERO; n];
                assert!(apply(&x, &mut y, dir), "no codelet for n={n}");
                let expected = reference::dft(&x, dir).unwrap();
                for (a, e) in y.iter().zip(&expected) {
                    assert!(
                        (a.re - e.re).abs() < 1e-12 && (a.im - e.im).abs() < 1e-12,
                        "n={n} dir={dir:?}: {a:?} vs {e:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn unsupported_length_reports_no_codelet_and_leaves_output_alone() {
        let x = input(7);
        let mut y = vec![Complex::new(9.0, 9.0); 7];
        assert!(!apply(&x, &mut y, Direction::Forward));
        assert!(y.iter().all(|c| *c == Complex::new(9.0, 9.0)));
    }
}

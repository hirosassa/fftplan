//! Rader's algorithm: a prime-length DFT as a cyclic convolution of length `p - 1`.

use crate::ct::factorize;
use crate::twiddle::{twiddle, usize_to_f64};
use crate::{Complex, Direction, Error, Float, Plan};

#[derive(Debug, Clone)]
pub(crate) struct Rader<T> {
    /// `g^r mod p` for `r` in `0..p-1`, `g` a primitive root.
    powers: Vec<usize>,
    /// `g^{-q} mod p` for `q` in `0..p-1`.
    inverse_powers: Vec<usize>,
    /// FFT of the twiddle sequence, pre-scaled by `1/(p-1)`.
    kernel_spectrum: Vec<Complex<T>>,
    forward: Box<Plan<T>>,
    backward: Box<Plan<T>>,
}

impl<T: Float> Rader<T> {
    /// `p` must be an odd prime.
    pub(crate) fn new(p: usize, dir: Direction) -> Result<Self, Error> {
        let len = p
            .checked_sub(1)
            .filter(|&l| l > 0)
            .ok_or(Error::InvalidLength)?;
        let g = primitive_root(p)?;
        let mut powers = Vec::with_capacity(len);
        let mut acc = 1_usize;
        for _ in 0..len {
            powers.push(acc);
            acc = mul_mod(acc, g, p)?;
        }
        // g^{p-2} is g^{-1} mod p (Fermat).
        let g_inv = pow_mod(g, p.checked_sub(2).ok_or(Error::InvalidLength)?, p)?;
        let mut inverse_powers = Vec::with_capacity(len);
        let mut acc = 1_usize;
        for _ in 0..len {
            inverse_powers.push(acc);
            acc = mul_mod(acc, g_inv, p)?;
        }

        // Cyclic kernel c'_s = W^{g^{-s}}, W = exp(±2πi/p).
        let kernel = inverse_powers
            .iter()
            .map(|&idx| twiddle(idx, p, dir))
            .collect::<Result<Vec<_>, _>>()?;
        let forward = Box::new(Plan::new(len, Direction::Forward)?);
        let backward = Box::new(Plan::new(len, Direction::Backward)?);
        let mut kernel_spectrum = vec![Complex::ZERO; len];
        forward.execute(&kernel, &mut kernel_spectrum)?;
        let inv_len = T::from_f64(1.0 / usize_to_f64(len)?);
        for v in &mut kernel_spectrum {
            *v = v.scale(inv_len);
        }
        Ok(Self {
            powers,
            inverse_powers,
            kernel_spectrum,
            forward,
            backward,
        })
    }

    #[expect(
        clippy::arithmetic_side_effects,
        reason = "complex float math cannot overflow"
    )]
    pub(crate) fn execute(
        &self,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
    ) -> Result<(), Error> {
        let x0 = input.first().copied().ok_or(Error::InvalidLength)?;
        let permuted = self
            .powers
            .iter()
            .map(|&i| input.get(i).copied().ok_or(Error::Overflow))
            .collect::<Result<Vec<_>, _>>()?;
        let sum = permuted.iter().fold(x0, |acc, &v| acc + v);

        let mut spectrum = vec![Complex::ZERO; permuted.len()];
        self.forward.execute(&permuted, &mut spectrum)?;
        for (s, &k) in spectrum.iter_mut().zip(&self.kernel_spectrum) {
            *s = *s * k;
        }
        let mut conv = vec![Complex::ZERO; permuted.len()];
        self.backward.execute(&spectrum, &mut conv)?;

        *output.first_mut().ok_or(Error::InvalidLength)? = sum;
        for (&idx, &y) in self.inverse_powers.iter().zip(&conv) {
            *output.get_mut(idx).ok_or(Error::Overflow)? = x0 + y;
        }
        Ok(())
    }
}

fn mul_mod(a: usize, b: usize, m: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or(Error::Overflow)?
        .checked_rem(m)
        .ok_or(Error::InvalidLength)
}

fn pow_mod(mut base: usize, mut exp: usize, m: usize) -> Result<usize, Error> {
    let mut result = 1_usize.checked_rem(m).ok_or(Error::InvalidLength)?;
    while exp > 0 {
        if exp & 1 == 1 {
            result = mul_mod(result, base, m)?;
        }
        base = mul_mod(base, base, m)?;
        exp >>= 1_u32;
    }
    Ok(result)
}

/// Smallest primitive root of the odd prime `p`.
fn primitive_root(p: usize) -> Result<usize, Error> {
    let phi = p.checked_sub(1).ok_or(Error::InvalidLength)?;
    let mut prime_factors = factorize(phi)?;
    prime_factors.dedup();
    for g in 2..p {
        let mut is_root = true;
        for &q in &prime_factors {
            let e = phi.checked_div(q).ok_or(Error::InvalidLength)?;
            if pow_mod(g, e, p)? == 1 {
                is_root = false;
                break;
            }
        }
        if is_root {
            return Ok(g);
        }
    }
    Err(Error::InvalidLength)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn primitive_roots_of_small_primes() {
        assert_eq!(primitive_root(3).unwrap(), 2);
        assert_eq!(primitive_root(5).unwrap(), 2);
        assert_eq!(primitive_root(7).unwrap(), 3);
        assert_eq!(primitive_root(11).unwrap(), 2);
        assert_eq!(primitive_root(13).unwrap(), 2);
    }

    #[test]
    fn a_modulus_without_a_primitive_root_is_reported() {
        // p = 2 has an empty candidate range; there is no generator to return.
        assert_eq!(primitive_root(2).unwrap_err(), Error::InvalidLength);
    }

    #[test]
    fn the_primitive_root_generates_every_nonzero_residue() {
        for p in [3_usize, 5, 7, 11, 13, 17, 97, 257] {
            let g = primitive_root(p).unwrap();
            let mut seen = vec![false; p];
            let mut acc = 1_usize;
            for _ in 0..p - 1 {
                assert!(!seen[acc], "p={p} g={g} repeats {acc}");
                seen[acc] = true;
                acc = acc * g % p;
            }
            assert_eq!(acc, 1, "p={p} g={g} must have order p-1");
        }
    }

    #[test]
    fn modular_power_matches_repeated_multiplication() {
        assert_eq!(pow_mod(3, 4, 7).unwrap(), 4);
        assert_eq!(pow_mod(5, 0, 7).unwrap(), 1);
    }
}

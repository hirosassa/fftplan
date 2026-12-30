//! Planning strategies: how a length-`n` transform is decomposed, plus the
//! candidate enumeration and analytic cost model used by `Estimate` planning.

use core::fmt;
use core::str::FromStr;

use crate::Error;
use crate::ct::{factorize, radices};
use crate::twiddle::usize_to_f64;

/// Primes above this make Rader/Bluestein candidates worth considering; below
/// it the direct butterfly is always competitive.
const LARGE_PRIME: usize = 7;
/// Cap on distinct stage orderings tried per length.
const MAX_ORDERINGS: usize = 12;

/// A concrete way of computing a length-`n` DFT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Strategy {
    /// Mixed-radix Cooley–Tukey with the given stage radices, outermost first.
    CooleyTukey(Vec<usize>),
    /// Rader's algorithm; the length must be an odd prime.
    Rader,
    /// Bluestein's chirp-z algorithm.
    Bluestein,
}

impl fmt::Display for Strategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CooleyTukey(radices) => {
                write!(f, "ct:")?;
                for (i, r) in radices.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    write!(f, "{r}")?;
                }
                Ok(())
            }
            Self::Rader => write!(f, "rader"),
            Self::Bluestein => write!(f, "bluestein"),
        }
    }
}

impl FromStr for Strategy {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "rader" => Ok(Self::Rader),
            "bluestein" => Ok(Self::Bluestein),
            _ => {
                let list = s.strip_prefix("ct:").ok_or(Error::InvalidStrategy)?;
                // `ct:` alone is the empty radix list used for length 1.
                if list.is_empty() {
                    return Ok(Self::CooleyTukey(Vec::new()));
                }
                let radices = list
                    .split(',')
                    .map(|r| r.parse::<usize>().map_err(|_| Error::InvalidStrategy))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Self::CooleyTukey(radices))
            }
        }
    }
}

/// Every strategy worth considering for length `n`, in no particular order.
pub(crate) fn candidates(n: usize) -> Result<Vec<Strategy>, Error> {
    let primes = factorize(n)?;
    let grouped = radices(primes.clone());
    let mut out: Vec<Strategy> = Vec::new();
    for ordering in orderings(&grouped) {
        out.push(Strategy::CooleyTukey(ordering));
    }
    if primes != grouped {
        out.push(Strategy::CooleyTukey(primes.clone()));
    }
    if primes.last().is_some_and(|&p| p > LARGE_PRIME) {
        if primes.len() == 1 {
            out.push(Strategy::Rader);
        }
        out.push(Strategy::Bluestein);
    }
    // For n == 1 `orderings(&[])` already yields the single empty radix list (the identity).
    Ok(out)
}

/// Up to [`MAX_ORDERINGS`] distinct permutations of `items`.
fn orderings(items: &[usize]) -> Vec<Vec<usize>> {
    fn recurse(rest: &mut Vec<usize>, current: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if out.len() >= MAX_ORDERINGS {
            return;
        }
        if rest.is_empty() {
            out.push(current.clone());
            return;
        }
        let mut tried = Vec::new();
        for i in 0..rest.len() {
            let Some(&pick) = rest.get(i) else { continue };
            if tried.contains(&pick) {
                continue;
            }
            tried.push(pick);
            rest.remove(i);
            current.push(pick);
            recurse(rest, current, out);
            current.pop();
            rest.insert(i, pick);
        }
    }
    let mut out = Vec::new();
    recurse(&mut items.to_vec(), &mut Vec::new(), &mut out);
    out
}

/// Approximate flop count of one `p`-point butterfly.
fn butterfly_cost(p: usize) -> Result<f64, Error> {
    Ok(match p {
        2 => 4.0,
        3 => 14.0,
        4 => 16.0,
        5 => 34.0,
        7 => 72.0,
        11 => 150.0,
        13 => 200.0,
        _ => {
            let p = usize_to_f64(p)?;
            8.0 * p * p
        }
    })
}

/// Estimated cost of `strategy` for length `n`, in rough flops.
///
/// # Errors
///
/// [`Error::Overflow`] if `n` is too large for the model, or
/// [`Error::InvalidStrategy`] if the strategy does not apply to `n`.
pub(crate) fn cost(n: usize, strategy: &Strategy) -> Result<f64, Error> {
    let nf = usize_to_f64(n)?;
    match strategy {
        Strategy::CooleyTukey(stages) => {
            let mut total = 0.0;
            for &r in stages {
                let rf = usize_to_f64(r)?;
                // n/r butterflies, each preceded by (r-1) twiddle multiplies and a gather.
                total += nf / rf * (butterfly_cost(r)? + 6.0 * (rf - 1.0)) + 2.0 * nf;
            }
            Ok(total)
        }
        Strategy::Rader => {
            let len = n.checked_sub(1).ok_or(Error::InvalidStrategy)?;
            Ok(2.0 * best_cost(len)? + 6.0 * usize_to_f64(len)? + 4.0 * nf)
        }
        Strategy::Bluestein => {
            let m = n
                .checked_mul(2)
                .and_then(|v| v.checked_sub(1))
                .and_then(usize::checked_next_power_of_two)
                .ok_or(Error::Overflow)?;
            Ok(2.0 * best_cost(m)? + 6.0 * usize_to_f64(m)? + 12.0 * nf)
        }
    }
}

/// Cost of the cheapest candidate for `n`.
pub(crate) fn best_cost(n: usize) -> Result<f64, Error> {
    let mut best: Option<f64> = None;
    for candidate in candidates(n)? {
        let c = cost(n, &candidate)?;
        best = Some(best.map_or(c, |b| c.min(b)));
    }
    best.ok_or(Error::InvalidStrategy)
}

/// The candidate with the lowest estimated cost; ties go to the earlier candidate.
pub(crate) fn estimate(n: usize) -> Result<Strategy, Error> {
    let mut best: Option<(f64, Strategy)> = None;
    for candidate in candidates(n)? {
        let c = cost(n, &candidate)?;
        if best.as_ref().is_none_or(|(b, _)| c < *b) {
            best = Some((c, candidate));
        }
    }
    best.map(|(_, s)| s).ok_or(Error::InvalidStrategy)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn strategies_round_trip_through_text() {
        for s in [
            Strategy::CooleyTukey(vec![4, 2, 3]),
            Strategy::CooleyTukey(vec![97]),
            Strategy::CooleyTukey(vec![]),
            Strategy::Rader,
            Strategy::Bluestein,
        ] {
            assert_eq!(s.to_string().parse::<Strategy>().unwrap(), s);
        }
        assert_eq!(Strategy::CooleyTukey(vec![4, 2]).to_string(), "ct:4,2");
    }

    #[test]
    fn malformed_strategy_text_is_rejected() {
        for bad in ["", "ct:a,b", "ct:4,", "fft", "ct:4;2"] {
            assert_eq!(
                bad.parse::<Strategy>().unwrap_err(),
                Error::InvalidStrategy,
                "{bad:?}"
            );
        }
    }

    #[test]
    fn orderings_are_distinct_and_capped() {
        let two = orderings(&[4, 2]);
        assert_eq!(two, vec![vec![4, 2], vec![2, 4]]);
        assert_eq!(orderings(&[3, 3]), vec![vec![3, 3]]);
        assert!(orderings(&[2, 3, 5, 7, 11, 13]).len() <= MAX_ORDERINGS);
    }

    #[test]
    fn candidates_cover_the_expected_algorithms() {
        let c = candidates(17).unwrap();
        assert!(c.contains(&Strategy::CooleyTukey(vec![17])));
        assert!(c.contains(&Strategy::Rader));
        assert!(c.contains(&Strategy::Bluestein));
        let c = candidates(64).unwrap();
        assert!(c.iter().all(|s| matches!(s, Strategy::CooleyTukey(_))));
        assert_eq!(candidates(1).unwrap(), vec![Strategy::CooleyTukey(vec![])]);
    }

    #[test]
    fn estimate_prefers_codelet_radices_and_fast_algorithms_for_big_primes() {
        assert!(matches!(estimate(64).unwrap(), Strategy::CooleyTukey(r) if r == vec![4, 4, 4]));
        assert_eq!(estimate(10_007).unwrap(), Strategy::Bluestein);
        assert_eq!(estimate(7).unwrap(), Strategy::CooleyTukey(vec![7]));
    }

    #[test]
    fn rader_and_bluestein_are_candidates_only_for_primes_above_the_direct_limit() {
        assert_eq!(candidates(7).unwrap(), vec![Strategy::CooleyTukey(vec![7])]);
        let c11 = candidates(11).unwrap();
        assert!(c11.contains(&Strategy::Rader) && c11.contains(&Strategy::Bluestein));
        // A composite with a large prime factor can use Bluestein but never Rader.
        let c22 = candidates(22).unwrap();
        assert!(c22.contains(&Strategy::Bluestein) && !c22.contains(&Strategy::Rader));
    }

    #[test]
    fn every_codelet_radix_is_modelled_cheaper_than_a_generic_butterfly() {
        let generic = |p: usize| 8.0 * f64::from(u32::try_from(p).unwrap()).powi(2);
        for p in [3, 4, 5, 7, 11, 13] {
            assert!(butterfly_cost(p).unwrap() < generic(p), "radix {p}");
        }
        // Radix 2 is a single add and subtract: far below even its generic 8*p^2 = 32.
        assert!(butterfly_cost(2).unwrap() < butterfly_cost(3).unwrap());
        let costs: Vec<_> = [2, 3, 4, 5, 7, 11, 13]
            .iter()
            .map(|&p| butterfly_cost(p).unwrap())
            .collect();
        assert!(
            costs.is_sorted_by(|a, b| a < b),
            "cost grows with the radix: {costs:?}"
        );
    }

    #[test]
    fn stage_costs_add_up_and_scale_linearly_with_the_length() {
        let stage = |n, r| cost(n, &Strategy::CooleyTukey(vec![r])).unwrap();
        for (a, b) in [(2, 3), (4, 5), (3, 13)] {
            let both = cost(60, &Strategy::CooleyTukey(vec![a, b])).unwrap();
            assert!(
                (both - (stage(60, a) + stage(60, b))).abs() < 1e-9,
                "radices {a},{b}"
            );
            let flipped = cost(60, &Strategy::CooleyTukey(vec![b, a])).unwrap();
            assert!(
                (both - flipped).abs() < 1e-9,
                "stage order does not change the model"
            );
        }
        for r in [2, 3, 4, 5, 7, 13] {
            assert!(
                (stage(240, r) - 2.0 * stage(120, r)).abs() < 1e-9,
                "radix {r}"
            );
        }
    }

    #[test]
    fn a_stage_costs_its_butterflies_plus_twiddles_plus_a_pass_over_the_data() {
        // n = 16, radix 4: 4 butterflies (16 flops) with 3 twiddle multiplies (6 flops each),
        // plus 2 flops per element. Update this if the cost model is retuned on purpose.
        let c = cost(16, &Strategy::CooleyTukey(vec![4])).unwrap();
        assert!((c - (4.0 * (16.0 + 18.0) + 32.0)).abs() < 1e-9, "{c}");
    }

    #[test]
    fn the_prime_length_algorithms_are_costed_by_their_inner_convolutions() {
        let n = 97_usize;
        let nf = f64::from(u32::try_from(n).unwrap());
        let rader = cost(n, &Strategy::Rader).unwrap();
        assert!(
            (rader - (2.0 * best_cost(n - 1).unwrap() + 6.0 * (nf - 1.0) + 4.0 * nf)).abs() < 1e-9
        );

        let m = 256_usize; // smallest power of two >= 2n - 1
        let mf = f64::from(u32::try_from(m).unwrap());
        let bluestein = cost(n, &Strategy::Bluestein).unwrap();
        assert!((bluestein - (2.0 * best_cost(m).unwrap() + 6.0 * mf + 12.0 * nf)).abs() < 1e-9);
    }

    #[test]
    fn estimate_keeps_smooth_composites_on_cooley_tukey() {
        for n in [10, 35, 77, 143, 360, 1001] {
            assert!(
                matches!(estimate(n).unwrap(), Strategy::CooleyTukey(_)),
                "n={n} should not need Rader or Bluestein"
            );
        }
    }
}

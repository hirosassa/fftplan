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
    if out.is_empty() {
        // n == 1: the empty radix list is the identity transform.
        out.push(Strategy::CooleyTukey(Vec::new()));
    }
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
}

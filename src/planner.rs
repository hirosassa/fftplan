//! FFTW-style planner: pick a strategy by cost model (`Estimate`) or by timing
//! the candidates (`Measure`), and remember measured choices as "wisdom".

use core::fmt::Write as _;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::strategy::{Strategy, candidates};
use crate::twiddle::usize_to_f64;
use crate::{Complex, Direction, Error, Float, Plan};

/// How much effort planning spends choosing a strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerFlags {
    /// Use the analytic cost model; instantaneous and deterministic.
    Estimate,
    /// Execute every candidate and keep the fastest; results are remembered.
    Measure,
}

/// Wisdom is keyed by length, direction and scalar width (`f32` vs `f64` can
/// prefer different strategies).
type Key = (usize, Direction, usize);

/// Time budget per measurement trial and the number of trials (best one wins).
const TRIAL_BUDGET: Duration = Duration::from_micros(400);
const TRIALS: usize = 3;

/// Creates plans according to [`PlannerFlags`] and accumulates wisdom.
#[derive(Debug, Clone)]
pub struct Planner {
    flags: PlannerFlags,
    wisdom: BTreeMap<Key, Strategy>,
}

impl Planner {
    #[must_use]
    pub fn new(flags: PlannerFlags) -> Self {
        Self {
            flags,
            wisdom: BTreeMap::new(),
        }
    }

    /// Plans a length-`n` transform, reusing wisdom when it has an entry.
    ///
    /// # Errors
    ///
    /// Any error from [`Plan::new`] / [`Plan::with_strategy`], including
    /// [`Error::InvalidStrategy`] when imported wisdom does not fit `n`.
    pub fn plan<T: Float>(&mut self, n: usize, dir: Direction) -> Result<Plan<T>, Error> {
        if n == 0 {
            return Err(Error::InvalidLength);
        }
        let key = (n, dir, size_of::<T>());
        if let Some(strategy) = self.wisdom.get(&key) {
            return Plan::with_strategy(n, dir, strategy);
        }
        match self.flags {
            PlannerFlags::Estimate => Plan::new(n, dir),
            PlannerFlags::Measure => {
                let best = measure::<T>(n, dir)?;
                self.wisdom.insert(key, best.strategy().clone());
                Ok(best)
            }
        }
    }

    /// Serialises the wisdom, one `n f|b scalar-bytes strategy` line per entry.
    #[must_use]
    pub fn export_wisdom(&self) -> String {
        let mut out = String::new();
        for (&(n, dir, bytes), strategy) in &self.wisdom {
            let d = match dir {
                Direction::Forward => 'f',
                Direction::Backward => 'b',
            };
            // Writing to a String cannot fail.
            if writeln!(out, "{n} {d} {bytes} {strategy}").is_err() {
                break;
            }
        }
        out
    }

    /// Merges wisdom produced by [`Self::export_wisdom`]; existing entries for
    /// the same key are replaced.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidStrategy`] if any line is malformed; nothing is merged then.
    pub fn import_wisdom(&mut self, text: &str) -> Result<(), Error> {
        let mut parsed = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let mut fields = line.splitn(4, ' ');
            let (Some(n), Some(d), Some(bytes), Some(strategy)) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                return Err(Error::InvalidStrategy);
            };
            let dir = match d {
                "f" => Direction::Forward,
                "b" => Direction::Backward,
                _ => return Err(Error::InvalidStrategy),
            };
            let key = (
                n.parse().map_err(|_| Error::InvalidStrategy)?,
                dir,
                bytes.parse().map_err(|_| Error::InvalidStrategy)?,
            );
            parsed.push((key, strategy.parse::<Strategy>()?));
        }
        self.wisdom.extend(parsed);
        Ok(())
    }

    /// Number of remembered strategies.
    #[must_use]
    pub fn wisdom_len(&self) -> usize {
        self.wisdom.len()
    }
}

/// Builds and times every candidate, returning the fastest plan.
fn measure<T: Float>(n: usize, dir: Direction) -> Result<Plan<T>, Error> {
    let input = (0..n)
        .map(|i| {
            let t = usize_to_f64(i)?;
            Ok(Complex::new(T::from_f64(t.sin()), T::from_f64(t.cos())))
        })
        .collect::<Result<Vec<Complex<T>>, Error>>()?;
    let mut output = vec![Complex::ZERO; n];
    let mut best: Option<(Duration, Plan<T>)> = None;
    let mut last_error = Error::InvalidStrategy;
    for candidate in candidates(n)? {
        let plan = match Plan::with_strategy(n, dir, &candidate) {
            Ok(plan) => plan,
            // A candidate that cannot be built is skipped; if none can, the
            // last error is returned below.
            Err(e) => {
                last_error = e;
                continue;
            }
        };
        let elapsed = time_plan(&plan, &input, &mut output)?;
        if is_faster(elapsed, best.as_ref().map(|(b, _)| *b)) {
            best = Some((elapsed, plan));
        }
    }
    best.map(|(_, plan)| plan).ok_or(last_error)
}

/// Whether `candidate` should replace the current best; ties keep the earlier candidate so
/// results do not depend on timer noise between equal plans.
fn is_faster(candidate: Duration, best: Option<Duration>) -> bool {
    best.is_none_or(|b| candidate < b)
}

/// Best-of-[`TRIALS`] mean time of one execution.
fn time_plan<T: Float>(
    plan: &Plan<T>,
    input: &[Complex<T>],
    output: &mut [Complex<T>],
) -> Result<Duration, Error> {
    let mut best: Option<Duration> = None;
    for _ in 0..TRIALS {
        let start = Instant::now();
        let mut reps = 0_u32;
        loop {
            plan.execute(input, output)?;
            reps = reps.checked_add(1).ok_or(Error::Overflow)?;
            if start.elapsed() >= TRIAL_BUDGET {
                break;
            }
        }
        let mean = start.elapsed().checked_div(reps).ok_or(Error::Overflow)?;
        best = Some(best.map_or(mean, |b| b.min(mean)));
    }
    best.ok_or(Error::Overflow)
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
                Complex::new((t * 0.2).sin(), (t * 0.9).cos() + 0.01 * t)
            })
            .collect()
    }

    fn assert_matches_reference(plan: &Plan<f64>, n: usize) {
        let input = signal(n);
        let mut out = vec![Complex::ZERO; n];
        plan.execute(&input, &mut out).unwrap();
        let expected = reference::dft(&input, Direction::Forward).unwrap();
        for (a, e) in out.iter().zip(&expected) {
            assert!(
                (a.re - e.re).abs() < 1e-7 && (a.im - e.im).abs() < 1e-7,
                "n={n}"
            );
        }
    }

    #[test]
    fn estimate_agrees_with_plan_new_and_records_no_wisdom() {
        let mut planner = Planner::new(PlannerFlags::Estimate);
        for n in [1, 12, 17, 64, 210] {
            let from_planner = planner.plan::<f64>(n, Direction::Forward).unwrap();
            let from_new = Plan::<f64>::new(n, Direction::Forward).unwrap();
            assert_eq!(from_planner.strategy(), from_new.strategy());
        }
        assert_eq!(planner.wisdom_len(), 0);
    }

    #[test]
    fn measure_returns_a_correct_plan_and_remembers_the_choice() {
        let mut planner = Planner::new(PlannerFlags::Measure);
        for n in [12, 17, 64, 100] {
            let plan = planner.plan::<f64>(n, Direction::Forward).unwrap();
            assert_matches_reference(&plan, n);
            let again = planner.plan::<f64>(n, Direction::Forward).unwrap();
            assert_eq!(plan.strategy(), again.strategy());
        }
        assert_eq!(planner.wisdom_len(), 4);
    }

    #[test]
    fn wisdom_round_trips_and_overrides_the_planner() {
        let mut source = Planner::new(PlannerFlags::Measure);
        source.plan::<f64>(30, Direction::Backward).unwrap();
        source.plan::<f32>(30, Direction::Forward).unwrap();
        let text = source.export_wisdom();
        assert_eq!(text.lines().count(), 2);

        let mut target = Planner::new(PlannerFlags::Estimate);
        target.import_wisdom(&text).unwrap();
        assert_eq!(target.export_wisdom(), text);

        let mut forced = Planner::new(PlannerFlags::Estimate);
        forced.import_wisdom("17 f 8 bluestein\n").unwrap();
        let plan = forced.plan::<f64>(17, Direction::Forward).unwrap();
        assert_eq!(plan.strategy(), &Strategy::Bluestein);
        assert_matches_reference(&plan, 17);
        // Other scalar widths and directions are unaffected by that entry.
        let other = forced.plan::<f32>(17, Direction::Forward).unwrap();
        assert_ne!(other.strategy(), &Strategy::Bluestein);
    }

    #[test]
    fn malformed_wisdom_is_rejected_atomically() {
        let mut planner = Planner::new(PlannerFlags::Estimate);
        for bad in [
            "17 f 8",
            "x f 8 rader",
            "17 q 8 rader",
            "17 f 8 fft",
            "17 f y rader",
        ] {
            assert_eq!(
                planner.import_wisdom(bad).unwrap_err(),
                Error::InvalidStrategy,
                "{bad:?}"
            );
        }
        assert_eq!(
            planner.import_wisdom("17 f 8 rader\nbroken").unwrap_err(),
            Error::InvalidStrategy
        );
        assert_eq!(planner.wisdom_len(), 0);
    }

    #[test]
    fn inapplicable_imported_wisdom_surfaces_at_plan_time() {
        let mut planner = Planner::new(PlannerFlags::Estimate);
        planner.import_wisdom("12 f 8 rader").unwrap();
        assert_eq!(
            planner.plan::<f64>(12, Direction::Forward).unwrap_err(),
            Error::InvalidStrategy
        );
    }

    #[test]
    fn the_first_candidate_is_always_accepted_and_only_strictly_faster_ones_replace_it() {
        let (fast, slow) = (Duration::from_nanos(10), Duration::from_nanos(20));
        assert!(is_faster(slow, None));
        assert!(is_faster(fast, Some(slow)));
        assert!(!is_faster(slow, Some(fast)));
        assert!(
            !is_faster(fast, Some(fast)),
            "ties keep the earlier candidate"
        );
    }

    #[test]
    fn zero_length_is_rejected() {
        let mut planner = Planner::new(PlannerFlags::Measure);
        assert_eq!(
            planner.plan::<f64>(0, Direction::Forward).unwrap_err(),
            Error::InvalidLength
        );
    }
}

use super::{MatchResult, Mode, Options, Verdict};
use crate::sprt;
use std::{io, num::NonZeroU32};

pub(super) fn nelo_summary(counts: [u64; 5], sprt: Option<&sprt::Config>) -> String {
    let method = if sprt.is_some() {
        "SPRT-adjusted approximate 95% CI"
    } else {
        "fixed-sample approximate 95% CI"
    };
    match estimate(counts, sprt) {
        Some(sprt::Estimate {
            nelo,
            interval: [lower, upper],
        }) => {
            format!("{nelo:+.1} ({lower:+.1}, {upper:+.1}) [{method}]")
        }
        None => "unavailable (insufficient pair-score variation)".into(),
    }
}

fn estimate(counts: [u64; 5], sprt: Option<&sprt::Config>) -> Option<sprt::Estimate> {
    match sprt {
        Some(config) => config.estimate(counts),
        None => sprt::fixed_estimate(counts),
    }
}

#[derive(Default)]
pub(super) struct MatchScore<'a> {
    sprt: Option<&'a sprt::Config>,
    pass_floor: u64,
    pairs: u64,
    max_pairs: u64,
    counts: [u64; 5],
    wdl: [u64; 3],
    llr: f64,
    early_pass: Option<(u64, f64)>,
    accepted: Option<(&'static str, f64)>,
}

impl<'a> MatchScore<'a> {
    pub(super) fn new(options: &'a Options, mode: Mode) -> io::Result<Self> {
        let (sprt, pass_floor) = match mode {
            Mode::Gainer => (
                Some(&options.sprt.gainer),
                options.min_passed_gainer_pairs.min(options.max_pairs),
            ),
            Mode::NonRegression => (Some(&options.sprt.non_regression), 0),
            Mode::DataRefresh => (Some(&options.sprt.data_refresh), 0),
            Mode::Fixed => (None, 0),
        };
        if sprt.as_ref().is_some_and(|sprt| !sprt.validate()) {
            return Err(io::Error::other("invalid SPRT nElo bounds or error rates"));
        }
        Ok(Self {
            sprt,
            pass_floor,
            max_pairs: options.max_pairs,
            ..Self::default()
        })
    }

    pub(super) fn print_bounds(&self) {
        if let Some(sprt) = self.sprt {
            println!(
                "SPRT [{}, {}] nElo, alpha={} beta={}",
                sprt.lower_nelo, sprt.upper_nelo, sprt.alpha, sprt.beta
            );
        }
    }

    pub(super) fn next_pair(&self) -> Option<u64> {
        (self.accepted.is_none() && self.pairs < self.max_pairs).then_some(self.pairs)
    }

    pub(super) fn max_pairs(&self) -> u64 {
        self.max_pairs
    }

    pub(super) fn record(&mut self, [first, second]: [usize; 2]) -> io::Result<()> {
        self.counts[first + second] += 1;
        self.wdl[2 - first] += 1;
        self.wdl[2 - second] += 1;
        self.pairs += 1;
        if let Some(sprt) = self.sprt {
            self.llr = sprt.llr(self.counts)?;
        }
        let decision = self.sprt.as_ref().and_then(|sprt| {
            let (lower, upper) = sprt.boundaries();
            if self.llr >= upper {
                Some(("H1", sprt.upper_nelo))
            } else if self.llr <= lower {
                Some(("H0", sprt.lower_nelo))
            } else {
                None
            }
        });
        if self.pairs.is_multiple_of(10) || decision.is_some() {
            println!("{}", self.tally());
        }
        if let Some((hypothesis, nelo)) = decision {
            if hypothesis == "H1" && self.pairs < self.pass_floor {
                println!(
                    "gainer passed at pair {}; continuing to {} pairs",
                    self.pairs, self.pass_floor
                );
                self.early_pass = Some((self.pairs, nelo));
                self.sprt = None;
                self.max_pairs = self.pass_floor;
            } else {
                self.accepted = Some((hypothesis, nelo));
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        max_batches: [usize; 2],
        candidate_visits: [NonZeroU32; 2],
    ) -> io::Result<MatchResult> {
        if self.next_pair().is_some() {
            return Err(io::Error::other("match ended with incomplete game pairs"));
        }
        println!("{}", self.summary(max_batches));
        let verdict = match self.accepted {
            Some(("H1", _)) => Verdict::Passed,
            Some(_) => Verdict::Failed,
            None if self.early_pass.is_some() => Verdict::Passed,
            None if self.sprt.is_some() => Verdict::Inconclusive,
            None => Verdict::Fixed,
        };
        let estimate = estimate(self.counts, self.sprt);
        Ok(MatchResult {
            verdict,
            pairs: self.pairs,
            nelo: estimate.as_ref().map(|e| e.nelo),
            ci95: estimate.map(|e| e.interval),
            wdl: self.wdl,
            counts: self.counts,
            candidate_visits,
        })
    }

    fn tally(&self) -> String {
        let evidence = if self.sprt.is_some() {
            format!(" LLR={:.4}", self.llr)
        } else {
            String::new()
        };
        format!(
            "pairs={} candidate W/D/L={:?} nElo={} pentanomial={:?}{evidence}",
            self.pairs,
            self.wdl,
            nelo_summary(self.counts, self.sprt),
            self.counts
        )
    }

    pub(super) fn summary(&self, max_batches: [usize; 2]) -> String {
        let status = if let Some((hypothesis, nelo)) = self.accepted {
            format!("accepted {hypothesis} ({nelo:+} nElo)")
        } else {
            let verdict = if let Some((pair, nelo)) = self.early_pass {
                format!("accepted H1 ({nelo:+} nElo) at pair {pair}")
            } else if self.sprt.is_some() {
                "inconclusive at cap".into()
            } else {
                "fixed match complete".into()
            };
            format!("{verdict}: {}", self.tally())
        };
        format!("{status}; largest inference batches (baseline/candidate)={max_batches:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reporting_labels_sprt_and_fixed_estimates() {
        let counts = [135, 440, 682, 529, 214];
        let config = sprt::Config {
            lower_nelo: 0.0,
            upper_nelo: 20.0,
            alpha: 0.05,
            beta: 0.05,
        };
        assert_eq!(
            nelo_summary(counts, Some(&config)),
            "+24.8 (+1.7, +47.2) [SPRT-adjusted approximate 95% CI]"
        );
        assert_eq!(
            nelo_summary(counts, None),
            "+28.1 (+17.3, +38.9) [fixed-sample approximate 95% CI]"
        );
        assert_eq!(
            nelo_summary([0; 5], None),
            "unavailable (insufficient pair-score variation)"
        );
    }
}

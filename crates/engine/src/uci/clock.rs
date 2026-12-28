use crate::{chess::Color, settings::TimeManagement};
use std::time::Duration;

pub(super) struct Limits {
    pub time: Option<Duration>,
    pub nodes: u32,
}

impl Limits {
    pub fn parse(
        args: &[&str],
        turn: Color,
        ply: u64,
        settings: TimeManagement,
    ) -> Result<Self, &'static str> {
        let mut remaining = None;
        let mut increment = 0;
        let mut fixed = None;
        let mut nodes = u32::MAX;
        let mut infinite = false;
        for (i, key) in args.iter().enumerate() {
            let number = || {
                args.get(i + 1)
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or("expected a number after go option")
            };
            match (*key, turn) {
                ("wtime", Color::White) | ("btime", Color::Black) => remaining = Some(number()?),
                ("winc", Color::White) | ("binc", Color::Black) => increment = number()?,
                ("movetime", _) => fixed = Some(number()?),
                ("nodes", _) => nodes = u32::try_from(number()?).unwrap_or(u32::MAX),
                ("infinite", _) => infinite = true,
                _ => {}
            }
        }
        let time = if infinite {
            None
        } else if let Some(ms) = fixed {
            Some(Duration::from_millis(ms))
        } else if let Some(ms) = remaining {
            Some(settings.budget(ms, increment, ply))
        } else if nodes != u32::MAX {
            None
        } else {
            return Err("expected clock, movetime, nodes or infinite");
        };
        Ok(Self { time, nodes })
    }
}

// Lc0 SimpleTimeManager's base allocation, without bonuses or saved-time tracking.
// https://github.com/LeelaChessZero/lc0/blob/master/src/search/classic/stoppers/simple.cc
impl TimeManagement {
    fn budget(self, remaining: u64, increment: u64, ply: u64) -> Duration {
        let available = remaining.saturating_sub(self.overhead_ms);
        let fraction = self.base_fraction
            + self.ply_fraction * ply as f64
            + self.increment_multiplier * increment as f64 / remaining.max(1) as f64;
        Duration::from_millis((available as f64 * fraction.min(1.0)) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_uses_moving_side_and_never_spends_future_increment() {
        let settings = TimeManagement {
            overhead_ms: 20,
            base_fraction: 0.014,
            ply_fraction: 0.00049,
            increment_multiplier: 1.5,
        };
        let args = [
            "wtime", "10000", "btime", "70", "winc", "100", "binc", "200",
        ];
        let white = Limits::parse(&args, Color::White, 0, settings).unwrap();
        assert_eq!(white.time, Some(Duration::from_millis(289)));
        assert_eq!(
            Limits::parse(&args, Color::Black, 0, settings)
                .unwrap()
                .time,
            Some(Duration::from_millis(50))
        );
        assert!(settings.budget(10000, 100, 50) > settings.budget(10000, 100, 0));
        assert_eq!(settings.budget(10, 100, 42), Duration::ZERO);
    }
}

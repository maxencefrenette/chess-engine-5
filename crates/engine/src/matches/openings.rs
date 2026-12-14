use super::Options;
use crate::chess::Game;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{io, num::NonZeroU32};

pub(super) struct Opening {
    pub(super) game: Game,
    pub(super) visits: NonZeroU32,
}

pub(super) fn scaled_visits(visits: NonZeroU32, ratio: f64) -> NonZeroU32 {
    NonZeroU32::new((f64::from(visits.get()) * ratio).round() as u32).unwrap_or(NonZeroU32::MIN)
}

pub(super) fn load(options: &Options, seed: u64) -> io::Result<Vec<Opening>> {
    if options.batch == 0 || options.max_pairs == 0 || options.max_pairs > u64::MAX / 2 {
        return Err(io::Error::other(
            "batch must be positive and max pairs must be positive and fit twice in u64",
        ));
    }
    let [min, max] = options.baseline_visits_per_move;
    if min > max {
        return Err(io::Error::other("baseline visit minimum exceeds maximum"));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let openings =
        chess_opening_book::load(&options.opening_book, options.max_pairs as usize, seed)?
            .into_iter()
            .map(|fen| {
                let game = Game::from_fen(&fen)
                    .map_err(|error| io::Error::other(format!("opening {fen}: {error}")))?;
                if game.outcome().is_some() {
                    return Err(io::Error::other(format!("terminal opening: {fen}")));
                }
                Ok(Opening {
                    game,
                    visits: NonZeroU32::new(rng.random_range(min.get()..=max.get())).unwrap(),
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
    println!(
        "opening_book={} pairs={} seed={seed}",
        options.opening_book,
        openings.len()
    );
    Ok(openings)
}

#[chess_config::toml_config]
#[derive(Clone, Copy, serde::Serialize)]
pub struct EngineConfig {
    pub search: SearchSettings,
    pub uci: UciSettings,
}

#[chess_config::toml_config]
#[derive(Clone, Copy, serde::Serialize)]
pub struct UciSettings {
    pub batch_size: std::num::NonZeroU16,
    pub time_management: TimeManagement,
}

#[chess_config::toml_config]
#[derive(Clone, Copy, serde::Serialize)]
pub struct TimeManagement {
    pub overhead_ms: u64,
    #[range(min = 0.0, max = 1.0)]
    pub base_fraction: f64,
    #[range(min = 0.0)]
    pub ply_fraction: f64,
    #[range(min = 0.0)]
    pub increment_multiplier: f64,
}

#[chess_config::toml_config]
#[derive(Clone, Copy, serde::Serialize)]
pub struct SearchSettings {
    pub root_move: RootMove,
    #[range(min = 0.0)]
    pub exploration: f32,
    #[range(min = 0.0)]
    pub root_exploration: f32,
    pub reuse_subtree: bool,
    pub first_play: FirstPlay,
    pub pending_value: PendingValue,
    #[range(min_exclusive = 0.0)]
    pub policy_temperature: f32,
}

#[chess_config::toml_config]
#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum FirstPlay {
    Zero {},
    Parent {
        #[range(min = 0.0, max = 2.0)]
        reduction: f32,
        #[range(min = 0.0, max = 2.0)]
        root_reduction: f32,
    },
}

#[chess_config::toml_config]
#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PendingValue {
    Loss {
        #[range(min = 0.0, max = 1.0)]
        amount: f32,
    },
    Mean {},
}

#[chess_config::toml_config]
#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RootMove {
    Visits {},
    Negamax {
        /// Depth in plies, including the root move.
        depth: std::num::NonZeroUsize,
        /// Weight given to the best eligible continuation when ranking a move.
        #[range(min = 0.0, max = 1.0)]
        blend: f32,
        /// Root-only penalty in units of the visit-scaled WDL standard deviation.
        #[range(min = 0.0)]
        uncertainty: f32,
    },
}

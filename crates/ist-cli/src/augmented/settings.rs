//! Multi-start controls are local to augmented. Standard docking and
//! confirmation retain the engine's original search parameters.
use std::collections::HashSet;

use anyhow::{Result, ensure};
use ist_dock::search::SearchParams;
use ist_dock::search::augmented::RefinementBudget;

#[derive(clap::ValueEnum, Clone, Copy, Default)]
enum Effort {
    #[default]
    Standard,
    Light,
    Tiny,
}

#[derive(clap::Args, Default)]
#[group(id = "estimation", multiple = true)]
pub(super) struct Options {
    /// Number of estimates, using consecutive seeds starting at --seed.
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    repeats: Option<u16>,
    /// Explicit, distinct search seeds instead of --repeats. --seed still controls confirmation.
    #[arg(long, value_delimiter = ',', conflicts_with = "repeats", value_name = "S1,S2,...")]
    seeds: Option<Vec<u64>>,
    /// Reuse the first seed's representative and auxiliary poses and fitted starts (default off).
    #[arg(long, value_name = "on|off", value_parser = clap::builder::BoolishValueParser::new(), hide_possible_values = true)]
    share_reps: Option<bool>,
    /// Per-estimate child search preset. Specific child options override this preset.
    #[arg(long, value_enum, default_value = "standard")]
    effort: Effort,
    /// Nearest donors used for each child, including auxiliaries (1-16).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=16))]
    donors: Option<u8>,
    /// Maximum poses to transfer per donor (1-9).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=9))]
    donor_modes: Option<u8>,
    /// Mutations per search for a child with six active torsions (scaled with flexibility).
    #[arg(long)]
    mutations: Option<u16>,
    /// Extra random starting poses per child and seed.
    #[arg(long)]
    random_starts: Option<u16>,
    /// Grid optimization iterations per start or mutation for children.
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    child_iters: Option<u16>,
    /// Number of distinct child poses to refine on the exact surface per seed.
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
    polish_modes: Option<u16>,
    /// TPE proposals for representatives (0 = ordinary docking). With a positive
    /// count, representatives also undergo child search and require confirmation.
    #[arg(long)]
    rep_steps: Option<u32>,
    /// TPE proposals for auxiliaries (default 128).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    aux_steps: Option<u32>,
}

pub(super) struct Plan {
    pub seeds: Vec<u64>,
    pub share_reps: bool,
    pub donors: usize,
    pub modes: usize,
    pub children: SearchParams,
    pub budget: RefinementBudget,
    pub rep_steps: usize,
    pub aux_steps: usize,
}

impl Options {
    pub(super) fn plan(&self, params: &SearchParams) -> Result<Plan> {
        let seeds = self.seeds.clone().unwrap_or_else(|| {
            (0..self.repeats.unwrap_or(1))
                .map(|i| params.seed.wrapping_add(u64::from(i)))
                .collect()
        });
        ensure!(!seeds.is_empty() && seeds.iter().collect::<HashSet<_>>().len() == seeds.len(),
            "supply one or more distinct seeds");
        let (donors, modes, mutations, random, polish, iters) = match self.effort {
            Effort::Standard => (4, 4, 128, 12, 4, params.chain_iters),
            Effort::Light => (4, 2, 64, 6, 3, 32),
            Effort::Tiny => (3, 2, 32, 3, 2, 26),
        };
        let mut children = params.clone();
        children.chain_iters = self.child_iters.map_or(iters, usize::from);
        Ok(Plan {
            seeds,
            share_reps: self.share_reps.unwrap_or(false),
            donors: usize::from(self.donors.unwrap_or(donors)),
            modes: usize::from(self.donor_modes.unwrap_or(modes)),
            children,
            budget: RefinementBudget {
                mutations: usize::from(self.mutations.unwrap_or(mutations)),
                random_starts: usize::from(self.random_starts.unwrap_or(random)),
                polish_modes: usize::from(self.polish_modes.unwrap_or(polish)),
            },
            rep_steps: self.rep_steps.unwrap_or(0) as usize,
            aux_steps: self.aux_steps.unwrap_or(128) as usize,
        })
    }
}

impl Plan {
    pub(super) fn log(&self) {
        eprintln!("seeds={:?} share_reps={} rep_steps={} aux_steps={} donors={} modes={} mutations={} random={} child_iters={} polish={}",
            self.seeds, self.share_reps, self.rep_steps, self.aux_steps, self.donors, self.modes,
            self.budget.mutations, self.budget.random_starts, self.children.chain_iters, self.budget.polish_modes);
    }
}

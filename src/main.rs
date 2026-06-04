mod board;
mod mcts;
mod model;
mod play;
mod web_play;
mod utils;

use clap::{Parser, Subcommand};
use tracing::{error, info};

use crate::utils::init_logging;

#[derive(Parser)]
#[command(name = "gomoku_zero", about = "AlphaZero-style Gomoku AI")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Play against the AI in a web browser
    Web {
        /// Board size (default 20)
        #[arg(long, default_value = "20")]
        board_size: usize,

        /// Number of CNN channels (must match the model)
        #[arg(long, default_value = "128")]
        channels: usize,

        /// Path to model checkpoint (.safetensors)
        #[arg(long)]
        model: Option<String>,

        /// Server port
        #[arg(long, default_value = "8080")]
        port: u16,
    },

    /// Play against the AI in the terminal
    Play {
        /// Board size (default 20)
        #[arg(long, default_value = "20")]
        board_size: usize,

        /// Number of CNN channels (must match the model)
        #[arg(long, default_value = "128")]
        channels: usize,

        /// Path to model checkpoint (.safetensors)
        #[arg(long)]
        model: Option<String>,

        /// MCTS simulations per AI move
        #[arg(long, default_value = "100")]
        n_playout: usize,

        /// PUCT exploration constant
        #[arg(long, default_value = "5.0")]
        c_puct: f32,

        /// AI plays first (Black)
        #[arg(long)]
        ai_first: bool,
    },
}

fn main() {
    let cli = Cli::parse();

    init_logging();
    info!("starting server ...");
    match cli.command {
        Command::Web {
            board_size, channels, model, port,
        } => {
            let config = web_play::WebPlayConfig {
                board_size,
                channels,
                model_path: model,
                port,
            };
            if let Err(e) = web_play::run_web_play(config) {
                error!("Error: {:?}", e);
                std::process::exit(1);
            }
        }

        Command::Play {
            board_size, channels, model, n_playout, c_puct, ai_first,
        } => {
            let config = play::PlayConfig {
                board_size,
                channels,
                model_path: model,
                n_playout,
                c_puct,
                ai_first,
            };
            if let Err(e) = play::run_play(config) {
                error!("Error: {:?}", e);
                std::process::exit(1);
            }
        }
    }
}

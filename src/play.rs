/// Terminal-based human vs AI gameplay.

use std::io::{self, Write};
use anyhow::Result;
use candle_core::Device;
use tracing::info;

use crate::board::Board;
use crate::mcts::Mcts;

pub struct PlayConfig {
    pub board_size: usize,
    pub channels: usize,
    pub model_path: Option<String>,
    pub n_playout: usize,
    pub c_puct: f32,
    pub ai_first: bool,
}

/// Run an interactive human vs AI game in the terminal.
pub fn run_play(config: PlayConfig) -> Result<()> {
    let device = Device::new_metal(0).unwrap();
    let board_size = config.board_size;

    let (model, _varmap) = if let Some(ref path) = config.model_path {
        info!("Loading model from {}...", path);
        let model = crate::model::load_model(path, board_size, config.channels, &device)?;
        let varmap = candle_nn::VarMap::new(); // dummy, won't be saved
        (model, varmap)
    } else {
        info!("No model specified, using untrained model.");
        crate::model::create_model(board_size, config.channels, &device)?
    };

    let mut board = Board::new(board_size);
    let mut mcts = Mcts::new(config.c_puct, config.n_playout);
    let human_player: i8 = if config.ai_first { -1 } else { 1 };
    let mut current_player: i8 = 1;

    if config.ai_first {
        info!("AI plays Black (X). You play White (O).");
    } else {
        info!("You play Black (X). AI plays White (O).");
    }

    loop {
        info!("\n{}", board);

        if board.move_count == board_size * board_size {
            info!("Board full — draw!");
            break;
        }

        if current_player == human_player {
            // Human turn
            let mv = loop {
                print!("Your move (e.g. h8): ");
                io::stdout().flush()?;
                let mut input = String::new();
                io::stdin().read_line(&mut input)?;
                let input = input.trim();
                if input == "quit" || input == "q" {
                    info!("Quitting.");
                    return Ok(());
                }
                if let Some(mv) = board.coord_to_move(input) {
                    if board.get_idx(mv) == 0 {
                        break mv;
                    }
                }
                info!("Invalid move. Try again.");
            };

            let (ended, winner) = board.make_move(mv, current_player);
            mcts.update_with_move(mv);

            if ended {
                info!("\n{}", board);
                match winner {
                    Some(_) => info!("You win!"),
                    None => info!("Draw!"),
                }
                break;
            }
        } else {
            // AI turn
            info!("AI thinking...");
            let (probs, action) = mcts.get_action_probs(
                &board, current_player, &model, &device, 1e-4,
            )?;

            let coord = board.move_to_coord(action);
            info!("AI plays: {} (value estimate from MCTS)", coord);

            // Print top moves for transparency
            let top_n = 3.min(probs.len());
            print!("  Top moves: ");
            for (i, (mv, prob)) in probs.iter().take(top_n).enumerate() {
                if i > 0 { print!(", "); }
                print!("{}({:.1}%)", board.move_to_coord(*mv), prob * 100.0);
            }

            let (ended, winner) = board.make_move(action, current_player);
            mcts.update_with_move(action);

            if ended {
                info!("\n{}", board);
                match winner {
                    Some(w) if w == human_player => info!("You win!"),
                    Some(_) => info!("AI wins!"),
                    None => info!("Draw!"),
                }
                break;
            }
        }

        current_player = -current_player;
    }

    Ok(())
}

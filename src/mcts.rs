/// Monte Carlo Tree Search with PUCT, backed by a neural network.
///
/// Each node stores:
/// - prior: prior probability from the policy network
/// - visit_count, value_sum: statistics for computing Q = value_sum / visit_count
/// - children: map from move index to child node
///
/// Q values are stored from the perspective of the player who just moved to reach
/// this node. During selection, the parent uses -child.q().

use std::collections::HashMap;
use std::rc::Rc;
use std::cell::RefCell;

use anyhow::{Result, Context};
use candle_core::{Device, Tensor};
use tracing::info;

use crate::board::Board;
use crate::model::PolicyValueModel;

pub struct MctsNode {
    pub prior: f32,
    pub visit_count: f32,
    pub value_sum: f32,
    children: HashMap<usize, Rc<RefCell<MctsNode>>>,
}

impl MctsNode {
    pub fn new(prior: f32) -> Self {
        Self { prior, visit_count: 0.0, value_sum: 0.0, children: HashMap::new() }
    }

    pub fn q(&self) -> f32 {
        if self.visit_count > 0.0 { self.value_sum / self.visit_count } else { 0.0 }
    }

    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    pub fn children(&self) -> &HashMap<usize, Rc<RefCell<MctsNode>>> {
        &self.children
    }

    /// Returns None if all children have NaN scores (model corrupted).
    pub(crate) fn select_action(&self, c_puct: f32) -> Option<usize> {
        let this = self;
        let sqrt_parent = (this.visit_count + 1.0).sqrt();
        let mut best_move = None;
        let mut best_score = f32::NEG_INFINITY;

        for (&mv, child) in &this.children {
            let c = child.borrow();
            let q = c.q();
            if q.is_nan() {
                return None;
            }
            let score = -q + c_puct * c.prior * sqrt_parent / (1.0 + c.visit_count);
            if score > best_score {
                best_score = score;
                best_move = Some(mv);
            }
        }
        best_move
    }

    pub(crate) fn get_child(&self, mv: usize) -> Rc<RefCell<MctsNode>> {
        self.children[&mv].clone()
    }

    pub(crate) fn expand(&mut self, action_priors: &[(usize, f32)]) {
        self.children.clear();
        for &(mv, prior) in action_priors {
            self.children.insert(mv, Rc::new(RefCell::new(MctsNode::new(prior))));
        }
    }

    pub(crate) fn update(&mut self, value: f32) {
        self.visit_count += 1.0;
        self.value_sum += value;
    }
}

pub struct Mcts {
    pub(crate) root: Rc<RefCell<MctsNode>>,
    pub(crate) c_puct: f32,
    pub(crate) n_playout: usize,
}

impl Mcts {
    pub fn new(c_puct: f32, n_playout: usize) -> Self {
        Self {
            root: Rc::new(RefCell::new(MctsNode::new(1.0))),
            c_puct,
            n_playout,
        }
    }

    /// Run MCTS and return (action_probabilities, chosen_action).
    /// Probabilities are (move_index, probability) pairs for visited children.
    pub fn get_action_probs(
        &mut self,
        board: &Board,
        current_player: i8,
        model: &PolicyValueModel,
        device: &Device,
        temp: f32,
    ) -> Result<(Vec<(usize, f32)>, usize)> {
        // Tactical shortcuts: immediate win or must-block
        if let Some(win_move) = board.find_winning_move(current_player) {
            return Ok((vec![(win_move, 1.0)], win_move));
        }
        if let Some(block_move) = board.find_winning_move(-current_player) {
            return Ok((vec![(block_move, 1.0)], block_move));
        }

        // Run simulations
        let mut total_model_call = 0;
        for _ in 0..self.n_playout {
            total_model_call += self.simulate(board, current_player, model, device)?;
        }
        info!("total_model_call {total_model_call}");

        // Collect visit counts from root children
        let moves = {
            let root = self.root.borrow();
            let m: Vec<(usize, f32)> = root.children.iter()
                .map(|(&mv, child)| (mv, child.borrow().visit_count))
                .collect();
            m
        };

        if moves.is_empty() {
            let lm = board.legal_moves();
            if let Some(&mv) = lm.first() {
                return Ok((vec![(mv, 1.0)], mv));
            }
            anyhow::bail!("no legal moves");
        }

        // Apply temperature
        let probs: Vec<(usize, f32)> = if temp < 1e-3 {
            let best = moves.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap().0;
            moves.iter().map(|&(mv, _)| (mv, if mv == best { 1.0 } else { 0.0 })).collect()
        } else {
            let scaled: Vec<f32> = moves.iter().map(|&(_, v)| v.powf(1.0 / temp)).collect();
            let sum: f32 = scaled.iter().sum();
            if sum < 1e-10 {
                moves.iter().map(|&(mv, _)| (mv, 1.0 / moves.len() as f32)).collect()
            } else {
                moves.iter().enumerate().map(|(i, &(mv, _))| (mv, scaled[i] / sum)).collect()
            }
        };

        let action = sample_action(&probs);
        Ok((probs, action))
    }

    /// Reuse the subtree for the chosen move.
    pub fn update_with_move(&mut self, last_move: usize) {
        let child = {
            let root = self.root.borrow();
            root.children.get(&last_move).cloned()
        };
        match child {
            Some(c) => self.root = c,
            None => self.root = Rc::new(RefCell::new(MctsNode::new(1.0))),
        }
    }

    /// Single simulation: select → expand & evaluate → backup.
    fn simulate(
        &self,
        board: &Board,
        current_player: i8,
        model: &PolicyValueModel,
        device: &Device,
    ) -> Result<i32> {
        let mut model_call_count = 0;
        let mut node = self.root.clone();
        let mut path: Vec<Rc<RefCell<MctsNode>>> = vec![node.clone()];
        let mut b = board.clone();
        let mut player = current_player;

        // Selection: traverse to a leaf
        while !node.borrow().is_leaf() {
            let action = match node.borrow().select_action(self.c_puct) {
                Some(a) => a,
                None => return Err(anyhow::anyhow!(
                    "MCTS selection failed: corrupted model (NaN Q-values detected)"
                )),
            };
            let child = node.borrow().get_child(action);
            let (new_b, ended, _) = b.next_board(action, player);
            b = new_b;
            if ended {
                // Reached a terminal state during selection; treat as leaf
                let leaf_value = match b.check_winner_full() {
                    Some(_) => -1.0, // player who needs to move now lost
                    None => 0.0,     // draw
                };
                // Backup
                let mut value = leaf_value;
                for n in path.iter().rev() {
                    n.borrow_mut().update(value);
                    value = -value;
                }
                return Ok(model_call_count);
            }
            player = -player;
            node = child;
            path.push(node.clone());
        }

        // Evaluation at leaf
        let leaf_value = {
            let winner = b.check_winner_full();
            if let Some(w) = winner {
                if w == player { 1.0 } else { -1.0 }
            } else if b.is_full() {
                0.0
            } else {
                // Expand leaf using model
                let state_data = b.encode_state(player);
                let state_tensor = Tensor::from_slice(
                    &state_data, (2, b.size, b.size), device,
                )?;
                let (policy_logits, value) = model.predict(&state_tensor, device)
                    .context("model inference in MCTS simulation failed")?;
                model_call_count += 1;

                // Guard against corrupted model producing NaN
                if value.is_nan() || policy_logits.iter().any(|v| v.is_nan()) {
                    return Err(anyhow::anyhow!(
                        "Model produced NaN output — weights may be corrupted"
                    ));
                }

                let candidates = b.candidate_moves(1);
                let priors = masked_softmax(&policy_logits, &candidates);
                node.borrow_mut().expand(&priors);
                value
            }
        };

        // Backup: update all nodes on path with alternating sign
        let mut value = leaf_value;
        for n in path.iter().rev() {
            n.borrow_mut().update(value);
            value = -value;
        }
        Ok(model_call_count)
    }
}

/// Softmax over a masked subset of logits.
/// Returns (move_index, probability) pairs sorted by probability.
pub(crate) fn masked_softmax(logits: &[f32], mask: &[usize]) -> Vec<(usize, f32)> {
    if mask.is_empty() {
        return vec![];
    }

    let extracted: Vec<f32> = mask.iter().map(|&i| logits[i]).collect();
    let max_val = extracted.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = extracted.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();

    if sum < 1e-10 {
        let p = 1.0 / mask.len() as f32;
        mask.iter().map(|&mv| (mv, p)).collect()
    } else {
        let mut result: Vec<(usize, f32)> = mask.iter().enumerate()
            .map(|(i, &mv)| (mv, exps[i] / sum))
            .collect();
        result.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        result
    }
}

/// Sample an action from a probability distribution.
pub(crate) fn sample_action(probs: &[(usize, f32)]) -> usize {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let r: f32 = rng.gen();
    let mut cum = 0.0f32;
    for &(mv, prob) in probs {
        cum += prob;
        if r <= cum {
            return mv;
        }
    }
    probs.last().map_or(0, |&(mv, _)| mv)
}

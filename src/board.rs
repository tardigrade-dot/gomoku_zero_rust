/// Gomoku board and game logic.
///
/// Board representation:
/// - 0 = empty, 1 = black (first player), -1 = white (second player)
/// - Board is stored as a flat Vec<i8> of size*size
/// - Move encoding: integer index = row * size + col

#[derive(Clone)]
pub struct Board {
    pub size: usize,
    cells: Vec<i8>,
    pub move_count: usize,
}

impl Board {
    pub fn new(size: usize) -> Self {
        Self { size, cells: vec![0; size * size], move_count: 0 }
    }

    pub fn get(&self, row: usize, col: usize) -> i8 {
        self.cells[row * self.size + col]
    }

    pub fn get_idx(&self, idx: usize) -> i8 {
        self.cells[idx]
    }

    /// Apply a move. Returns (game_ended, winner).
    /// winner is None for draw, Some(player) for win.
    pub fn make_move(&mut self, mv: usize, player: i8) -> (bool, Option<i8>) {
        debug_assert!(self.cells[mv] == 0, "move on occupied cell");
        self.cells[mv] = player;
        self.move_count += 1;

        if self.has_five_from(mv, player) {
            return (true, Some(player));
        }
        if self.move_count == self.size * self.size {
            return (true, None);
        }
        (false, None)
    }

    /// Create a new board with the given move applied.
    pub fn next_board(&self, mv: usize, player: i8) -> (Board, bool, Option<i8>) {
        let mut b = self.clone();
        let result = b.make_move(mv, player);
        (b, result.0, result.1)
    }

    /// All empty positions.
    pub fn legal_moves(&self) -> Vec<usize> {
        self.cells.iter()
            .enumerate()
            .filter(|(_, &v)| v == 0)
            .map(|(i, _)| i)
            .collect()
    }

    /// Empty positions within Chebyshev distance `dist` of existing stones.
    /// Returns center on empty board.
    pub fn candidate_moves(&self, dist: usize) -> Vec<usize> {
        let n = self.size * self.size;
        if self.move_count == 0 {
            let c = self.size / 2;
            return vec![c * self.size + c];
        }

        let mut near = vec![false; n];
        for i in 0..n {
            if self.cells[i] != 0 {
                let row = (i / self.size) as isize;
                let col = (i % self.size) as isize;
                let d = dist as isize;
                for dr in -d..=d {
                    for dc in -d..=d {
                        let r = row + dr;
                        let c = col + dc;
                        if r >= 0 && r < self.size as isize && c >= 0 && c < self.size as isize {
                            let idx = (r as usize) * self.size + (c as usize);
                            if self.cells[idx] == 0 {
                                near[idx] = true;
                            }
                        }
                    }
                }
            }
        }

        let moves: Vec<usize> = near.iter().enumerate()
            .filter(|(_, &v)| v)
            .map(|(i, _)| i)
            .collect();

        if moves.is_empty() {
            self.legal_moves()
        } else {
            moves
        }
    }

    /// Check if placing `player` at `mv` creates a five-in-a-row.
    pub fn has_five_from(&self, mv: usize, player: i8) -> bool {
        let row = (mv / self.size) as isize;
        let col = (mv % self.size) as isize;
        let dirs: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];

        for (dr, dc) in dirs {
            let count = 1
                + self.count_dir(row, col, dr, dc, player)
                + self.count_dir(row, col, -dr, -dc, player);
            if count >= 5 {
                return true;
            }
        }
        false
    }

    fn count_dir(&self, row: isize, col: isize, dr: isize, dc: isize, player: i8) -> usize {
        let mut count = 0;
        let mut r = row + dr;
        let mut c = col + dc;
        let s = self.size as isize;
        while r >= 0 && r < s && c >= 0 && c < s
            && self.cells[(r as usize) * self.size + (c as usize)] == player
        {
            count += 1;
            r += dr;
            c += dc;
        }
        count
    }

    /// Scan the entire board for a winner. Returns Some(player) or None.
    pub fn check_winner_full(&self) -> Option<i8> {
        for mv in 0..self.cells.len() {
            if self.cells[mv] != 0 {
                let p = self.cells[mv];
                if self.has_five_from(mv, p) {
                    return Some(p);
                }
            }
        }
        None
    }

    /// Is the board completely full? (draw)
    pub fn is_full(&self) -> bool {
        self.move_count == self.size * self.size
    }

    /// Find an immediate winning move for `player`, or None.
    pub fn find_winning_move(&self, player: i8) -> Option<usize> {
        for mv in self.legal_moves() {
            let (_, ended, winner) = self.next_board(mv, player);
            if ended && winner == Some(player) {
                return Some(mv);
            }
        }
        None
    }

    /// Encode board state for the neural network.
    /// Returns 2 * size * size floats:
    ///   [0..n): current_player's stones
    ///   [n..2n): opponent's stones
    pub fn encode_state(&self, current_player: i8) -> Vec<f32> {
        let n = self.size * self.size;
        let mut state = vec![0.0f32; 2 * n];
        let opp = -current_player;
        for i in 0..n {
            if self.cells[i] == current_player {
                state[i] = 1.0;
            } else if self.cells[i] == opp {
                state[n + i] = 1.0;
            }
        }
        state
    }

    /// Human-readable coordinate from move index.
    pub fn move_to_coord(&self, mv: usize) -> String {
        let row = mv / self.size;
        let col = mv % self.size;
        format!("{}{}", (b'A' + col as u8) as char, row + 1)
    }

    /// Parse coordinate like "h8" -> move index.
    pub fn coord_to_move(&self, s: &str) -> Option<usize> {
        let s = s.trim().to_lowercase();
        if s.len() < 2 { return None; }
        let col_char = s.chars().next()?;
        if !col_char.is_ascii_alphabetic() { return None; }
        let col = (col_char as u8 - b'a') as usize;
        let row: usize = s[1..].parse().ok()?;
        if row < 1 || row > self.size || col >= self.size {
            return None;
        }
        Some((row - 1) * self.size + col)
    }
}

impl std::fmt::Display for Board {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Column headers
        write!(f, "   ")?;
        for c in 0..self.size {
            write!(f, " {} ", (b'A' + c as u8) as char)?;
        }
        writeln!(f)?;

        for r in 0..self.size {
            write!(f, "{:2} ", r + 1)?;
            for c in 0..self.size {
                let ch = match self.get(r, c) {
                    1 => 'X',
                    -1 => 'O',
                    _ => '.',
                };
                write!(f, " {} ", ch)?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_win_horizontal() {
        let mut board = Board::new(15);
        // Place 5 black stones in a row
        for c in 0..5 {
            board.cells[7 * 15 + c] = 1;
        }
        assert_eq!(board.check_winner_full(), Some(1));
    }

    #[test]
    fn test_win_diagonal() {
        let mut board = Board::new(15);
        for i in 0..5 {
            board.cells[i * 15 + i] = -1;
        }
        assert_eq!(board.check_winner_full(), Some(-1));
    }

    #[test]
    fn test_candidate_moves_empty() {
        let board = Board::new(15);
        let moves = board.candidate_moves(1);
        assert_eq!(moves.len(), 1);
        assert_eq!(moves[0], 7 * 15 + 7); // center
    }

    #[test]
    fn test_encode_state() {
        let mut board = Board::new(15);
        board.make_move(0, 1); // black at a1
        let state = board.encode_state(1);
        assert_eq!(state[0], 1.0); // black sees own stone
        assert_eq!(state[225], 0.0); // no opponent stone at pos 0

        let state_w = board.encode_state(-1);
        assert_eq!(state_w[0], 0.0); // white doesn't have stone at 0
        assert_eq!(state_w[225], 1.0); // white sees opponent stone at 0
    }

    #[test]
    fn test_find_winning_move() {
        let mut board = Board::new(15);
        for c in 0..4 {
            board.make_move(0 * 15 + c, 1);
            board.make_move(1 * 15 + c, -1);
        }
        let win = board.find_winning_move(1);
        assert_eq!(win, Some(4)); // complete the row at (0,4)
    }
}

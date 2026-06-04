/// Web-based Gomoku UI: axum server + embedded HTML canvas board.
/// Human clicks to place stones; AI responds using MCTS + model.
///
/// Game state lives on a dedicated thread (Mcts uses Rc, which isn't Send).
/// Handlers communicate with the game thread via channels.

use std::collections::HashMap;
use std::sync::{mpsc, Arc};

use anyhow::Result;
use axum::{
    extract::{Path, State},
    response::Html,
    routing::{get, post},
    Json, Router,
};
use candle_core::Device;
use serde::{Deserialize, Serialize};
use tower_http::cors::{Any, CorsLayer};
use tracing::{error, info};
use uuid::Uuid;

use crate::board::Board;
use crate::mcts::Mcts;
use crate::model::PolicyValueModel;

// ---------------------------------------------------------------------------
// Request / response types
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct NewGameRequest {
    board_size: Option<usize>,
    #[serde(default = "default_n_playout")]
    n_playout: usize,
    #[serde(default = "default_c_puct")]
    c_puct: f32,
    #[serde(default)]
    ai_first: bool,
}

fn default_n_playout() -> usize { 100 }
fn default_c_puct() -> f32 { 1.0 }

#[derive(Serialize, Clone)]
struct CoordInfo {
    row: usize,
    col: usize,
    coord: String,
}

#[derive(Deserialize)]
struct MoveRequest {
    game_id: String,
    row: usize,
    col: usize,
}

#[derive(Serialize)]
struct NewGameResponse {
    game_id: String,
    board_size: usize,
    ai_move: Option<CoordInfo>,
}

#[derive(Serialize)]
struct MoveResponse {
    valid: bool,
    error: Option<String>,
    human_move: Option<CoordInfo>,
    ai_move: Option<CoordInfo>,
    game_over: bool,
    winner: Option<String>,
}

// ---------------------------------------------------------------------------
// Game thread: messages
// ---------------------------------------------------------------------------

struct GameMsg {
    /// Which game this command targets.
    game_id: String,
    /// Command payload.
    cmd: GameCommand,
    /// Oneshot sender to reply back to the HTTP handler.
    reply: tokio::sync::oneshot::Sender<GameReply>,
}

enum GameCommand {
    NewGame {
        board_size: usize,
        n_playout: usize,
        c_puct: f32,
        ai_first: bool,
    },
    MakeMove {
        row: usize,
        col: usize,
    },
    GetState,
}

/// Untagged reply — the HTTP handler knows which variant to expect.
enum GameReply {
    NewGame(NewGameResponse),
    Move(MoveResponse),
    State(serde_json::Value),
}

// ---------------------------------------------------------------------------
// Game session (lives only on the game thread)
// ---------------------------------------------------------------------------

struct GameSession {
    board: Board,
    mcts: Mcts,
    current_player: i8,
    human_player: i8,
    game_over: bool,
    winner: Option<String>,
    last_move: Option<(usize, usize)>,
}

impl GameSession {
    fn make_coord(&self, mv: usize) -> CoordInfo {
        let row = mv / self.board.size;
        let col = mv % self.board.size;
        let col_letter = (b'a' + col as u8) as char;
        let row_num = self.board.size - row;
        CoordInfo { row, col, coord: format!("{}{}", col_letter, row_num) }
    }
}

fn winner_string(winner: Option<i8>, human_player: i8) -> Option<String> {
    match winner {
        Some(w) if w == human_player => Some("black".into()),
        Some(_) => Some("white".into()),
        None => Some("draw".into()),
    }
}

// ---------------------------------------------------------------------------
// Game thread entry point
// ---------------------------------------------------------------------------

fn game_thread(rx: mpsc::Receiver<GameMsg>, model: Arc<PolicyValueModel>, device: Device) {
    let mut sessions: HashMap<String, GameSession> = HashMap::new();

    for msg in rx {
        let result = match msg.cmd {
            GameCommand::NewGame { board_size, n_playout, c_puct, ai_first } => {
                let human_player: i8 = if ai_first { -1 } else { 1 };
                let mut session = GameSession {
                    board: Board::new(board_size),
                    mcts: Mcts::new(c_puct, n_playout),
                    current_player: 1,
                    human_player,
                    game_over: false,
                    winner: None,
                    last_move: None,
                };
                let mut ai_move: Option<CoordInfo> = None;

                if ai_first {
                    match session.mcts.get_action_probs(
                        &session.board, 1, &model, &device, 1e-4,
                    ) {
                        Ok((_, action)) => {
                            session.board.make_move(action, 1);
                            session.mcts.update_with_move(action);
                            session.last_move = Some((action / board_size, action % board_size));
                            session.current_player = -1;
                            ai_move = Some(session.make_coord(action));
                        }
                        Err(e) => {
                            error!("[ERROR] model inference failed (ai first move): {e:#}");
                            panic!("model inference failed (ai first move)");
                        }
                    }
                }

                let game_id = msg.game_id.clone();
                sessions.insert(game_id, session);
                GameReply::NewGame(NewGameResponse { game_id: msg.game_id, board_size, ai_move })
            }

            GameCommand::MakeMove { row, col } => {
                let response = make_move_impl(&mut sessions, &msg.game_id, row, col, &model, &device);
                GameReply::Move(response)
            }

            GameCommand::GetState => {
                let reply = match sessions.get(&msg.game_id) {
                    Some(s) => {
                        let size = s.board.size;
                        let mut board = vec![vec![0i8; size]; size];
                        for r in 0..size {
                            for c in 0..size {
                                board[r][c] = s.board.get_idx(r * size + c);
                            }
                        }
                        let last_move = s.last_move.map(|(r, c)| CoordInfo {
                            row: r, col: c,
                            coord: format!("{}{}", (b'a' + c as u8) as char, size - r),
                        });
                        serde_json::json!({
                            "board": board,
                            "current_player": s.current_player,
                            "game_over": s.game_over,
                            "winner": s.winner,
                            "move_count": s.board.move_count,
                            "last_move": last_move,
                        })
                    }
                    None => serde_json::json!({ "error": "Game not found" }),
                };
                GameReply::State(reply)
            }
        };

        let _ = msg.reply.send(result);
    }
}

fn make_move_impl(
    sessions: &mut HashMap<String, GameSession>,
    game_id: &str,
    row: usize,
    col: usize,
    model: &PolicyValueModel,
    device: &Device,
) -> MoveResponse {
    let err = |msg: &str| MoveResponse {
        valid: false,
        error: Some(msg.into()),
        human_move: None,
        ai_move: None,
        game_over: false,
        winner: None,
    };

    let Some(session) = sessions.get_mut(game_id) else { return err("Game not found"); };

    if session.game_over {
        return MoveResponse {
            valid: false,
            error: Some("Game is over".into()),
            human_move: None,
            ai_move: None,
            game_over: true,
            winner: session.winner.clone(),
        };
    }

    if session.current_player != session.human_player {
        return err("Not your turn");
    }

    let mv = row * session.board.size + col;
    if session.board.get_idx(mv) != 0 {
        return err("Cell occupied");
    }

    // --- Human move ---
    let human_coord = session.make_coord(mv);
    let (ended, winner) = session.board.make_move(mv, session.human_player);
    session.mcts.update_with_move(mv);
    session.last_move = Some((row, col));

    if ended {
        session.game_over = true;
        session.winner = winner_string(winner, session.human_player);
        return MoveResponse {
            valid: true,
            error: None,
            human_move: Some(human_coord),
            ai_move: None,
            game_over: true,
            winner: session.winner.clone(),
        };
    }

    session.current_player = -session.current_player;

    // --- AI move ---
    let (ai_action, ai_coord) = match session.mcts.get_action_probs(
        &session.board,
        session.current_player,
        model,
        device,
        1e-4,
    ) {
        Ok((_, action)) => {
            let coord = session.make_coord(action);
            (action, coord)
        }
        Err(e) => {
            // einfo! to stderr is unbuffered — guaranteed to flush before panic
            error!("[ERROR] model inference failed: {e:#}");
            panic!("model inference failed");
            // if let Some(&action) = session.board.legal_moves().first() {
            //     let coord = session.make_coord(action);
            //     (action, coord)
            // } else {
            //     return MoveResponse {
            //         valid: true,
            //         error: None,
            //         human_move: Some(human_coord),
            //         ai_move: None,
            //         game_over: true,
            //         winner: Some("draw".into()),
            //     };
            // }
        }
    };

    let (ai_ended, ai_winner) = session.board.make_move(ai_action, session.current_player);
    session.mcts.update_with_move(ai_action);
    session.last_move = Some((ai_action / session.board.size, ai_action % session.board.size));

    if ai_ended {
        session.game_over = true;
        session.winner = winner_string(ai_winner, session.human_player);
        return MoveResponse {
            valid: true,
            error: None,
            human_move: Some(human_coord),
            ai_move: Some(ai_coord),
            game_over: true,
            winner: session.winner.clone(),
        };
    }

    session.current_player = -session.current_player;

    MoveResponse {
        valid: true,
        error: None,
        human_move: Some(human_coord),
        ai_move: Some(ai_coord),
        game_over: false,
        winner: None,
    }
}

// ---------------------------------------------------------------------------
// Axum shared state (just the channel sender, which is Send)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AppState {
    tx: mpsc::Sender<GameMsg>,
    default_board_size: usize,
}

// ---------------------------------------------------------------------------
// Route handlers
// ---------------------------------------------------------------------------

async fn serve_html() -> Html<&'static str> {
    Html(HTML_PAGE)
}

async fn handle_new_game(
    State(state): State<AppState>,
    Json(req): Json<NewGameRequest>,
) -> Json<NewGameResponse> {
    let board_size = req.board_size.unwrap_or(state.default_board_size);
    let game_id = Uuid::new_v4().to_string();
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();

    let _ = state.tx.send(GameMsg {
        game_id,
        cmd: GameCommand::NewGame {
            board_size,
            n_playout: req.n_playout,
            c_puct: req.c_puct,
            ai_first: req.ai_first,
        },
        reply: reply_tx,
    });

    match reply_rx.await {
        Ok(GameReply::NewGame(resp)) => Json(resp),
        _ => Json(NewGameResponse {
            game_id: String::new(),
            board_size,
            ai_move: None,
        }),
    }
}

async fn handle_move(
    State(state): State<AppState>,
    Json(req): Json<MoveRequest>,
) -> Json<MoveResponse> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();

    let _ = state.tx.send(GameMsg {
        game_id: req.game_id,
        cmd: GameCommand::MakeMove { row: req.row, col: req.col },
        reply: reply_tx,
    });

    match reply_rx.await {
        Ok(GameReply::Move(resp)) => Json(resp),
        _ => Json(MoveResponse {
            valid: false,
            error: Some("Internal error".into()),
            human_move: None,
            ai_move: None,
            game_over: false,
            winner: None,
        }),
    }
}

async fn handle_get_state(
    State(state): State<AppState>,
    Path(game_id): Path<String>,
) -> Json<serde_json::Value> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();

    let _ = state.tx.send(GameMsg {
        game_id,
        cmd: GameCommand::GetState,
        reply: reply_tx,
    });

    match reply_rx.await {
        Ok(GameReply::State(val)) => Json(val),
        _ => Json(serde_json::json!({ "error": "Internal error" })),
    }
}

// ---------------------------------------------------------------------------
// Web play entry point
// ---------------------------------------------------------------------------

pub struct WebPlayConfig {
    pub board_size: usize,
    pub channels: usize,
    pub model_path: Option<String>,
    pub port: u16,
}

pub fn run_web_play(config: WebPlayConfig) -> Result<()> {
    let device = Device::new_metal(0).unwrap();
    let board_size = config.board_size;
    let model: PolicyValueModel = if let Some(ref path) = config.model_path {
        info!("Loading model from {}...", path);
        crate::model::load_model(path, board_size, config.channels, &device)?
    } else {
        info!("No model specified, using untrained model.");
        crate::model::create_model(board_size, config.channels, &device)?.0
    };

    // Spawn a dedicated OS thread for game logic (Mcts uses Rc, can't be Send)
    let (tx, rx) = mpsc::channel::<GameMsg>();
    let game_device = device.clone();
    std::thread::spawn(move || game_thread(rx, Arc::new(model), game_device));

    let app_state = AppState { tx, default_board_size: board_size };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/", get(serve_html))
        .route("/api/new_game", post(handle_new_game))
        .route("/api/move", post(handle_move))
        .route("/api/state/{game_id}", get(handle_get_state))
        .layer(cors)
        .with_state(app_state);

    let addr = format!("0.0.0.0:{}", config.port);
    let url = format!("http://localhost:{}", config.port);
    info!("\n  Web UI ready at {}", url);

    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(&url).spawn();
    }
    #[cfg(not(target_os = "macos"))]
    {
        info!("  Open {} in your browser", url);
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?;

    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        axum::serve(listener, app).await?;
        Ok::<_, anyhow::Error>(())
    })
}

// ---------------------------------------------------------------------------
// Embedded HTML page
// ---------------------------------------------------------------------------

const HTML_PAGE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Gomoku AI</title>
<style>
  :root {
    --bg: #1a1a2e;
    --surface: #16213e;
    --text: #e0e0e0;
    --accent: #e94560;
    --gold: #f0c040;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    display: flex; flex-direction: column; align-items: center;
    min-height: 100vh; padding: 20px;
  }
  h1 {
    margin-bottom: 8px; font-weight: 300; letter-spacing: 2px;
    color: var(--gold);
  }
  #status {
    margin: 8px 0 16px; font-size: 16px; min-height: 24px;
    color: #aaa;
  }
  canvas {
    border-radius: 8px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5);
  }
  .controls {
    margin-top: 16px; display: flex; gap: 12px; flex-wrap: wrap; justify-content: center;
  }
  button {
    padding: 8px 20px; border: 1px solid #444; border-radius: 6px;
    background: var(--surface); color: var(--text); font-size: 14px; cursor: pointer;
    transition: background 0.2s;
  }
  button:hover { background: #1f3050; }
  .settings { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  .settings label { font-size: 13px; color: #888; }
  .settings input { width: 60px; padding: 4px 8px; border: 1px solid #444;
    border-radius: 4px; background: var(--surface); color: var(--text); text-align: center; }
  #move-info { margin-top: 8px; font-size: 13px; color: #888; min-height: 20px; }
</style>
</head>
<body>
<h1>GOMOKU AI</h1>
<div id="status">Loading...</div>
<canvas id="board"></canvas>
<div id="move-info"></div>
<div class="controls">
  <button onclick="newGame()">New Game</button>
  <button onclick="switchSide()">Switch Side</button>
  <div class="settings">
    <label>Size</label><input id="set-size" type="number" value="20" min="9" max="20">
    <label>Playouts</label><input id="set-playouts" type="number" value="100" min="50" max="2000" step="50">
  </div>
</div>

<script>
let gameId = null;
let boardSize = 20;
let board = [];
let currentPlayer = 1;
let humanPlayer = 1;
let gameOver = false;
let lastMove = null;
let aiMove = null;
let hoverPos = null;

const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');
const PAD = 30;

function cellSize() { return (canvas.width - 2 * PAD) / (boardSize - 1); }

function resizeCanvas() {
  const sz = Math.min(window.innerWidth - 40, window.innerHeight - 300, 640);
  canvas.width = sz; canvas.height = sz;
}

function draw() {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, '#d4a44a'); bg.addColorStop(0.5, '#c8943c'); bg.addColorStop(1, '#b8842e');
  ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(0,0,0,0.03)'; ctx.lineWidth = 1;
  for (let i = 0; i < w; i += 4) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + (Math.sin(i*0.1)*8), h); ctx.stroke();
  }

  const cs = cellSize();
  ctx.strokeStyle = '#3a2a0a'; ctx.lineWidth = 1;
  for (let i = 0; i < boardSize; i++) {
    const pos = PAD + i * cs;
    ctx.beginPath(); ctx.moveTo(PAD, pos); ctx.lineTo(PAD + (boardSize-1)*cs, pos); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pos, PAD); ctx.lineTo(pos, PAD + (boardSize-1)*cs); ctx.stroke();
  }

  const stars = boardSize === 15
    ? [[3,3],[3,7],[3,11],[7,3],[7,7],[7,11],[11,3],[11,7],[11,11]]
    : boardSize === 19
    ? [[3,3],[3,9],[3,15],[9,3],[9,9],[9,15],[15,3],[15,9],[15,15]]
    : [];
  ctx.fillStyle = '#3a2a0a';
  for (const [r,c] of stars) {
    ctx.beginPath(); ctx.arc(PAD+c*cs, PAD+r*cs, cs*0.12, 0, Math.PI*2); ctx.fill();
  }

  for (let r = 0; r < boardSize; r++) {
    for (let c = 0; c < boardSize; c++) {
      const val = board[r]?.[c] ?? 0;
      if (val === 0) continue;
      drawStone(PAD + c * cs, PAD + r * cs, cs * 0.44, val === 1);
    }
  }

  if (lastMove) {
    const cx = PAD + lastMove.col * cs, cy = PAD + lastMove.row * cs;
    ctx.strokeStyle = '#ff4444'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, cs * 0.2, 0, Math.PI * 2); ctx.stroke();
  }
  if (aiMove) {
    const cx = PAD + aiMove.col * cs, cy = PAD + aiMove.row * cs;
    ctx.strokeStyle = '#ff8800'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, cs * 0.18, 0, Math.PI * 2); ctx.stroke();
  }

  if (hoverPos && !gameOver && currentPlayer === humanPlayer) {
    const r = hoverPos.row, c = hoverPos.col;
    if (board[r]?.[c] === 0) {
      const cx = PAD + c * cs, cy = PAD + r * cs, rad = cs * 0.44;
      ctx.fillStyle = humanPlayer === 1 ? 'rgba(0,0,0,0.25)' : 'rgba(255,255,255,0.35)';
      ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI*2); ctx.fill();
    }
  }
}

function drawStone(cx, cy, rad, isBlack) {
  const grad = ctx.createRadialGradient(cx-rad*0.3, cy-rad*0.35, rad*0.05, cx, cy, rad);
  if (isBlack) {
    grad.addColorStop(0, '#555'); grad.addColorStop(0.7, '#111'); grad.addColorStop(1, '#000');
  } else {
    grad.addColorStop(0, '#fff'); grad.addColorStop(0.7, '#e8e8e8'); grad.addColorStop(1, '#bbb');
  }
  ctx.fillStyle = 'rgba(0,0,0,0.15)';
  ctx.beginPath(); ctx.arc(cx+1, cy+1.5, rad, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI*2); ctx.fill();
}

canvas.addEventListener('click', async (e) => {
  if (gameOver || !gameId || currentPlayer !== humanPlayer) return;
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const mx = (e.clientX - rect.left) * scaleX;
  const my = (e.clientY - rect.top) * scaleY;
  const cs = cellSize();
  const col = Math.round((mx - PAD) / cs);
  const row = Math.round((my - PAD) / cs);
  if (row < 0 || row >= boardSize || col < 0 || col >= boardSize) return;
  const cx = PAD + col * cs, cy = PAD + row * cs;
  if (Math.sqrt((mx-cx)**2 + (my-cy)**2) > cs * 0.45) return;
  if (board[row][col] !== 0) return;
  await makeMove(row, col);
});

canvas.addEventListener('mousemove', (e) => {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const mx = (e.clientX - rect.left) * scaleX;
  const my = (e.clientY - rect.top) * scaleY;
  const cs = cellSize();
  const col = Math.round((mx - PAD) / cs);
  const row = Math.round((my - PAD) / cs);
  if (row < 0 || row >= boardSize || col < 0 || col >= boardSize) {
    hoverPos = null;
  } else {
    const cx = PAD + col * cs, cy = PAD + row * cs;
    const dist = Math.sqrt((mx-cx)**2 + (my-cy)**2);
    hoverPos = dist <= cs * 0.45 ? {row, col} : null;
  }
  draw();
});

canvas.addEventListener('mouseleave', () => { hoverPos = null; draw(); });

async function newGame() {
  boardSize = parseInt(document.getElementById('set-size').value) || 20;
  const playouts = parseInt(document.getElementById('set-playouts').value) || 500;
  const aiFirst = humanPlayer === -1;
  updateStatus('Creating game...');
  const resp = await fetch('/api/new_game', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ board_size: boardSize, n_playout: playouts, c_puct: 5.0, ai_first: aiFirst })
  });
  const data = await resp.json();
  gameId = data.game_id;
  boardSize = data.board_size;
  initBoard();
  lastMove = null; aiMove = null;
  if (data.ai_move) {
    board[data.ai_move.row][data.ai_move.col] = 1;
    lastMove = data.ai_move; aiMove = data.ai_move;
    currentPlayer = -1;
  } else {
    currentPlayer = 1;
  }
  resizeCanvas(); draw();
  updateStatusBoard();
  document.getElementById('move-info').textContent = '';
}

async function makeMove(row, col) {
  updateStatus('AI thinking...');
  const resp = await fetch('/api/move', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ game_id: gameId, row, col })
  });
  const data = await resp.json();
  if (!data.valid) { updateStatus(data.error || 'Invalid move'); return; }

  board[row][col] = humanPlayer;
  lastMove = {row, col}; aiMove = null;

  if (data.ai_move) {
    board[data.ai_move.row][data.ai_move.col] = -humanPlayer;
    aiMove = data.ai_move; lastMove = data.ai_move;
  }

  gameOver = data.game_over;
  if (data.game_over) {
    if (data.winner === 'draw') updateStatus('Game Over — Draw!');
    else if ((data.winner === 'black' && humanPlayer === 1) || (data.winner === 'white' && humanPlayer === -1))
      updateStatus('You win!');
    else updateStatus('AI wins!');
  } else { updateStatusBoard(); }

  const hc = data.human_move?.coord || '';
  const ac = data.ai_move?.coord || '';
  document.getElementById('move-info').textContent = ac ? `You: ${hc}  |  AI: ${ac}` : `You: ${hc}`;
  draw();
}

function switchSide() { humanPlayer = -humanPlayer; newGame(); }

function initBoard() {
  board = [];
  for (let r = 0; r < boardSize; r++) board[r] = new Array(boardSize).fill(0);
  gameOver = false;
}

function updateStatusBoard() {
  const who = currentPlayer === humanPlayer ? 'Your' : "AI's";
  const stone = currentPlayer === 1 ? 'Black' : 'White';
  updateStatus(`${who} turn (${stone})`);
}

function updateStatus(msg) { document.getElementById('status').innerHTML = msg; }

resizeCanvas(); initBoard(); newGame();
</script>
</body>
</html>"##;

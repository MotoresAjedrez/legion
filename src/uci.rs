//! Protocolo UCI. El hilo principal lee stdin; la búsqueda corre en un hilo aparte.
use crate::board::*;
use crate::movegen::*;
use crate::search::{SearchControl, SearchMode, SearchTeam, MAX_THREADS, SEARCH_STACK};
use crate::timeman::Limits;
use std::io::{self, BufRead, Write};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

const NAME: &str = "Legion 0.3 NativeWDL";

struct ActiveSearch {
    control: Arc<SearchControl>,
    worker: JoinHandle<SearchTeam>,
}

struct Engine {
    board: Board,
    history: Vec<u64>,
    team: Option<SearchTeam>,
    active: Option<ActiveSearch>,
    ponder_enabled: bool,
    /// valor base de las tablas (opción DrawBias)
    base_bias: i32,
    /// si el rival tiene menos de `apuro_ms` de reloj (y nosotros más que él), las tablas valen base - apuro_bias
    apuro_bias: i32,
    apuro_ms: u64,
    exp: Arc<Mutex<crate::exp::ExpTable>>,
}

impl Engine {
    fn stop(&self) {
        if let Some(active) = &self.active {
            active.control.stop();
            active.worker.thread().unpark();
        }
    }

    fn halt(&mut self) {
        self.stop();
        if let Some(active) = self.active.take() {
            self.team = Some(active.worker.join().expect("falló el hilo de búsqueda"));
        }
    }

    fn ponderhit(&self) {
        if let Some(active) = &self.active {
            active.control.ponderhit();
            active.worker.thread().unpark();
        }
    }

    fn set_position(&mut self, tokens: &[&str]) {
        let i;
        let mut board;
        if tokens.first() == Some(&"startpos") {
            board = Board::startpos();
            i = 1;
        } else if tokens.first() == Some(&"fen") {
            let mut j = 1;
            while j < tokens.len() && tokens[j] != "moves" {
                j += 1;
            }
            match Board::from_fen(&tokens[1..j].join(" ")) {
                Some(b) => board = b,
                None => {
                    println!("info string FEN invalido");
                    return;
                }
            }
            i = j;
        } else {
            return;
        }
        let mut history = Vec::with_capacity(256);
        if tokens.get(i) == Some(&"moves") {
            for t in &tokens[i + 1..] {
                match parse_move(&board, t) {
                    Some(m) => {
                        history.push(board.hash);
                        board.make_move(m);
                    }
                    None => {
                        println!("info string jugada ilegal ignorada: {}", t);
                        break;
                    }
                }
            }
        }
        self.board = board;
        self.history = history;
        if let Ok(mut tbl) = self.exp.lock() {
            if tbl.is_active() {
                if let Some(res) = tbl.detect_terminal_result(&self.board, &self.history) {
                    tbl.finish_game(res);
                }
            }
        }
    }

    fn go(&mut self, tokens: &[&str]) {
        let mut l = Limits::default();
        let mut ponder = false;
        let mut i = 0;
        let num = |i: usize| -> Option<i64> { tokens.get(i + 1).and_then(|s| s.parse::<i64>().ok()) };
        while i < tokens.len() {
            match tokens[i] {
                "perft" => {
                    let d = num(i).unwrap_or(1).max(1) as u32;
                    let t = Instant::now();
                    let n = crate::perft::divide(&self.board, d);
                    let ms = t.elapsed().as_millis().max(1) as u64;
                    println!("info string perft {} nodes {} time {} nps {}", d, n, ms, n * 1000 / ms);
                    return;
                }
                "wtime" => l.wtime = num(i).map(|v| v.max(0) as u64),
                "btime" => l.btime = num(i).map(|v| v.max(0) as u64),
                "winc" => l.winc = num(i).unwrap_or(0).max(0) as u64,
                "binc" => l.binc = num(i).unwrap_or(0).max(0) as u64,
                "movestogo" => l.movestogo = num(i).filter(|&v| v > 0).map(|v| v as u32),
                "movetime" => l.movetime = num(i).map(|v| v.max(1) as u64),
                "depth" => l.depth = num(i).map(|v| v.clamp(1, 200) as i32),
                "nodes" => l.nodes = num(i).map(|v| v.max(1) as u64),
                "infinite" => l.infinite = true,
                "ponder" => ponder = true,
                _ => {}
            }
            i += 1;
        }
        let no_limits = l.wtime.is_none() && l.btime.is_none() && l.movetime.is_none()
            && l.depth.is_none() && l.nodes.is_none();
        let mode = if ponder {
            SearchMode::Ponder
        } else if l.infinite || no_limits {
            SearchMode::Infinite
        } else {
            SearchMode::Turn
        };
        let control = Arc::new(SearchControl::new(mode));
        let signal = Arc::clone(&control);
        let send_ponder = self.ponder_enabled || ponder;
        let mut team = self.team.take().expect("el buscador está ocupado");
        let board = self.board;
        let history = self.history.clone();
        // valor de las tablas para esta jugada: más negativo si el rival está en apuro de reloj
        let (mine, theirs) = if board.side == 0 { (l.wtime, l.btime) } else { (l.btime, l.wtime) };
        let mut bias = self.base_bias;
        if let (Some(m), Some(o)) = (mine, theirs) {
            if self.apuro_bias != 0 && o < self.apuro_ms && m > o {
                bias -= self.apuro_bias;
            }
        }
        let exp = Arc::clone(&self.exp);
        let worker = std::thread::Builder::new()
            .stack_size(SEARCH_STACK)
            .spawn(move || {
                team.main().draw_bias = bias;
                if let Ok(tbl) = exp.lock() {
                    if tbl.is_active() {
                        tbl.seed_tt(&board, &team.main().tt, 6);
                    }
                }
                let result = team.go(&board, &history, &l, &signal);
                if let Ok(mut tbl) = exp.lock() {
                    if tbl.is_active() {
                        tbl.set_last_side(board.side);
                        tbl.record(board.hash, result.best, result.score, result.depth);
                        if result.best.0 != 0 {
                            let mut after = board;
                            if after.make_move_only(result.best) {
                                let mut after_hist = history.clone();
                                after_hist.push(board.hash);
                                if let Some(res) = tbl.detect_terminal_result(&after, &after_hist) {
                                    tbl.finish_game(res);
                                }
                            }
                        }
                    }
                }
                let time = signal.elapsed_ms();
                println!("info nodes {} nps {} time {}", result.nodes, result.nodes * 1000 / time.max(1), time);
                signal.wait_for_bestmove();

                let mut out = io::stdout().lock();
                let best = result.best.to_uci();
                if let Some(reply) = result.ponder.filter(|_| send_ponder) {
                    let _ = writeln!(out, "bestmove {} ponder {}", best, reply.to_uci());
                } else {
                    let _ = writeln!(out, "bestmove {}", best);
                }
                let _ = out.flush();
                team
            })
            .expect("no pude crear el hilo de busqueda");
        self.active = Some(ActiveSearch { control, worker });
    }

    fn setoption(&mut self, tokens: &[&str]) {
        // setoption name <Nombre con espacios> value <v>
        let vpos = tokens.iter().position(|&t| t == "value");
        let npos = tokens.iter().position(|&t| t == "name");
        let (Some(n), Some(v)) = (npos, vpos) else { return };
        if v <= n {
            return;
        }
        let name = tokens[n + 1..v].join(" ").to_ascii_lowercase();
        let value = tokens[v + 1..].join(" ");
        let team = self.team.as_mut().expect("el buscador está ocupado");
        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    team.set_hash(mb.clamp(1, 4096));
                }
            }
            "threads" => {
                if let Ok(n) = value.parse::<i32>() {
                    team.set_threads(n.clamp(1, MAX_THREADS as i32) as usize);
                }
            }
            "multipv" => {
                if let Ok(n) = value.parse::<i32>() {
                    team.main().multipv = n.clamp(1, 32) as usize;
                }
            }
            "ponder" => self.ponder_enabled = value.eq_ignore_ascii_case("true"),
            "uci_showwdl" => {
                team.main().show_wdl = value.trim().eq_ignore_ascii_case("true");
            }
            "nnue" => {
                crate::nnue::set_enabled(value.trim().eq_ignore_ascii_case("true"));
                self.board.acc = crate::nnue::refresh(&self.board);
                team.new_game();
            }
            "evalfile" => {
                match crate::nnue::load_file(&value) {
                    Ok(h) => {
                        self.board.acc = crate::nnue::refresh(&self.board);
                        team.new_game();
                        println!("info string EvalFile cargado (H={h})");
                    }
                    Err(err) => println!("info string Error EvalFile: {err}"),
                }
            }
            "drawbias" => {
                if let Ok(v) = value.trim().parse::<i32>() {
                    team.main().draw_bias = v.clamp(-300, 300);
                    self.base_bias = v.clamp(-300, 300);
                }
            }
            "qsevasiones" => {
                if let Ok(v) = value.trim().parse::<usize>() {
                    team.main().qs_evasiones = v.min(256);
                }
            }
            "apurobias" => {
                if let Ok(v) = value.trim().parse::<i32>() {
                    self.apuro_bias = v.clamp(0, 300);
                }
            }
            "apuroms" => {
                if let Ok(v) = value.trim().parse::<u64>() {
                    self.apuro_ms = v.min(60000);
                }
            }
            "move overhead" => {
                if let Ok(ms) = value.parse::<u64>() {
                    team.main().move_overhead = ms.min(5000);
                }
            }
            "experiencefile" => {
                if let Ok(mut tbl) = self.exp.lock() {
                    tbl.set_file(&value);
                }
            }
            "experiencereadonly" => {
                if let Ok(mut tbl) = self.exp.lock() {
                    tbl.read_only = value.trim().eq_ignore_ascii_case("true");
                }
            }
            "gameresult" => {
                if let Some(res) = crate::exp::GameResult::parse(&value) {
                    if let Ok(mut tbl) = self.exp.lock() {
                        if tbl.is_active() {
                            tbl.finish_game(res);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn bench(&mut self, depth: i32) {
        let mut total = 0u64;
        let t = Instant::now();
        let team = self.team.as_mut().expect("el buscador está ocupado");
        for &(fen, _, _) in crate::perft::SUITE {
            let b = Board::from_fen(fen).unwrap();
            team.new_game();
            let l = Limits { depth: Some(depth), ..Default::default() };
            let control = SearchControl::new(SearchMode::Turn);
            total += team.go(&b, &[], &l, &control).nodes;
        }
        team.new_game();
        let ms = t.elapsed().as_millis().max(1) as u64;
        println!("bench: {} nodes {} ms {} nps", total, ms, total * 1000 / ms);
    }
}

pub fn run() {
    let mut e = Engine {
        board: Board::startpos(),
        history: Vec::new(),
        team: Some({
            // DrawBias 0 por defecto: medido 49.0% vs 42.7% (240 partidas por brazo contra Mittens)
            let mut team = SearchTeam::new(64);
            team.main().draw_bias = 0;
            team
        }),
        active: None,
        ponder_enabled: false,
        base_bias: 0,
        apuro_bias: 0,
        apuro_ms: 400,
        exp: Arc::new(Mutex::new(crate::exp::ExpTable::new())),
    };
    // modo línea de comandos: `legion bench [d]` / `legion perft <d>`
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        match args[1].as_str() {
            "bench" => e.bench(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(8)),
            "perft" => {
                let d = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
                let t = Instant::now();
                let n = crate::perft::perft(&e.board, d);
                let ms = t.elapsed().as_millis().max(1) as u64;
                println!("perft {} = {} ({} ms, {} nps)", d, n, ms, n * 1000 / ms);
            }
            "magics" => crate::attacks::dump_magics(),
            "check" => {
                // perft con comprobación de hash incremental y acumulador de la red en todo el árbol
                crate::nnue::set_enabled(true);
                for &(fen, _, _) in crate::perft::SUITE {
                    let n = crate::perft::perft_check(&Board::from_fen(fen).unwrap(), 3);
                    println!("check OK {} ({} hojas)", fen, n);
                }
            }
            "perftsuite" => {
                let mut ok = true;
                for &(fen, d, expect) in crate::perft::SUITE {
                    let n = crate::perft::perft(&Board::from_fen(fen).unwrap(), d);
                    println!("{} {} d{} = {} (esperado {})", if n == expect { "OK  " } else { "FALLA" }, fen, d, n, expect);
                    ok &= n == expect;
                }
                std::process::exit(if ok { 0 } else { 1 });
            }
            _ => {}
        }
        return;
    }
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { continue };
        match cmd {
            "uci" => {
                println!("id name {}", NAME);
                println!("id author Legion Team");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max {}", MAX_THREADS);
                println!("option name MultiPV type spin default 1 min 1 max 32");
                println!("option name Ponder type check default false");
                println!("option name UCI_ShowWDL type check default false");
                println!("option name NNUE type check default {}", crate::nnue::enabled());
                println!("option name EvalFile type string default builtin");
                println!("option name DrawBias type spin default 0 min -300 max 300");
                println!("option name QsEvasiones type spin default 4 min 0 max 256");
                println!("option name ApuroBias type spin default 0 min 0 max 300");
                println!("option name ApuroMs type spin default 400 min 0 max 60000");
                println!("option name Move Overhead type spin default 30 min 0 max 5000");
                println!("option name ExperienceFile type string default ");
                println!("option name ExperienceReadOnly type check default false");
                println!("option name GameResult type string default ");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                e.halt();
                if let Ok(mut tbl) = e.exp.lock() {
                    tbl.finish_game_from_eval();
                }
                e.team.as_mut().expect("el buscador está ocupado").new_game();
                e.board = Board::startpos();
                e.history.clear();
            }
            "setoption" => {
                e.halt();
                e.setoption(&tokens[1..]);
            }
            "position" => {
                e.halt();
                e.set_position(&tokens[1..]);
            }
            "go" => {
                e.halt();
                e.go(&tokens[1..]);
            }
            "stop" => e.stop(),
            "ponderhit" => e.ponderhit(),
            "quit" => {
                e.halt();
                if let Ok(mut tbl) = e.exp.lock() {
                    tbl.finish_game_from_eval();
                }
                break;
            }
            "d" | "fen" => println!("{}", e.board.to_fen()),
            "eval" => {
                let (w, d, l) = crate::nnue::evaluate_wdl(&e.board, None);
                println!("eval {} cp (del que mueve) | red {} cp | wdl {} {} {} | NNUE {}", crate::eval::evaluate(&e.board), crate::nnue::evaluate(&e.board), w, d, l, crate::nnue::enabled());
            }
            "perft" => {
                e.halt();
                let d = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
                e.go(&["perft", &d.to_string()]);
            }
            "bench" => {
                e.halt();
                e.bench(tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(8));
            }
            _ => {}
        }
        let _ = io::stdout().flush();
    }
    e.halt();
}

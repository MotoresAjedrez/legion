//! Position Learning (Experience File) persistente en disco para Legion,
//! con aprendizaje por resultado (estilo BrainLearn / ShashChess).
//!
//! Formato binario de 16 bytes por registro (little-endian):
//! - `key: u64`   (hash Zobrist de la posicion)
//! - `mv: u16`    (mejor jugada empaquetada `Move.0`)
//! - `score: i16` (evaluacion en centipeones desde el bando al turno)
//! - `depth: u8`  (profundidad alcanzada)
//! - `count: u8`  (veces reforzada; 0 si esta marcada como sospechosa)
//! - `flags: u16` (bit 0 = FLAG_SUSPECT; 0 en archivos antiguos -> compatible)
//!
//! Se desactiva por defecto (`ExperienceFile` vacio) para no alterar torneos ni SPRT.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use crate::board::Board;
use crate::movegen::{gen_all, Move, MoveList};
use crate::tt::{BOUND_EXACT, BOUND_UPPER, NO_EVAL, TT};

const RECORD_SIZE: usize = 16;
const MAX_ENTRIES: usize = 2_000_000;

/// Bit 0 de `flags`: posicion asociada a una derrota (sospechosa / perdedora).
pub const FLAG_SUSPECT: u16 = 1;

/// Ventana de ultimas jugadas de Legion ajustadas al terminar la partida.
const RESULT_WINDOW: usize = 20;
/// Castigo maximo en centipeones al final de una derrota (decrece linealmente hacia atras).
const LOSS_PENALTY_MAX: f64 = 150.0;
/// Refuerzo maximo en centipeones al final de una victoria.
const WIN_BONUS_MAX: f64 = 40.0;
/// Fraccion maxima de atraccion hacia 0 en tablas (0.5 = 50% en la ultima jugada).
const DRAW_PULL_MAX: f64 = 0.50;
/// Umbral de eval (cp) para inferir resultado en `ucinewgame` si no llego `GameResult`.
const INFER_EVAL_THRESHOLD: i32 = 300;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameResult {
    Win,
    Loss,
    Draw,
}

impl GameResult {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "win" | "1" | "1-0" => Some(Self::Win),
            "loss" | "lose" | "0" | "0-1" => Some(Self::Loss),
            "draw" | "1/2" | "1/2-1/2" | "0.5" => Some(Self::Draw),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpEntry {
    pub mv: u16,
    pub score: i16,
    pub depth: u8,
    pub count: u8,
    pub flags: u16,
}

impl ExpEntry {
    #[inline]
    pub fn is_suspect(&self) -> bool {
        (self.flags & FLAG_SUSPECT) != 0 || self.count == 0
    }
}

#[derive(Clone, Copy, Debug)]
struct GameMoveRecord {
    key: u64,
    mv: u16,
    score: i16,
    depth: u8,
}

pub struct ExpTable {
    path: Option<PathBuf>,
    pub read_only: bool,
    entries: HashMap<u64, ExpEntry>,
    game_trace: Vec<GameMoveRecord>,
    last_eval: Option<i32>,
    last_side: Option<usize>,
}

impl ExpTable {
    pub fn new() -> Self {
        Self {
            path: None,
            read_only: false,
            entries: HashMap::new(),
            game_trace: Vec::new(),
            last_eval: None,
            last_side: None,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_active(&self) -> bool {
        self.path.is_some()
    }

    pub fn get(&self, key: u64) -> Option<ExpEntry> {
        self.entries.get(&key).copied()
    }

    pub fn trace_len(&self) -> usize {
        self.game_trace.len()
    }

    pub fn clear_trace(&mut self) {
        self.game_trace.clear();
        self.last_eval = None;
        self.last_side = None;
    }

    pub fn set_last_side(&mut self, side: usize) {
        self.last_side = Some(side);
    }

    /// Carga un archivo `.exp` existente (o lo prepara si aun no existe).
    pub fn set_file(&mut self, path_str: &str) {
        let trimmed = path_str.trim();
        self.entries.clear();
        self.clear_trace();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("<empty>") {
            self.path = None;
            return;
        }
        let pb = PathBuf::from(trimmed);
        if let Ok(file) = File::open(&pb) {
            let mut reader = BufReader::new(file);
            let mut buf = [0u8; RECORD_SIZE];
            while reader.read_exact(&mut buf).is_ok() {
                let key = u64::from_le_bytes(buf[0..8].try_into().unwrap());
                let mv = u16::from_le_bytes(buf[8..10].try_into().unwrap());
                let score = i16::from_le_bytes(buf[10..12].try_into().unwrap());
                let depth = buf[12];
                let count = buf[13];
                let flags = u16::from_le_bytes(buf[14..16].try_into().unwrap());
                if mv == 0 || depth == 0 {
                    continue;
                }
                self.merge_mem(key, ExpEntry { mv, score, depth, count, flags });
            }
        }
        self.path = Some(pb);
        println!(
            "info string ExperienceFile loaded: {} entries ({})",
            self.entries.len(),
            trimmed
        );
    }

    fn merge_mem(&mut self, key: u64, incoming: ExpEntry) {
        if let Some(cur) = self.entries.get_mut(&key) {
            if incoming.depth > cur.depth {
                cur.mv = incoming.mv;
                cur.score = incoming.score;
                cur.depth = incoming.depth;
                cur.flags = incoming.flags;
                cur.count = if incoming.is_suspect() {
                    0
                } else {
                    cur.count.saturating_add(incoming.count.max(1))
                };
            } else if incoming.depth == cur.depth {
                if incoming.is_suspect() {
                    cur.mv = incoming.mv;
                    cur.score = incoming.score;
                    cur.count = 0;
                    cur.flags |= FLAG_SUSPECT;
                } else if cur.is_suspect() {
                    // Una nueva observacion no sospechosa con igual profundidad solo actualiza
                    // si se probo otra jugada distinta a la perdedora.
                    if incoming.mv != cur.mv {
                        cur.mv = incoming.mv;
                        cur.score = incoming.score;
                        cur.count = incoming.count.max(1);
                        cur.flags &= !FLAG_SUSPECT;
                    }
                } else {
                    // Promedio suave hacia la observacion mas reciente
                    let blended = (cur.score as i32 * 2 + incoming.score as i32) / 3;
                    cur.mv = incoming.mv;
                    cur.score = blended.clamp(-29000, 29000) as i16;
                    cur.count = cur.count.saturating_add(1);
                }
            }
        } else if self.entries.len() < MAX_ENTRIES {
            self.entries.insert(key, incoming);
        }
    }

    /// Registra la mejor jugada aprendida en la raiz, la agrega al historial de la partida
    /// en memoria y la anexa al archivo `.exp`.
    pub fn record(&mut self, key: u64, mv: Move, score: i32, depth: i32) {
        if !self.is_active() {
            return;
        }
        // Siempre guardar la ultima eval vista (incluidos mates) para inferencia de resultado
        self.last_eval = Some(score);

        if mv.0 != 0 && depth >= 1 {
            let rec = GameMoveRecord {
                key,
                mv: mv.0,
                score: score.clamp(-29000, 29000) as i16,
                depth: depth.clamp(1, 255) as u8,
            };
            if self.game_trace.last().map(|r| r.key) == Some(key) {
                if let Some(last) = self.game_trace.last_mut() {
                    *last = rec;
                }
            } else {
                self.game_trace.push(rec);
            }
        }

        let Some(path) = self.path.clone() else { return };
        if self.read_only || mv.0 == 0 || depth < 8 || score.abs() >= 29000 {
            return;
        }
        let d = depth.clamp(8, 255) as u8;
        let sc = score.clamp(-29000, 29000) as i16;

        // Solo escribir si es nueva o alcanza al menos la profundidad previa
        if let Some(cur) = self.entries.get(&key) {
            if d < cur.depth {
                return;
            }
        }

        let entry = ExpEntry { mv: mv.0, score: sc, depth: d, count: 1, flags: 0 };
        self.merge_mem(key, entry);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
            let saved = self.entries.get(&key).copied().unwrap_or(entry);
            let rec = encode_record(key, saved);
            let _ = f.write_all(&rec);
        }
    }

    /// Ajusta las ultimas `RESULT_WINDOW` posiciones de la partida segun el resultado
    /// y persiste el archivo `.exp` de forma atomica (archivo temporal + rename).
    pub fn finish_game(&mut self, result: GameResult) {
        if !self.is_active() || self.read_only || self.game_trace.is_empty() {
            self.clear_trace();
            return;
        }

        let total = self.game_trace.len();
        let n = total.min(RESULT_WINDOW);
        let start = total - n;
        let mut adjusted = 0usize;

        for (offset, gm) in self.game_trace[start..].iter().copied().enumerate() {
            // i = 0 en la ultima jugada (mayor peso), i = n-1 en la mas lejana de la ventana
            let i = (n - 1 - offset) as f64;
            let weight = 1.0 - (i / n as f64);

            // Si la entrada no estaba aun en el mapa (ej. depth < 8) pero hay cupo, insertarla
            if !self.entries.contains_key(&gm.key) {
                if self.entries.len() < MAX_ENTRIES && gm.mv != 0 && gm.depth >= 4 {
                    self.entries.insert(
                        gm.key,
                        ExpEntry {
                            mv: gm.mv,
                            score: gm.score,
                            depth: gm.depth,
                            count: 1,
                            flags: 0,
                        },
                    );
                } else {
                    continue;
                }
            }

            if let Some(entry) = self.entries.get_mut(&gm.key) {
                match result {
                    GameResult::Loss => {
                        let penalty = (LOSS_PENALTY_MAX * weight).round() as i32;
                        let new_score = (entry.score as i32 - penalty).clamp(-29000, 29000) as i16;
                        entry.score = new_score;
                        entry.count = 0;
                        entry.flags |= FLAG_SUSPECT;
                    }
                    GameResult::Win => {
                        let bonus = (WIN_BONUS_MAX * weight).round() as i32;
                        let new_score = (entry.score as i32 + bonus).clamp(-29000, 29000) as i16;
                        entry.score = new_score;
                        entry.count = entry.count.saturating_add(1).max(1);
                        entry.flags &= !FLAG_SUSPECT;
                    }
                    GameResult::Draw => {
                        let factor = DRAW_PULL_MAX * weight;
                        let new_score = ((entry.score as f64) * (1.0 - factor))
                            .round()
                            .clamp(-29000.0, 29000.0) as i16;
                        entry.score = new_score;
                    }
                }
                adjusted += 1;
            }
        }

        self.clear_trace();

        if adjusted > 0 {
            let _ = self.save_atomic();
            println!(
                "info string ExperienceFile updated ({:?}, {} positions adjusted, {} total)",
                result,
                adjusted,
                self.entries.len()
            );
        }
    }

    /// Si quedo una partida abierta al recibir `ucinewgame`/`quit` sin `GameResult` explicito,
    /// infiere el resultado a partir de la ultima eval vista si fue decisiva.
    pub fn finish_game_from_eval(&mut self) {
        if !self.is_active() || self.game_trace.is_empty() {
            self.clear_trace();
            return;
        }
        if let Some(ev) = self.last_eval {
            if ev <= -INFER_EVAL_THRESHOLD {
                self.finish_game(GameResult::Loss);
                return;
            } else if ev >= INFER_EVAL_THRESHOLD {
                self.finish_game(GameResult::Win);
                return;
            }
        }
        self.clear_trace();
    }

    /// Detecta si `board` es una posicion terminal (mate, ahogado, 50 jugadas o triple repeticion)
    /// y devuelve el resultado desde la perspectiva del bando que jugo Legion (`last_side`).
    pub fn detect_terminal_result(&self, board: &Board, history: &[u64]) -> Option<GameResult> {
        let my_side = self.last_side?;
        if self.game_trace.is_empty() {
            return None;
        }

        // 1) Comprobar si hay al menos una jugada legal
        let mut list = MoveList::new();
        gen_all(board, &mut list);
        let mut has_legal = false;
        for i in 0..list.len {
            let mut nb = *board;
            if nb.make_move_only(list.moves[i]) {
                has_legal = true;
                break;
            }
        }
        if !has_legal {
            if board.in_check() {
                // El bando al turno esta en jaque mate
                return Some(if board.side == my_side {
                    GameResult::Loss
                } else {
                    GameResult::Win
                });
            } else {
                return Some(GameResult::Draw);
            }
        }

        // 2) Regla de 50 jugadas
        if board.halfmove >= 100 {
            return Some(GameResult::Draw);
        }

        // 3) Triple repeticion
        let reps = history.iter().filter(|&&h| h == board.hash).count();
        if reps >= 2 {
            return Some(GameResult::Draw);
        }

        None
    }

    /// Persiste todas las entradas en disco mediante escritura atomica (archivo temporal + rename).
    pub fn save_atomic(&self) -> std::io::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if self.read_only {
            return Ok(());
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let pid = std::process::id();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("legion_experience.exp");
        let tmp_path = path.with_file_name(format!(".{}.tmp.{}", file_name, pid));

        let write_res = (|| -> std::io::Result<()> {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            for (&key, &entry) in self.entries.iter().take(MAX_ENTRIES) {
                let rec = encode_record(key, entry);
                writer.write_all(&rec)?;
            }
            writer.flush()?;
            writer.get_ref().sync_all()?;
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }

        std::fs::rename(&tmp_path, path)
    }

    /// Siembra la TT desde la posicion raiz, sus hijos legales y la linea aprendida (hasta `max_plies`).
    /// Las entradas marcadas como sospechosas/perdedoras NO siembran su jugada como mejor jugada
    /// de la TT: solo su score corregido (`mv = 0`, `BOUND_UPPER`) para fomentar otra linea.
    pub fn seed_tt(&self, root: &Board, tt: &TT, max_plies: usize) {
        if self.entries.is_empty() {
            return;
        }
        // 1) Sembrar la raiz y seguir la linea principal aprendida hasta max_plies
        let mut cur = *root;
        for _ in 0..max_plies {
            let Some(&e) = self.entries.get(&cur.hash) else { break };
            let seed_d = (e.depth as i32).min(12);
            if e.is_suspect() {
                tt.store(cur.hash, 0, e.score as i32, NO_EVAL, seed_d, BOUND_UPPER, 0, false);
                break;
            }
            tt.store(cur.hash, e.mv as u32, e.score as i32, NO_EVAL, seed_d, BOUND_EXACT, 0, true);
            let mut next = cur;
            if !next.make_move_only(Move(e.mv)) {
                break;
            }
            cur = next;
        }

        // 2) Sembrar hijos legales directos de la raiz si ya existen en experiencia
        let mut list = MoveList::new();
        gen_all(root, &mut list);
        for i in 0..list.len {
            let m = list.moves[i];
            let mut nb = *root;
            if !nb.make_move_only(m) {
                continue;
            }
            if let Some(&e) = self.entries.get(&nb.hash) {
                let seed_d = (e.depth as i32).min(12);
                if e.is_suspect() {
                    tt.store(nb.hash, 0, e.score as i32, NO_EVAL, seed_d, BOUND_UPPER, 1, false);
                } else {
                    tt.store(nb.hash, e.mv as u32, e.score as i32, NO_EVAL, seed_d, BOUND_EXACT, 1, true);
                }
            }
        }
    }
}

#[inline]
fn encode_record(key: u64, e: ExpEntry) -> [u8; RECORD_SIZE] {
    let mut rec = [0u8; RECORD_SIZE];
    rec[0..8].copy_from_slice(&key.to_le_bytes());
    rec[8..10].copy_from_slice(&e.mv.to_le_bytes());
    rec[10..12].copy_from_slice(&e.score.to_le_bytes());
    rec[12] = e.depth;
    rec[13] = e.count;
    rec[14..16].copy_from_slice(&e.flags.to_le_bytes());
    rec
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    #[test]
    fn exp_roundtrip_and_seed() {
        let tmp = std::env::temp_dir().join("legion_test_exp_roundtrip.exp");
        let _ = std::fs::remove_file(&tmp);

        let b = Board::startpos();
        let mut list = MoveList::new();
        gen_all(&b, &mut list);
        let mv = list.moves[0];

        let mut exp = ExpTable::new();
        exp.set_file(tmp.to_str().unwrap());
        exp.record(b.hash, mv, 42, 14);
        assert_eq!(exp.len(), 1);

        let mut exp2 = ExpTable::new();
        exp2.set_file(tmp.to_str().unwrap());
        assert_eq!(exp2.len(), 1);

        let tt = TT::new(1);
        exp2.seed_tt(&b, &tt, 4);
        let probe = tt.probe(b.hash, 0).expect("TT debe contener la entrada sembrada");
        assert_eq!(probe.mv as u16, mv.0);
        assert_eq!(probe.score, 42);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn exp_loss_penalizes_reloads_and_hides_move_in_tt() {
        let tmp = std::env::temp_dir().join("legion_test_exp_loss.exp");
        let _ = std::fs::remove_file(&tmp);

        // Construir dos posiciones reales distintas (inicio y tras una jugada legal)
        let b1 = Board::startpos();
        let mut list1 = MoveList::new();
        gen_all(&b1, &mut list1);
        let mv1 = list1.moves[0];

        let mut b2 = b1;
        assert!(b2.make_move_only(mv1));
        let mut list2 = MoveList::new();
        gen_all(&b2, &mut list2);
        let mv2 = list2.moves[0];

        let mut exp = ExpTable::new();
        exp.set_file(tmp.to_str().unwrap());
        // Legion creia ir +150 cp en ambas posiciones
        exp.record(b1.hash, mv1, 150, 14);
        exp.record(b2.hash, mv2, 150, 14);
        exp.finish_game(GameResult::Loss);

        // Recargar desde disco (escritura atomica)
        let mut exp2 = ExpTable::new();
        exp2.set_file(tmp.to_str().unwrap());
        let e1 = exp2.get(b1.hash).expect("b1 debe existir tras recargar");
        let e2 = exp2.get(b2.hash).expect("b2 debe existir tras recargar");

        // Ambas deben haber bajado de +150, y la mas cercana al final (b2) debe bajar mas
        assert!(e1.score < 150, "e1.score={} debio bajar", e1.score);
        assert!(e2.score < e1.score, "e2.score={} debio bajar mas que e1.score={}", e2.score, e1.score);
        assert!(e1.is_suspect() && e2.is_suspect());
        assert_eq!(e1.count, 0);
        assert_eq!(e2.count, 0);

        // En seed_tt, la entrada perdedora NO debe sembrar su jugada como mejor jugada de la TT
        let tt = TT::new(1);
        exp2.seed_tt(&b1, &tt, 4);
        let probe = tt.probe(b1.hash, 0).expect("TT debe tener el score corregido");
        assert_eq!(probe.mv, 0, "una entrada perdedora no debe sembrar su jugada");
        assert_eq!(probe.score, e1.score as i32);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn exp_win_and_draw_adjustments() {
        let tmp = std::env::temp_dir().join("legion_test_exp_win_draw.exp");
        let _ = std::fs::remove_file(&tmp);

        let b = Board::startpos();
        let mut list = MoveList::new();
        gen_all(&b, &mut list);
        let mv = list.moves[0];

        let mut exp = ExpTable::new();
        exp.set_file(tmp.to_str().unwrap());
        exp.record(b.hash, mv, 100, 12);
        exp.finish_game(GameResult::Win);

        let after_win = exp.get(b.hash).unwrap();
        assert!(after_win.score > 100, "win debe subir el score ligeramente");
        assert!(!after_win.is_suspect());

        // Ahora tablas: debe acercar el score hacia 0
        exp.record(b.hash, mv, after_win.score as i32, 12);
        exp.finish_game(GameResult::Draw);
        let after_draw = exp.get(b.hash).unwrap();
        assert!(
            after_draw.score.abs() < after_win.score.abs(),
            "draw debe acercar {} hacia 0 (obtuvo {})",
            after_win.score,
            after_draw.score
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn exp_infer_result_on_ucinewgame_and_terminal_mate() {
        let tmp = std::env::temp_dir().join("legion_test_exp_infer.exp");
        let _ = std::fs::remove_file(&tmp);

        let b = Board::startpos();
        let mut list = MoveList::new();
        gen_all(&b, &mut list);
        let mv = list.moves[0];

        let mut exp = ExpTable::new();
        exp.set_file(tmp.to_str().unwrap());
        exp.record(b.hash, mv, 120, 12);
        // Simular que mas adelante la eval se desplomo a -600 antes de ucinewgame
        exp.last_eval = Some(-600);
        exp.finish_game_from_eval();

        let e = exp.get(b.hash).unwrap();
        assert!(e.score < 120);
        assert!(e.is_suspect());

        // Deteccion automatica de mate (mate del loco: negras ganan, blancas al turno en mate)
        let mate_board = Board::from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3").unwrap();
        exp.record(b.hash, mv, 0, 12);
        exp.set_last_side(0); // Legion jugaba blancas
        assert_eq!(exp.detect_terminal_result(&mate_board, &[]), Some(GameResult::Loss));
        exp.set_last_side(1); // Legion jugaba negras
        assert_eq!(exp.detect_terminal_result(&mate_board, &[]), Some(GameResult::Win));

        let _ = std::fs::remove_file(&tmp);
    }
}

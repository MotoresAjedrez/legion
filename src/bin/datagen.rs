//! Generador de datos de entrenamiento por autojuego de Legion.
//!
//! Uso: datagen --salida F [--partidas N (0 = sin fin)] [--nodos 5000] [--hilos 2] [--semilla 1] [--fen-debug N]
//! Reanudable: si `F.parteK` existe se continúa al final (una escritura por partida, siempre múltiplos de 32).
//! Cada hilo escribe `F.parteK` (registros de 32 bytes):
//!   occ u64 | pcs 16 bytes (nibbles, en orden ascendente de casilla) | score i16 | result u8 | ksq | oksq | 3 de relleno
//!
//! Perspectiva:
//!   * Si mueven NEGRAS el tablero se guarda VOLTEADO (casilla ^ 56, color ^ 1): siempre "mueve blanco".
//!   * `score` y `result` van desde EL QUE MUEVE. score = nota de la búsqueda (negamax, ya relativa);
//!     result = 2 gana el que mueve, 1 tablas, 0 pierde. El resultado es el REAL de la partida.
//!
//! Partida: 8 jugadas al azar de apertura (no se guardan), luego Legion contra sí mismo a nodos fijos
//! hasta mate / ahogado / triple repetición / 50 jugadas / material insuficiente. No hay adjudicación.
//! No se guardan: posiciones en jaque, notas |score| >= 3000, ni posiciones cuya mejor jugada es
//! captura o promoción (no son tranquilas). Las partidas que llegan al tope de plies se descartan.
use legion::board::{Board, BLACK, KING, WHITE};
use legion::endgame::insufficient_material;
use legion::movegen::gen_legal;
use legion::search::Searcher;
use legion::timeman::Limits;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

const PLIES_ALEATORIOS: usize = 8;
const MAX_PLIES: usize = 500;
const LIMITE_SCORE: i32 = 3000;
/// Apertura al azar demasiado desequilibrada: se descarta la partida.
const LIMITE_APERTURA: i32 = 1000;

struct Rng(u64);
impl Rng {
    fn sig(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

struct Muestra {
    b: Board,
    score: i32,
}

/// `res_stm`: 0 pierde / 1 tablas / 2 gana, YA desde el que mueve.
fn empaquetar(b: &Board, score: i32, res_stm: u8, out: &mut Vec<u8>) {
    let negras = b.side == BLACK;
    let mut piezas: Vec<(u8, u8, u8)> = Vec::with_capacity(32);
    for c in [WHITE, BLACK] {
        for pt in 0..6 {
            let mut bb = b.pieces[c][pt];
            while bb != 0 {
                let sq = bb.trailing_zeros() as u8;
                bb &= bb - 1;
                let (mut s, mut col) = (sq, c as u8);
                if negras {
                    s ^= 56;
                    col ^= 1;
                }
                piezas.push((s, col, pt as u8));
            }
        }
    }
    piezas.sort_unstable();
    let mut occ = 0u64;
    let mut pcs = [0u8; 16];
    let (mut ksq, mut oksq) = (0u8, 0u8);
    for (i, &(sq, col, pt)) in piezas.iter().enumerate() {
        occ |= 1u64 << sq;
        pcs[i / 2] |= ((col << 3) | pt) << (4 * (i % 2));
        if pt as usize == KING {
            if col == 0 {
                ksq = sq;
            } else {
                oksq = sq ^ 56;
            }
        }
    }
    out.extend_from_slice(&occ.to_le_bytes());
    out.extend_from_slice(&pcs);
    out.extend_from_slice(&(score.clamp(-32000, 32000) as i16).to_le_bytes());
    out.push(res_stm);
    out.push(ksq);
    out.push(oksq);
    out.extend_from_slice(&[0u8; 3]);
}

/// Devuelve nº de posiciones guardadas (0 si la partida se descartó).
fn jugar(s: &mut Searcher, rng: &mut Rng, nodos: u64, buf: &mut Vec<u8>, dbg: &mut Option<std::fs::File>) -> usize {
    let stop = AtomicBool::new(false);
    let lim = Limits { nodes: Some(nodos), ..Default::default() };
    let mut b = Board::startpos();
    for _ in 0..PLIES_ALEATORIOS {
        let l = gen_legal(&b);
        if l.is_empty() {
            return 0;
        }
        let m = l.as_slice()[(rng.sig() % l.as_slice().len() as u64) as usize];
        b.make_move(m);
    }
    s.new_game();
    let mut muestras: Vec<Muestra> = Vec::with_capacity(256);
    // posiciones ANTERIORES a la actual (go() añade la actual por su cuenta)
    let mut hist: Vec<u64> = Vec::with_capacity(MAX_PLIES + 8);
    let res_blancas: u8; // 2 ganan blancas, 1 tablas, 0 ganan negras
    let mut ply = 0usize;
    loop {
        let l = gen_legal(&b);
        if l.is_empty() {
            res_blancas = if b.in_check() {
                if b.side == WHITE { 0 } else { 2 }
            } else {
                1
            };
            break;
        }
        if b.halfmove >= 100 || insufficient_material(&b) || hist.iter().filter(|&&h| h == b.hash).count() >= 2 {
            res_blancas = 1;
            break;
        }
        if ply >= MAX_PLIES {
            return 0; // sin resultado real: no se inventa uno
        }
        let m = s.go(&b, &hist, &lim, &stop);
        let score = s.last_score();
        if m.is_null() {
            return 0;
        }
        if ply == 0 && score.abs() > LIMITE_APERTURA {
            return 0;
        }
        if !b.in_check() && score.abs() < LIMITE_SCORE && !m.is_capture() && !m.is_promo() {
            muestras.push(Muestra { b: b.clone(), score });
        }
        hist.push(b.hash);
        b.make_move(m);
        ply += 1;
    }
    for mu in &muestras {
        let r = if mu.b.side == WHITE { res_blancas } else { 2 - res_blancas };
        empaquetar(&mu.b, mu.score, r, buf);
        if let Some(f) = dbg {
            let _ = writeln!(f, "{};{};{}", mu.b.to_fen(), mu.score, res_blancas);
        }
    }
    muestras.len()
}

fn main() {
    legion::attacks::init();
    legion::nnue::init();
    if let Some(b) = Board::from_fen("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1") {
        let _ = legion::eval::evaluate(&b);
    }
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let salida = arg("--salida").expect("falta --salida F");
    let partidas: u64 = arg("--partidas").and_then(|s| s.parse().ok()).unwrap_or(1000);
    let nodos: u64 = arg("--nodos").and_then(|s| s.parse().ok()).unwrap_or(5000);
    let hilos: u64 = arg("--hilos").and_then(|s| s.parse().ok()).unwrap_or(2);
    let semilla: u64 = arg("--semilla").and_then(|s| s.parse().ok()).unwrap_or(1);
    let fen_debug: bool = args.iter().any(|a| a == "--fen-debug");

    let hechas = Arc::new(AtomicU64::new(0));
    let pos = Arc::new(AtomicU64::new(0));
    let t0 = std::time::Instant::now();
    let mut hs = Vec::new();
    for h in 0..hilos {
        let (salida, hechas, pos) = (salida.clone(), hechas.clone(), pos.clone());
        hs.push(std::thread::Builder::new().stack_size(64 << 20).spawn(move || {
            let mut s = Searcher::new(16);
            s.verbose = false;
            s.draw_bias = 0; // notas neutrales: sin sesgo de tablas en las etiquetas
            let mut rng = Rng((semilla.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (h + 1).wrapping_mul(0xD1B5_4A32_D192_ED03)) | 1);
            for _ in 0..16 {
                rng.sig();
            }
            // Reanudable: si el archivo ya existe se CONTINÚA (append). Se recorta a múltiplo de 32 por si
            // un corte dejó un registro a medias, y el nº de registros previos entra en la semilla para
            // no repetir las mismas partidas al reanudar.
            let ruta = format!("{}.parte{}", salida, h);
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&ruta).expect("no puedo abrir salida");
            let previo = f.metadata().map(|m| m.len()).unwrap_or(0);
            if previo % 32 != 0 {
                f.set_len(previo - previo % 32).unwrap();
            }
            let previo = previo / 32;
            rng.0 ^= previo.wrapping_mul(0xA24B_AED4_963E_E407);
            rng.0 |= 1;
            for _ in 0..16 {
                rng.sig();
            }
            let mut dbg = if fen_debug { Some(std::fs::File::create(format!("{}.fen", ruta)).unwrap()) } else { None };
            let mut buf = Vec::with_capacity(32 * 512);
            loop {
                let n = hechas.fetch_add(1, Ordering::Relaxed);
                if partidas != 0 && n >= partidas {
                    break;
                }
                buf.clear();
                let k = jugar(&mut s, &mut rng, nodos, &mut buf, &mut dbg);
                f.write_all(&buf).unwrap();
                let p = pos.fetch_add(k as u64, Ordering::Relaxed) + k as u64;
                if (n + 1) % 500 == 0 {
                    let seg = t0.elapsed().as_secs_f64().max(0.001);
                    eprintln!("partidas {} posiciones {} ({:.0} pos/s)", n + 1, p, p as f64 / seg);
                }
            }
        }).unwrap());
    }
    for h in hs {
        h.join().unwrap();
    }
    println!("FIN partidas {} posiciones {} en {:.1} s", partidas, pos.load(Ordering::Relaxed), t0.elapsed().as_secs_f64());
}

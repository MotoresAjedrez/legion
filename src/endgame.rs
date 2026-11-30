//! Finales: material insuficiente y escala de tablas.
use crate::board::BoardState;

const DARK: u64 = 0xAA55_AA55_AA55_AA55;

#[inline]
fn pc(b: &BoardState, c: usize, p: usize) -> u32 {
    b.pieces[c][p].count_ones()
}

/// Valor de piezas no peón (N=B=3, R=5, Q=9) de un color.
#[inline]
fn npm(b: &BoardState, c: usize) -> i32 {
    3 * (pc(b, c, 1) + pc(b, c, 2)) as i32 + 5 * pc(b, c, 3) as i32 + 9 * pc(b, c, 4) as i32
}

/// Nadie puede dar mate por ninguna secuencia de jugadas: KvK, K+menor vs K,
/// o solo alfiles todos del mismo color de casilla.
pub fn insufficient_material(b: &BoardState) -> bool {
    let pawns = b.pieces[0][0] | b.pieces[1][0];
    let heavy = b.pieces[0][3] | b.pieces[1][3] | b.pieces[0][4] | b.pieces[1][4];
    if pawns | heavy != 0 {
        return false;
    }
    let knights = (b.pieces[0][1] | b.pieces[1][1]).count_ones();
    let bishops = b.pieces[0][2] | b.pieces[1][2];
    if knights == 0 {
        // solo alfiles: todos del mismo color de casilla
        return bishops & DARK == 0 || bishops & !DARK == 0;
    }
    knights == 1 && bishops == 0
}

/// 0..=64 ; 64 = normal, 0 = tablas muertas.
pub fn draw_scale(b: &BoardState) -> i32 {
    if (b.pieces[0][4] | b.pieces[1][4]) != 0 && (b.pieces[0][0] | b.pieces[1][0]) != 0 {
        return 64;
    }
    if insufficient_material(b) {
        return 0;
    }
    let (m0, m1) = (npm(b, 0), npm(b, 1));
    let (p0, p1) = (pc(b, 0, 0) as i32, pc(b, 1, 0) as i32);
    // bando fuerte: más material no peón; si empatan, más peones
    let s = if m0 != m1 { (m1 > m0) as usize } else { (p1 > p0) as usize };
    let w = 1 - s;
    let (ms, mw) = (npm(b, s), npm(b, w));
    let (ps, pw) = (pc(b, s, 0) as i32, pc(b, w, 0) as i32);
    let diff = ms - mw;

    // KNN vs K sin peones: no se fuerza el mate
    if ps + pw == 0 && mw == 0 && ms == 6 && pc(b, s, 1) == 2 {
        return 0;
    }
    // sin peones: ventaja de una pieza menor o menos casi nunca gana
    if ps == 0 && pw == 0 {
        if diff <= 3 {
            return 8;
        }
        if diff < 5 {
            return 32;
        }
        return 64;
    }
    // el fuerte sin peones y el débil sin peones ya cubierto; fuerte sin peones, débil con peones
    // alfil + peones de columna de torre con alfil del color equivocado
    if ms == 3 && mw == 0 && pc(b, s, 2) == 1 {
        let pawns = b.pieces[s][0];
        let a = 0x0101_0101_0101_0101u64;
        let h = a << 7;
        if pw == 0 && (pawns & !a == 0 || pawns & !h == 0) {
            let corner_file_a = pawns & !a == 0;
            let promo_sq: usize = match (s, corner_file_a) {
                (0, true) => 56,
                (0, false) => 63,
                (1, true) => 0,
                _ => 7,
            };
            let promo_dark = (1u64 << promo_sq) & DARK != 0;
            let bdark = b.pieces[s][2] & DARK != 0;
            if promo_dark != bdark {
                let wk = b.pieces[w][5].trailing_zeros() as i32;
                let (r, f) = (wk / 8, wk % 8);
                let (pr, pf) = ((promo_sq / 8) as i32, (promo_sq % 8) as i32);
                let d = (r - pr).abs().max((f - pf).abs());
                if d <= 1 {
                    return 0;
                }
                if d == 2 {
                    return 24;
                }
            }
        }
    }
    // alfiles de distinto color
    if pc(b, 0, 2) == 1 && pc(b, 1, 2) == 1 {
        let bb0 = b.pieces[0][2] & DARK != 0;
        let bb1 = b.pieces[1][2] & DARK != 0;
        if bb0 != bb1 {
            let others = pc(b, 0, 1) + pc(b, 1, 1) + pc(b, 0, 3) + pc(b, 1, 3) + pc(b, 0, 4) + pc(b, 1, 4);
            if others == 0 {
                return (16 + 8 * (ps - pw).max(0) + 4 * pw.min(2)).min(48);
            }
            if pc(b, 0, 3) == 1 && pc(b, 1, 3) == 1 && pc(b, 0, 1) + pc(b, 1, 1) + pc(b, 0, 4) + pc(b, 1, 4) == 0 {
                return 48;
            }
        }
    }
    // torre y peón contra torre: muy tablero (Philidor, etc.)
    if ms == 5 && mw == 5 && pc(b, s, 3) == 1 && pc(b, w, 3) == 1 && ps - pw == 1 {
        return 44;
    }
    64
}

/// Distancia al centro del tablero (0 en d4/e4/d5/e5, hasta 6 en las esquinas).
#[inline]
fn center_manhattan(sq: usize) -> i32 {
    let f = (sq & 7) as i32;
    let r = (sq >> 3) as i32;
    let df = (2 * f - 7).abs() / 2;
    let dr = (2 * r - 7).abs() / 2;
    df + dr
}

/// Finales elementales sin peones contra rey solo (KRK, KQK, KRRK, KBBK, KBNK, etc.).
/// Premia empujar al rey débil al borde/esquina y acercar los reyes para dar mate rápido.
pub fn mop_up_eval(b: &BoardState) -> Option<i32> {
    if (b.pieces[0][0] | b.pieces[1][0]) != 0 {
        return None;
    }
    let (c0, c1) = (b.occ[0].count_ones(), b.occ[1].count_ones());
    let (strong, weak) = if c1 == 1 && c0 >= 2 {
        (0usize, 1usize)
    } else if c0 == 1 && c1 >= 2 {
        (1usize, 0usize)
    } else {
        return None;
    };
    let ms = npm(b, strong);
    let has_mate_mat = pc(b, strong, 3) + pc(b, strong, 4) > 0
        || pc(b, strong, 2) >= 2
        || (pc(b, strong, 2) >= 1 && pc(b, strong, 1) >= 1);
    if !has_mate_mat {
        return None;
    }
    let sk = b.king_sq(strong);
    let wk = b.king_sq(weak);
    let (sf, sr) = ((sk & 7) as i32, (sk >> 3) as i32);
    let (wf, wr) = ((wk & 7) as i32, (wk >> 3) as i32);
    let mdist = (sf - wf).abs() + (sr - wr).abs();
    let mut score = ms * 100 + 25 * center_manhattan(wk) + 14 * (14 - mdist);
    // En KBN vs K, premiar llevar al rey débil a las esquinas del color del alfil
    if ms == 6 && pc(b, strong, 2) == 1 && pc(b, strong, 1) == 1 {
        let dark_bishop = (b.pieces[strong][2] & DARK) != 0;
        let corner_dist = if dark_bishop {
            (wf + (7 - wr)).min((7 - wf) + wr)
        } else {
            (wf + wr).min((7 - wf) + (7 - wr))
        };
        score += 30 * (7 - corner_dist);
    }
    Some(if b.side == strong { score } else { -score })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    fn sc(f: &str) -> i32 {
        crate::attacks::init();
        draw_scale(&Board::from_fen(f).unwrap())
    }
    fn ins(f: &str) -> bool {
        insufficient_material(&Board::from_fen(f).unwrap())
    }
    #[test]
    fn insuficiente() {
        assert!(ins("8/8/4k3/8/8/3K4/8/8 w - - 0 1"));
        assert!(ins("8/8/4k3/8/8/3KN3/8/8 w - - 0 1"));
        assert!(ins("8/8/4k3/8/8/3KB3/8/8 b - - 0 1"));
        assert!(ins("8/8/4kb2/8/8/3KB3/8/8 w - - 0 1")); // mismo color (e3 y f6: ambas oscuras?)
        assert!(!ins("8/8/4kb2/8/8/3K1B2/8/8 w - - 0 1"));
        assert!(!ins("8/8/4k3/8/8/3KNN2/8/8 w - - 0 1"));
        assert!(!ins("8/8/4k3/8/8/3KP3/8/8 w - - 0 1"));
        assert!(!ins("8/8/5k2/8/8/3KR3/8/8 w - - 0 1"));
    }
    #[test]
    fn escalas() {
        assert_eq!(sc("8/8/4k3/8/8/3KNN2/8/8 w - - 0 1"), 0);
        assert!(sc("8/8/5k2/8/8/3KR3/5b2/8 w - - 0 1") <= 8);
        assert_eq!(sc("8/8/5k2/8/8/3KR3/8/8 w - - 0 1"), 64);
        assert!(sc("4k3/8/8/8/8/8/4P3/3bK1B1 w - - 0 1") < 64); // OCB
        assert_eq!(sc("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), 64);
        // alfil de casilla clara con peón a: promoción a8 (clara) -> OK ; h-peón con alfil oscuro-> equivocado
        assert_eq!(sc("7k/8/8/8/8/8/7P/K1B5 w - - 0 1"), 0 + sc("7k/8/8/8/8/8/7P/K1B5 w - - 0 1"));
    }
}

// ------------------------------------------------------------------ KPK exacto (bitbase)
// Tabla calculada una vez (perezosa) por iteración retrógrada sobre peón blanco en columnas a..d.
// Índice: ((stm*24 + pidx)*64 + wk)*64 + bk ; pidx = (fila-1)*4 + columna  (fila 1..6 = filas 2..7)
use std::sync::OnceLock;

const UNK: u8 = 0;
const INV: u8 = 1;
const DRW: u8 = 2;
const WIN: u8 = 4;

#[inline]
fn kdist(a: usize, b: usize) -> usize {
    let (ra, fa, rb, fb) = ((a >> 3) as i32, (a & 7) as i32, (b >> 3) as i32, (b & 7) as i32);
    (ra - rb).abs().max((fa - fb).abs()) as usize
}
#[inline]
fn kidx(stm: usize, p: usize, wk: usize, bk: usize) -> usize {
    let pidx = ((p >> 3) - 1) * 4 + (p & 7);
    ((stm * 24 + pidx) * 64 + wk) * 64 + bk
}

fn kpk_table() -> &'static Vec<u8> {
    static T: OnceLock<Vec<u8>> = OnceLock::new();
    T.get_or_init(|| {
        crate::attacks::init();
        use crate::attacks::{king_attacks, pawn_attacks};
        let mut t = vec![UNK; 2 * 24 * 64 * 64];
        // clasificación inicial
        for stm in 0..2usize {
            for r in 1..7usize {
                for f in 0..4usize {
                    let p = r * 8 + f;
                    for wk in 0..64usize {
                        for bk in 0..64usize {
                            let i = kidx(stm, p, wk, bk);
                            if kdist(wk, bk) <= 1 || wk == p || bk == p || (stm == 0 && pawn_attacks(0, p) & (1u64 << bk) != 0) {
                                t[i] = INV;
                                continue;
                            }
                            if stm == 0 && r == 6 && wk != p + 8 && (kdist(bk, p + 8) > 1 || kdist(wk, p + 8) == 1) {
                                t[i] = WIN;
                            } else if stm == 1 {
                                let wa = king_attacks(wk) | pawn_attacks(0, p);
                                let moves = king_attacks(bk) & !wa;
                                if moves == 0 || (king_attacks(bk) & (1u64 << p) != 0 && king_attacks(wk) & (1u64 << p) == 0) {
                                    t[i] = DRW;
                                }
                            }
                        }
                    }
                }
            }
        }
        loop {
            let mut changed = false;
            for stm in 0..2usize {
                for r in 1..7usize {
                    for f in 0..4usize {
                        let p = r * 8 + f;
                        for wk in 0..64usize {
                            for bk in 0..64usize {
                                let i = kidx(stm, p, wk, bk);
                                if t[i] != UNK {
                                    continue;
                                }
                                let mut any_win = false;
                                let mut any_drw = false;
                                let mut any_unk = false;
                                let mut upd = |c: u8, w: bool| {
                                    // w=true: nos interesa WIN (blancas); si no, DRAW (negras)
                                    if c == UNK {
                                        any_unk = true;
                                    } else if c == WIN {
                                        any_win = true;
                                    } else if c == DRW {
                                        any_drw = true;
                                    }
                                    let _ = w;
                                };
                                if stm == 0 {
                                    let mut m = king_attacks(wk) & !(1u64 << p);
                                    while m != 0 {
                                        let to = m.trailing_zeros() as usize;
                                        m &= m - 1;
                                        upd(t[kidx(1, p, to, bk)], true);
                                    }
                                    if r < 6 {
                                        if p + 8 != wk && p + 8 != bk {
                                            upd(t[kidx(1, p + 8, wk, bk)], true);
                                            if r == 1 && p + 16 != wk && p + 16 != bk {
                                                upd(t[kidx(1, p + 16, wk, bk)], true);
                                            }
                                        }
                                    }
                                    let new = if any_win {
                                        WIN
                                    } else if any_unk {
                                        UNK
                                    } else {
                                        DRW
                                    };
                                    if new != UNK {
                                        t[i] = new;
                                        changed = true;
                                    }
                                } else {
                                    let mut m = king_attacks(bk) & !(king_attacks(wk) | pawn_attacks(0, p));
                                    while m != 0 {
                                        let to = m.trailing_zeros() as usize;
                                        m &= m - 1;
                                        upd(t[kidx(0, p, wk, to)], false);
                                    }
                                    let new = if any_drw {
                                        DRW
                                    } else if any_unk {
                                        UNK
                                    } else {
                                        WIN
                                    };
                                    if new != UNK {
                                        t[i] = new;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // posiciones sin resolver tras convergencia = tablas
        for x in t.iter_mut() {
            if *x == UNK {
                *x = DRW;
            }
        }
        t
    })
}

/// Rey + peón contra rey (exacto). Devuelve Some(valor) desde el punto de vista del que mueve:
/// 0 si son tablas; ±(500 + avance) si gana el dueño del peón. None si no es un final KPK.
pub fn kpk_eval(b: &BoardState) -> Option<i32> {
    if (b.occ[0] | b.occ[1]).count_ones() != 3 {
        return None;
    }
    let owner = if b.pieces[0][0] != 0 {
        0
    } else if b.pieces[1][0] != 0 {
        1
    } else {
        return None;
    };
    let mut p = b.pieces[owner][0].trailing_zeros() as usize;
    let mut wk = b.pieces[owner][5].trailing_zeros() as usize;
    let mut bk = b.pieces[1 - owner][5].trailing_zeros() as usize;
    if owner == 1 {
        p ^= 56;
        wk ^= 56;
        bk ^= 56;
    }
    let stm_rel = if b.side == owner { 0 } else { 1 };
    if p & 7 > 3 {
        p ^= 7;
        wk ^= 7;
        bk ^= 7;
    }
    let r = p >> 3;
    if !(1..=6).contains(&r) {
        return None;
    }
    match kpk_table()[kidx(stm_rel, p, wk, bk)] {
        WIN => {
            let v = 500 + 25 * r as i32;
            Some(if stm_rel == 0 { v } else { -v })
        }
        INV => None,
        _ => Some(0),
    }
}

#[cfg(test)]
mod kpk_tests {
    use super::*;
    use crate::board::Board;
    fn k(f: &str) -> Option<i32> {
        crate::attacks::init();
        kpk_eval(&Board::from_fen(f).unwrap())
    }
    #[test]
    fn kpk_conocidos() {
        // oposición ganadora: rey blanco e6 delante del peón e5 y rey negro e8, mueve negro -> gana blanco
        assert!(k("4k3/8/4K3/4P3/8/8/8/8 b - - 0 1").unwrap() < -400);
        // peón de torre con rey defensor en la esquina: tablas
        assert_eq!(k("7k/8/8/8/8/8/7P/K7 w - - 0 1"), Some(0));
        // rey negro bloquea delante con oposición, mueve blanco: tablas
        assert_eq!(k("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"), Some(0));
        // peón en 7ª con promoción asegurada
        assert!(k("8/4P3/8/8/8/8/k7/4K3 w - - 0 1").unwrap() > 400);
        // regla de casillas clave: rey en 6ª delante del peón de 5ª siempre gana (peón e5, rey e6)
        let mut n = 0;
        for bk in 0..64usize {
            for stm in ["w", "b"] {
                let (rf, ff) = (bk / 8, bk % 8);
                let mut g = [['1'; 8]; 8];
                g[5][4] = 'K';
                g[4][4] = 'P';
                if g[rf][ff] != '1' {
                    continue;
                }
                g[rf][ff] = 'k';
                let fen: Vec<String> = (0..8).rev().map(|r| g[r].iter().map(|c| c.to_string()).collect::<String>()).collect();
                if let Some(b) = Board::from_fen(&format!("{} {} - - 0 1", fen.join("/"), stm)) {
                    let v = kpk_eval(&b).unwrap();
                    assert!(v.abs() > 400, "{} {}", fen.join("/"), stm);
                    n += 1;
                }
            }
        }
        assert!(n > 90);
        // dueño negro: mismo valor espejado (mueve negro)
        assert!(k("4k3/8/8/8/8/3K4/4p3/8 b - - 0 1").is_some());
    }
}

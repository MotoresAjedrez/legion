//! Evaluación tapered (medio juego / final), lineal en sus pesos para poder ajustarla con Texel.
//! Todas las características se registran con un `Acc` (acumulador): en producción suma pesos,
//! en el tuner guarda los coeficientes.
use crate::attacks::*;
use crate::board::{Board, BoardState};
use crate::endgame;

// ---------------------------------------------------------------- índices de pesos
pub const PST: usize = 0; // 6*64 (pieza*64 + casilla desde el punto de vista del bando; incluye material)
pub const MOB_N: usize = 384; // 9
pub const MOB_B: usize = MOB_N + 9; // 14
pub const MOB_R: usize = MOB_B + 14; // 15
pub const MOB_Q: usize = MOB_R + 15; // 28
pub const PASSED: usize = MOB_Q + 28; // 8 por fila relativa
pub const PASS_FREE: usize = PASSED + 8; // 8: casilla delante libre
pub const PASS_KDIST: usize = PASS_FREE + 8; // 1: (dist rey rival - dist rey propio) * fila
pub const CONNECTED: usize = PASS_KDIST + 1; // 8 por fila
pub const DOUBLED: usize = CONNECTED + 8;
pub const ISOLATED: usize = DOUBLED + 1;
pub const BACKWARD: usize = ISOLATED + 1;
pub const BISHOP_PAIR: usize = BACKWARD + 1;
pub const ROOK_OPEN: usize = BISHOP_PAIR + 1;
pub const ROOK_SEMI: usize = ROOK_OPEN + 1;
pub const ROOK_7TH: usize = ROOK_SEMI + 1;
pub const KNIGHT_OUTPOST: usize = ROOK_7TH + 1;
pub const BAD_BISHOP: usize = KNIGHT_OUTPOST + 1;
pub const SHIELD1: usize = BAD_BISHOP + 1;
pub const SHIELD2: usize = SHIELD1 + 1;
pub const KING_OPEN: usize = SHIELD2 + 1; // columna del rey sin peones propios
pub const KING_OPEN2: usize = KING_OPEN + 1; // sin peones de nadie
pub const SAFETY: usize = KING_OPEN2 + 1; // 32
pub const THREAT_PAWN: usize = SAFETY + 32; // 4 (N,B,R,Q atacados por peón)
pub const THREAT_MINOR: usize = THREAT_PAWN + 4; // 2 (R,Q atacados por menor)
pub const BLOCKED: usize = THREAT_MINOR + 2; // 8 peón bloqueado por pieza rival, por fila
pub const KN_PAWNS: usize = BLOCKED + 8; // caballos * peones totales
pub const BI_PAWNS: usize = KN_PAWNS + 1;
pub const RO_PAWNS: usize = BI_PAWNS + 1;
pub const ROOK_BEHIND_PASSER: usize = RO_PAWNS + 1;
pub const BISHOP_OUTPOST: usize = ROOK_BEHIND_PASSER + 1;
pub const SPACE: usize = BISHOP_OUTPOST + 1;
pub const HANGING: usize = SPACE + 1; // 4: pieza rival (N,B,R,Q) atacada y sin defensa
pub const SAFECHECK: usize = HANGING + 4; // 4: casillas de jaque seguras por tipo (N,B,R,Q)
pub const STORM: usize = SAFECHECK + 4; // 4: peones rivales en columnas del rey a distancia 1..4 (delante)
pub const MINOR_PROT: usize = STORM + 4; // 1: menor protegido por peón
pub const PASS_SUPP: usize = MINOR_PROT + 1; // 1: pasado protegido por peón
pub const TEMPO: usize = PASS_SUPP + 1;
pub const NP: usize = TEMPO + 1;

pub static WT: [i16; 2 * NP] = include!("eval_weights.in");

pub trait Acc {
    /// `sign` = +1 blancas / -1 negras ; `n` = número de veces
    fn add(&mut self, idx: usize, sign: i32, n: i32);
}

struct Sum {
    mg: i32,
    eg: i32,
}
impl Acc for Sum {
    #[inline(always)]
    fn add(&mut self, idx: usize, sign: i32, n: i32) {
        let k = sign * n;
        self.mg += k * WT[2 * idx] as i32;
        self.eg += k * WT[2 * idx + 1] as i32;
    }
}

// ---------------------------------------------------------------- máscaras
const FILE_A_: u64 = 0x0101_0101_0101_0101;
const FILE_H_: u64 = FILE_A_ << 7;

const fn file_bb(f: usize) -> u64 {
    FILE_A_ << f
}
const fn adj_files(f: usize) -> u64 {
    let mut m = 0;
    if f > 0 {
        m |= file_bb(f - 1);
    }
    if f < 7 {
        m |= file_bb(f + 1);
    }
    m
}
/// Casillas estrictamente por delante de la fila `r` para el color.
const fn ahead(c: usize, r: usize) -> u64 {
    if c == 0 {
        if r >= 7 {
            0
        } else {
            !0u64 << (8 * (r + 1))
        }
    } else if r == 0 {
        0
    } else {
        !0u64 >> (8 * (8 - r))
    }
}
const fn build_front(adj_only: bool, with_own: bool) -> [[u64; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut c = 0;
    while c < 2 {
        let mut sq = 0;
        while sq < 64 {
            let (r, f) = (sq / 8, sq % 8);
            let mut files = adj_files(f);
            if !adj_only || with_own {
                files |= file_bb(f);
            }
            t[c][sq] = files & ahead(c, r);
            sq += 1;
        }
        c += 1;
    }
    t
}
/// Delante en archivos adyacentes + propio (zona de peón pasado).
static PASSED_MASK: [[u64; 64]; 2] = build_front(false, true);
/// Delante solo en archivos adyacentes (zona de ataque de peones rivales: puestos avanzados).
static ADJ_AHEAD: [[u64; 64]; 2] = build_front(true, false);
/// Delante en la propia columna.
const fn build_file_ahead() -> [[u64; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut c = 0;
    while c < 2 {
        let mut sq = 0;
        while sq < 64 {
            t[c][sq] = file_bb(sq % 8) & ahead(c, sq / 8);
            sq += 1;
        }
        c += 1;
    }
    t
}
static FILE_AHEAD: [[u64; 64]; 2] = build_file_ahead();
/// Casillas en filas <= r (relativas al color) de archivos adyacentes: para "atrasado".
const fn build_behind_adj() -> [[u64; 64]; 2] {
    let mut t = [[0u64; 64]; 2];
    let mut c = 0;
    while c < 2 {
        let mut sq = 0;
        while sq < 64 {
            let (r, f) = (sq / 8, sq % 8);
            t[c][sq] = adj_files(f) & !ahead(c, r);
            sq += 1;
        }
        c += 1;
    }
    t
}
static BEHIND_ADJ: [[u64; 64]; 2] = build_behind_adj();
static ADJ: [u64; 8] = {
    let mut t = [0; 8];
    let mut f = 0;
    while f < 8 {
        t[f] = adj_files(f);
        f += 1;
    }
    t
};
const DARK: u64 = 0xAA55_AA55_AA55_AA55;

#[inline(always)]
fn pawn_att<const C: usize>(p: u64) -> u64 {
    if C == 0 {
        ((p << 7) & !FILE_H_) | ((p << 9) & !FILE_A_)
    } else {
        ((p >> 9) & !FILE_H_) | ((p >> 7) & !FILE_A_)
    }
}
#[inline(always)]
fn fwd<const C: usize>(b: u64) -> u64 {
    if C == 0 {
        b << 8
    } else {
        b >> 8
    }
}
#[inline(always)]
fn rel_sq<const C: usize>(sq: usize) -> usize {
    if C == 0 {
        sq
    } else {
        sq ^ 56
    }
}
#[inline(always)]
fn rel_rank<const C: usize>(sq: usize) -> usize {
    if C == 0 {
        sq >> 3
    } else {
        7 - (sq >> 3)
    }
}
#[inline(always)]
fn cdist(a: usize, b: usize) -> i32 {
    let (ra, fa, rb, fb) = ((a >> 3) as i32, (a & 7) as i32, (b >> 3) as i32, (b & 7) as i32);
    (ra - rb).abs().max((fa - fb).abs())
}

/// Fase 0..=24 (24 = todas las piezas).
#[inline]
pub fn phase(b: &BoardState) -> i32 {
    let mut p = 0;
    for c in 0..2 {
        p += (b.pieces[c][1] | b.pieces[c][2]).count_ones() as i32;
        p += 2 * b.pieces[c][3].count_ones() as i32;
        p += 4 * b.pieces[c][4].count_ones() as i32;
    }
    p.min(24)
}

/// Registra todas las características de la posición (desde las blancas, signo ±1).
pub struct Maps {
    by: [[u64; 4]; 2], // ataques de N,B,R,Q de cada color
    att: [u64; 2],     // todos los ataques
}

pub fn features<A: Acc>(b: &BoardState, acc: &mut A) {
    let mut units = [0i32; 2]; // unidades de ataque que cada color hace al rey rival
    let mut att_cnt = [0i32; 2];
    let mut maps = Maps { by: [[0; 4]; 2], att: [0; 2] };
    side::<0, A>(b, acc, &mut units, &mut att_cnt, &mut maps);
    side::<1, A>(b, acc, &mut units, &mut att_cnt, &mut maps);
    let occ = b.occ[0] | b.occ[1];
    for c in 0..2 {
        maps.att[c] |= maps.by[c][0] | maps.by[c][1] | maps.by[c][2] | maps.by[c][3] | king_attacks(b.pieces[c][5].trailing_zeros() as usize) | pawn_att_c(b.pieces[c][0], c);
    }
    for c in 0..2 {
        let e = 1 - c;
        let sign = if c == 0 { 1 } else { -1 };
        for p in 1..5 {
            let n = (b.pieces[e][p] & maps.att[c] & !maps.att[e]).count_ones() as i32;
            if n != 0 {
                acc.add(HANGING + p - 1, sign, n);
            }
        }
        let eksq = b.pieces[e][5].trailing_zeros() as usize;
        let safe = !b.occ[c] & !maps.att[e];
        let ra = rook_attacks(eksq, occ);
        let ba = bishop_attacks(eksq, occ);
        let ch = [
            knight_attacks(eksq) & maps.by[c][0] & safe,
            ba & maps.by[c][1] & safe,
            ra & maps.by[c][2] & safe,
            (ra | ba) & maps.by[c][3] & safe,
        ];
        for i in 0..4 {
            let n = ch[i].count_ones() as i32;
            if n != 0 {
                acc.add(SAFECHECK + i, sign, n);
            }
        }
    }
    for c in 0..2 {
        // c ataca al rey de 1-c
        if att_cnt[c] >= 2 {
            let mut u = units[c];
            if b.pieces[c][4] == 0 {
                u /= 2;
            }
            let sign = if c == 0 { 1 } else { -1 };
            acc.add(SAFETY + (u.min(31) as usize), sign, 1);
        }
    }
    acc.add(TEMPO, if b.side == 0 { 1 } else { -1 }, 1);
}

fn side<const C: usize, A: Acc>(b: &BoardState, acc: &mut A, units: &mut [i32; 2], att_cnt: &mut [i32; 2], maps: &mut Maps) {
    let e = 1 - C;
    let sign: i32 = if C == 0 { 1 } else { -1 };
    let occ = b.occ[0] | b.occ[1];
    let my_pawns = b.pieces[C][0];
    let en_pawns = b.pieces[e][0];
    let all_pawns = my_pawns | en_pawns;
    let en_patt = pawn_att_c(en_pawns, e);
    let my_patt = pawn_att::<C>(my_pawns);
    let ksq = b.pieces[C][5].trailing_zeros() as usize;
    let eksq = b.pieces[e][5].trailing_zeros() as usize;
    let ering = king_attacks(eksq) | (1u64 << eksq);
    let mob_area = !(b.occ[C] | en_patt);

    // --- peones
    let mut pw = my_pawns;
    while pw != 0 {
        let sq = pw.trailing_zeros() as usize;
        pw &= pw - 1;
        let r = rel_rank::<C>(sq);
        acc.add(PST + rel_sq::<C>(sq), sign, 1);
        let f = sq & 7;
        let passed = PASSED_MASK[C][sq] & en_pawns == 0;
        if passed {
            acc.add(PASSED + r, sign, 1);
            if pawn_att::<C>(my_pawns) & (1u64 << sq) != 0 {
                acc.add(PASS_SUPP, sign, 1);
            }
            let stop = if C == 0 { sq + 8 } else { sq.wrapping_sub(8) };
            if stop < 64 && occ & (1u64 << stop) == 0 {
                acc.add(PASS_FREE + r, sign, 1);
            }
            if stop < 64 {
                let d = cdist(eksq, stop) - cdist(ksq, stop);
                acc.add(PASS_KDIST, sign, d * (r as i32 - 1).max(0));
            }
        }
        {
            let stop = if C == 0 { sq + 8 } else { sq.wrapping_sub(8) };
            if stop < 64 && b.occ[e] & (1u64 << stop) != 0 {
                acc.add(BLOCKED + r, sign, 1);
            }
        }
        if passed && file_bb(f) & !FILE_AHEAD[C][sq] & !(1u64 << sq) & b.pieces[C][3] != 0 {
            acc.add(ROOK_BEHIND_PASSER, sign, 1);
        }
        if FILE_AHEAD[C][sq] & my_pawns != 0 {
            acc.add(DOUBLED, sign, 1);
        }
        let isolated = my_pawns & ADJ[f] == 0;
        if isolated {
            acc.add(ISOLATED, sign, 1);
        } else if my_pawns & BEHIND_ADJ[C][sq] == 0 {
            // atrasado: sin peones propios a la par o detrás en columnas adyacentes
            let stop = if C == 0 { sq + 8 } else { sq.wrapping_sub(8) };
            if stop < 64 && en_patt & (1u64 << stop) != 0 {
                acc.add(BACKWARD, sign, 1);
            }
        }
        let bit = 1u64 << sq;
        let supported = pawn_att::<C>(my_pawns) & bit != 0;
        let phalanx = my_pawns & ADJ[f] & (0xFFu64 << (sq & 56)) != 0;
        if supported || phalanx {
            acc.add(CONNECTED + r, sign, 1);
        }
    }
    let _ = my_patt;

    // --- caballos
    let mut m = b.pieces[C][1];
    while m != 0 {
        let sq = m.trailing_zeros() as usize;
        m &= m - 1;
        acc.add(PST + 64 + rel_sq::<C>(sq), sign, 1);
        let a = knight_attacks(sq);
        maps.by[C][0] |= a;
        acc.add(MOB_N + (a & mob_area).count_ones() as usize, sign, 1);
        let r = rel_rank::<C>(sq);
        let bit = 1u64 << sq;
        if (3..=5).contains(&r) && pawn_att::<C>(my_pawns) & bit != 0 && ADJ_AHEAD[C][sq] & en_pawns == 0 {
            acc.add(KNIGHT_OUTPOST, sign, 1);
        }
        let z = a & ering;
        if z != 0 {
            units[C] += 2 + z.count_ones() as i32;
            att_cnt[C] += 1;
        }
        let ep = b.pieces[e];
        let _ = ep;
    }
    // --- alfiles
    let mut m = b.pieces[C][2];
    let nb = m.count_ones();
    if nb >= 2 {
        acc.add(BISHOP_PAIR, sign, 1);
    }
    while m != 0 {
        let sq = m.trailing_zeros() as usize;
        m &= m - 1;
        acc.add(PST + 128 + rel_sq::<C>(sq), sign, 1);
        let a = bishop_attacks(sq, occ);
        maps.by[C][1] |= a;
        acc.add(MOB_B + (a & mob_area).count_ones() as usize, sign, 1);
        let same = if (1u64 << sq) & DARK != 0 { DARK } else { !DARK };
        acc.add(BAD_BISHOP, sign, (my_pawns & same).count_ones() as i32);
        {
            let r = rel_rank::<C>(sq);
            if (3..=5).contains(&r) && pawn_att::<C>(my_pawns) & (1u64 << sq) != 0 && ADJ_AHEAD[C][sq] & en_pawns == 0 {
                acc.add(BISHOP_OUTPOST, sign, 1);
            }
        }
        let z = a & ering;
        if z != 0 {
            units[C] += 2 + z.count_ones() as i32;
            att_cnt[C] += 1;
        }
    }
    // --- torres
    let mut m = b.pieces[C][3];
    while m != 0 {
        let sq = m.trailing_zeros() as usize;
        m &= m - 1;
        acc.add(PST + 192 + rel_sq::<C>(sq), sign, 1);
        let a = rook_attacks(sq, occ);
        maps.by[C][2] |= a;
        acc.add(MOB_R + (a & mob_area).count_ones() as usize, sign, 1);
        let fm = file_bb(sq & 7);
        if fm & all_pawns == 0 {
            acc.add(ROOK_OPEN, sign, 1);
        } else if fm & my_pawns == 0 {
            acc.add(ROOK_SEMI, sign, 1);
        }
        if rel_rank::<C>(sq) == 6 && rel_rank::<C>(eksq) == 7 {
            acc.add(ROOK_7TH, sign, 1);
        }
        let z = a & ering;
        if z != 0 {
            units[C] += 3 + z.count_ones() as i32;
            att_cnt[C] += 1;
        }
    }
    // --- damas
    let mut m = b.pieces[C][4];
    while m != 0 {
        let sq = m.trailing_zeros() as usize;
        m &= m - 1;
        acc.add(PST + 256 + rel_sq::<C>(sq), sign, 1);
        let a = queen_attacks(sq, occ);
        maps.by[C][3] |= a;
        acc.add(MOB_Q + (a & mob_area).count_ones() as usize, sign, 1);
        let z = a & ering;
        if z != 0 {
            units[C] += 5 + z.count_ones() as i32;
            att_cnt[C] += 1;
        }
    }
    {
        let np = all_pawns.count_ones() as i32;
        acc.add(KN_PAWNS, sign, b.pieces[C][1].count_ones() as i32 * np);
        acc.add(BI_PAWNS, sign, b.pieces[C][2].count_ones() as i32 * np);
        acc.add(RO_PAWNS, sign, b.pieces[C][3].count_ones() as i32 * np);
        let area: u64 = if C == 0 { 0x0000_0000_3C3C_3C00 } else { 0x003C_3C3C_0000_0000 };
        acc.add(SPACE, sign, (area & !my_pawns & !en_patt).count_ones() as i32);
    }
    {
        let patt = pawn_att::<C>(my_pawns);
        acc.add(MINOR_PROT, sign, (patt & (b.pieces[C][1] | b.pieces[C][2])).count_ones() as i32);
        // tormenta: peones rivales en las 3 columnas del rey, por distancia (en filas) al rey
        let kf = ksq & 7;
        let files = file_bb(kf) | ADJ[kf];
        let kr = rel_rank::<C>(ksq);
        let mut sp = en_pawns & files;
        while sp != 0 {
            let q = sp.trailing_zeros() as usize;
            sp &= sp - 1;
            let qr = rel_rank::<C>(q);
            if qr > kr {
                let d = qr - kr;
                if d <= 4 {
                    acc.add(STORM + d - 1, sign, 1);
                }
            }
        }
    }
    // --- rey
    acc.add(PST + 320 + rel_sq::<C>(ksq), sign, 1);
    {
        let k = 1u64 << ksq;
        let zone = k | ((k << 1) & !FILE_A_) | ((k >> 1) & !FILE_H_);
        let s1 = fwd::<C>(zone);
        let s2 = fwd::<C>(s1);
        acc.add(SHIELD1, sign, (my_pawns & s1).count_ones() as i32);
        acc.add(SHIELD2, sign, (my_pawns & s2).count_ones() as i32);
        let fm = file_bb(ksq & 7);
        if fm & my_pawns == 0 {
            acc.add(KING_OPEN, sign, 1);
            if fm & en_pawns == 0 {
                acc.add(KING_OPEN2, sign, 1);
            }
        }
    }
    // --- amenazas de peones y menores sobre piezas rivales
    let patt = pawn_att::<C>(my_pawns);
    for (i, p) in [1usize, 2, 3, 4].iter().enumerate() {
        let n = (patt & b.pieces[e][*p]).count_ones() as i32;
        if n != 0 {
            acc.add(THREAT_PAWN + i, sign, n);
        }
    }
    let mut minor_att = 0u64;
    let mut m = b.pieces[C][1];
    while m != 0 {
        minor_att |= knight_attacks(m.trailing_zeros() as usize);
        m &= m - 1;
    }
    let mut m = b.pieces[C][2];
    while m != 0 {
        minor_att |= bishop_attacks(m.trailing_zeros() as usize, occ);
        m &= m - 1;
    }
    let n = (minor_att & b.pieces[e][3]).count_ones() as i32;
    if n != 0 {
        acc.add(THREAT_MINOR, sign, n);
    }
    let n = (minor_att & b.pieces[e][4]).count_ones() as i32;
    if n != 0 {
        acc.add(THREAT_MINOR + 1, sign, n);
    }
}

#[inline(always)]
fn pawn_att_c(p: u64, c: usize) -> u64 {
    if c == 0 {
        pawn_att::<0>(p)
    } else {
        pawn_att::<1>(p)
    }
}

#[inline]
pub fn evaluate_classical(b: &BoardState) -> i32 {
    let mut s = Sum { mg: 0, eg: 0 };
    features(b, &mut s);
    let ph = phase(b);
    let v = (s.mg * ph + s.eg * (24 - ph)) / 24;
    let v = if b.side == 0 { v } else { -v };
    let sc = endgame::draw_scale(b);
    if sc == 64 {
        v
    } else {
        v * sc / 64
    }
}

/// Centipeones desde el punto de vista del que mueve.
pub fn evaluate(b: &Board) -> i32 {
    if let Some(v) = endgame::kpk_eval(b) {
        return v; // KPK exacto (bitbase)
    }
    if crate::nnue::enabled() {
        return crate::nnue::evaluate_scaled(b); // red mini (ARQUITECTO); opción UCI NNUE
    }
    evaluate_classical(b)
}

/// Pesos iniciales hechos a mano (punto de partida del ajuste). [mg, eg] intercalados.
pub fn init_weights() -> Vec<i16> {
    let mut w = vec![[0i32; 2]; NP];
    let mat = [[82, 94], [337, 281], [365, 297], [477, 512], [1025, 936], [0, 0]];
    for p in 0..6 {
        for sq in 0..64usize {
            let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
            let cf = (f - 3).abs().min((f - 4).abs()); // 0..3 distancia al centro (columna)
            let cr = (r - 3).abs().min((r - 4).abs());
            let cen = 6 - (cf + cr) * 2; // 0..6
            let (mut mg, mut eg) = (mat[p][0], mat[p][1]);
            match p {
                0 => {
                    if r == 0 || r == 7 {
                        mg = 0;
                        eg = 0;
                    } else {
                        mg += (r - 1) * 3 + if cf == 0 { 6 } else { 0 };
                        eg += (r - 1) * 7;
                    }
                }
                1 => {
                    mg += cen * 6 - 20;
                    eg += cen * 4 - 15;
                }
                2 => {
                    mg += cen * 3 - 8;
                    eg += cen * 3 - 8;
                }
                3 => {
                    mg += if r == 6 { 10 } else { 0 } + if cf <= 1 { 3 } else { 0 };
                    eg += 0;
                }
                4 => {
                    mg += cen * 2 - 5;
                    eg += cen * 4 - 10;
                }
                _ => {
                    mg += (3 - r).max(0) * -12 + if r == 0 && (f == 6 || f == 1 || f == 2) { 25 } else { 0 } - cf * 6 * (r > 0) as i32 + 10 * (r == 0) as i32 * 0;
                    eg += cen * 6 - 15;
                }
            }
            w[PST + p * 64 + sq] = [mg, eg];
        }
    }
    for i in 0..9 {
        w[MOB_N + i] = [(i as i32 - 4) * 4, (i as i32 - 4) * 4];
    }
    for i in 0..14 {
        w[MOB_B + i] = [(i as i32 - 6) * 3, (i as i32 - 6) * 4];
    }
    for i in 0..15 {
        w[MOB_R + i] = [(i as i32 - 7) * 2, (i as i32 - 7) * 4];
    }
    for i in 0..28 {
        w[MOB_Q + i] = [(i as i32 - 13), (i as i32 - 13) * 2];
    }
    let pr = [0, 5, 8, 14, 28, 55, 90, 0];
    for r in 0..8 {
        w[PASSED + r] = [pr[r] / 2, pr[r]];
        w[PASS_FREE + r] = [pr[r] / 4, pr[r] / 2];
        w[CONNECTED + r] = [(r as i32) * 2, (r as i32) * 3];
    }
    w[PASS_KDIST] = [0, 3];
    w[DOUBLED] = [-8, -16];
    w[ISOLATED] = [-8, -12];
    w[BACKWARD] = [-6, -8];
    w[BISHOP_PAIR] = [25, 40];
    w[ROOK_OPEN] = [20, 10];
    w[ROOK_SEMI] = [10, 8];
    w[ROOK_7TH] = [15, 25];
    w[KNIGHT_OUTPOST] = [20, 10];
    w[BAD_BISHOP] = [-2, -3];
    w[SHIELD1] = [12, 0];
    w[SHIELD2] = [6, 0];
    w[KING_OPEN] = [-15, 0];
    w[KING_OPEN2] = [-15, 0];
    for u in 0..32 {
        let v = (u * u / 4).min(300) as i32;
        w[SAFETY + u] = [-0 + v, 0];
    }
    w[THREAT_PAWN] = [30, 20];
    w[THREAT_PAWN + 1] = [30, 20];
    w[THREAT_PAWN + 2] = [45, 25];
    w[THREAT_PAWN + 3] = [55, 30];
    w[THREAT_MINOR] = [25, 15];
    w[THREAT_MINOR + 1] = [35, 20];
    w[TEMPO] = [12, 6];
    w[MINOR_PROT] = [6, 4];
    w[PASS_SUPP] = [8, 10];
    for i in 0..4 {
        w[STORM + i] = [-[12, 8, 4, 2][i], 0];
    }
    for i in 0..4 {
        w[HANGING + i] = [30 + 10 * i as i32, 30 + 10 * i as i32];
        w[SAFECHECK + i] = [[20, 20, 25, 40][i], 5];
    }
    for r in 0..8 {
        w[BLOCKED + r] = [-(r as i32), -(r as i32)];
    }
    w[ROOK_BEHIND_PASSER] = [5, 15];
    w[BISHOP_OUTPOST] = [10, 5];
    w.iter().flat_map(|p| [p[0] as i16, p[1] as i16]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mirror_fen(fen: &str) -> String {
        let p: Vec<&str> = fen.split(' ').collect();
        let ranks: Vec<String> = p[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
            .collect();
        let side = if p[1] == "w" { "b" } else { "w" };
        let cast: String = if p[2] == "-" {
            "-".into()
        } else {
            p[2].chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect()
        };
        let ep = if p[3] == "-" {
            "-".to_string()
        } else {
            let b = p[3].as_bytes();
            format!("{}{}", b[0] as char, 9 - (b[1] - b'0'))
        };
        format!("{} {} {} {} {} {}", ranks.join("/"), side, cast, ep, p[4], p[5])
    }

    const FENS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/pp2ppbp/2np1np1/2p5/4P1b1/2NP1N2/PPP1BPPP/R1BQ1RK1 b - - 3 9",
        "8/8/4k3/3b4/8/3B1K2/8/8 w - - 0 1",
        "4k3/8/8/8/8/8/P7/B3K3 w - - 0 1",
        "8/5pk1/6p1/8/8/1B6/5PPP/6K1 w - - 0 1",
    ];

    #[test]
    fn simetria_espejo() {
        init();
        for f in FENS {
            let a = Board::from_fen(f).unwrap();
            let b = Board::from_fen(&mirror_fen(f)).unwrap();
            assert_eq!(evaluate(&a), evaluate(&b), "{}", f);
        }
    }
    fn init() {
        crate::attacks::init();
    }
    #[test]
    fn startpos_pequena() {
        init();
        let e = evaluate(&Board::startpos());
        assert!(e.abs() < 80, "startpos {}", e);
    }
    #[test]
    #[ignore]
    fn velocidad() {
        init();
        let bs: Vec<Board> = FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        let t = std::time::Instant::now();
        let mut s = 0i64;
        let n = 2_000_000;
        for i in 0..n {
            s += evaluate(&bs[i % bs.len()]) as i64;
        }
        eprintln!("{} evals: {:?} ({} ns/eval) {}", n, t.elapsed(), t.elapsed().as_nanos() / n as u128, s);
    }
}

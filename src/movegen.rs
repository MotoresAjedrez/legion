//! Generación de jugadas pseudo-legales (la legalidad la comprueba Board::make_move).
use crate::attacks::*;
use crate::board::*;

/// bits 0-5 from, 6-11 to, 12-15 flag.
/// Flags: 0 quieta, 1 doble paso, 2 O-O, 3 O-O-O, 4 captura, 5 al paso,
/// 8-11 promoción N/B/R/Q, 12-15 promoción con captura N/B/R/Q.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub struct Move(pub u16);

pub const F_QUIET: u16 = 0;
pub const F_DOUBLE: u16 = 1;
pub const F_OO: u16 = 2;
pub const F_OOO: u16 = 3;
pub const F_CAPTURE: u16 = 4;
pub const F_EP: u16 = 5;
pub const F_PROMO: u16 = 8;
pub const F_PROMO_CAP: u16 = 12;

impl Move {
    pub const NULL: Move = Move(0);
    #[inline(always)]
    pub fn new(from: usize, to: usize, flag: u16) -> Move {
        Move((from as u16) | ((to as u16) << 6) | (flag << 12))
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline(always)]
    pub fn flag(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.0 & (4 << 12) != 0
    }
    #[inline(always)]
    pub fn is_promo(self) -> bool {
        self.0 & (8 << 12) != 0
    }
    /// Pieza de promoción (1=N, 2=B, 3=R, 4=Q). Solo válido si is_promo().
    #[inline(always)]
    pub fn promo_piece(self) -> usize {
        (((self.0 >> 12) & 3) + 1) as usize
    }
    #[inline(always)]
    pub fn is_ep(self) -> bool {
        self.flag() == F_EP
    }
    #[inline(always)]
    pub fn is_castle(self) -> bool {
        let f = self.flag();
        f == F_OO || f == F_OOO
    }
    /// Ni captura ni promoción.
    #[inline(always)]
    pub fn is_quiet(self) -> bool {
        self.0 & (12 << 12) == 0
    }
    pub fn to_uci(self) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let mut s = String::with_capacity(5);
        let (f, t) = (self.from(), self.to());
        s.push((b'a' + (f & 7) as u8) as char);
        s.push((b'1' + (f >> 3) as u8) as char);
        s.push((b'a' + (t & 7) as u8) as char);
        s.push((b'1' + (t >> 3) as u8) as char);
        if self.is_promo() {
            s.push(b"pnbrqk"[self.promo_piece()] as char);
        }
        s
    }
}

#[derive(Clone, Copy)]
pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList { moves: [Move::NULL; 256], len: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        debug_assert!(self.len < 256);
        unsafe {
            *self.moves.get_unchecked_mut(self.len & 255) = m;
        }
        self.len += 1;
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList::new()
    }
}

const NOISY: u8 = 1;
const QUIET: u8 = 2;

#[inline(always)]
fn push_promos(list: &mut MoveList, from: usize, to: usize, base: u16, mode: u8) {
    if mode & NOISY != 0 {
        list.push(Move::new(from, to, base + 3));
    }
    if mode & QUIET != 0 {
        list.push(Move::new(from, to, base + 2));
        list.push(Move::new(from, to, base + 1));
        list.push(Move::new(from, to, base));
    }
}

#[inline(always)]
fn generate(b: &BoardState, list: &mut MoveList, mode: u8) {
    let us = b.side;
    let them = us ^ 1;
    let own = b.occ[us];
    let enemy = b.occ[them];
    let occ = own | enemy;
    let empty = !occ;
    let noisy = mode & NOISY != 0;
    let quiet = mode & QUIET != 0;

    // ---- peones ----
    let pawns = b.pieces[us][PAWN];
    if us == WHITE {
        let single = (pawns << 8) & empty;
        let mut promo_push = single & RANK_8;
        while promo_push != 0 {
            let to = promo_push.trailing_zeros() as usize;
            promo_push &= promo_push - 1;
            push_promos(list, to - 8, to, F_PROMO, mode);
        }
        if quiet {
            let mut s = single & !RANK_8;
            while s != 0 {
                let to = s.trailing_zeros() as usize;
                s &= s - 1;
                list.push(Move::new(to - 8, to, F_QUIET));
            }
            let mut d = ((single & RANK_3) << 8) & empty;
            while d != 0 {
                let to = d.trailing_zeros() as usize;
                d &= d - 1;
                list.push(Move::new(to - 16, to, F_DOUBLE));
            }
        }
        let left = ((pawns & !FILE_A) << 7) & enemy;
        let right = ((pawns & !FILE_H) << 9) & enemy;
        for (bb, delta) in [(left, 7usize), (right, 9usize)] {
            let mut p = bb & RANK_8;
            while p != 0 {
                let to = p.trailing_zeros() as usize;
                p &= p - 1;
                push_promos(list, to - delta, to, F_PROMO_CAP, mode);
            }
            if noisy {
                let mut c = bb & !RANK_8;
                while c != 0 {
                    let to = c.trailing_zeros() as usize;
                    c &= c - 1;
                    list.push(Move::new(to - delta, to, F_CAPTURE));
                }
            }
        }
    } else {
        let single = (pawns >> 8) & empty;
        let mut promo_push = single & RANK_1;
        while promo_push != 0 {
            let to = promo_push.trailing_zeros() as usize;
            promo_push &= promo_push - 1;
            push_promos(list, to + 8, to, F_PROMO, mode);
        }
        if quiet {
            let mut s = single & !RANK_1;
            while s != 0 {
                let to = s.trailing_zeros() as usize;
                s &= s - 1;
                list.push(Move::new(to + 8, to, F_QUIET));
            }
            let mut d = ((single & RANK_6) >> 8) & empty;
            while d != 0 {
                let to = d.trailing_zeros() as usize;
                d &= d - 1;
                list.push(Move::new(to + 16, to, F_DOUBLE));
            }
        }
        let left = ((pawns & !FILE_A) >> 9) & enemy;
        let right = ((pawns & !FILE_H) >> 7) & enemy;
        for (bb, delta) in [(left, 9usize), (right, 7usize)] {
            let mut p = bb & RANK_1;
            while p != 0 {
                let to = p.trailing_zeros() as usize;
                p &= p - 1;
                push_promos(list, to + delta, to, F_PROMO_CAP, mode);
            }
            if noisy {
                let mut c = bb & !RANK_1;
                while c != 0 {
                    let to = c.trailing_zeros() as usize;
                    c &= c - 1;
                    list.push(Move::new(to + delta, to, F_CAPTURE));
                }
            }
        }
    }
    if noisy && b.ep != NO_SQ {
        let ep = b.ep as usize;
        let mut att = pawn_attacks(them, ep) & pawns;
        while att != 0 {
            let from = att.trailing_zeros() as usize;
            att &= att - 1;
            list.push(Move::new(from, ep, F_EP));
        }
    }

    // ---- piezas ----
    let mut targets = 0u64;
    if noisy {
        targets |= enemy;
    }
    if quiet {
        targets |= empty;
    }
    for piece in KNIGHT..=KING {
        let mut bb = b.pieces[us][piece];
        while bb != 0 {
            let from = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            let att = match piece {
                KNIGHT => knight_attacks(from),
                BISHOP => bishop_attacks(from, occ),
                ROOK => rook_attacks(from, occ),
                QUEEN => queen_attacks(from, occ),
                _ => king_attacks(from),
            } & targets;
            let mut caps = att & enemy;
            while caps != 0 {
                let to = caps.trailing_zeros() as usize;
                caps &= caps - 1;
                list.push(Move::new(from, to, F_CAPTURE));
            }
            let mut q = att & empty;
            while q != 0 {
                let to = q.trailing_zeros() as usize;
                q &= q - 1;
                list.push(Move::new(from, to, F_QUIET));
            }
        }
    }

    // ---- enroques ----
    if quiet && b.castling != 0 {
        if us == WHITE {
            if b.castling & 1 != 0 && occ & 0x60 == 0 && !b.is_attacked(4, them) && !b.is_attacked(5, them) {
                list.push(Move::new(4, 6, F_OO));
            }
            if b.castling & 2 != 0 && occ & 0x0E == 0 && !b.is_attacked(4, them) && !b.is_attacked(3, them) {
                list.push(Move::new(4, 2, F_OOO));
            }
        } else {
            if b.castling & 4 != 0 && occ & (0x60u64 << 56) == 0 && !b.is_attacked(60, them) && !b.is_attacked(61, them) {
                list.push(Move::new(60, 62, F_OO));
            }
            if b.castling & 8 != 0 && occ & (0x0Eu64 << 56) == 0 && !b.is_attacked(60, them) && !b.is_attacked(59, them) {
                list.push(Move::new(60, 58, F_OOO));
            }
        }
    }
}

/// Todas las jugadas pseudo-legales.
pub fn gen_all(b: &BoardState, list: &mut MoveList) {
    generate(b, list, NOISY | QUIET);
}
/// Capturas, al paso y promociones a dama.
pub fn gen_noisy(b: &BoardState, list: &mut MoveList) {
    generate(b, list, NOISY);
}
/// Todo lo demás: quietas, enroques y subpromociones.
pub fn gen_quiet(b: &BoardState, list: &mut MoveList) {
    generate(b, list, QUIET);
}

/// Jugadas estrictamente legales (más lento: para raíz, tests y UCI).
pub fn gen_legal(b: &BoardState) -> MoveList {
    let mut all = MoveList::new();
    gen_all(b, &mut all);
    let mut legal = MoveList::new();
    for &m in all.as_slice() {
        let mut nb = *b;
        if nb.make_move_only(m) {
            legal.push(m);
        }
    }
    legal
}

/// Convierte texto UCI ("e2e4", "e7e8q") en una jugada legal de la posición.
pub fn parse_move(b: &BoardState, s: &str) -> Option<Move> {
    let s = s.trim().to_ascii_lowercase();
    let legal = gen_legal(b);
    legal.as_slice().iter().copied().find(|m| m.to_uci() == s)
}

/// ¿Es `m` pseudo-legal en `b`? (validación O(1) para jugadas de la TT / killers / counter)
pub fn is_pseudo_legal(b: &BoardState, m: Move) -> bool {
    if m.is_null() {
        return false;
    }
    let from = m.from();
    let to = m.to();
    let flag = m.flag();
    let us = b.side;
    let them = us ^ 1;
    let from_bit = 1u64 << from;
    if (b.occ[us] & from_bit) == 0 {
        return false;
    }
    let to_bit = 1u64 << to;
    if (b.occ[us] & to_bit) != 0 {
        return false;
    }
    let pc = b.piece_on(from);
    let occ = b.all_occ();
    let empty = !occ;
    let enemy = b.occ[them];

    if pc == PAWN {
        let promo_rank = if us == WHITE { to >= 56 } else { to < 8 };
        return match flag {
            F_EP => b.ep != NO_SQ && to == b.ep as usize && (pawn_attacks(them, to) & from_bit) != 0,
            F_DOUBLE => {
                (empty & to_bit) != 0
                    && if us == WHITE {
                        (from >> 3) == 1 && from + 16 == to && (empty & (1u64 << (from + 8))) != 0
                    } else {
                        (from >> 3) == 6 && to + 16 == from && (empty & (1u64 << (from - 8))) != 0
                    }
            }
            F_QUIET => !promo_rank && (empty & to_bit) != 0 && if us == WHITE { from + 8 == to } else { to + 8 == from },
            f if (F_PROMO..F_PROMO_CAP).contains(&f) => {
                promo_rank && (empty & to_bit) != 0 && if us == WHITE { from + 8 == to } else { to + 8 == from }
            }
            F_CAPTURE => !promo_rank && (enemy & to_bit) != 0 && (pawn_attacks(us, from) & to_bit) != 0,
            f if f >= F_PROMO_CAP => promo_rank && (enemy & to_bit) != 0 && (pawn_attacks(us, from) & to_bit) != 0,
            _ => false,
        };
    }

    if flag == F_OO {
        return pc == KING
            && if us == WHITE {
                from == 4 && to == 6 && (b.castling & 1) != 0 && (occ & 0x60) == 0 && !b.is_attacked(4, them) && !b.is_attacked(5, them)
            } else {
                from == 60
                    && to == 62
                    && (b.castling & 4) != 0
                    && (occ & (0x60u64 << 56)) == 0
                    && !b.is_attacked(60, them)
                    && !b.is_attacked(61, them)
            };
    }
    if flag == F_OOO {
        return pc == KING
            && if us == WHITE {
                from == 4 && to == 2 && (b.castling & 2) != 0 && (occ & 0x0E) == 0 && !b.is_attacked(4, them) && !b.is_attacked(3, them)
            } else {
                from == 60
                    && to == 58
                    && (b.castling & 8) != 0
                    && (occ & (0x0Eu64 << 56)) == 0
                    && !b.is_attacked(60, them)
                    && !b.is_attacked(59, them)
            };
    }

    let expected = if (enemy & to_bit) != 0 { F_CAPTURE } else { F_QUIET };
    if flag != expected {
        return false;
    }
    let att = match pc {
        KNIGHT => knight_attacks(from),
        BISHOP => bishop_attacks(from, occ),
        ROOK => rook_attacks(from, occ),
        QUEEN => queen_attacks(from, occ),
        KING => king_attacks(from),
        _ => return false,
    };
    (att & to_bit) != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    #[test]
    fn pseudo_legal_exacta_todos_u16() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            let mut list = MoveList::new();
            gen_all(&b.state, &mut list);
            for raw in 0u16..=u16::MAX {
                let m = Move(raw);
                let expected = raw != 0 && list.as_slice().contains(&m);
                assert_eq!(is_pseudo_legal(&b.state, m), expected, "mismatch raw={} ({}) on {}", raw, m.to_uci(), fen);
            }
        }
    }
}

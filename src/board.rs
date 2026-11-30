//! Tablero: bitboards + mailbox, zobrist incremental, copy-make.
use crate::attacks::*;
use crate::movegen::Move;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NO_PIECE: usize = 6;
pub const NO_SQ: u8 = 64;
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

pub struct Zobrist {
    pub piece: [[[u64; 64]; 6]; 2],
    pub castle: [u64; 16],
    pub ep: [u64; 8],
    pub side: u64,
}

const fn splitmix(s: u64) -> (u64, u64) {
    let s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (s, z ^ (z >> 31))
}

const fn build_zobrist() -> Zobrist {
    let mut z = Zobrist { piece: [[[0; 64]; 6]; 2], castle: [0; 16], ep: [0; 8], side: 0 };
    let mut s = 0x1234_5678_9ABC_DEF1u64;
    let mut c = 0;
    while c < 2 {
        let mut p = 0;
        while p < 6 {
            let mut q = 0;
            while q < 64 {
                let r = splitmix(s);
                s = r.0;
                z.piece[c][p][q] = r.1;
                q += 1;
            }
            p += 1;
        }
        c += 1;
    }
    let mut i = 0;
    while i < 16 {
        let r = splitmix(s);
        s = r.0;
        z.castle[i] = r.1;
        i += 1;
    }
    i = 0;
    while i < 8 {
        let r = splitmix(s);
        s = r.0;
        z.ep[i] = r.1;
        i += 1;
    }
    z.side = splitmix(s).1;
    z
}

pub static ZOB: Zobrist = build_zobrist();

/// Máscara de derechos de enroque que sobreviven si se toca la casilla.
const fn build_castle_mask() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !2; // a1
    m[7] = 15 & !1; // h1
    m[4] = 15 & !3; // e1
    m[56] = 15 & !8; // a8
    m[63] = 15 & !4; // h8
    m[60] = 15 & !12; // e8
    m
}
static CASTLE_MASK: [u8; 64] = build_castle_mask();

use std::ops::{Deref, DerefMut};

#[derive(Clone, Copy)]
pub struct BoardState {
    pub pieces: [[u64; 6]; 2],
    pub occ: [u64; 2],
    pub side: usize,
    /// 1=K, 2=Q, 4=k, 8=q
    pub castling: u8,
    /// casilla de al paso; 64 = no hay
    pub ep: u8,
    pub halfmove: u16,
    pub hash: u64,
    /// tipo de pieza por casilla (0..5), 6 = vacía
    pub mailbox: [u8; 64],
    pub fullmove: u16,
    /// zobrist solo de peones (ambos colores)
    pub pawn_hash: u64,
    /// zobrist de piezas no-peón por color
    pub non_pawn_hash: [u64; 2],
}

#[derive(Clone, Copy)]
pub struct Board {
    pub state: BoardState,
    /// acumulador de la red (perspectiva blanca, negra); lo mantienen put/remove
    pub acc: [[i16; crate::nnue::H]; 2],
}

impl Deref for Board {
    type Target = BoardState;
    #[inline(always)]
    fn deref(&self) -> &BoardState {
        &self.state
    }
}

impl DerefMut for Board {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut BoardState {
        &mut self.state
    }
}

impl BoardState {
    pub fn empty() -> BoardState {
        BoardState {
            pieces: [[0; 6]; 2],
            occ: [0; 2],
            side: WHITE,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
            hash: 0,
            mailbox: [NO_PIECE as u8; 64],
            fullmove: 1,
            pawn_hash: 0,
            non_pawn_hash: [0; 2],
        }
    }

    #[inline(always)]
    fn put_raw(&mut self, c: usize, p: usize, sq: usize) {
        let b = 1u64 << sq;
        self.pieces[c][p] |= b;
        self.occ[c] |= b;
        self.mailbox[sq] = p as u8;
        let k = ZOB.piece[c][p][sq];
        self.hash ^= k;
        if p == PAWN {
            self.pawn_hash ^= k;
        } else {
            self.non_pawn_hash[c] ^= k;
        }
    }

    #[inline(always)]
    fn remove_raw(&mut self, c: usize, p: usize, sq: usize) {
        let b = 1u64 << sq;
        self.pieces[c][p] ^= b;
        self.occ[c] ^= b;
        self.mailbox[sq] = NO_PIECE as u8;
        let k = ZOB.piece[c][p][sq];
        self.hash ^= k;
        if p == PAWN {
            self.pawn_hash ^= k;
        } else {
            self.non_pawn_hash[c] ^= k;
        }
    }

    #[inline(always)]
    pub fn all_occ(&self) -> u64 {
        self.occ[0] | self.occ[1]
    }
    /// Tipo de pieza en la casilla (6 = vacía).
    #[inline(always)]
    pub fn piece_on(&self, sq: usize) -> usize {
        self.mailbox[sq & 63] as usize
    }
    /// Color de la pieza en la casilla (2 = vacía).
    #[inline(always)]
    pub fn color_on(&self, sq: usize) -> usize {
        let b = 1u64 << sq;
        if self.occ[0] & b != 0 {
            0
        } else if self.occ[1] & b != 0 {
            1
        } else {
            2
        }
    }
    #[inline(always)]
    pub fn king_sq(&self, c: usize) -> usize {
        (self.pieces[c][KING].trailing_zeros() as usize) & 63
    }

    /// ¿La casilla `sq` está atacada por alguna pieza del color `by`?
    #[inline]
    pub fn is_attacked(&self, sq: usize, by: usize) -> bool {
        let p = &self.pieces[by];
        if pawn_attacks(by ^ 1, sq) & p[PAWN] != 0 {
            return true;
        }
        if knight_attacks(sq) & p[KNIGHT] != 0 {
            return true;
        }
        if king_attacks(sq) & p[KING] != 0 {
            return true;
        }
        let occ = self.all_occ();
        if bishop_attacks(sq, occ) & (p[BISHOP] | p[QUEEN]) != 0 {
            return true;
        }
        rook_attacks(sq, occ) & (p[ROOK] | p[QUEEN]) != 0
    }

    /// Todas las piezas (de ambos colores) que atacan `sq` con la ocupación `occ`.
    #[inline]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        let w = &self.pieces[0];
        let b = &self.pieces[1];
        (pawn_attacks(BLACK, sq) & w[PAWN])
            | (pawn_attacks(WHITE, sq) & b[PAWN])
            | (knight_attacks(sq) & (w[KNIGHT] | b[KNIGHT]))
            | (king_attacks(sq) & (w[KING] | b[KING]))
            | (bishop_attacks(sq, occ) & (w[BISHOP] | b[BISHOP] | w[QUEEN] | b[QUEEN]))
            | (rook_attacks(sq, occ) & (w[ROOK] | b[ROOK] | w[QUEEN] | b[QUEEN]))
    }

    /// Piezas rivales que dan jaque al rey del que mueve.
    #[inline]
    pub fn checkers(&self) -> u64 {
        self.attackers_to(self.king_sq(self.side), self.all_occ()) & self.occ[self.side ^ 1]
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.is_attacked(self.king_sq(self.side), self.side ^ 1)
    }

    /// ¿Tiene `c` alguna pieza que no sea peón ni rey? (para null move)
    #[inline]
    pub fn has_non_pawn(&self, c: usize) -> bool {
        self.occ[c] & !(self.pieces[c][PAWN] | self.pieces[c][KING]) != 0
    }

    /// Aplica la jugada sin actualizar el acumulador NNUE (para perft / gen_legal).
    #[inline]
    pub fn make_move_only(&mut self, m: Move) -> bool {
        let us = self.side;
        let them = us ^ 1;
        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        let piece = self.mailbox[from] as usize;
        debug_assert!(piece < 6);

        if self.ep != NO_SQ {
            self.hash ^= ZOB.ep[(self.ep & 7) as usize];
            self.ep = NO_SQ;
        }
        self.halfmove += 1;

        if flag & 4 != 0 {
            let cap_sq = if flag == 5 { to ^ 8 } else { to };
            let captured = self.mailbox[cap_sq] as usize;
            debug_assert!(captured < 5);
            self.remove_raw(them, captured, cap_sq);
            self.halfmove = 0;
        }

        self.remove_raw(us, piece, from);
        if flag & 8 != 0 {
            self.put_raw(us, ((flag & 3) + 1) as usize, to);
        } else {
            self.put_raw(us, piece, to);
        }

        if piece == PAWN {
            self.halfmove = 0;
            if flag == 1 {
                let ep_sq = (from + to) / 2;
                if pawn_attacks(us, ep_sq) & self.pieces[them][PAWN] != 0 {
                    self.ep = ep_sq as u8;
                    self.hash ^= ZOB.ep[ep_sq & 7];
                }
            }
        } else if flag == 2 {
            self.remove_raw(us, ROOK, to + 1);
            self.put_raw(us, ROOK, to - 1);
        } else if flag == 3 {
            self.remove_raw(us, ROOK, to - 2);
            self.put_raw(us, ROOK, to + 1);
        }

        let nc = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if nc != self.castling {
            self.hash ^= ZOB.castle[self.castling as usize] ^ ZOB.castle[nc as usize];
            self.castling = nc;
        }

        self.side = them;
        self.hash ^= ZOB.side;
        if us == BLACK {
            self.fullmove += 1;
        }
        !self.is_attacked(self.king_sq(us), them)
    }

    /// Aplica la jugada y registra el delta NNUE sin aplicarlo todavía (para evaluación perezosa).
    #[inline]
    pub fn make_move_delta(&mut self, m: Move, d: &mut crate::nnue::Delta) -> bool {
        let us = self.side;
        let them = us ^ 1;
        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        let piece = self.mailbox[from] as usize;
        debug_assert!(piece < 6);
        *d = crate::nnue::Delta::new();

        if self.ep != NO_SQ {
            self.hash ^= ZOB.ep[(self.ep & 7) as usize];
            self.ep = NO_SQ;
        }
        self.halfmove += 1;

        if flag & 4 != 0 {
            let cap_sq = if flag == 5 { to ^ 8 } else { to };
            let captured = self.mailbox[cap_sq] as usize;
            debug_assert!(captured < 5);
            self.remove_raw(them, captured, cap_sq);
            d.sub(them, captured, cap_sq);
            self.halfmove = 0;
        }

        self.remove_raw(us, piece, from);
        d.sub(us, piece, from);
        if flag & 8 != 0 {
            let pp = ((flag & 3) + 1) as usize;
            self.put_raw(us, pp, to);
            d.add(us, pp, to);
        } else {
            self.put_raw(us, piece, to);
            d.add(us, piece, to);
        }

        if piece == PAWN {
            self.halfmove = 0;
            if flag == 1 {
                let ep_sq = (from + to) / 2;
                if pawn_attacks(us, ep_sq) & self.pieces[them][PAWN] != 0 {
                    self.ep = ep_sq as u8;
                    self.hash ^= ZOB.ep[ep_sq & 7];
                }
            }
        } else if flag == 2 {
            self.remove_raw(us, ROOK, to + 1);
            self.put_raw(us, ROOK, to - 1);
            d.sub(us, ROOK, to + 1);
            d.add(us, ROOK, to - 1);
        } else if flag == 3 {
            self.remove_raw(us, ROOK, to - 2);
            self.put_raw(us, ROOK, to + 1);
            d.sub(us, ROOK, to - 2);
            d.add(us, ROOK, to + 1);
        }

        let nc = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if nc != self.castling {
            self.hash ^= ZOB.castle[self.castling as usize] ^ ZOB.castle[nc as usize];
            self.castling = nc;
        }

        self.side = them;
        self.hash ^= ZOB.side;
        if us == BLACK {
            self.fullmove += 1;
        }
        !self.is_attacked(self.king_sq(us), them)
    }

    /// Jugada nula (pasar el turno). No llamar estando en jaque.
    #[inline]
    pub fn make_null(&mut self) {
        if self.ep != NO_SQ {
            self.hash ^= ZOB.ep[(self.ep & 7) as usize];
            self.ep = NO_SQ;
        }
        self.halfmove += 1;
        self.side ^= 1;
        self.hash ^= ZOB.side;
    }

    /// Recalcula los hashes desde cero (para comprobaciones).
    pub fn compute_hashes(&self) -> (u64, u64, [u64; 2]) {
        let mut h = 0u64;
        let mut ph = 0u64;
        let mut nph = [0u64; 2];
        for c in 0..2 {
            for p in 0..6 {
                let mut bb = self.pieces[c][p];
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let k = ZOB.piece[c][p][sq];
                    h ^= k;
                    if p == PAWN {
                        ph ^= k;
                    } else {
                        nph[c] ^= k;
                    }
                }
            }
        }
        h ^= ZOB.castle[self.castling as usize];
        if self.ep != NO_SQ {
            h ^= ZOB.ep[(self.ep & 7) as usize];
        }
        if self.side == BLACK {
            h ^= ZOB.side;
        }
        (h, ph, nph)
    }

    pub fn compute_hash(&self) -> (u64, u64) {
        let (h, ph, _) = self.compute_hashes();
        (h, ph)
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let sq = rank * 8 + file;
                let p = self.mailbox[sq] as usize;
                if p == NO_PIECE {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    s.push_str(&empty.to_string());
                    empty = 0;
                }
                let ch = b"pnbrqk"[p] as char;
                s.push(if self.color_on(sq) == WHITE { ch.to_ascii_uppercase() } else { ch });
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.side == WHITE { 'w' } else { 'b' });
        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            for (bit, ch) in [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] {
                if self.castling & bit != 0 {
                    s.push(ch);
                }
            }
        }
        s.push(' ');
        if self.ep == NO_SQ {
            s.push('-');
        } else {
            s.push((b'a' + (self.ep & 7)) as char);
            s.push((b'1' + (self.ep >> 3)) as char);
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }
}

impl Board {
    pub fn empty() -> Board {
        Board { state: BoardState::empty(), acc: crate::nnue::bias() }
    }

    pub fn startpos() -> Board {
        Board::from_fen(START_FEN).unwrap()
    }

    /// Coloca una pieza (el acumulador NNUE se refresca al final de from_fen).
    #[inline(always)]
    fn put(&mut self, c: usize, p: usize, sq: usize) {
        self.state.put_raw(c, p, sq);
    }

    /// Aplica la jugada (pseudo-legal). Devuelve false si deja al propio rey en jaque
    /// (en ese caso el tablero queda modificado: usar siempre sobre una copia).
    #[inline]
    pub fn make_move(&mut self, m: Move) -> bool {
        if crate::nnue::enabled() {
            let prev_kh = [
                crate::nnue::king_bucket_hm(&self.state, 0),
                crate::nnue::king_bucket_hm(&self.state, 1),
            ];
            let mut d = crate::nnue::Delta::new();
            let ok = self.state.make_move_delta(m, &mut d);
            if ok {
                for persp in 0..2 {
                    let kh = crate::nnue::king_bucket_hm(&self.state, persp);
                    if kh == prev_kh[persp] {
                        let kb = (kh >> 1) as usize;
                        let hm_xor = ((kh & 1) as usize) * 7;
                        d.apply_persp(&mut self.acc[persp], persp, kb, hm_xor);
                    } else {
                        self.acc[persp] = crate::nnue::refresh_persp(&self.state, persp);
                    }
                }
            }
            ok
        } else {
            self.state.make_move_only(m)
        }
    }

    pub fn from_fen(fen: &str) -> Option<Board> {
        crate::attacks::init();
        let mut b = Board::empty();
        let mut parts = fen.split_whitespace();
        let placement = parts.next()?;
        let mut rank: i32 = 7;
        let mut file: i32 = 0;
        for ch in placement.chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += ch as i32 - '0' as i32,
                _ => {
                    let c = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    let p = match ch.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => return None,
                    };
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return None;
                    }
                    let sq = (rank * 8 + file) as usize;
                    if b.mailbox[sq] != NO_PIECE as u8 {
                        return None;
                    }
                    b.put(c, p, sq);
                    file += 1;
                }
            }
        }
        if b.pieces[0][KING].count_ones() != 1 || b.pieces[1][KING].count_ones() != 1 {
            return None;
        }
        b.side = match parts.next().unwrap_or("w") {
            "w" => WHITE,
            "b" => BLACK,
            _ => return None,
        };
        let cast = parts.next().unwrap_or("-");
        for ch in cast.chars() {
            match ch {
                'K' => b.castling |= 1,
                'Q' => b.castling |= 2,
                'k' => b.castling |= 4,
                'q' => b.castling |= 8,
                _ => {}
            }
        }
        // quitar derechos imposibles
        let wk = b.pieces[0][KING] & (1 << 4) != 0;
        let bk = b.pieces[1][KING] & (1 << 60) != 0;
        if !(wk && b.pieces[0][ROOK] & (1 << 7) != 0) {
            b.castling &= !1;
        }
        if !(wk && b.pieces[0][ROOK] & 1 != 0) {
            b.castling &= !2;
        }
        if !(bk && b.pieces[1][ROOK] & (1 << 63) != 0) {
            b.castling &= !4;
        }
        if !(bk && b.pieces[1][ROOK] & (1 << 56) != 0) {
            b.castling &= !8;
        }
        let eps = parts.next().unwrap_or("-");
        if eps.len() == 2 {
            let bytes = eps.as_bytes();
            let f = bytes[0] as i32 - 'a' as i32;
            let r = bytes[1] as i32 - '1' as i32;
            if (0..8).contains(&f) && (r == 2 || r == 5) {
                let sq = (r * 8 + f) as usize;
                let us = b.side;
                let them = us ^ 1;
                // peón rival que acaba de avanzar dos, y peón nuestro que pueda capturar
                let pawn_sq = if us == WHITE { sq - 8 } else { sq + 8 };
                let ok_rank = (us == WHITE && r == 5) || (us == BLACK && r == 2);
                if ok_rank
                    && b.pieces[them][PAWN] & (1u64 << pawn_sq) != 0
                    && b.mailbox[sq] == NO_PIECE as u8
                    && pawn_attacks(them, sq) & b.pieces[us][PAWN] != 0
                {
                    b.ep = sq as u8;
                }
            }
        }
        b.halfmove = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmove = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
        let (h, ph, nph) = b.compute_hashes();
        b.hash = h;
        b.pawn_hash = ph;
        b.non_pawn_hash = nph;
        // el que NO mueve no puede estar en jaque
        if b.is_attacked(b.king_sq(b.side ^ 1), b.side) {
            return None;
        }
        if crate::nnue::enabled() {
            b.acc = crate::nnue::refresh_state(&b.state);
        }
        Some(b)
    }
}

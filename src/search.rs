//! Búsqueda de Legion: profundización iterativa, PVS, aspiración, quiescencia con SEE,
//! null move, LMR, podas, killers/history/countermove/continuation, extensiones
//! (jaque y singular), repetición y regla de 50 correctas, gestión de tiempo segura.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::io::{self, Write};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks, FILE_A, FILE_H};
use crate::board::{Board, BoardState};
use crate::endgame::insufficient_material;
use crate::movegen::{gen_all, gen_legal, gen_noisy, gen_quiet, is_pseudo_legal, Move, MoveList};
use crate::nnue::{self, Delta};
use crate::timeman::{Limits, TimeManager, DEFAULT_OVERHEAD_MS};
use crate::tt::{BOUND_EXACT, BOUND_LOWER, BOUND_UPPER, MATE, MATE_BOUND, TT};

pub const MAX_PLY: usize = 128;
pub(crate) const MAX_THREADS: usize = 64;
pub(crate) const SEARCH_STACK: usize = 64 * 1024 * 1024;
const INF: i32 = 32500;
const NONE_EVAL: i32 = -32000;

const SEE_VAL: [i32; 7] = [100, 320, 330, 500, 950, 20000, 0];

const TT_SCORE: i32 = 1 << 30;
const GOOD_CAPTURE: i32 = 8_000_000;
const KILLER1: i32 = 900_000;
const KILLER2: i32 = 800_000;
const COUNTER: i32 = 700_000;
const BAD_CAPTURE: i32 = -8_000_000;

const HIST_MAX: i32 = 16384;
const PROBCUT: bool = false;
const NODE_TM: bool = true;
const CORR_SIZE: usize = 16384;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = 64 * CORR_GRAIN;

#[derive(Clone, Copy)]
struct Ss {
    eval: i32,
    raw: i32,
    mv: u16,
    cont: usize,
    threat_bits: u8,
    killers: [u16; 2],
    excluded: u16,
    in_check: bool,
    cutoffs: u32,
    red: i32,
    double_exts: u8,
}

impl Default for Ss {
    fn default() -> Self {
        Ss {
            eval: NONE_EVAL,
            raw: NONE_EVAL,
            mv: 0,
            cont: 768,
            threat_bits: 0,
            killers: [0; 2],
            excluded: 0,
            in_check: false,
            cutoffs: 0,
            red: 0,
            double_exts: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct AccSlot {
    acc: [[i16; nnue::H]; 2],
    delta: Delta,
    valid: [bool; 2],
    kb_hm: [u8; 2],
}

impl Default for AccSlot {
    fn default() -> Self {
        AccSlot { acc: [[0; nnue::H]; 2], delta: Delta::new(), valid: [false; 2], kb_hm: [0; 2] }
    }
}

struct RootLine {
    score: i32,
    seldepth: usize,
    pv: [u16; MAX_PLY + 2],
    len: usize,
}

pub(crate) enum SearchMode {
    Turn,
    Infinite,
    Ponder,
}

pub(crate) struct SearchControl {
    stop: AtomicBool,
    mode: SearchMode,
    start: Instant,
    turn_start: OnceLock<Instant>,
}

impl SearchControl {
    pub(crate) fn new(mode: SearchMode) -> Self {
        let start = Instant::now();
        let turn_start = match mode {
            SearchMode::Turn => OnceLock::from(start),
            _ => OnceLock::new(),
        };
        Self { stop: AtomicBool::new(false), mode, start, turn_start }
    }

    pub(crate) fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    pub(crate) fn ponderhit(&self) {
        if matches!(self.mode, SearchMode::Ponder) {
            self.turn_start.get_or_init(Instant::now);
        }
    }

    pub(crate) fn wait_for_bestmove(&self) {
        while !self.stop.load(Ordering::Relaxed) && self.turn_start.get().is_none() {
            std::thread::park();
        }
    }

    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}

#[derive(Default)]
struct SearchGroup {
    done: AtomicBool,
    nodes: AtomicU64,
}

struct SearchRun<'a> {
    stop: &'a AtomicBool,
    group: Option<&'a SearchGroup>,
    control: &'a SearchControl,
    timer: TimeManager,
    node_check_mask: u64,
}

impl SearchRun<'_> {
    fn node_check_mask(limits: &Limits, threads: usize) -> u64 {
        let budget = limits.nodes.unwrap_or(u64::MAX);
        (budget / (threads as u64 * 16)).clamp(1, 1024).next_power_of_two() - 1
    }

    #[inline]
    fn cancelled(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self.group.is_some_and(|group| group.done.load(Ordering::Relaxed))
    }

    fn active_timer(&self) -> Option<TimeManager> {
        if self.timer.unlimited {
            return None;
        }
        let start = *self.control.turn_start.get()?;
        Some(TimeManager { start, ..self.timer.clone() })
    }
}

pub struct Searcher {
    pub tt: Arc<TT>,
    pub nodes: u64,
    pub draw_bias: i32,
    pub qs_evasiones: usize,
    pub move_overhead: u64,
    pub verbose: bool,
    pub multipv: usize,
    pub show_wdl: bool,

    /// quiet history indexado por [bando][from_amenazado][to_amenazado][from][to] (32768)
    history: Vec<i16>,
    cont_hist: Vec<[i16; 768]>, // [769][768] (fila 768 = basura para "sin jugada previa")
    counter: Box<[[u16; 64]; 12]>,
    cap_hist: Box<[[[i16; 6]; 64]; 12]>,
    /// corrección de la eval estática por estructura de peones [bando][pawn_hash]
    corr: Vec<[i32; 2]>,
    /// corrección por piezas no-peón (blancas/negras) [color_piezas][hash][bando]
    corr_np: Vec<[[i32; 2]; 2]>,
    /// corrección por jugada previa (1-ply continuation) [cont][bando]
    corr_1ply: Vec<[i32; 2]>,
    /// corrección por secuencia de 2 jugadas previas (2-ply continuation) [hash][bando]
    corr_cont: Vec<[i32; 2]>,
    ss: Vec<Ss>,
    acc_stack: Vec<AccSlot>,
    finny: Box<nnue::FinnyTable>,
    pv: Vec<[u16; MAX_PLY + 2]>,
    pv_len: [usize; MAX_PLY + 2],
    hist: Vec<u64>,
    lmr: [[i32; 64]; 64],

    published_nodes: u64,
    stopped: bool,
    node_limit: u64,
    seldepth: usize,
    root_depth: i32,
    nmp_min_ply: usize,
    root_score: i32,
    root_excluded: Vec<u16>,
    /// nodos gastados en cada jugada de la raíz durante la iteración actual
    root_nodes: Vec<(u16, u64)>,
}

#[inline]
fn bit(sq: usize) -> u64 {
    1u64 << sq
}

#[inline]
fn has_non_pawn(b: &BoardState, side: usize) -> bool {
    (b.pieces[side][1] | b.pieces[side][2] | b.pieces[side][3] | b.pieces[side][4]) != 0
}

/// SEE: ¿la jugada gana al menos `thr` centipeones en el intercambio estático?
pub fn see_ge(b: &BoardState, m: Move, thr: i32) -> bool {
    if m.is_castle() {
        return thr <= 0;
    }
    let from = m.from();
    let to = m.to();
    let mut attacker = b.piece_on(from);
    let mut bal = if m.is_ep() { SEE_VAL[0] } else { SEE_VAL[b.piece_on(to).min(6)] } - thr;
    if m.is_promo() {
        let pp = m.promo_piece();
        bal += SEE_VAL[pp] - SEE_VAL[0];
        attacker = pp;
    }
    if bal < 0 {
        return false;
    }
    bal -= SEE_VAL[attacker.min(6)];
    if bal >= 0 {
        return true;
    }
    let mut occ = (b.all_occ() ^ bit(from)) | bit(to);
    if m.is_ep() {
        let cap_sq = if b.side == 0 { to - 8 } else { to + 8 };
        occ &= !bit(cap_sq);
    }
    let mut stm = b.side ^ 1;
    let bq = b.pieces[0][2] | b.pieces[1][2] | b.pieces[0][4] | b.pieces[1][4];
    let rq = b.pieces[0][3] | b.pieces[1][3] | b.pieces[0][4] | b.pieces[1][4];
    let ba = bishop_attacks(to, occ);
    let ra = rook_attacks(to, occ);
    let w = &b.pieces[0];
    let blk = &b.pieces[1];
    let mut attackers = ((crate::attacks::pawn_attacks(1, to) & w[0])
        | (crate::attacks::pawn_attacks(0, to) & blk[0])
        | (crate::attacks::knight_attacks(to) & (w[1] | blk[1]))
        | (crate::attacks::king_attacks(to) & (w[5] | blk[5]))
        | (ba & bq)
        | (ra & rq))
        & occ;
    if (attackers & b.occ[stm]) == 0 {
        return true;
    }
    loop {
        attackers &= occ;
        let mine = attackers & b.occ[stm];
        if mine == 0 {
            break;
        }
        let mut pt = 0;
        while pt < 5 && (mine & b.pieces[stm][pt]) == 0 {
            pt += 1;
        }
        let sub = mine & b.pieces[stm][pt];
        occ ^= sub & sub.wrapping_neg();
        if pt == 0 || pt == 2 || pt == 4 {
            attackers |= bishop_attacks(to, occ) & bq;
        }
        if pt == 3 || pt == 4 {
            attackers |= rook_attacks(to, occ) & rq;
        }
        stm ^= 1;
        bal = -bal - 1 - SEE_VAL[pt];
        if bal >= 0 {
            if pt == 5 && (attackers & occ & b.occ[stm]) != 0 {
                stm ^= 1;
            }
            break;
        }
    }
    stm != b.side
}

#[derive(Clone, Copy)]
struct Threats {
    pawn: u64,
    minor: u64,
    rook: u64,
    all: u64,
}

impl Threats {
    const EMPTY: Threats = Threats { pawn: 0, minor: 0, rook: 0, all: 0 };

    #[inline]
    fn compute(b: &BoardState) -> Self {
        let them = b.side ^ 1;
        let p = &b.pieces[them];
        let occ = b.all_occ();
        let pawns = p[0];
        let pawn = if them == 0 {
            ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
        } else {
            ((pawns & !FILE_H) >> 7) | ((pawns & !FILE_A) >> 9)
        };
        let mut minor = pawn;
        let mut bb = p[1];
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            minor |= knight_attacks(sq);
        }
        let mut bb = p[2];
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            minor |= bishop_attacks(sq, occ);
        }
        let mut rook = minor;
        let mut bb = p[3];
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            rook |= rook_attacks(sq, occ);
        }
        let mut all = rook | king_attacks(b.king_sq(them));
        let mut bb = p[4];
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            all |= queen_attacks(sq, occ);
        }
        Threats { pawn, minor, rook, all }
    }
}

#[inline]
fn direct_check_sq(b: &BoardState) -> [u64; 5] {
    let ek = b.king_sq(b.side ^ 1);
    let occ = b.all_occ();
    let d = bishop_attacks(ek, occ);
    let r = rook_attacks(ek, occ);
    [pawn_attacks(b.side ^ 1, ek), knight_attacks(ek), d, r, d | r]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MoveStage {
    TtMove,
    GenNoisy,
    GoodNoisy,
    Killer1,
    Killer2,
    Counter,
    GenQuiet,
    Quiet,
    BadNoisy,
    Done,
}

struct MovePicker {
    stage: MoveStage,
    ply: usize,
    tt_move: u16,
    excluded: u16,
    tried_k1: u16,
    tried_k2: u16,
    tried_cm: u16,
    prev1: usize,
    prev2: usize,
    prev4: usize,
    list: MoveList,
    scores: [i32; 256],
    hists: [i32; 256],
    idx: usize,
    bad_moves: [Move; 64],
    bad_scores: [i32; 64],
    bad_len: usize,
    bad_idx: usize,
    threats: Threats,
    has_threats: bool,
    check_sq: [u64; 5],
    has_checks: bool,
}

impl MovePicker {
    #[inline]
    fn new(s: &Searcher, ply: usize, tt_move: u16, excluded: u16) -> Self {
        let prev1 = if ply >= 1 { s.ss[ply - 1].cont } else { 768 };
        let prev2 = if ply >= 2 { s.ss[ply - 2].cont } else { 768 };
        let prev4 = if ply >= 4 { s.ss[ply - 4].cont } else { 768 };
        MovePicker {
            stage: if tt_move != 0 { MoveStage::TtMove } else { MoveStage::GenNoisy },
            ply,
            tt_move,
            excluded,
            tried_k1: 0,
            tried_k2: 0,
            tried_cm: 0,
            prev1,
            prev2,
            prev4,
            list: MoveList::new(),
            scores: [0; 256],
            hists: [0; 256],
            idx: 0,
            bad_moves: [Move::NULL; 64],
            bad_scores: [0; 64],
            bad_len: 0,
            bad_idx: 0,
            threats: Threats::EMPTY,
            has_threats: false,
            check_sq: [0; 5],
            has_checks: false,
        }
    }

    #[inline]
    fn ensure_threats(&mut self, b: &BoardState) {
        if !self.has_threats {
            self.threats = Threats::compute(b);
            self.has_threats = true;
        }
    }

    #[inline]
    fn ensure_checks(&mut self, b: &BoardState) {
        if !self.has_checks {
            self.check_sq = direct_check_sq(b);
            self.has_checks = true;
        }
    }

    #[inline]
    fn is_direct_check(&mut self, b: &BoardState, m: Move) -> bool {
        self.ensure_checks(b);
        let pc = b.piece_on(m.from());
        pc < 5 && (self.check_sq[pc] & bit(m.to())) != 0
    }

    #[inline]
    fn move_threat_bits(&mut self, b: &BoardState, m: Move) -> u8 {
        if !m.is_quiet() {
            return 0;
        }
        if self.has_threats {
            let ft = ((self.threats.all >> m.from()) & 1) as u8;
            let tt = ((self.threats.all >> m.to()) & 1) as u8;
            (ft << 1) | tt
        } else {
            let them = b.side ^ 1;
            let ft = b.is_attacked(m.from(), them) as u8;
            let tt = b.is_attacked(m.to(), them) as u8;
            (ft << 1) | tt
        }
    }

    fn next(&mut self, s: &Searcher, b: &BoardState, skip_quiets: bool) -> Option<(Move, i32, i32)> {
        loop {
            match self.stage {
                MoveStage::TtMove => {
                    self.stage = MoveStage::GenNoisy;
                    let m = Move(self.tt_move);
                    if self.tt_move != 0 && self.tt_move != self.excluded && is_pseudo_legal(b, m) {
                        return Some((m, TT_SCORE, 0));
                    }
                    self.tt_move = 0;
                }
                MoveStage::GenNoisy => {
                    self.list.len = 0;
                    gen_noisy(b, &mut self.list);
                    for (i, &m) in self.list.as_slice().iter().enumerate() {
                        self.scores[i] = s.noisy_raw_score(b, m);
                    }
                    self.idx = 0;
                    self.stage = MoveStage::GoodNoisy;
                }
                MoveStage::GoodNoisy => {
                    while self.idx < self.list.len {
                        let (m, raw_sc) = Searcher::pick(&mut self.list, &mut self.scores, self.idx);
                        self.idx += 1;
                        if m.0 == self.tt_move || m.0 == self.excluded {
                            continue;
                        }
                        if !Searcher::is_good_noisy(b, m) {
                            if self.bad_len < 64 {
                                self.bad_moves[self.bad_len] = m;
                                self.bad_scores[self.bad_len] = BAD_CAPTURE + raw_sc;
                                self.bad_len += 1;
                            }
                            continue;
                        }
                        return Some((m, GOOD_CAPTURE + raw_sc, 0));
                    }
                    self.stage = MoveStage::Killer1;
                }
                MoveStage::Killer1 => {
                    if skip_quiets {
                        self.stage = MoveStage::BadNoisy;
                        continue;
                    }
                    self.stage = MoveStage::Killer2;
                    let k1 = s.ss[self.ply].killers[0];
                    let m = Move(k1);
                    if k1 != 0 && k1 != self.tt_move && k1 != self.excluded && m.is_quiet() && is_pseudo_legal(b, m) {
                        self.tried_k1 = k1;
                        return Some((m, KILLER1, 0));
                    }
                }
                MoveStage::Killer2 => {
                    if skip_quiets {
                        self.stage = MoveStage::BadNoisy;
                        continue;
                    }
                    self.stage = MoveStage::Counter;
                    let k2 = s.ss[self.ply].killers[1];
                    let m = Move(k2);
                    if k2 != 0
                        && k2 != self.tt_move
                        && k2 != self.tried_k1
                        && k2 != self.excluded
                        && m.is_quiet()
                        && is_pseudo_legal(b, m)
                    {
                        self.tried_k2 = k2;
                        return Some((m, KILLER2, 0));
                    }
                }
                MoveStage::Counter => {
                    if skip_quiets {
                        self.stage = MoveStage::BadNoisy;
                        continue;
                    }
                    self.stage = MoveStage::GenQuiet;
                    let cm = if self.prev1 < 768 { s.counter[self.prev1 / 64][self.prev1 % 64] } else { 0 };
                    let m = Move(cm);
                    if cm != 0
                        && cm != self.tt_move
                        && cm != self.tried_k1
                        && cm != self.tried_k2
                        && cm != self.excluded
                        && m.is_quiet()
                        && is_pseudo_legal(b, m)
                    {
                        self.tried_cm = cm;
                        return Some((m, COUNTER, 0));
                    }
                }
                MoveStage::GenQuiet => {
                    if skip_quiets {
                        self.stage = MoveStage::BadNoisy;
                        continue;
                    }
                    self.ensure_threats(b);
                    self.ensure_checks(b);
                    self.list.len = 0;
                    gen_quiet(b, &mut self.list);
                    let mut write = 0usize;
                    for r in 0..self.list.len {
                        let m = self.list.moves[r];
                        let raw = m.0;
                        if raw == self.tt_move
                            || raw == self.tried_k1
                            || raw == self.tried_k2
                            || raw == self.tried_cm
                            || raw == self.excluded
                        {
                            continue;
                        }
                        if !m.is_quiet() {
                            if self.bad_len < 64 {
                                self.bad_moves[self.bad_len] = m;
                                self.bad_scores[self.bad_len] = BAD_CAPTURE + s.noisy_raw_score(b, m);
                                self.bad_len += 1;
                            }
                            continue;
                        }
                        let h = s.quiet_hist(b, m, self.threats.all, self.prev1, self.prev2, self.prev4);
                        let bonus = Searcher::quiet_order_bonus(b, &self.threats, &self.check_sq, m);
                        self.list.moves[write] = m;
                        self.hists[write] = h;
                        self.scores[write] = h + bonus;
                        write += 1;
                    }
                    self.list.len = write;
                    self.idx = 0;
                    self.stage = MoveStage::Quiet;
                }
                MoveStage::Quiet => {
                    if skip_quiets {
                        self.stage = MoveStage::BadNoisy;
                        continue;
                    }
                    if self.idx < self.list.len {
                        let mut best = self.idx;
                        for j in (self.idx + 1)..self.list.len {
                            if self.scores[j] > self.scores[best] {
                                best = j;
                            }
                        }
                        self.list.moves.swap(self.idx, best);
                        self.scores.swap(self.idx, best);
                        self.hists.swap(self.idx, best);
                        let res = (self.list.moves[self.idx], self.scores[self.idx], self.hists[self.idx]);
                        self.idx += 1;
                        return Some(res);
                    }
                    self.stage = MoveStage::BadNoisy;
                }
                MoveStage::BadNoisy => {
                    if self.bad_idx < self.bad_len {
                        let mut best = self.bad_idx;
                        for j in (self.bad_idx + 1)..self.bad_len {
                            if self.bad_scores[j] > self.bad_scores[best] {
                                best = j;
                            }
                        }
                        self.bad_moves.swap(self.bad_idx, best);
                        self.bad_scores.swap(self.bad_idx, best);
                        let res = (self.bad_moves[self.bad_idx], self.bad_scores[self.bad_idx], 0);
                        self.bad_idx += 1;
                        return Some(res);
                    }
                    self.stage = MoveStage::Done;
                    return None;
                }
                MoveStage::Done => return None,
            }
        }
    }
}

#[inline(always)]
fn hist_idx(side: usize, ft: usize, tt: usize, from: usize, to: usize) -> usize {
    (side << 14) | (ft << 13) | (tt << 12) | (from << 6) | to
}

#[inline]
fn hist_update(h: &mut i16, bonus: i32) {
    let v = *h as i32;
    *h = (v + bonus - v * bonus.abs() / HIST_MAX) as i16;
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Searcher {
        Self::with_table(Arc::new(TT::new(hash_mb)))
    }

    fn with_table(tt: Arc<TT>) -> Searcher {
        let mut lmr = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                lmr[d][m] = ((0.35 + (d as f64).ln() * (m as f64).ln() / 2.35) * 1024.0) as i32;
            }
        }
        Searcher {
            tt,
            nodes: 0,
            draw_bias: 50,
            qs_evasiones: 4,
            move_overhead: DEFAULT_OVERHEAD_MS,
            verbose: true,
            multipv: 1,
            show_wdl: false,
            history: vec![0i16; 32768],
            cont_hist: vec![[0i16; 768]; 769],
            counter: Box::new([[0; 64]; 12]),
            cap_hist: Box::new([[[0; 6]; 64]; 12]),
            corr: vec![[0i32; 2]; CORR_SIZE],
            corr_np: vec![[[0i32; 2]; 2]; CORR_SIZE],
            corr_1ply: vec![[0i32; 2]; 769],
            corr_cont: vec![[0i32; 2]; CORR_SIZE],
            ss: vec![Ss::default(); MAX_PLY + 8],
            acc_stack: vec![AccSlot::default(); MAX_PLY + 8],
            finny: nnue::FinnyTable::new(),
            pv: vec![[0u16; MAX_PLY + 2]; MAX_PLY + 2],
            pv_len: [0; MAX_PLY + 2],
            hist: Vec::with_capacity(1024),
            lmr,
            published_nodes: 0,
            stopped: false,
            node_limit: u64::MAX,
            seldepth: 0,
            root_depth: 0,
            nmp_min_ply: 0,
            root_score: 0,
            root_excluded: Vec::with_capacity(32),
            root_nodes: Vec::with_capacity(256),
        }
    }

    /// Nota de la última búsqueda (relativa al que mueve). La usa el generador de datos.
    pub fn last_score(&self) -> i32 {
        self.root_score
    }

    pub fn set_hash(&mut self, mb: usize) {
        self.tt = Arc::new(TT::new(mb));
    }

    pub fn new_game(&mut self) {
        self.tt.clear();
        self.clear_history();
    }

    fn clear_history(&mut self) {
        self.history.fill(0);
        for a in self.cont_hist.iter_mut() {
            a.fill(0);
        }
        for a in self.counter.iter_mut() {
            a.fill(0);
        }
        for a in self.corr.iter_mut() {
            *a = [0; 2];
        }
        for a in self.corr_np.iter_mut() {
            *a = [[0; 2]; 2];
        }
        for a in self.corr_1ply.iter_mut() {
            *a = [0; 2];
        }
        for a in self.corr_cont.iter_mut() {
            *a = [0; 2];
        }
        for a in self.cap_hist.iter_mut() {
            for b in a.iter_mut() {
                b.fill(0);
            }
        }
    }

    // ------------------------------------------------------------------ utilidades

    #[inline]
    fn draw_score(&self, ply: usize) -> i32 {
        if ply & 1 == 0 {
            self.draw_bias
        } else {
            -self.draw_bias
        }
    }

    #[inline]
    fn publish_nodes(&mut self, run: &SearchRun<'_>) -> u64 {
        let Some(group) = run.group else { return self.nodes };
        let delta = self.nodes - self.published_nodes;
        self.published_nodes = self.nodes;
        if delta == 0 {
            group.nodes.load(Ordering::Relaxed)
        } else {
            group.nodes.fetch_add(delta, Ordering::Relaxed) + delta
        }
    }

    #[inline]
    fn check_time(&mut self, run: &SearchRun<'_>) {
        let nodes = self.publish_nodes(run);
        if run.cancelled() || nodes >= self.node_limit || run.active_timer().is_some_and(|tm| tm.hard_stop()) {
            self.stopped = true;
        }
    }

    /// Repetición: basta una repetición (dentro de la ventana de la regla de 50).
    #[inline]
    fn is_repetition(&self, b: &BoardState) -> bool {
        let n = self.hist.len();
        let lim = (b.halfmove as usize).min(n - 1);
        let h = b.hash;
        let mut i = 2;
        while i <= lim {
            if self.hist[n - 1 - i] == h {
                return true;
            }
            i += 2;
        }
        false
    }

    fn has_legal_move(b: &BoardState) -> bool {
        let mut l = MoveList::new();
        gen_all(b, &mut l);
        for &m in l.as_slice() {
            let mut nb = *b;
            if nb.make_move_only(m) {
                return true;
            }
        }
        false
    }

    /// Evaluación estática perezosa, amortiguada cuando se acerca la regla de 50.
    #[inline]
    fn static_eval_acc(&mut self, b: &BoardState, acc_idx: usize) -> i32 {
        let e = if let Some(v) = crate::endgame::kpk_eval(b).or_else(|| crate::endgame::mop_up_eval(b)) {
            v
        } else if nnue::enabled() {
            for persp in 0..2 {
                if !self.acc_stack[acc_idx].valid[persp] {
                    let target_kh = self.acc_stack[acc_idx].kb_hm[persp];
                    let mut k = acc_idx;
                    let mut needs_refresh = false;
                    while k > 0 && !self.acc_stack[k].valid[persp] {
                        if self.acc_stack[k - 1].kb_hm[persp] != target_kh {
                            needs_refresh = true;
                            break;
                        }
                        k -= 1;
                    }
                    if needs_refresh
                        || !self.acc_stack[k].valid[persp]
                        || self.acc_stack[k].kb_hm[persp] != target_kh
                    {
                        self.finny.refresh_persp(b, persp, &mut self.acc_stack[acc_idx].acc[persp]);
                        self.acc_stack[acc_idx].valid[persp] = true;
                    } else {
                        let kb = (target_kh >> 1) as usize;
                        let hm_xor = ((target_kh & 1) as usize) * 7;
                        for j in (k + 1)..=acc_idx {
                            let d = self.acc_stack[j].delta;
                            let (left, right) = self.acc_stack.split_at_mut(j);
                            d.apply_persp_from(
                                persp,
                                kb,
                                hm_xor,
                                &left[j - 1].acc[persp],
                                &mut right[0].acc[persp],
                            );
                            right[0].valid[persp] = true;
                        }
                    }
                }
            }
            debug_assert_eq!(self.acc_stack[acc_idx].acc, nnue::refresh_state(b));
            nnue::evaluate_acc_scaled(&self.acc_stack[acc_idx].acc, b)
        } else {
            crate::eval::evaluate_classical(b)
        };
        let e = e.clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
        let hm = (b.halfmove as i32).min(100);
        e * (220 - hm) / 220
    }

    /// Eval estática corregida con lo aprendido en la búsqueda para peones y no-peones.
    #[inline]
    fn corrected(&self, b: &BoardState, ply: usize, raw: i32) -> i32 {
        let mask = CORR_SIZE - 1;
        let pc = self.corr[(b.pawn_hash as usize) & mask][b.side];
        let wnp = self.corr_np[(b.non_pawn_hash[0] as usize) & mask][0][b.side];
        let bnp = self.corr_np[(b.non_pawn_hash[1] as usize) & mask][1][b.side];
        let mut c1 = 0;
        let mut c2 = 0;
        if ply >= 1 {
            let p1 = self.ss[ply - 1].cont;
            if p1 < 768 {
                c1 = self.corr_1ply[p1][b.side];
                if ply >= 2 {
                    let p2 = self.ss[ply - 2].cont;
                    if p2 < 768 {
                        let h = (p1.wrapping_mul(0x9E37_79B9) ^ p2.wrapping_mul(0x517C_C1B7)) & mask;
                        c2 = self.corr_cont[h][b.side];
                    }
                }
            }
        }
        let adj = (pc + (wnp + bnp) / 2 + (c1 + c2) / 2) / CORR_GRAIN;
        (raw + adj).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline]
    fn cont_index(b: &BoardState, m: Move) -> usize {
        (b.side * 6 + b.piece_on(m.from()).min(5)) * 64 + m.to()
    }

    #[inline]
    fn quiet_hist(&self, b: &BoardState, m: Move, threats_all: u64, prev1: usize, prev2: usize, prev4: usize) -> i32 {
        let from = m.from();
        let to = m.to();
        let ft = ((threats_all >> from) & 1) as usize;
        let tt = ((threats_all >> to) & 1) as usize;
        let ci = Self::cont_index(b, m);
        self.history[hist_idx(b.side, ft, tt, from, to)] as i32
            + self.cont_hist[prev1][ci] as i32
            + self.cont_hist[prev2][ci] as i32
            + (self.cont_hist[prev4][ci] as i32) / 2
    }

    #[inline]
    fn quiet_order_bonus(b: &BoardState, threats: &Threats, check_sq: &[u64; 5], m: Move) -> i32 {
        let from = m.from();
        let to = m.to();
        let pc = b.piece_on(from);
        let from_bit = bit(from);
        let to_bit = bit(to);
        let lesser = match pc {
            1 | 2 => threats.pawn,
            3 => threats.minor,
            4 => threats.rook,
            5 => threats.all,
            _ => 0,
        };
        let mut s = 0;
        if lesser != 0 {
            let mag = match pc {
                1 | 2 => 3000,
                3 => 5000,
                4 => 7500,
                _ => 2000,
            };
            if (lesser & from_bit) != 0 && (lesser & to_bit) == 0 {
                s += mag;
            } else if (lesser & from_bit) == 0 && (lesser & to_bit) != 0 {
                s -= mag;
            }
        } else if pc == 0 && (threats.pawn & to_bit) != 0 {
            s -= 1500;
        }
        if pc < 5 && (check_sq[pc] & to_bit) != 0 {
            s += 2000;
        }
        s
    }

    #[inline]
    fn noisy_raw_score(&self, b: &BoardState, m: Move) -> i32 {
        let victim = if m.is_ep() { 0 } else { b.piece_on(m.to()) };
        let pc = b.piece_on(m.from()).min(5);
        let mut s = if victim < 6 { SEE_VAL[victim] * 16 } else { 0 };
        if victim < 6 {
            s += self.cap_hist[b.side * 6 + pc][m.to()][victim] as i32 / 8;
        }
        if m.is_promo() {
            s += if m.promo_piece() == 4 { 12000 } else { -20000 };
        }
        s - SEE_VAL[pc] / 100
    }

    fn score_noisy_raw(&self, b: &BoardState, list: &MoveList, scores: &mut [i32; 256], tt_move: u16) {
        for (i, &m) in list.as_slice().iter().enumerate() {
            scores[i] = if m.0 == tt_move { TT_SCORE } else { self.noisy_raw_score(b, m) };
        }
    }

    fn score_evasions(&self, b: &BoardState, list: &MoveList, scores: &mut [i32; 256], tt_move: u16, ply: usize) {
        let k = self.ss[ply].killers;
        let prev1 = if ply >= 1 { self.ss[ply - 1].cont } else { 768 };
        let prev2 = if ply >= 2 { self.ss[ply - 2].cont } else { 768 };
        let cm = if prev1 < 768 { self.counter[prev1 / 64][prev1 % 64] } else { 0 };
        let them = b.side ^ 1;
        for (i, &m) in list.as_slice().iter().enumerate() {
            let raw = m.0;
            scores[i] = if raw == tt_move {
                TT_SCORE
            } else if !m.is_quiet() {
                let s = self.noisy_raw_score(b, m);
                if Self::is_good_noisy(b, m) {
                    GOOD_CAPTURE + s
                } else {
                    BAD_CAPTURE + s
                }
            } else if raw == k[0] {
                KILLER1
            } else if raw == k[1] {
                KILLER2
            } else if raw == cm {
                COUNTER
            } else {
                let ft = b.is_attacked(m.from(), them) as usize;
                let tt = b.is_attacked(m.to(), them) as usize;
                let ci = Self::cont_index(b, m);
                self.history[hist_idx(b.side, ft, tt, m.from(), m.to())] as i32
                    + self.cont_hist[prev1][ci] as i32
                    + self.cont_hist[prev2][ci] as i32
            };
        }
    }

    #[inline]
    fn is_good_noisy(b: &BoardState, m: Move) -> bool {
        if m.is_promo() && m.promo_piece() != 4 {
            return false;
        }
        let victim = if m.is_ep() { 0 } else { b.piece_on(m.to()) };
        let pc = b.piece_on(m.from()).min(5);
        let trivially_good = victim < 6 && SEE_VAL[victim] >= SEE_VAL[pc] && !m.is_promo();
        trivially_good || see_ge(b, m, -20)
    }

    #[inline]
    fn pick(list: &mut MoveList, scores: &mut [i32; 256], i: usize) -> (Move, i32) {
        let mut best = i;
        for j in (i + 1)..list.len {
            if scores[j] > scores[best] {
                best = j;
            }
        }
        list.moves.swap(i, best);
        scores.swap(i, best);
        (list.moves[i], scores[i])
    }

    #[inline]
    fn push_child(&mut self, b: &BoardState, nb: &BoardState, m: Move, ply: usize, acc_idx: usize, d: Delta, threat_bits: u8, in_check: bool) -> usize {
        let child_acc = acc_idx + 1;
        self.acc_stack[child_acc].delta = d;
        self.acc_stack[child_acc].valid = [false; 2];
        self.acc_stack[child_acc].kb_hm = [nnue::king_bucket_hm(nb, 0), nnue::king_bucket_hm(nb, 1)];
        self.ss[ply].mv = m.0;
        self.ss[ply].cont = Self::cont_index(b, m);
        self.ss[ply].threat_bits = threat_bits;
        self.ss[ply + 1].in_check = in_check;
        self.hist.push(nb.hash);
        child_acc
    }

    #[inline]
    fn update_quiet_single(&mut self, side: usize, ft: usize, tt: usize, from: usize, to: usize, ci: usize, prev1: usize, prev2: usize, prev4: usize, bonus: i32) {
        hist_update(&mut self.history[hist_idx(side, ft, tt, from, to)], bonus);
        if prev1 < 768 {
            hist_update(&mut self.cont_hist[prev1][ci], bonus);
        }
        if prev2 < 768 {
            hist_update(&mut self.cont_hist[prev2][ci], bonus);
        }
        if prev4 < 768 {
            hist_update(&mut self.cont_hist[prev4][ci], bonus / 2);
        }
    }

    fn update_quiet_stats(&mut self, b: &BoardState, ply: usize, threats_all: u64, best: Move, depth: i32, tried: &[Move]) {
        let bonus = (depth * depth * 12 + 40 * depth).min(1800);
        let prev1 = if ply >= 1 { self.ss[ply - 1].cont } else { 768 };
        let prev2 = if ply >= 2 { self.ss[ply - 2].cont } else { 768 };
        let prev4 = if ply >= 4 { self.ss[ply - 4].cont } else { 768 };
        if self.ss[ply].killers[0] != best.0 {
            self.ss[ply].killers[1] = self.ss[ply].killers[0];
            self.ss[ply].killers[0] = best.0;
        }
        if prev1 < 768 {
            self.counter[prev1 / 64][prev1 % 64] = best.0;
        }
        let side = b.side;
        for &m in tried {
            let bn = if m == best { bonus } else { -bonus };
            let from = m.from();
            let to = m.to();
            let ft = ((threats_all >> from) & 1) as usize;
            let tt = ((threats_all >> to) & 1) as usize;
            let ci = Self::cont_index(b, m);
            self.update_quiet_single(side, ft, tt, from, to, ci, prev1, prev2, prev4, bn);
        }
    }

    fn update_capture_stats(&mut self, b: &BoardState, best: Move, best_is_capture: bool, depth: i32, tried: &[Move]) {
        let bonus = (depth * depth * 12 + 40 * depth).min(1800);
        for &m in tried {
            let victim = if m.is_ep() { 0 } else { b.piece_on(m.to()) };
            if victim >= 6 {
                continue;
            }
            let pc = b.side * 6 + b.piece_on(m.from()).min(5);
            if m == best {
                if best_is_capture {
                    hist_update(&mut self.cap_hist[pc][m.to()][victim], bonus);
                }
            } else {
                hist_update(&mut self.cap_hist[pc][m.to()][victim], -bonus);
            }
        }
    }

    // ------------------------------------------------------------------ quiescencia

    fn qsearch(&mut self, b: &BoardState, mut alpha: i32, beta: i32, ply: usize, acc_idx: usize, run: &SearchRun<'_>) -> i32 {
        // La hoja no aporta PV: impedir que el padre copie una cola de otra rama.
        self.pv_len[ply] = 0;
        self.nodes += 1;
        if self.nodes & run.node_check_mask == 0 {
            self.check_time(run);
        }
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        let in_check = self.ss[ply].in_check;
        if insufficient_material(b) || self.is_repetition(b) {
            return self.draw_score(ply);
        }
        if b.halfmove >= 100 && (!in_check || Self::has_legal_move(b)) {
            return self.draw_score(ply);
        }
        if ply >= MAX_PLY - 2 {
            return if in_check { self.draw_score(ply) } else { self.static_eval_acc(b, acc_idx) };
        }
        let pv_node = beta - alpha > 1;

        let mut tt_move = 0u16;
        let mut tt_eval = NONE_EVAL;
        let mut tt_pv = pv_node;
        if let Some(p) = self.tt.probe(b.hash, ply) {
            tt_move = p.mv as u16;
            tt_eval = p.eval;
            tt_pv |= p.was_pv;
            if !pv_node
                && (p.bound == BOUND_EXACT
                    || (p.bound == BOUND_LOWER && p.score >= beta)
                    || (p.bound == BOUND_UPPER && p.score <= alpha))
            {
                return p.score;
            }
        }

        let raw_eval;
        let mut best;
        if in_check {
            raw_eval = NONE_EVAL;
            best = -INF;
        } else {
            raw_eval = if tt_eval != NONE_EVAL { tt_eval } else { self.static_eval_acc(b, acc_idx) };
            best = self.corrected(b, ply, raw_eval);
            if best >= beta {
                return best;
            }
            if best > alpha {
                alpha = best;
            }
        }
        let stand = best;
        let alpha0 = alpha;

        let mut list = MoveList::new();
        if in_check {
            gen_all(b, &mut list);
        } else {
            gen_noisy(b, &mut list);
        }
        let mut scores = [0i32; 256];
        if in_check {
            self.score_evasions(b, &list, &mut scores, tt_move, ply);
        } else {
            self.score_noisy_raw(b, &list, &mut scores, tt_move);
        }

        let mut best_move = 0u16;
        let mut legal = 0;
        let mut d = Delta::new();
        for i in 0..list.len {
            let (m, sc) = Self::pick(&mut list, &mut scores, i);
            if !in_check {
                if m.0 != tt_move && !Self::is_good_noisy(b, m) {
                    continue;
                }
                if !m.is_promo() {
                    let victim = if m.is_ep() { 0 } else { b.piece_on(m.to()).min(6) };
                    if stand + SEE_VAL[victim] + 220 <= alpha {
                        if stand + SEE_VAL[victim] + 220 > best {
                            best = stand + SEE_VAL[victim] + 220;
                        }
                        continue;
                    }
                }
            } else if legal > 0 && best > -MATE_BOUND && m.is_quiet() && sc < KILLER2 && self.qs_evasiones > 0 && legal >= self.qs_evasiones {
                // ya hay evasión que no pierde por mate: no explorar todas las quietas
                continue;
            }
            let mut nb = *b;
            if !nb.make_move_delta(m, &mut d) {
                continue;
            }
            legal += 1;
            self.tt.prefetch(nb.hash);
            let child_acc = self.push_child(b, &nb, m, ply, acc_idx, d, 0, nb.in_check());
            let score = -self.qsearch(&nb, -beta, -alpha, ply + 1, child_acc, run);
            self.hist.pop();
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = m.0;
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        if in_check && legal == 0 {
            return -MATE + ply as i32;
        }
        let bound = if best >= beta {
            BOUND_LOWER
        } else if best > alpha0 {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        self.tt.store(b.hash, best_move as u32, best, raw_eval, 0, bound, ply, tt_pv);
        best
    }

    // ------------------------------------------------------------------ búsqueda principal

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        b: &BoardState,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        acc_idx: usize,
        cutnode: bool,
        run: &SearchRun<'_>,
    ) -> i32 {
        let in_check = self.ss[ply].in_check;
        if depth <= 0 && !in_check {
            return self.qsearch(b, alpha, beta, ply, acc_idx, run);
        }
        if depth < 1 {
            depth = 1;
        }
        self.nodes += 1;
        self.pv_len[ply] = 0;
        if self.nodes & run.node_check_mask == 0 {
            self.check_time(run);
        }
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        let root = ply == 0;
        let restricted_root = root && !self.root_excluded.is_empty();
        let pv_node = beta - alpha > 1;

        if !root {
            if insufficient_material(b) || self.is_repetition(b) {
                return self.draw_score(ply);
            }
            if b.halfmove >= 100 && (!in_check || Self::has_legal_move(b)) {
                return self.draw_score(ply);
            }
            if ply >= MAX_PLY - 2 {
                return if in_check { self.draw_score(ply) } else { self.static_eval_acc(b, acc_idx) };
            }
            // poda por distancia de mate
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let excluded = self.ss[ply].excluded;
        let mut tt_move = 0u16;
        let mut tt_score = 0;
        let mut tt_depth = -1;
        let mut tt_bound = 0u8;
        let mut tt_eval = NONE_EVAL;
        let mut tt_pv = pv_node;
        if excluded == 0 {
            if let Some(p) = self.tt.probe(b.hash, ply) {
                tt_move = p.mv as u16;
                tt_score = p.score;
                tt_depth = p.depth;
                tt_bound = p.bound;
                tt_eval = p.eval;
                tt_pv |= p.was_pv;
                if !pv_node
                    && p.depth >= depth
                    && b.halfmove < 90
                    && (p.bound == BOUND_EXACT
                        || (p.bound == BOUND_LOWER && p.score >= beta)
                        || (p.bound == BOUND_UPPER && p.score <= alpha))
                {
                    if tt_move != 0 && excluded == 0 && p.score >= beta {
                        let tm = Move(tt_move);
                        if tm.is_quiet() && is_pseudo_legal(b, tm) {
                            let bn = (depth * depth * 4 + 20 * depth).min(600);
                            let them = b.side ^ 1;
                            let ft = b.is_attacked(tm.from(), them) as usize;
                            let tt_b = b.is_attacked(tm.to(), them) as usize;
                            let ci = Self::cont_index(b, tm);
                            let p1 = if ply >= 1 { self.ss[ply - 1].cont } else { 768 };
                            let p2 = if ply >= 2 { self.ss[ply - 2].cont } else { 768 };
                            let p4 = if ply >= 4 { self.ss[ply - 4].cont } else { 768 };
                            self.update_quiet_single(b.side, ft, tt_b, tm.from(), tm.to(), ci, p1, p2, p4, bn);
                        }
                    }
                    return p.score;
                }
            }
        }

        // evaluación estática
        let raw_eval;
        let mut eval;
        if in_check {
            raw_eval = NONE_EVAL;
            eval = NONE_EVAL;
            self.ss[ply].eval = NONE_EVAL;
        } else {
            raw_eval = if excluded != 0 {
                self.ss[ply].raw
            } else if tt_eval != NONE_EVAL {
                tt_eval
            } else {
                self.static_eval_acc(b, acc_idx)
            };
            let st = self.corrected(b, ply, raw_eval);
            self.ss[ply].raw = raw_eval;
            self.ss[ply].eval = st;
            eval = st;
            if tt_bound != 0
                && tt_score.abs() < MATE_BOUND
                && (tt_bound == BOUND_EXACT
                    || (tt_bound == BOUND_LOWER && tt_score > eval)
                    || (tt_bound == BOUND_UPPER && tt_score < eval))
            {
                eval = tt_score;
            }
        }
        let improving = !in_check
            && ((ply >= 2 && self.ss[ply - 2].eval != NONE_EVAL && self.ss[ply].eval > self.ss[ply - 2].eval)
                || (ply >= 4
                    && self.ss[ply - 2].eval == NONE_EVAL
                    && self.ss[ply - 4].eval != NONE_EVAL
                    && self.ss[ply].eval > self.ss[ply - 4].eval));
        let corr_diff = if !in_check { (self.ss[ply].eval - self.ss[ply].raw).abs() } else { 0 };
        if !in_check && excluded == 0 && ply >= 1 && self.ss[ply - 1].mv != 0 && self.ss[ply - 1].eval != NONE_EVAL {
            let sum_eval = self.ss[ply].eval + self.ss[ply - 1].eval;
            if !pv_node && depth >= 2 && self.ss[ply].red >= 1 && sum_eval >= 180 {
                depth -= 1;
            } else if self.ss[ply].red >= 3 && sum_eval <= -160 {
                depth += 1;
            }
        }

        self.ss[ply + 1].killers = [0; 2];
        self.ss[ply + 1].excluded = 0;
        self.ss[ply + 1].cutoffs = 0;
        self.ss[ply + 1].red = 0;

        if !pv_node && !in_check && excluded == 0 {
            // poda de futilidad inversa cuadrática
            let rfp_margin = 5 * depth * depth + 52 * depth - (50 + 4 * depth) * improving as i32 + 25 * tt_pv as i32;
            if depth <= 10 && eval < MATE_BOUND && eval - rfp_margin >= beta && beta > -MATE_BOUND {
                return (eval + beta) / 2;
            }
            // razoring cuadrático (verificado con qsearch)
            if depth <= 3 && eval + 200 + 210 * depth + 30 * depth * depth < alpha {
                let q = self.qsearch(b, alpha, alpha + 1, ply, acc_idx, run);
                if self.stopped {
                    return 0;
                }
                if q <= alpha {
                    return q;
                }
            }
            // null move
            if depth >= 3
                && eval >= beta
                && self.ss[ply].eval >= beta - 25 * depth + 150
                && ply >= self.nmp_min_ply
                && ply >= 1
                && self.ss[ply - 1].mv != 0
                && has_non_pawn(b, b.side)
                && beta > -MATE_BOUND
            {
                let r = 3 + depth / 4 + ((eval - beta) / 200).min(3);
                let mut nb = *b;
                nb.make_null();
                nb.halfmove = 0; // corta la ventana de repeticiones a través de la jugada nula
                self.ss[ply].mv = 0;
                self.ss[ply].cont = 768;
                self.ss[ply].threat_bits = 0;
                self.ss[ply + 1].in_check = false;
                self.hist.push(nb.hash);
                let mut score = -self.negamax(&nb, -beta, -beta + 1, depth - r, ply + 1, acc_idx, !cutnode, run);
                self.hist.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    if score >= MATE_BOUND {
                        score = beta;
                    }
                    if depth < 12 || self.nmp_min_ply != 0 {
                        return score;
                    }
                    // verificación contra zugzwang a profundidad alta
                    self.nmp_min_ply = ply + (3 * (depth - r) / 4) as usize;
                    let v = self.negamax(b, beta - 1, beta, depth - r, ply, acc_idx, false, run);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        return score;
                    }
                }
            }
        }

        // ProbCut: una captura buena que supera beta con margen en búsqueda reducida corta el nodo
        let pc_beta = beta + 190 - 50 * improving as i32;
        if PROBCUT
            && !pv_node
            && !in_check
            && excluded == 0
            && depth >= 5
            && beta.abs() < MATE_BOUND
            && !(tt_depth >= depth - 3 && tt_bound != 0 && tt_score < pc_beta)
        {
            let mut nl = MoveList::new();
            gen_noisy(b, &mut nl);
            let mut nsc = [0i32; 256];
            self.score_noisy_raw(b, &nl, &mut nsc, tt_move);
            let mut d_pc = Delta::new();
            for i in 0..nl.len {
                let (m, _) = Self::pick(&mut nl, &mut nsc, i);
                if m.0 != tt_move && !Self::is_good_noisy(b, m) {
                    continue;
                }
                if !see_ge(b, m, pc_beta - eval) {
                    continue;
                }
                let mut nb = *b;
                if !nb.make_move_delta(m, &mut d_pc) {
                    continue;
                }
                let child_acc = self.push_child(b, &nb, m, ply, acc_idx, d_pc, 0, nb.in_check());
                let mut s = -self.qsearch(&nb, -pc_beta, -pc_beta + 1, ply + 1, child_acc, run);
                if s >= pc_beta {
                    s = -self.negamax(&nb, -pc_beta, -pc_beta + 1, depth - 4, ply + 1, child_acc, !cutnode, run);
                }
                self.hist.pop();
                if self.stopped {
                    return 0;
                }
                if s >= pc_beta {
                    self.tt.store(b.hash, m.0 as u32, s, raw_eval, depth - 3, BOUND_LOWER, ply, tt_pv);
                    return s;
                }
            }
            self.ss[ply + 1].killers = [0; 2];
        }

        // reducción interna: sin jugada de TT el nodo vale menos
        if depth >= 4 && tt_move == 0 && excluded == 0 && (pv_node || cutnode) && !(root && self.multipv > 1) {
            depth -= 1;
        }

        let mut mp = MovePicker::new(self, ply, tt_move, excluded);
        let tt_capture = tt_move != 0 && !Move(tt_move).is_quiet();
        let alpha0 = alpha;
        let mut best = -INF;
        let mut best_move = 0u16;
        let mut legal = 0usize;
        let mut quiets: [Move; 64] = [Move(0); 64];
        let mut nq = 0usize;
        let mut caps: [Move; 32] = [Move(0); 32];
        let mut nc = 0usize;
        let mut skip_quiets = false;
        let npm = has_non_pawn(b, b.side);
        let lmp_limit = (3 + depth * depth) as usize / (2 - improving as usize);
        let mut d_mv = Delta::new();

        while let Some((m, sc, hist)) = mp.next(self, b, skip_quiets) {
            if m.0 == excluded || (restricted_root && self.root_excluded.contains(&m.0)) {
                continue;
            }
            let quiet = m.is_quiet();
            if quiet && skip_quiets {
                continue;
            }

            // podas en nodos poco profundos (nunca en jaque, si recibimos mate ni si da jaque directo)
            if !root && !in_check && npm && best > -MATE_BOUND && legal > 0 {
                let d = depth.min(63) as usize;
                let base_r = (self.lmr[d][legal.min(63)] + 512) >> 10;
                let lmr_depth = (depth - base_r).max(0);
                if quiet {
                    if !mp.is_direct_check(b, m) {
                        if depth <= 10 && nq >= lmp_limit {
                            skip_quiets = true;
                            continue;
                        }
                        if sc < COUNTER {
                            if lmr_depth <= 7 && eval + 110 + 92 * lmr_depth <= alpha {
                                skip_quiets = true;
                                continue;
                            }
                            if lmr_depth <= 8 && eval + 100 + 90 * lmr_depth + hist / 140 <= alpha {
                                continue;
                            }
                            if lmr_depth <= 4 && hist < -3500 * depth {
                                continue;
                            }
                        }
                    }
                    if depth <= 8 && !see_ge(b, m, -55 * lmr_depth - 10) {
                        continue;
                    }
                } else if depth <= 6 && sc < 0 && !see_ge(b, m, -95 * depth) {
                    continue;
                }
            }

            let mut nb = *b;
            if !nb.make_move_delta(m, &mut d_mv) {
                continue;
            }
            legal += 1;
            self.tt.prefetch(nb.hash);
            let gives_check = nb.in_check();

            // extensiones
            let mut ext = 0;
            if !root
                && depth >= 6
                && m.0 == tt_move
                && excluded == 0
                && tt_depth >= depth - 3
                && (tt_bound & BOUND_LOWER) != 0
                && tt_score.abs() < MATE_BOUND
                && (ply as i32) < 2 * self.root_depth
            {
                let sbeta = tt_score - 2 * depth;
                self.ss[ply].excluded = m.0;
                let s = self.negamax(b, sbeta - 1, sbeta, (depth - 1) / 2, ply, acc_idx, cutnode, run);
                self.ss[ply].excluded = 0;
                if self.stopped {
                    return 0;
                }
                if s < sbeta {
                    ext = if !pv_node && s < sbeta - 25 && self.ss[ply].double_exts < 10 { 2 } else { 1 };
                } else if sbeta >= beta {
                    return sbeta; // multicut
                } else if tt_score >= beta {
                    ext = -2 + pv_node as i32;
                } else if cutnode {
                    ext = -2;
                }
                self.ss[ply + 1].killers = [0; 2];
            } else if gives_check && (ply as i32) < 2 * self.root_depth && see_ge(b, m, 0) {
                ext = 1;
            }
            self.ss[ply + 1].double_exts = self.ss[ply].double_exts + (ext == 2) as u8;
            let new_depth = depth - 1 + ext;
            let nodes_before = self.nodes;

            let child_acc = self.push_child(b, &nb, m, ply, acc_idx, d_mv, mp.move_threat_bits(b, m), gives_check);

            let mut score;
            if legal == 1 {
                score = -self.negamax(&nb, -beta, -alpha, new_depth, ply + 1, child_acc, !pv_node && !cutnode, run);
            } else {
                let mut r = 0;
                if depth >= 3 && legal > 1 + root as usize && sc < GOOD_CAPTURE {
                    let mut r_fp = self.lmr[depth.min(63) as usize][legal.min(63)];
                    if quiet {
                        if sc >= COUNTER {
                            r_fp -= 1024;
                        } else {
                            r_fp -= (hist * 1024 / 6500).clamp(-2048, 2048);
                        }
                        if tt_capture {
                            r_fp += 1024;
                        }
                    } else {
                        r_fp -= 1024;
                    }
                    if !improving {
                        r_fp += 1024;
                    }
                    if cutnode {
                        r_fp += 1024;
                        if tt_move == 0 {
                            r_fp += 1024;
                        }
                    }
                    if tt_pv {
                        r_fp -= 1024;
                    }
                    if gives_check {
                        r_fp -= 1024;
                    }
                    if in_check {
                        r_fp -= 1024;
                    }
                    if self.ss[ply + 1].cutoffs > 2 {
                        r_fp += 1024;
                    }
                    r_fp -= (corr_diff * 4).min(768);
                    r = ((r_fp + 512) >> 10).clamp(0, (new_depth - 1).max(0));
                }
                self.ss[ply + 1].red = r;
                score = -self.negamax(&nb, -alpha - 1, -alpha, new_depth - r, ply + 1, child_acc, true, run);
                self.ss[ply + 1].red = 0;
                if score > alpha && r > 0 {
                    let do_deeper = best.abs() < MATE_BOUND && score > best + 45 + 2 * new_depth;
                    let do_shallower = best.abs() < MATE_BOUND && score < best + new_depth;
                    let adj_depth = (new_depth + do_deeper as i32 - do_shallower as i32).max(1);
                    if adj_depth > new_depth - r {
                        score = -self.negamax(&nb, -alpha - 1, -alpha, adj_depth, ply + 1, child_acc, !cutnode, run);
                    }
                }
                if pv_node && score > alpha && (root || score < beta) {
                    score = -self.negamax(&nb, -beta, -alpha, new_depth, ply + 1, child_acc, false, run);
                }
            }
            self.hist.pop();
            if self.stopped {
                return 0;
            }
            if root {
                let spent = self.nodes - nodes_before;
                if let Some(e) = self.root_nodes.iter_mut().find(|e| e.0 == m.0) {
                    e.1 += spent;
                } else {
                    self.root_nodes.push((m.0, spent));
                }
            }

            if score > best {
                best = score;
                if score > alpha {
                    best_move = m.0;
                    alpha = score;
                    if pv_node {
                        // copiar la variante principal
                        let n = self.pv_len[ply + 1];
                        let (head, tail) = self.pv.split_at_mut(ply + 1);
                        head[ply][0] = m.0;
                        head[ply][1..=n].copy_from_slice(&tail[0][..n]);
                        self.pv_len[ply] = n + 1;
                    }
                    if score >= beta {
                        self.ss[ply].cutoffs += 1;
                        break;
                    }
                }
            }
            if quiet {
                if nq < 64 {
                    quiets[nq] = m;
                    nq += 1;
                }
            } else if nc < 32 {
                caps[nc] = m;
                nc += 1;
            }
        }

        if legal == 0 {
            return if excluded != 0 {
                alpha
            } else if in_check {
                -MATE + ply as i32
            } else {
                self.draw_score(ply)
            };
        }

        if best >= beta && best_move != 0 {
            let bm = Move(best_move);
            if bm.is_quiet() {
                // la jugada que cortó puede no estar en `quiets` (se añade tras el corte)
                if nq < 64 {
                    quiets[nq] = bm;
                    nq += 1;
                }
                let threats_all = if nq <= 2 && !mp.has_threats {
                    let them = b.side ^ 1;
                    let mut mask = 0u64;
                    for &qm in &quiets[..nq] {
                        if b.is_attacked(qm.from(), them) {
                            mask |= bit(qm.from());
                        }
                        if b.is_attacked(qm.to(), them) {
                            mask |= bit(qm.to());
                        }
                    }
                    mask
                } else {
                    mp.ensure_threats(b);
                    mp.threats.all
                };
                self.update_quiet_stats(b, ply, threats_all, bm, depth, &quiets[..nq]);
                self.update_capture_stats(b, bm, false, depth, &caps[..nc]);
            } else {
                if nc < 32 {
                    caps[nc] = bm;
                    nc += 1;
                }
                self.update_capture_stats(b, bm, true, depth, &caps[..nc]);
            }
        } else if !root && excluded == 0 && best <= alpha0 && ply >= 1 && depth >= 2 && self.ss[ply - 1].mv != 0 {
            let pm = Move(self.ss[ply - 1].mv);
            if pm.is_quiet() {
                let bn = (depth * depth * 5 + 15 * depth).min(750);
                let tb = self.ss[ply - 1].threat_bits;
                let ft = ((tb >> 1) & 1) as usize;
                let tt_b = (tb & 1) as usize;
                let ci = self.ss[ply - 1].cont;
                let p2 = if ply >= 2 { self.ss[ply - 2].cont } else { 768 };
                let p3 = if ply >= 3 { self.ss[ply - 3].cont } else { 768 };
                let p5 = if ply >= 5 { self.ss[ply - 5].cont } else { 768 };
                self.update_quiet_single(b.side ^ 1, ft, tt_b, pm.from(), pm.to(), ci, p2, p3, p5, bn);
            }
        }

        // Las cotas de una raíz con jugadas excluidas no valen para la posición completa.
        if excluded == 0 && !restricted_root {
            let bound = if best >= beta {
                BOUND_LOWER
            } else if best > alpha0 {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            self.tt.store(b.hash, best_move as u32, best, raw_eval, depth, bound, ply, tt_pv);
            if !in_check
                && best.abs() < MATE_BOUND
                && (best_move == 0 || Move(best_move).is_quiet())
                && !(bound == BOUND_LOWER && best <= self.ss[ply].eval)
                && !(bound == BOUND_UPPER && best >= self.ss[ply].eval)
            {
                let err = (best - self.ss[ply].eval).clamp(-400, 400);
                let w = (depth + 1).min(16);
                let bonus = err * CORR_GRAIN * w / 256;
                let mask = CORR_SIZE - 1;
                let upd = |e: &mut i32| {
                    let v = *e as i64 + bonus as i64 - (*e as i64 * bonus.abs() as i64) / CORR_MAX as i64;
                    *e = (v as i32).clamp(-CORR_MAX, CORR_MAX);
                };
                upd(&mut self.corr[(b.pawn_hash as usize) & mask][b.side]);
                upd(&mut self.corr_np[(b.non_pawn_hash[0] as usize) & mask][0][b.side]);
                upd(&mut self.corr_np[(b.non_pawn_hash[1] as usize) & mask][1][b.side]);
                if ply >= 1 {
                    let p1 = self.ss[ply - 1].cont;
                    if p1 < 768 {
                        upd(&mut self.corr_1ply[p1][b.side]);
                        if ply >= 2 {
                            let p2 = self.ss[ply - 2].cont;
                            if p2 < 768 {
                                let h = (p1.wrapping_mul(0x9E37_79B9) ^ p2.wrapping_mul(0x517C_C1B7)) & mask;
                                upd(&mut self.corr_cont[h][b.side]);
                            }
                        }
                    }
                }
            }
        }
        best
    }

    // ------------------------------------------------------------------ raíz

    fn print_info(&self, b: &Board, depth: i32, lines: &[RootLine], nodes: u64, ms: u64) {
        let nps = nodes * 1000 / ms.max(1);
        let hashfull = self.tt.hashfull();
        let mut out = io::stdout().lock();
        for (i, line) in lines.iter().enumerate() {
            let score = line.score;
            let sc = if score >= MATE_BOUND {
                format!("mate {}", (MATE - score + 1) / 2)
            } else if score <= -MATE_BOUND {
                format!("mate -{}", (MATE + score + 1) / 2)
            } else {
                format!("cp {}", score)
            };
            let wdl = if self.show_wdl {
                let cp_opt = if score >= MATE_BOUND {
                    Some(32000)
                } else if score <= -MATE_BOUND {
                    Some(-32000)
                } else {
                    Some(score)
                };
                let (w, d, l) = crate::nnue::evaluate_wdl(b, cp_opt);
                format!(" wdl {} {} {}", w, d, l)
            } else {
                String::new()
            };
            let mut pv = String::new();
            for &mv in &line.pv[..line.len] {
                pv.push(' ');
                pv.push_str(&Move(mv).to_uci());
            }
            let _ = writeln!(
                out,
                "info multipv {} depth {} seldepth {} score {}{} nodes {} nps {} time {} hashfull {} pv{}",
                i + 1,
                depth,
                line.seldepth,
                sc,
                wdl,
                nodes,
                nps,
                ms,
                hashfull,
                pv
            );
        }
    }

    /// Búsqueda de un solo hilo. `history` son los hashes anteriores a la posición actual.
    pub fn go(&mut self, b: &Board, history: &[u64], limits: &Limits, stop: &AtomicBool) -> Move {
        self.tt.new_search();
        let mode = if limits.infinite { SearchMode::Infinite } else { SearchMode::Turn };
        let control = SearchControl::new(mode);
        let run = SearchRun {
            stop,
            group: None,
            control: &control,
            timer: TimeManager::new_at(limits, b.side, self.move_overhead, control.start),
            node_check_mask: SearchRun::node_check_mask(limits, 1),
        };
        self.iterative_deepening(b, history, limits, &run, 0).0
    }

    fn iterative_deepening(
        &mut self, b: &Board, history: &[u64], limits: &Limits, run: &SearchRun<'_>, thread_id: usize,
    ) -> (Move, Option<Move>) {
        self.nodes = 0;
        self.published_nodes = 0;
        self.node_limit = limits.nodes.unwrap_or(u64::MAX);
        self.stopped = false;
        let legal = gen_legal(b);
        if legal.is_empty() {
            self.root_score = if b.in_check() { -MATE } else { self.draw_bias };
            return (Move::NULL, None);
        }
        let mut best = legal.moves[0];
        let mut ponder = None;
        self.root_score = 0;
        self.check_time(run);
        if self.stopped {
            return (best, ponder);
        }

        self.nmp_min_ply = 0;
        self.hist.clear();
        self.hist.extend_from_slice(history);
        self.hist.push(b.hash);
        for s in self.ss.iter_mut() {
            *s = Ss::default();
        }
        self.pv_len = [0; MAX_PLY + 2];
        if nnue::enabled() {
            self.acc_stack[0].acc = nnue::refresh_state(&b.state);
            self.acc_stack[0].valid = [true; 2];
            self.acc_stack[0].kb_hm = [nnue::king_bucket_hm(&b.state, 0), nnue::king_bucket_hm(&b.state, 1)];
        }

        self.ss[0].in_check = b.in_check();

        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 4).clamp(1, MAX_PLY as i32 - 4);
        // Con una sola jugada legal y reloj: responder casi al instante.
        let forced = legal.len == 1 && limits.movetime.is_none();

        let mut prev_score = 0;
        let mut stable = 0u32;
        let mut last_best = Move::NULL;
        let line_count = self.multipv.clamp(1, 32).min(legal.len);
        let mut lines = Vec::with_capacity(line_count);

        'depths: for depth in 1..=max_depth {
            // Los auxiliares recorren profundidades distintas y comparten sus hallazgos por la TT.
            if thread_id != 0 && (4..max_depth).contains(&depth)
                && (depth as usize + thread_id) % (3 + thread_id % 4) == 0
            {
                continue;
            }
            self.root_depth = depth;
            self.root_nodes.clear();
            self.root_excluded.clear();
            lines.clear();
            let iter_start_nodes = self.nodes;

            for rank in 0..line_count {
                self.seldepth = 0;
                let mut delta = 14 + 3 * (thread_id % 5) as i32;
                let (mut alpha, mut beta) = if depth >= 5 && rank == 0 {
                    ((prev_score - delta).max(-INF), (prev_score + delta).min(INF))
                } else {
                    (-INF, INF)
                };
                let score = loop {
                    self.check_time(run);
                    if self.stopped {
                        break 'depths;
                    }
                    let score = self.negamax(&b.state, alpha, beta, depth, 0, 0, false, run);
                    if self.stopped {
                        break 'depths;
                    }
                    if score <= alpha {
                        beta = (alpha + beta) / 2;
                        alpha = (score - delta).max(-INF);
                    } else if score >= beta {
                        beta = (score + delta).min(INF);
                    } else {
                        break score;
                    }
                    delta += delta / 2 + 4;
                    if delta > 900 {
                        alpha = -INF;
                        beta = INF;
                    }
                };
                let pv = self.pv[0];
                self.root_excluded.push(pv[0]);
                lines.push(RootLine { score, seldepth: self.seldepth, pv, len: self.pv_len[0] });
            }

            // La búsqueda selectiva puede cambiar la puntuación al reordenar las jugadas.
            lines.sort_by(|a, b| b.score.cmp(&a.score));
            let line = &lines[0];
            let score = line.score;
            best = Move(line.pv[0]);
            ponder = (line.len > 1).then(|| Move(line.pv[1]));
            self.root_score = score;
            let nodes = self.publish_nodes(run);
            if self.verbose {
                self.print_info(b, depth, &lines, nodes, run.control.elapsed_ms());
            }

            if best == last_best {
                stable += 1;
            } else {
                stable = 0;
                last_best = best;
            }
            // Escala del tiempo blando: jugada estable -> menos; nota cayendo -> más.
            let mut scale: u64 = match stable {
                0 => 150,
                1 => 125,
                2 => 105,
                3 => 90,
                4 => 80,
                _ => 70,
            };
            if depth >= 5 {
                let drop = prev_score - score;
                if drop > 60 {
                    scale = scale * 160 / 100;
                } else if drop > 25 {
                    scale = scale * 130 / 100;
                }
            }
            prev_score = score;
            // Fracción de nodos en la mejor jugada: si casi todo el esfuerzo fue para ella, la
            // decisión es clara (menos tiempo); si está repartido, hay duda (más tiempo).
            if NODE_TM && depth >= 7 {
                let total = (self.nodes - iter_start_nodes).max(1);
                let bn = self.root_nodes.iter().find(|e| e.0 == best.0).map(|e| e.1).unwrap_or(0);
                let frac = (bn * 100 / total).min(100); // 0..100
                scale = scale * (150 - frac) / 80; // frac 90 -> x0.75 ; frac 50 -> x1.25 ; frac 20 -> x1.62
            }

            if let Some(tm) = run.active_timer() {
                let mate = score.abs() >= MATE_BOUND && depth >= 12 && MATE - score.abs() < depth;
                if (forced && depth >= 4) || (thread_id == 0 && tm.soft_stop(scale)) || mate {
                    break;
                }
            }
            // comprobar parada externa entre iteraciones
            if run.cancelled() || nodes >= self.node_limit {
                break;
            }
        }

        self.publish_nodes(run);
        // Garantía final: la jugada devuelta es legal.
        if legal.as_slice().contains(&best) {
            (best, ponder)
        } else {
            (legal.moves[0], None)
        }
    }
}

/// Los historiales se conservan entre jugadas, pero cada hilo modifica sólo su propio buscador.
pub(crate) struct SearchTeam {
    workers: Vec<Searcher>,
}

pub(crate) struct SearchResult {
    pub best: Move,
    pub ponder: Option<Move>,
    pub nodes: u64,
    pub score: i32,
    pub depth: i32,
}

impl SearchTeam {
    pub(crate) fn new(hash_mb: usize) -> Self {
        Self { workers: vec![Searcher::new(hash_mb)] }
    }

    pub(crate) fn main(&mut self) -> &mut Searcher {
        &mut self.workers[0]
    }

    pub(crate) fn set_threads(&mut self, count: usize) {
        let tt = Arc::clone(&self.main().tt);
        self.workers.resize_with(count.clamp(1, MAX_THREADS), || {
            let mut worker = Searcher::with_table(Arc::clone(&tt));
            worker.verbose = false;
            worker
        });
    }

    pub(crate) fn set_hash(&mut self, mb: usize) {
        self.main().set_hash(mb);
        let tt = Arc::clone(&self.main().tt);
        for worker in &mut self.workers[1..] {
            worker.tt = Arc::clone(&tt);
        }
    }

    pub(crate) fn new_game(&mut self) {
        self.main().tt.clear();
        for worker in &mut self.workers {
            worker.clear_history();
        }
    }

#[cfg(target_os = "macos")]
#[inline]
fn set_thread_qos_high() {
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // QOS_CLASS_USER_INITIATED = 0x19 (mantiene los hilos SMP en P-cores en Apple Silicon)
    unsafe {
        let _ = pthread_set_qos_class_self_np(0x19, 0);
    }
}

#[cfg(not(target_os = "macos"))]
#[inline]
fn set_thread_qos_high() {}

    pub(crate) fn go(&mut self, b: &Board, history: &[u64], limits: &Limits, control: &SearchControl) -> SearchResult {
        let threads = self.workers.len();
        let Some((main, helpers)) = self.workers.split_first_mut() else { unreachable!() };
        main.tt.new_search();
        let group = SearchGroup::default();
        let run = SearchRun {
            stop: &control.stop,
            group: (threads > 1).then_some(&group),
            control,
            timer: TimeManager::new_at(limits, b.side, main.move_overhead, control.start),
            node_check_mask: SearchRun::node_check_mask(limits, threads),
        };
        if helpers.is_empty() {
            let (best, ponder) = main.iterative_deepening(b, history, limits, &run, 0);
            return SearchResult {
                best,
                ponder,
                nodes: main.nodes,
                score: main.root_score,
                depth: main.root_depth,
            };
        }

        let (best, ponder) = std::thread::scope(|scope| {
            for (i, worker) in helpers.iter_mut().enumerate() {
                if run.cancelled() {
                    break;
                }
                worker.draw_bias = main.draw_bias;
                worker.qs_evasiones = main.qs_evasiones;
                let run = &run;
                let thread = std::thread::Builder::new().stack_size(SEARCH_STACK).spawn_scoped(scope, move || {
                    Self::set_thread_qos_high();
                    worker.iterative_deepening(b, history, limits, run, i + 1);
                });
                if let Err(err) = thread {
                    eprintln!("No se pudo iniciar el hilo de búsqueda {}: {}", i + 1, err);
                    break;
                }
            }
            Self::set_thread_qos_high();
            let choice = main.iterative_deepening(b, history, limits, &run, 0);
            group.done.store(true, Ordering::Relaxed);
            choice
        });
        SearchResult {
            best,
            ponder,
            nodes: group.nodes.load(Ordering::Relaxed),
            score: main.root_score,
            depth: main.root_depth,
        }
    }
}

use crate::board::{Board, BoardState};
use crate::movegen::*;

#[inline]
fn perft_state(b: &BoardState, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    gen_all(b, &mut list);
    let mut n = 0u64;
    for &m in list.as_slice() {
        let mut nb = *b;
        if !nb.make_move_only(m) {
            continue;
        }
        n += if depth == 1 { 1 } else { perft_state(&nb, depth - 1) };
    }
    n
}

pub fn perft(b: &Board, depth: u32) -> u64 {
    perft_state(&b.state, depth)
}

/// Perft con desglose por jugada (comando `go perft N`).
pub fn divide(b: &Board, depth: u32) -> u64 {
    let legal = gen_legal(b);
    let mut total = 0u64;
    for &m in legal.as_slice() {
        let mut nb = b.state;
        nb.make_move_only(m);
        let n = if depth <= 1 { 1 } else { perft_state(&nb, depth - 1) };
        println!("{}: {}", m.to_uci(), n);
        total += n;
    }
    println!("\nNodes searched: {}", total);
    total
}

/// Comprueba hashes incrementales y noisy+quiet == all en todo el árbol.
pub fn perft_check(b: &Board, depth: u32) -> u64 {
    let (h, ph, nph) = b.compute_hashes();
    assert!(h == b.hash && ph == b.pawn_hash && nph == b.non_pawn_hash, "hash incremental roto en {}", b.to_fen());
    assert!(!crate::nnue::enabled() || crate::nnue::refresh(b) == b.acc, "acumulador roto en {}", b.to_fen());
    let mut list = MoveList::new();
    gen_all(b, &mut list);
    let mut n2 = MoveList::new();
    gen_noisy(b, &mut n2);
    gen_quiet(b, &mut n2);
    assert!(n2.len == list.len, "noisy+quiet != all en {}", b.to_fen());
    for &m in n2.as_slice() {
        assert!(list.as_slice().contains(&m));
    }
    if depth == 0 {
        return 1;
    }
    let mut n = 0u64;
    for &m in list.as_slice() {
        let mut nb = *b;
        if !nb.make_move(m) {
            continue;
        }
        // ida y vuelta por FEN conserva el hash
        let rb = Board::from_fen(&nb.to_fen()).expect("fen propio inválido");
        assert!(rb.hash == nb.hash, "hash != hash(fen) tras {} en {}", m.to_uci(), b.to_fen());
        n += perft_check(&nb, depth - 1);
    }
    n
}

pub const SUITE: &[(&str, u32, u64)] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594),
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn perft_suite() {
        for &(fen, d, expect) in SUITE {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(perft(&b, d), expect, "perft {} d{}", fen, d);
        }
    }
    #[test]
    fn hash_y_generadores() {
        for &(fen, _, _) in SUITE {
            let b = Board::from_fen(fen).unwrap();
            perft_check(&b, 3);
        }
    }
}

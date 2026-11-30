fn main() {
    legion::attacks::init();
    legion::nnue::init();
    // calienta las tablas perezosas (bitbase KPK) antes de que corra ningún reloj
    if let Some(b) = legion::board::Board::from_fen("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1") {
        let _ = legion::eval::evaluate(&b);
    }
    legion::uci::run();
}

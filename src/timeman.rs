//! Gestión de tiempo de Legion. Prioridad absoluta: JAMÁS perder por tiempo.

use std::time::Instant;

/// Límites que llegan del comando UCI `go` (tiempos en milisegundos).
#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: u64,
    pub binc: u64,
    pub movestogo: Option<u32>,
    pub movetime: Option<u64>,
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

/// Margen por latencia de GUI/python-chess/pipes (ms).
pub const DEFAULT_OVERHEAD_MS: u64 = 40;

#[derive(Clone)]
pub struct TimeManager {
    pub start: Instant,
    /// Tras terminar una iteración, si pasamos de aquí no empezamos otra.
    pub soft_ms: u64,
    /// Nunca pasar de aquí: se aborta la búsqueda.
    pub hard_ms: u64,
    /// Sin límite de reloj (depth/nodes/infinite).
    pub unlimited: bool,
}

impl TimeManager {
    /// `side`: 0 = blancas, 1 = negras (el que mueve).
    pub fn new(limits: &Limits, side: usize, overhead_ms: u64) -> TimeManager {
        Self::new_at(limits, side, overhead_ms, Instant::now())
    }

    /// Igual que `new`, pero contando desde `start` (el instante en que llegó `go`).
    pub fn new_at(limits: &Limits, side: usize, overhead_ms: u64, start: Instant) -> TimeManager {
        if let Some(mt) = limits.movetime {
            let t = mt.saturating_sub(overhead_ms).max(1);
            return TimeManager { start, soft_ms: t, hard_ms: t, unlimited: false };
        }
        let (time, inc) = if side == 0 { (limits.wtime, limits.winc) } else { (limits.btime, limits.binc) };
        let time = match time {
            Some(t) => t,
            None => {
                return TimeManager { start, soft_ms: u64::MAX, hard_ms: u64::MAX, unlimited: true };
            }
        };

        // Tiempo realmente utilizable en ESTA jugada sin que caiga la bandera.
        let usable = time.saturating_sub(overhead_ms);

        let (mut soft, mut hard);
        if let Some(mtg) = limits.movestogo.filter(|&m| m > 0) {
            let mtg = mtg.min(40) as u64;
            soft = usable / (mtg + 1) + inc * 3 / 4;
            hard = usable / (mtg.min(4) + 1) + inc * 3 / 4;
            if mtg == 1 {
                // Última jugada del control: no apurar.
                soft = usable / 2;
                hard = usable * 3 / 4;
            }
        } else {
            // Muerte súbita / incremento: conservar reloj en apertura y medio juego.
            let div = if inc == 0 { 32 } else { 26 };
            soft = usable / div + inc * 3 / 4;
            hard = usable / 7 + inc * 3 / 4;
        }

        // Con poco reloj: vivir del incremento y guardar colchón.
        if usable < 2000 {
            soft = usable / 30 + inc / 2;
            hard = usable / 10 + inc / 2;
        }
        if usable < 400 {
            soft = usable / 40 + inc / 4;
            hard = usable / 12 + inc / 4;
        }

        // Tope duro: nunca más de la mitad de lo utilizable, y dejar siempre colchón.
        hard = hard.min(usable / 2);
        hard = hard.min(usable.saturating_sub(20));
        soft = soft.min(hard * 6 / 10 + 1);
        hard = hard.max(1);
        soft = soft.max(1).min(hard);

        TimeManager { start, soft_ms: soft, hard_ms: hard, unlimited: false }
    }

    #[inline]
    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    /// ¿Hay que abortar ya? (se consulta cada ~1024 nodos)
    #[inline]
    pub fn hard_stop(&self) -> bool {
        !self.unlimited && self.elapsed_ms() >= self.hard_ms
    }

    /// ¿Conviene NO empezar otra iteración? `scale` en porcentaje
    /// (100 = normal; <100 si la mejor jugada es estable; >100 si la nota cae).
    #[inline]
    pub fn soft_stop(&self, scale_pct: u64) -> bool {
        if self.unlimited {
            return false;
        }
        let lim = (self.soft_ms.saturating_mul(scale_pct) / 100).min(self.hard_ms);
        self.elapsed_ms() >= lim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lim(t: u64, inc: u64) -> Limits {
        Limits { wtime: Some(t), btime: Some(t), winc: inc, binc: inc, ..Default::default() }
    }

    #[test]
    fn nunca_supera_el_reloj() {
        for t in [1u64, 5, 20, 45, 60, 100, 150, 300, 500, 1000, 2000, 5000, 10000, 60000] {
            for inc in [0u64, 100, 1000] {
                let tm = TimeManager::new(&lim(t, inc), 0, DEFAULT_OVERHEAD_MS);
                assert!(tm.hard_ms >= 1);
                assert!(tm.soft_ms <= tm.hard_ms);
                if t > DEFAULT_OVERHEAD_MS + 25 {
                    assert!(tm.hard_ms + DEFAULT_OVERHEAD_MS + 20 <= t, "t={} hard={}", t, tm.hard_ms);
                }
            }
        }
    }

    #[test]
    fn control_10s_mas_01() {
        let tm = TimeManager::new(&lim(10000, 100), 0, DEFAULT_OVERHEAD_MS);
        assert!(tm.soft_ms > 200 && tm.soft_ms < 900, "soft={}", tm.soft_ms);
        assert!(tm.hard_ms <= 2100, "hard={}", tm.hard_ms);
    }
}

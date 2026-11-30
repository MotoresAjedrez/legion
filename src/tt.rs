//! Tabla de transposición compartida sin candados.
//! Entradas de 16 bytes, 2 por cubeta, reemplazo por profundidad/edad.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

pub const BOUND_NONE: u8 = 0;
pub const BOUND_UPPER: u8 = 1; // nota <= valor (fail-low)
pub const BOUND_LOWER: u8 = 2; // nota >= valor (fail-high)
pub const BOUND_EXACT: u8 = 3;

pub const MATE: i32 = 32000;
pub const MATE_BOUND: i32 = MATE - 512; // por encima de esto es mate en N
pub const NO_EVAL: i32 = -32768 + 1;

#[derive(Default)]
struct Slot {
    key_xor: AtomicU64,
    data: AtomicU64,
}

// De menor a mayor: jugada, nota, eval (16 bits c/u), profundidad (8),
// cota (2), PV (1) y generación (5).
#[derive(Clone, Copy)]
struct Data(u64);

impl Data {
    #[inline]
    fn mv(self) -> u16 {
        self.0 as u16
    }

    #[inline]
    fn depth(self) -> i32 {
        (self.0 >> 48) as u8 as i32
    }

    #[inline]
    fn bound(self) -> u8 {
        ((self.0 >> 56) & 3) as u8
    }

    #[inline]
    fn was_pv(self) -> bool {
        self.0 & Self::PV != 0
    }

    #[inline]
    fn age(self) -> u8 {
        (self.0 >> 59) as u8
    }

    const PV: u64 = 1 << 58;
    const AGE_MASK: u8 = 31;
}

impl Slot {
    #[inline]
    fn read(&self) -> (Data, u64) {
        let data = self.data.load(Relaxed);
        // Una lectura de dos escrituras distintas no reconstruye la clave.
        (Data(data), self.key_xor.load(Relaxed) ^ data)
    }

    #[inline]
    fn write(&self, hash: u64, data: u64) {
        self.key_xor.store(hash ^ data, Relaxed);
        self.data.store(data, Relaxed);
    }
}

/// Resultado de una consulta.
#[derive(Clone, Copy)]
pub struct Probe {
    pub mv: u32,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: u8,
    pub was_pv: bool,
}

pub struct TT {
    table: Vec<[Slot; 2]>,
    mask: usize,
    age: AtomicU8,
}

/// Nota hacia la tabla: los mates se guardan relativos al nodo.
#[inline]
pub fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

/// Nota desde la tabla: los mates vuelven a ser relativos a la raíz.
#[inline]
pub fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let mb = mb.clamp(1, 4096);
        let bytes = mb * 1024 * 1024;
        let want = bytes / std::mem::size_of::<[Slot; 2]>();
        let mut n = 1usize;
        while n * 2 <= want {
            n *= 2;
        }
        TT {
            table: (0..n).map(|_| Default::default()).collect(),
            mask: n - 1,
            age: AtomicU8::new(0),
        }
    }

    pub fn resize(&mut self, mb: usize) {
        *self = Self::new(mb);
    }

    /// Llamar con todos los buscadores detenidos.
    pub fn clear(&self) {
        for bucket in &self.table {
            for slot in bucket {
                slot.data.store(0, Relaxed);
            }
        }
        self.age.store(0, Relaxed);
    }

    /// Llamar una sola vez antes de iniciar los buscadores.
    pub fn new_search(&self) {
        self.age.store((self.age.load(Relaxed) + 1) & Data::AGE_MASK, Relaxed);
    }

    #[inline]
    fn index(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    /// Trae a caché la cubeta de `hash` (se llama justo después de make_move).
    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        let ptr = unsafe { self.table.as_ptr().add((hash as usize) & self.mask) };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) ptr, options(nostack, preserves_flags, readonly));
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = ptr;
    }

    #[inline]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<Probe> {
        for slot in &self.table[self.index(hash)] {
            let (data, key) = slot.read();
            if key == hash && data.bound() != BOUND_NONE {
                return Some(Probe {
                    mv: data.mv() as u32,
                    score: score_from_tt((data.0 >> 16) as i16 as i32, ply),
                    eval: (data.0 >> 32) as i16 as i32,
                    depth: data.depth(),
                    bound: data.bound(),
                    was_pv: data.was_pv(),
                });
            }
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, hash: u64, mv: u32, score: i32, eval: i32, depth: i32, bound: u8, ply: usize, was_pv: bool) {
        let age = self.age.load(Relaxed);
        let bucket = &self.table[self.index(hash)];
        // Elegir hueco: misma clave, si no el de menor valor (profundidad - 8*antigüedad).
        let mut chosen = 0;
        let mut old = Data(0);
        let mut same = false;
        let mut worst = i32::MAX;
        for (i, slot) in bucket.iter().enumerate() {
            let (data, key) = slot.read();
            if data.bound() == BOUND_NONE || key == hash {
                chosen = i;
                old = data;
                same = data.bound() != BOUND_NONE;
                break;
            }
            let rel_age = (age.wrapping_sub(data.age()) & Data::AGE_MASK) as i32;
            let v = data.depth() - 8 * rel_age;
            if v < worst {
                worst = v;
                chosen = i;
            }
        }
        // No pisar una entrada más profunda de la misma posición con una cota floja.
        if same && bound != BOUND_EXACT && depth + 3 < old.depth() && old.age() == age {
            let mut data = old.0;
            if old.mv() == 0 {
                data |= mv as u16 as u64;
            }
            if was_pv {
                data |= Data::PV;
            }
            if data != old.0 {
                bucket[chosen].write(hash, data);
            }
            return;
        }
        let keep_mv = if mv == 0 && same { old.mv() } else { mv as u16 };
        let keep_pv = was_pv || (same && old.was_pv());
        let score = score_to_tt(score, ply).clamp(-32767, 32767) as u16;
        let eval = eval.clamp(-32767, 32767) as u16;
        let data = u64::from(keep_mv)
            | (u64::from(score) << 16)
            | (u64::from(eval) << 32)
            | ((depth.clamp(0, 255) as u64) << 48)
            | (u64::from(bound & 3) << 56)
            | (u64::from(keep_pv) << 58)
            | (u64::from(age) << 59);
        bucket[chosen].write(hash, data);
    }

    /// Ocupación en por mil (para `info hashfull`).
    pub fn hashfull(&self) -> usize {
        let n = self.table.len().min(500);
        let mut c = 0;
        let age = self.age.load(Relaxed);
        for b in self.table.iter().take(n) {
            for slot in b {
                let data = Data(slot.data.load(Relaxed));
                if data.bound() != BOUND_NONE && data.age() == age {
                    c += 1;
                }
            }
        }
        c * 1000 / (n * 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_mate_and_preserves_a_deeper_bound() {
        let tt = TT::new(1);
        let key = 0x3210_0000_0000_0000;
        tt.new_search();
        tt.store(key, 0, MATE - 9, NO_EVAL, 42, BOUND_LOWER, 5, false);
        tt.store(key, 0xffff, -32, -14, 2, BOUND_UPPER, 2, true);

        let entry = tt.probe(key, 2).unwrap();
        assert_eq!(entry.mv, 0xffff);
        assert_eq!(entry.score, MATE - 6);
        assert_eq!(entry.eval, NO_EVAL);
        assert_eq!(entry.depth, 42);
        assert_eq!(entry.bound, BOUND_LOWER);
        assert!(entry.was_pv);
        assert!(tt.probe(key ^ (1 << 30), 2).is_none());
        tt.clear();
        assert!(tt.probe(key, 2).is_none());
    }

    #[test]
    fn contended_bucket_only_returns_matching_payloads() {
        let tt = TT::new(1);
        std::thread::scope(|scope| {
            for worker in 1..=4u64 {
                let tt = &tt;
                scope.spawn(move || {
                    let key = worker.wrapping_mul(0x1234_5678_9abc) << 16;
                    let mv = worker as u32;
                    for i in 0..10_000 {
                        let score = 8 * (i % 200) + worker as i32;
                        tt.store(key, mv, score, -score, 8, BOUND_EXACT, 0, false);
                        if let Some(p) = tt.probe(key, 0) {
                            assert_eq!(p.mv, mv);
                            assert_eq!(p.score % 8, worker as i32);
                            assert_eq!(p.eval, -p.score);
                        }
                    }
                });
            }
        });
    }
}

//! Bitboards de ataques: tablas de saltadores y magics "fancy" para deslizadores.
use std::sync::Once;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = 0x8080_8080_8080_8080;
pub const RANK_1: u64 = 0xFF;
pub const RANK_2: u64 = 0xFF00;
pub const RANK_3: u64 = 0xFF_0000;
pub const RANK_6: u64 = 0xFF00_0000_0000;
pub const RANK_7: u64 = 0xFF_0000_0000_0000;
pub const RANK_8: u64 = 0xFF00_0000_0000_0000;

#[derive(Clone, Copy)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}
const MAGIC0: Magic = Magic { mask: 0, magic: 0, shift: 0, offset: 0 };

const TABLE_SIZE: usize = 102400 + 5248;
static mut KNIGHT: [u64; 64] = [0; 64];
static mut KING: [u64; 64] = [0; 64];
static mut PAWN: [[u64; 64]; 2] = [[0; 64]; 2];
static mut ROOK_M: [Magic; 64] = [MAGIC0; 64];
static mut BISHOP_M: [Magic; 64] = [MAGIC0; 64];
static mut TABLE: [u64; TABLE_SIZE] = [0; TABLE_SIZE];
static INIT: Once = Once::new();

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn slow_attacks(sq: usize, occ: u64, dirs: &[(i32, i32); 4]) -> u64 {
    let mut a = 0u64;
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while (0..8).contains(&r) && (0..8).contains(&f) {
            let b = 1u64 << (r * 8 + f);
            a |= b;
            if occ & b != 0 {
                break;
            }
            r += dr;
            f += df;
        }
    }
    a
}

fn relevant_mask(sq: usize, dirs: &[(i32, i32); 4]) -> u64 {
    let mut a = 0u64;
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while (0..8).contains(&(r + dr)) && (0..8).contains(&(f + df)) {
            a |= 1u64 << (r * 8 + f);
            r += dr;
            f += df;
        }
    }
    a
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

unsafe fn init_slider(dirs: &[(i32, i32); 4], magics: *mut Magic, offset: &mut usize, rng: &mut Rng, known: Option<&[u64; 64]>) {
    let table = std::ptr::addr_of_mut!(TABLE) as *mut u64;
    let mut occs = vec![0u64; 4096];
    let mut atts = vec![0u64; 4096];
    let mut epoch = vec![0u32; 4096];
    let mut cur = 0u32;
    for sq in 0..64 {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count_ones();
        let n = 1usize << bits;
        let shift = 64 - bits;
        // enumerar subconjuntos (carry-rippler)
        let mut sub = 0u64;
        for i in 0..n {
            occs[i] = sub;
            atts[i] = slow_attacks(sq, sub, dirs);
            sub = sub.wrapping_sub(mask) & mask;
        }
        let base = table.add(*offset);
        let mut first = known.map(|k| k[sq]);
        loop {
            let magic = match first.take() {
                Some(m) => m,
                None => rng.sparse(),
            };
            if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
                continue;
            }
            cur += 1;
            let mut ok = true;
            for i in 0..n {
                let idx = (occs[i].wrapping_mul(magic) >> shift) as usize;
                if epoch[idx] != cur {
                    epoch[idx] = cur;
                    *base.add(idx) = atts[i];
                } else if *base.add(idx) != atts[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                *magics.add(sq) = Magic { mask, magic, shift, offset: *offset };
                break;
            }
        }
        *offset += n;
    }
}

/// Inicializa las tablas (idempotente y barato de volver a llamar).
pub fn init() {
    INIT.call_once(|| unsafe {
        let knight = std::ptr::addr_of_mut!(KNIGHT) as *mut u64;
        let king = std::ptr::addr_of_mut!(KING) as *mut u64;
        let pawn = std::ptr::addr_of_mut!(PAWN) as *mut u64;
        for sq in 0..64usize {
            let (r, f) = ((sq / 8) as i32, (sq % 8) as i32);
            let mut n = 0u64;
            for (dr, df) in [(2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2)] {
                let (rr, ff) = (r + dr, f + df);
                if (0..8).contains(&rr) && (0..8).contains(&ff) {
                    n |= 1u64 << (rr * 8 + ff);
                }
            }
            *knight.add(sq) = n;
            let mut k = 0u64;
            for dr in -1..=1 {
                for df in -1..=1 {
                    if dr == 0 && df == 0 {
                        continue;
                    }
                    let (rr, ff) = (r + dr, f + df);
                    if (0..8).contains(&rr) && (0..8).contains(&ff) {
                        k |= 1u64 << (rr * 8 + ff);
                    }
                }
            }
            *king.add(sq) = k;
            let b = 1u64 << sq;
            *pawn.add(sq) = ((b & !FILE_A) << 7) | ((b & !FILE_H) << 9);
            *pawn.add(64 + sq) = ((b & !FILE_A) >> 9) | ((b & !FILE_H) >> 7);
        }
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut offset = 0usize;
        init_slider(&ROOK_DIRS, std::ptr::addr_of_mut!(ROOK_M) as *mut Magic, &mut offset, &mut rng, KNOWN_ROOK);
        init_slider(&BISHOP_DIRS, std::ptr::addr_of_mut!(BISHOP_M) as *mut Magic, &mut offset, &mut rng, KNOWN_BISHOP);
        debug_assert!(offset == TABLE_SIZE);
    });
}

#[inline(always)]
pub fn knight_attacks(sq: usize) -> u64 {
    unsafe { *(std::ptr::addr_of!(KNIGHT) as *const u64).add(sq & 63) }
}
#[inline(always)]
pub fn king_attacks(sq: usize) -> u64 {
    unsafe { *(std::ptr::addr_of!(KING) as *const u64).add(sq & 63) }
}
/// Casillas que ataca un peón de `color` situado en `sq`.
#[inline(always)]
pub fn pawn_attacks(color: usize, sq: usize) -> u64 {
    unsafe { *(std::ptr::addr_of!(PAWN) as *const u64).add(((color & 1) << 6) | (sq & 63)) }
}
#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    unsafe {
        let m = &*(std::ptr::addr_of!(ROOK_M) as *const Magic).add(sq & 63);
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        *(std::ptr::addr_of!(TABLE) as *const u64).add(m.offset + idx)
    }
}
#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    unsafe {
        let m = &*(std::ptr::addr_of!(BISHOP_M) as *const Magic).add(sq & 63);
        let idx = ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
        *(std::ptr::addr_of!(TABLE) as *const u64).add(m.offset + idx)
    }
}
#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

/// Imprime los magics encontrados (para incrustarlos y arrancar al instante).
pub fn dump_magics() {
    init();
    unsafe {
        for (name, ptr) in [("ROOK", std::ptr::addr_of!(ROOK_M) as *const Magic), ("BISHOP", std::ptr::addr_of!(BISHOP_M) as *const Magic)] {
            println!("const KNOWN_{}: Option<&[u64; 64]> = Some(&[", name);
            for sq in 0..64 {
                println!("    0x{:016X},", (*ptr.add(sq)).magic);
            }
            println!("]);");
        }
    }
}
// MAGICS_BEGIN
const KNOWN_ROOK: Option<&[u64; 64]> = Some(&[
    0x2080002080400010,
    0x00C0002001401000,
    0x2100110008402002,
    0x0880080081041000,
    0x0200020020041008,
    0x2300040008010012,
    0x0C00283004008201,
    0x0180010000407A80,
    0x0168800080400020,
    0x0010400040201000,
    0x1001002001001048,
    0x1001002408100100,
    0x0801000408010012,
    0x4001000209000400,
    0x08A20004C8020001,
    0x2002801145002280,
    0x0080860021004200,
    0x001000C009402002,
    0x00B0002004002800,
    0x100A808010020800,
    0x8101010008000410,
    0x0244008002000480,
    0x0000040010810208,
    0x2000020000448534,
    0x4104400480008033,
    0x0000810100204000,
    0x0440430900200010,
    0x4600240900100100,
    0x0060080080040080,
    0x0001000300080400,
    0x0004084400011002,
    0x0023040200008041,
    0x0580050043002080,
    0x0400804002802008,
    0x0001002001004010,
    0x1000200901001000,
    0x4410800801800C00,
    0xA012003806001004,
    0x0020100104008802,
    0x0004808402000041,
    0x0010400170898000,
    0x0080500020004004,
    0x1040408012020020,
    0x8010040008004040,
    0x2001080100110004,
    0x0000020004008080,
    0x0021010810040002,
    0x0800008C43020024,
    0x0000800021005100,
    0x0070201040008080,
    0x0000D04282006A00,
    0x0010014400080240,
    0x0001080110050100,
    0x0012000810240600,
    0x0402000801040200,
    0x028100108A004100,
    0x0050800300102045,
    0x8208210040120882,
    0x8010600101183441,
    0x020B000910006045,
    0x0241001002480005,
    0x0081000400880241,
    0x0000009008024124,
    0x0048122980410402,
]);
const KNOWN_BISHOP: Option<&[u64; 64]> = Some(&[
    0x0848020822040013,
    0x8010A40085821200,
    0x0008008430840822,
    0x0808048108040000,
    0x1304042100008104,
    0x5001012010204023,
    0x81048801B8200420,
    0x200A008084012000,
    0x0040102001042084,
    0x840A505042428020,
    0x0000700102202920,
    0x44101C0C10800002,
    0x0040040422000000,
    0x0180020802090202,
    0x4020020811041202,
    0x000104308C042000,
    0x4140661002424400,
    0x0028012008010460,
    0x0188062102002A00,
    0x0014004840102008,
    0x0105000290400002,
    0x8001022200410400,
    0x104A041918013446,
    0x008A000082008238,
    0x04A0060008100430,
    0x0008220008820801,
    0x2508041208005010,
    0x4008080200202020,
    0x2441001013004000,
    0x0030008060407000,
    0x4008108000420800,
    0x0012021050290100,
    0x0210080482200500,
    0xCC01112048100480,
    0x0020402806500440,
    0x00048E0080580080,
    0x0040102020020080,
    0x0028010440080807,
    0x4601041108008800,
    0x8040810E04104200,
    0x901210110400088A,
    0xA003080212081050,
    0x00C1004048401004,
    0x900000A014400800,
    0x0008021040405401,
    0x4020008206002090,
    0x0004190424030100,
    0x0424008A02026250,
    0x8004088250900040,
    0x1C00430088A04200,
    0x0001020094040001,
    0x8040210020880061,
    0x2010040450442032,
    0x0800840850044001,
    0x0004040802140004,
    0x0004080A04222020,
    0x8088802110022000,
    0x1081A10416114400,
    0x0205010A24060820,
    0x0000000720411080,
    0x1008000208430400,
    0x580C026028810840,
    0x802020441020A110,
    0x12C0022401020018,
]);
// MAGICS_END

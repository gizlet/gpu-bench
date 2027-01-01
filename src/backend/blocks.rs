//! Blocks of compressed textures, for the extensions that bring them. Most are
//! red on the left and green on the right.

/// Writes numbers bit by bit, the lowest one first.
#[derive(Default)]
pub struct Bits {
    pub bytes: [u8; 16],
    count: usize,
}

impl Bits {
    pub fn put(mut self, value: u32, bits: usize) -> Self {
        for i in 0..bits {
            let bit = value.checked_shr(i as u32).unwrap_or(0) & 1;
            self.bytes[self.count / 8] |= (bit as u8) << (self.count % 8);
            self.count += 1;
        }
        self
    }

    /// An index for each of the 16 texels, the same one for each half. The first may be shorter.
    pub fn halves(mut self, left: u32, right: u32, bits: usize, first: usize) -> Self {
        for i in 0..16 {
            self = self.put(if i % 4 < 2 { left } else { right }, if i == 0 { first } else { bits });
        }
        self
    }
}

pub const BC1: [u8; 8] = [0x00, 0xF8, 0xE0, 0x07, 0x50, 0x50, 0x50, 0x50];
/// Also a block of ETC2. Two of 255 in the other channels cannot be avoided.
pub const ETC1: [u8; 8] = [0xF0, 0x0F, 0x00, 0x00, 0, 0, 0, 0];

/// One channel that is 255 on one side and 0 on the other: BC4.
pub fn one_channel(left_is_full: bool) -> [u8; 8] {
    let (left, right) = if left_is_full { (0, 1) } else { (1, 0) };
    let bits = Bits::default().put(255, 8).put(0, 8).halves(left, right, 3, 3);
    std::array::from_fn(|i| bits.bytes[i])
}

pub fn behind(first: [u8; 8], second: [u8; 8]) -> [u8; 16] {
    std::array::from_fn(|i| if i < 8 { first[i] } else { second[i - 8] })
}

/// An alpha of 136 on the right.
pub fn bc2() -> [u8; 16] {
    behind([0xFF, 0x88, 0xFF, 0x88, 0xFF, 0x88, 0xFF, 0x88], BC1)
}

/// An alpha of 0 on the right.
pub fn bc3() -> [u8; 16] {
    behind(one_channel(true), BC1)
}

pub fn bc5() -> [u8; 16] {
    behind(one_channel(true), one_channel(false))
}

/// Mode 6: two colors with seven bits for each channel and one more for all,
/// then 16 steps between them.
pub fn bc7() -> [u8; 16] {
    let mut bits = Bits::default().put(1 << 6, 7);
    for (first, second) in [(127, 0), (0, 127), (0, 0), (127, 127)] {
        bits = bits.put(first, 7).put(second, 7);
    }
    bits.put(1, 1).put(1, 1).halves(0, 15, 4, 3).bytes
}

/// Half floats without a sign, in mode 11: ten bits for each channel. 495
/// stands for a red of 1.0 and 528 for a green of 2.0.
pub fn bc6h() -> [u8; 16] {
    let mut bits = Bits::default().put(3, 5);
    for v in [495, 0, 0, 0, 528, 0] {
        bits = bits.put(v, 10);
    }
    bits.halves(0, 15, 4, 3).bytes
}

/// A block of ASTC that has one color: 16 bits for each channel, as a fraction
/// or, with more range, as a half float.
pub fn astc(range: bool, color: [u16; 4]) -> [u8; 16] {
    let mut block = [0xFF; 16];
    (block[0], block[1]) = (0xFC, if range { 0xFF } else { 0xFD });
    for (i, c) in color.iter().enumerate() {
        block[8 + i * 2..10 + i * 2].copy_from_slice(&c.to_le_bytes());
    }
    block
}

/// The same from a color in eight bits.
pub fn astc_color(color: [u8; 4]) -> [u8; 16] {
    astc(false, color.map(|c| u16::from(c) * 257))
}

/// Whole numbers and simple fractions as half floats.
pub fn half(v: f32) -> u16 {
    let bits = v.to_bits();
    if v == 0.0 {
        return 0;
    }
    ((bits >> 16 & 0x8000) | (((bits >> 23 & 0xFF) + 15 - 127) << 10) | (bits >> 13 & 0x3FF)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!([0.25, 2.5, -1.0, 1.0, 16.0, 0.0].map(half), [0x3400, 0x4100, 0xBC00, 0x3C00, 0x4C00, 0]);
    }

    #[test]
    fn the_last_bit_of_a_block_is_the_last_one() {
        let count = |b: Bits| b.count;
        assert_eq!(count(Bits::default().put(0, 65).halves(0, 15, 4, 3)), 128);
        assert_eq!(one_channel(true), [255, 0, 0x40, 0x02, 0x24, 0x40, 0x02, 0x24]);
    }
}

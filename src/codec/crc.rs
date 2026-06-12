//! CRC-32 (as used by PNG) and Adler-32 (as used by zlib).

/// Lookup table for the reflected CRC-32 with polynomial 0xEDB88320.
const fn crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
}

const CRC_TABLE: [u32; 256] = crc_table();

/// CRC-32/ISO-HDLC over `data` (PNG chunk CRC).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc = CRC_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

const ADLER_MOD: u32 = 65_521;

/// Largest number of bytes that can be summed before `s2` could overflow
/// a u32 (zlib's NMAX), allowing the modulo to be deferred per chunk.
const ADLER_NMAX: usize = 5552;

/// Adler-32 checksum (zlib).
pub fn adler32(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(ADLER_NMAX) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= ADLER_MOD;
        s2 %= ADLER_MOD;
    }
    (s2 << 16) | s1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn crc32_empty() {
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn crc32_iend() {
        // CRC of the 4-byte chunk type "IEND" (constant in every PNG).
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
    }

    #[test]
    fn adler32_check_value() {
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn adler32_empty() {
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn adler32_long_input_deferred_modulo() {
        // Exercise the chunked (deferred modulo) path with > NMAX bytes.
        let data = vec![0xFFu8; 20_000];
        let mut s1: u64 = 1;
        let mut s2: u64 = 0;
        for &b in &data {
            s1 = (s1 + b as u64) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        assert_eq!(adler32(&data), ((s2 as u32) << 16) | s1 as u32);
    }
}

//! Minimal DEFLATE compression for PNG encoding (RFC 1950/1951).

use super::crc::adler32;
use super::inflate::{DIST_BASE, DIST_EXTRA, LEN_BASE, LEN_EXTRA};

const WINDOW: usize = 32_768;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const HASH_BITS: u32 = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
/// How many hash-chain candidates to try per position (greedy, "good
/// enough" setting; raising it trades speed for ratio).
const MAX_CHAIN: usize = 128;
const NO_POS: usize = usize::MAX;

/// LSB-first bit writer. Huffman codes must be fed through [`Self::huff`],
/// which reverses them so the MSB of the code enters the stream first;
/// plain extra-bit fields go through [`Self::bits`] LSB-first.
#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    buf: u32,
    cnt: u32,
}

impl BitWriter {
    fn bits(&mut self, value: u32, n: u32) {
        debug_assert!(n <= 16 && (n == 32 || value < (1 << n)));
        self.buf |= value << self.cnt;
        self.cnt += n;
        while self.cnt >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.cnt -= 8;
        }
    }

    fn huff(&mut self, code: u32, n: u32) {
        let mut rev = 0u32;
        for i in 0..n {
            rev |= ((code >> i) & 1) << (n - 1 - i);
        }
        self.bits(rev, n);
    }

    /// Pad to a byte boundary with zero bits and return the buffer.
    fn finish(mut self) -> Vec<u8> {
        if self.cnt > 0 {
            self.out.push(self.buf as u8);
        }
        self.out
    }
}

/// Fixed literal/length Huffman table: (code, bit length) per symbol,
/// built canonically from the RFC 1951 section 3.2.6 lengths.
fn fixed_litlen_codes() -> [(u16, u8); 288] {
    let mut lens = [0u8; 288];
    lens[..144].fill(8);
    lens[144..256].fill(9);
    lens[256..280].fill(7);
    lens[280..].fill(8);

    let mut bl_count = [0u16; 10];
    for &l in &lens {
        bl_count[l as usize] += 1;
    }
    let mut next_code = [0u16; 10];
    let mut code = 0u16;
    for bits in 1..10 {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }

    let mut table = [(0u16, 0u8); 288];
    for (sym, &l) in lens.iter().enumerate() {
        table[sym] = (next_code[l as usize], l);
        next_code[l as usize] += 1;
    }
    table
}

/// Map a match length (3..=258) to (symbol, extra bits value, extra bits count).
fn length_code(len: usize) -> (usize, u32, u32) {
    let mut i = LEN_BASE.len() - 1;
    while LEN_BASE[i] as usize > len {
        i -= 1;
    }
    (
        257 + i,
        (len - LEN_BASE[i] as usize) as u32,
        LEN_EXTRA[i] as u32,
    )
}

/// Map a distance (1..=32768) to (symbol, extra bits value, extra bits count).
fn dist_code(dist: usize) -> (usize, u32, u32) {
    let mut i = DIST_BASE.len() - 1;
    while DIST_BASE[i] as usize > dist {
        i -= 1;
    }
    (
        i,
        (dist - DIST_BASE[i] as usize) as u32,
        DIST_EXTRA[i] as u32,
    )
}

fn hash3(data: &[u8], i: usize) -> usize {
    let h = (data[i] as u32) << 16 | (data[i + 1] as u32) << 8 | data[i + 2] as u32;
    (h.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

/// Greedy LZ77 over a 32 KiB window, emitting one fixed-Huffman block.
fn deflate_fixed(data: &[u8]) -> Vec<u8> {
    let litlen = fixed_litlen_codes();
    let mut w = BitWriter::default();
    w.bits(1, 1); // BFINAL = 1
    w.bits(1, 2); // BTYPE = 01 (fixed Huffman)

    // Hash chains over 3-byte prefixes: head[h] = most recent position with
    // hash h, prev[p] = previous position with the same hash as p.
    let mut head = vec![NO_POS; HASH_SIZE];
    let mut prev = vec![NO_POS; data.len()];
    let insert = |head: &mut [usize], prev: &mut [usize], pos: usize| {
        if pos + MIN_MATCH <= data.len() {
            let h = hash3(data, pos);
            prev[pos] = head[h];
            head[h] = pos;
        }
    };

    let mut i = 0;
    while i < data.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + MIN_MATCH <= data.len() {
            let max_len = (data.len() - i).min(MAX_MATCH);
            let limit = i.saturating_sub(WINDOW);
            let mut cand = head[hash3(data, i)];
            let mut chain = 0;
            while cand != NO_POS && cand >= limit && chain < MAX_CHAIN {
                let mut l = 0;
                while l < max_len && data[cand + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = i - cand;
                    if l == max_len {
                        break;
                    }
                }
                if cand == 0 {
                    break;
                }
                cand = prev[cand];
                chain += 1;
            }
        }

        if best_len >= MIN_MATCH {
            let (sym, ev, eb) = length_code(best_len);
            let (code, bits) = litlen[sym];
            w.huff(code as u32, bits as u32);
            w.bits(ev, eb);
            let (dsym, dev, deb) = dist_code(best_dist);
            w.huff(dsym as u32, 5); // fixed distance codes: symbol == code, 5 bits
            w.bits(dev, deb);
            for p in i..i + best_len {
                insert(&mut head, &mut prev, p);
            }
            i += best_len;
        } else {
            let (code, bits) = litlen[data[i] as usize];
            w.huff(code as u32, bits as u32);
            insert(&mut head, &mut prev, i);
            i += 1;
        }
    }

    let (code, bits) = litlen[256];
    w.huff(code as u32, bits as u32); // end of block
    w.finish()
}

/// Encode `data` as stored (BTYPE=00) blocks of at most 65535 bytes each.
/// Used as a fallback when fixed-Huffman coding would expand the data.
fn deflate_stored(data: &[u8]) -> Vec<u8> {
    let n_blocks = data.len().div_ceil(65_535).max(1);
    let mut out = Vec::with_capacity(data.len() + 5 * n_blocks);
    let mut chunks = data.chunks(65_535).peekable();
    if chunks.peek().is_none() {
        // Empty input: a zero-length final stored block is legal.
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
        return out;
    }
    while let Some(chunk) = chunks.next() {
        let bfinal = if chunks.peek().is_none() { 1u8 } else { 0u8 };
        let len = chunk.len() as u16;
        out.push(bfinal); // BFINAL bit, BTYPE=00, padding to byte boundary
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

/// Compress `data` into a zlib stream (header + deflate + adler32).
/// Compression quality only needs to be reasonable, not optimal.
pub fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut deflated = deflate_fixed(data);
    // Incompressible input (e.g. noise) expands under fixed Huffman codes;
    // fall back to stored blocks, which cap overhead at 5 bytes per 64 KiB.
    let stored_size = data.len() + 5 * data.len().div_ceil(65_535).max(1);
    if deflated.len() > stored_size {
        deflated = deflate_stored(data);
    }
    let mut out = Vec::with_capacity(deflated.len() + 6);
    out.push(0x78); // CMF: deflate, 32 KiB window
    out.push(0x01); // FLG: 0x7801 = 31 * 991, no FDICT
    out.extend_from_slice(&deflated);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::super::inflate::zlib_decompress;
    use super::*;

    fn xorshift_bytes(n: usize, mut seed: u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed as u8
            })
            .collect()
    }

    fn patterned_bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| ((i * 7 + i / 13) % 256) as u8).collect()
    }

    #[test]
    fn roundtrip_sizes() {
        for n in [0usize, 1, 100, 65_535, 65_536, 200_000] {
            let pat = patterned_bytes(n);
            assert_eq!(
                zlib_decompress(&zlib_compress(&pat)).unwrap(),
                pat,
                "patterned, n = {n}"
            );
            let rnd = xorshift_bytes(n, 0x1234_5678_9ABC_DEF0 ^ n as u64);
            assert_eq!(
                zlib_decompress(&zlib_compress(&rnd)).unwrap(),
                rnd,
                "random, n = {n}"
            );
        }
    }

    #[test]
    fn roundtrip_misc_data() {
        let cases: Vec<Vec<u8>> = vec![
            b"hello hello hello".to_vec(),
            vec![0u8; 10_000],
            vec![0xAB; 70_000],
            b"abcabcabcabcabcabcabcabc".to_vec(),
            (0..=255u8).collect(),
            b"the quick brown fox jumps over the lazy dog. "
                .repeat(500)
                .to_vec(),
        ];
        for (i, data) in cases.iter().enumerate() {
            assert_eq!(
                &zlib_decompress(&zlib_compress(data)).unwrap(),
                data,
                "case {i}"
            );
        }
    }

    #[test]
    fn header_and_trailer() {
        let data = b"some data for header checking";
        let out = zlib_compress(data);
        assert_eq!(out[0], 0x78);
        assert_eq!(out[1], 0x01);
        assert_eq!((out[0] as u16 * 256 + out[1] as u16) % 31, 0);
        let trailer = u32::from_be_bytes(out[out.len() - 4..].try_into().unwrap());
        assert_eq!(trailer, adler32(data));
    }

    #[test]
    fn empty_input_is_valid_stream() {
        let out = zlib_compress(&[]);
        assert_eq!(zlib_decompress(&out).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn actually_compresses() {
        // Repetitive data must shrink substantially (real LZ77, not stored).
        let data = b"the quick brown fox jumps over the lazy dog. ".repeat(1000);
        let out = zlib_compress(&data);
        assert!(
            out.len() < data.len() / 10,
            "ratio too poor: {} -> {}",
            data.len(),
            out.len()
        );
        // A long run must compress to almost nothing.
        let run = vec![7u8; 100_000];
        let out = zlib_compress(&run);
        assert!(out.len() < 1000, "run compressed to {}", out.len());
    }

    #[test]
    fn incompressible_data_barely_expands() {
        // Stored fallback: noise must not grow more than 5 bytes / 64 KiB
        // plus the 6-byte zlib wrapper.
        let data = xorshift_bytes(200_000, 7);
        let out = zlib_compress(&data);
        let max = data.len() + 5 * data.len().div_ceil(65_535) + 6;
        assert!(out.len() <= max, "{} > {}", out.len(), max);
        assert_eq!(zlib_decompress(&out).unwrap(), data);
    }

    #[test]
    fn max_match_and_far_distances() {
        // Force matches of exactly MAX_MATCH and distances near the window edge.
        let mut data = xorshift_bytes(40_000, 99);
        let chunk = data[..300].to_vec();
        data.extend_from_slice(&chunk); // distance 40_000 > window in part
        let chunk = data[5..263].to_vec();
        data.extend_from_slice(&chunk); // 258-byte match candidate
        assert_eq!(zlib_decompress(&zlib_compress(&data)).unwrap(), data);
    }

    #[test]
    #[ignore = "requires python3 on PATH; run with: cargo test -- --ignored"]
    fn python_zlib_accepts_output() {
        let data = patterned_bytes(50_000);
        let compressed = zlib_compress(&data);
        let dir = std::env::temp_dir();
        let comp_path = dir.join("img2px_zlib_compress_test.zz");
        let orig_path = dir.join("img2px_zlib_compress_test.orig");
        std::fs::write(&comp_path, &compressed).unwrap();
        std::fs::write(&orig_path, &data).unwrap();
        let script = format!(
            "import sys, zlib\n\
             d = zlib.decompress(open(r'{}', 'rb').read())\n\
             o = open(r'{}', 'rb').read()\n\
             sys.exit(0 if d == o else 1)\n",
            comp_path.display(),
            orig_path.display()
        );
        let status = std::process::Command::new("python3")
            .arg("-c")
            .arg(&script)
            .status()
            .expect("failed to run python3");
        assert!(status.success(), "python3 zlib rejected our stream");
    }
}

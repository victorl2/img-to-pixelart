//! RFC 1950 (zlib) / RFC 1951 (DEFLATE) decompression.

/// Maximum bit length of any deflate Huffman code.
const MAX_BITS: usize = 15;

/// Default cap on decompressed output (~1 GiB) for the unbounded entry
/// points. DEFLATE expands up to ~1032x, so without a cap a small hostile
/// stream can force enormous allocations before any caller-side length check.
const MAX_OUTPUT: usize = 1 << 30;

/// Base match lengths for length symbols 257..=285.
pub(crate) const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for length symbols 257..=285.
pub(crate) const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Base distances for distance symbols 0..=29.
pub(crate) const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for distance symbols 0..=29.
pub(crate) const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Order in which code-length-code lengths are stored in a dynamic block.
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// LSB-first bit reader over a byte slice.
struct BitReader<'a> {
    data: &'a [u8],
    /// Index of the next unread byte.
    pos: usize,
    /// Bit buffer; bits are consumed from the low end.
    buf: u32,
    /// Number of valid bits in `buf`.
    cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            buf: 0,
            cnt: 0,
        }
    }

    /// Read `n` bits (0..=16) as an LSB-first integer.
    fn bits(&mut self, n: u32) -> Result<u32, String> {
        while self.cnt < n {
            let b = *self
                .data
                .get(self.pos)
                .ok_or("deflate: unexpected end of input")?;
            self.buf |= (b as u32) << self.cnt;
            self.cnt += 8;
            self.pos += 1;
        }
        let v = self.buf & ((1u32 << n) - 1);
        self.buf >>= n;
        self.cnt -= n;
        Ok(v)
    }

    fn bit(&mut self) -> Result<u32, String> {
        self.bits(1)
    }

    /// Discard buffered bits so reading continues at the next byte boundary.
    /// (`cnt` is always < 8 between reads, so `pos` already points there.)
    fn align(&mut self) {
        self.buf = 0;
        self.cnt = 0;
    }
}

/// Canonical Huffman decoding tables: code counts per bit length plus the
/// symbols sorted by (code length, symbol value).
struct Huffman {
    count: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl Huffman {
    /// Build from per-symbol code lengths (0 = symbol unused). Rejects
    /// over-subscribed codes; incomplete codes are allowed (any unassigned
    /// code simply fails to decode).
    fn new(lengths: &[u8]) -> Result<Huffman, String> {
        let mut count = [0u16; MAX_BITS + 1];
        for &l in lengths {
            if l as usize > MAX_BITS {
                return Err("deflate: code length exceeds 15 bits".into());
            }
            count[l as usize] += 1;
        }
        count[0] = 0;

        let mut left: i32 = 1;
        for &c in &count[1..] {
            left <<= 1;
            left -= c as i32;
            if left < 0 {
                return Err("deflate: over-subscribed Huffman code".into());
            }
        }

        // Starting index in `symbols` for each code length.
        let mut offs = [0usize; MAX_BITS + 1];
        for len in 1..MAX_BITS {
            offs[len + 1] = offs[len] + count[len] as usize;
        }
        let total = offs[MAX_BITS] + count[MAX_BITS] as usize;

        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize]] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Huffman { count, symbols })
    }

    /// Decode one symbol, reading bits MSB-of-code-first from the
    /// LSB-first bitstream.
    fn decode(&self, r: &mut BitReader) -> Result<u16, String> {
        let mut code: u32 = 0; // code accumulated so far
        let mut first: u32 = 0; // first code of the current length
        let mut index: usize = 0; // index of first symbol of current length
        for len in 1..=MAX_BITS {
            code |= r.bit()?;
            let cnt = self.count[len] as u32;
            if code < first + cnt {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += cnt as usize;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err("deflate: invalid Huffman code".into())
    }
}

/// Fixed literal/length code lengths (RFC 1951 section 3.2.6).
fn fixed_litlen_lengths() -> [u8; 288] {
    let mut lens = [0u8; 288];
    lens[..144].fill(8);
    lens[144..256].fill(9);
    lens[256..280].fill(7);
    lens[280..].fill(8);
    lens
}

fn fixed_tables() -> Result<(Huffman, Huffman), String> {
    let lit = Huffman::new(&fixed_litlen_lengths())?;
    let dist = Huffman::new(&[5u8; 32])?;
    Ok((lit, dist))
}

/// Read the dynamic-block header and build its two Huffman tables.
fn dynamic_tables(r: &mut BitReader) -> Result<(Huffman, Huffman), String> {
    let hlit = r.bits(5)? as usize + 257;
    let hdist = r.bits(5)? as usize + 1;
    let hclen = r.bits(4)? as usize + 4;
    if hlit > 286 {
        return Err("deflate: HLIT exceeds 286".into());
    }
    if hdist > 30 {
        return Err("deflate: HDIST exceeds 30".into());
    }

    let mut cl_lens = [0u8; 19];
    for &idx in CLEN_ORDER.iter().take(hclen) {
        cl_lens[idx] = r.bits(3)? as u8;
    }
    let cl_huff = Huffman::new(&cl_lens)?;

    // HLIT + HDIST code lengths form one continuous sequence; a code-16
    // repeat may cross the literal/distance boundary.
    let mut lens = vec![0u8; hlit + hdist];
    let mut i = 0;
    while i < lens.len() {
        let sym = cl_huff.decode(r)?;
        match sym {
            0..=15 => {
                lens[i] = sym as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err("deflate: repeat code with no previous length".into());
                }
                let prev = lens[i - 1];
                let rep = 3 + r.bits(2)? as usize;
                if i + rep > lens.len() {
                    return Err("deflate: code-length repeat overflows".into());
                }
                lens[i..i + rep].fill(prev);
                i += rep;
            }
            17 => {
                let rep = 3 + r.bits(3)? as usize;
                if i + rep > lens.len() {
                    return Err("deflate: code-length repeat overflows".into());
                }
                i += rep; // already zero
            }
            18 => {
                let rep = 11 + r.bits(7)? as usize;
                if i + rep > lens.len() {
                    return Err("deflate: code-length repeat overflows".into());
                }
                i += rep; // already zero
            }
            _ => return Err("deflate: invalid code-length symbol".into()),
        }
    }
    if lens[256] == 0 {
        return Err("deflate: missing end-of-block code".into());
    }

    let lit = Huffman::new(&lens[..hlit])?;
    let dist = Huffman::new(&lens[hlit..])?;
    Ok((lit, dist))
}

/// Error returned as soon as the output would exceed the caller's cap.
fn limit_err() -> String {
    "deflate: output exceeds size limit".into()
}

/// Decode one compressed block's symbols until end-of-block (256), erroring
/// before `out` would grow beyond `max_out` bytes.
fn inflate_block(
    r: &mut BitReader,
    out: &mut Vec<u8>,
    lit: &Huffman,
    dist: &Huffman,
    max_out: usize,
) -> Result<(), String> {
    loop {
        let sym = lit.decode(r)?;
        if sym < 256 {
            if out.len() >= max_out {
                return Err(limit_err());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let idx = sym as usize - 257;
            if idx >= LEN_BASE.len() {
                return Err("deflate: invalid length symbol".into());
            }
            let len = LEN_BASE[idx] as usize + r.bits(LEN_EXTRA[idx] as u32)? as usize;

            let dsym = dist.decode(r)? as usize;
            if dsym >= DIST_BASE.len() {
                return Err("deflate: invalid distance symbol".into());
            }
            let d = DIST_BASE[dsym] as usize + r.bits(DIST_EXTRA[dsym] as u32)? as usize;
            if d > out.len() {
                return Err("deflate: distance too far back".into());
            }
            if len > max_out - out.len() {
                return Err(limit_err());
            }
            // Byte-by-byte to handle overlapping copies (d < len).
            for _ in 0..len {
                out.push(out[out.len() - d]);
            }
        }
    }
}

/// Decompress a zlib stream (2-byte header, deflate body, adler32 trailer).
/// Verifies the adler32 checksum. Output is capped at ~1 GiB.
pub fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    zlib_decompress_limited(data, MAX_OUTPUT)
}

/// Like [`zlib_decompress`], but errors as soon as the decompressed output
/// would exceed `max_out` bytes (before the oversized data is materialized).
pub fn zlib_decompress_limited(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib: stream too short".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0F != 8 {
        return Err("zlib: unsupported compression method".into());
    }
    if cmf >> 4 > 7 {
        return Err("zlib: invalid window size".into());
    }
    if !(cmf as u16 * 256 + flg as u16).is_multiple_of(31) {
        return Err("zlib: header check failed".into());
    }
    if flg & 0x20 != 0 {
        return Err("zlib: preset dictionary not supported".into());
    }

    let body = &data[2..data.len() - 4];
    let out = inflate_limited(body, max_out)?;

    let mut trailer = [0u8; 4];
    trailer.copy_from_slice(&data[data.len() - 4..]);
    let stored = u32::from_be_bytes(trailer);
    if super::crc::adler32(&out) != stored {
        return Err("zlib: adler32 mismatch".into());
    }
    Ok(out)
}

/// Decompress a raw DEFLATE stream (stored, fixed and dynamic Huffman blocks).
/// Output is capped at ~1 GiB.
pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    inflate_limited(data, MAX_OUTPUT)
}

/// Like [`inflate`], but errors as soon as the decompressed output would
/// exceed `max_out` bytes (before the oversized data is materialized).
pub fn inflate_limited(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut r = BitReader::new(data);
    let mut out = Vec::new();
    loop {
        let bfinal = r.bit()?;
        let btype = r.bits(2)?;
        match btype {
            0 => {
                // Stored block: align, LEN u16 LE, NLEN = !LEN, raw bytes.
                r.align();
                if r.pos + 4 > data.len() {
                    return Err("deflate: truncated stored block header".into());
                }
                let len = u16::from_le_bytes([data[r.pos], data[r.pos + 1]]) as usize;
                let nlen = u16::from_le_bytes([data[r.pos + 2], data[r.pos + 3]]);
                if nlen != !(len as u16) {
                    return Err("deflate: stored block NLEN mismatch".into());
                }
                r.pos += 4;
                if r.pos + len > data.len() {
                    return Err("deflate: truncated stored block data".into());
                }
                if len > max_out - out.len() {
                    return Err(limit_err());
                }
                out.extend_from_slice(&data[r.pos..r.pos + len]);
                r.pos += len;
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_block(&mut r, &mut out, &lit, &dist, max_out)?;
            }
            2 => {
                let (lit, dist) = dynamic_tables(&mut r)?;
                inflate_block(&mut r, &mut out, &lit, &dist, max_out)?;
            }
            _ => return Err("deflate: invalid block type 11".into()),
        }
        if bfinal == 1 {
            return Ok(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test-local LSB-first bit writer for hand-crafting malformed streams.
    #[derive(Default)]
    struct W {
        out: Vec<u8>,
        buf: u32,
        cnt: u32,
    }

    impl W {
        fn bits(&mut self, v: u32, n: u32) {
            self.buf |= v << self.cnt;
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
        fn finish(mut self) -> Vec<u8> {
            if self.cnt > 0 {
                self.out.push(self.buf as u8);
            }
            self.out
        }
    }

    #[test]
    fn stored_block() {
        let data = [0x01, 0x03, 0x00, 0xfc, 0xff, b'a', b'b', b'c'];
        assert_eq!(inflate(&data).unwrap(), b"abc");
    }

    #[test]
    fn fixed_huffman_with_backrefs() {
        let data = [0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00];
        assert_eq!(inflate(&data).unwrap(), b"hello hello hello");
    }

    #[test]
    fn overlapping_backref_run() {
        // Fixed block: literal 'a', then length 100 at distance 1 -> "a" * 101.
        // Length symbol 279 (base 99, 4 extra bits) + extra 1 = 100; it sits
        // in the 256..280 fixed range, so its 7-bit code value is 279 - 256.
        let mut w = W::default();
        w.bits(1, 1); // BFINAL
        w.bits(1, 2); // BTYPE = 01
        w.huff(0x30 + b'a' as u32, 8); // literal 'a' (codes 0x30.. for 0..=143)
        w.huff(279 - 256, 7); // length symbol 279
        w.bits(1, 4); // extra bits -> length 100
        w.huff(0, 5); // distance symbol 0 -> distance 1
        w.huff(0, 7); // end of block (symbol 256)
        let out = inflate(&w.finish()).unwrap();
        assert_eq!(out, vec![b'a'; 101]);
    }

    #[test]
    fn python_zlib_cross_check() {
        // (orig, raw-deflate) pairs produced by python3 zlib.compressobj
        // at levels 0/1/6/9 (see tests/data/). Covers stored, fixed and
        // dynamic blocks, empty input and a 100 KiB stream.
        let cases: [(&[u8], &[u8]); 6] = [
            (
                include_bytes!("../../tests/data/s0_text.orig"),
                include_bytes!("../../tests/data/s0_text.deflate"),
            ),
            (
                include_bytes!("../../tests/data/s1_random.orig"),
                include_bytes!("../../tests/data/s1_random.deflate"),
            ),
            (
                include_bytes!("../../tests/data/s6_runs.orig"),
                include_bytes!("../../tests/data/s6_runs.deflate"),
            ),
            (
                include_bytes!("../../tests/data/s6_empty.orig"),
                include_bytes!("../../tests/data/s6_empty.deflate"),
            ),
            (
                include_bytes!("../../tests/data/s9_100k.orig"),
                include_bytes!("../../tests/data/s9_100k.deflate"),
            ),
            (
                include_bytes!("../../tests/data/s9_mixed.orig"),
                include_bytes!("../../tests/data/s9_mixed.deflate"),
            ),
        ];
        for (i, (orig, deflated)) in cases.iter().enumerate() {
            let out = inflate(deflated).unwrap_or_else(|e| panic!("case {i}: {e}"));
            assert_eq!(&out, orig, "case {i} mismatch");
        }
    }

    #[test]
    fn truncated_streams_err() {
        assert!(inflate(&[]).is_err());
        assert!(inflate(&[0x01]).is_err()); // stored header cut off
        assert!(inflate(&[0x01, 0x03, 0x00, 0xfc, 0xff, b'a']).is_err()); // stored data cut
        let hello = [0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00];
        for n in 1..hello.len() {
            assert!(inflate(&hello[..n]).is_err(), "prefix of {n} bytes");
        }
    }

    #[test]
    fn bad_nlen_err() {
        let data = [0x01, 0x03, 0x00, 0x00, 0x00, b'a', b'b', b'c'];
        assert!(inflate(&data).is_err());
    }

    #[test]
    fn btype_11_err() {
        assert!(inflate(&[0x07]).is_err()); // BFINAL=1, BTYPE=11
    }

    #[test]
    fn distance_beyond_output_err() {
        // Fixed block: literal 'a', then length 3 at distance 2 (> 1 byte out).
        let mut w = W::default();
        w.bits(1, 1);
        w.bits(1, 2);
        w.huff(0x30 + b'a' as u32, 8);
        w.huff(257 - 256, 7); // length 3
        w.huff(1, 5); // distance symbol 1 -> distance 2
        w.huff(0, 7); // end of block
        assert!(inflate(&w.finish()).is_err());
    }

    #[test]
    fn oversized_hlit_err() {
        // Dynamic block with HLIT = 30 + 257 = 287 > 286.
        let mut w = W::default();
        w.bits(1, 1); // BFINAL
        w.bits(2, 2); // BTYPE = 10
        w.bits(30, 5); // HLIT
        w.bits(0, 5); // HDIST
        w.bits(0, 4); // HCLEN
        w.bits(0, 16); // padding so reads don't hit EOF first
        assert!(inflate(&w.finish()).is_err());
    }

    #[test]
    fn zlib_decompress_ok() {
        // python3: zlib.compress(b"hello hello hello") - standard stream.
        let mut stream = vec![0x78, 0x9c];
        stream.extend_from_slice(&[0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00]);
        stream.extend_from_slice(&super::super::crc::adler32(b"hello hello hello").to_be_bytes());
        assert_eq!(zlib_decompress(&stream).unwrap(), b"hello hello hello");
    }

    #[test]
    fn zlib_bad_header_err() {
        assert!(zlib_decompress(&[]).is_err());
        assert!(zlib_decompress(&[0x78]).is_err());
        // wrong method (7 instead of 8)
        assert!(zlib_decompress(&[0x77, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]).is_err());
        // FCHECK failure
        assert!(zlib_decompress(&[0x78, 0x02, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]).is_err());
        // FDICT set (0x78 0xBA passes the %31 check with bit 5 of FLG set)
        let mut found_fdict = false;
        for flg in 0u16..256 {
            let flg = flg as u8;
            if (0x78u16 * 256 + flg as u16).is_multiple_of(31) && flg & 0x20 != 0 {
                let s = [0x78, flg, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01];
                assert!(zlib_decompress(&s).is_err());
                found_fdict = true;
            }
        }
        assert!(found_fdict);
    }

    #[test]
    fn zlib_adler_mismatch_err() {
        let mut stream = vec![0x78, 0x9c];
        stream.extend_from_slice(&[0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00]);
        stream.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(zlib_decompress(&stream).is_err());
    }

    /// Fixed-Huffman stream expanding to 1 + 258 * `n` bytes of 'a': one
    /// literal followed by `n` length-258 back-references at distance 1.
    fn high_ratio_stream(n: usize) -> Vec<u8> {
        let mut w = W::default();
        w.bits(1, 1); // BFINAL
        w.bits(1, 2); // BTYPE = 01
        w.huff(0x30 + b'a' as u32, 8); // literal 'a'
        for _ in 0..n {
            w.huff(0xC0 + (285 - 280), 8); // length symbol 285 -> 258, no extra
            w.huff(0, 5); // distance symbol 0 -> distance 1
        }
        w.huff(0, 7); // end of block (symbol 256)
        w.finish()
    }

    #[test]
    fn inflate_limited_caps_backref_amplification() {
        // ~6.7 KB of input expanding to ~1 MB; a small cap must error out
        // without materializing the output.
        let stream = high_ratio_stream(4096);
        let full = 1 + 258 * 4096;
        let e = inflate_limited(&stream, 1000).unwrap_err();
        assert!(e.contains("size limit"), "got: {e}");
        assert!(inflate_limited(&stream, full - 1).is_err());
        let out = inflate_limited(&stream, full).unwrap();
        assert_eq!(out.len(), full);
        assert!(out.iter().all(|&b| b == b'a'));
    }

    #[test]
    fn inflate_limited_caps_literals_and_stored() {
        // Literal pushes: "hello hello hello" is 17 bytes of fixed-block
        // literals + backrefs.
        let hello = [0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00];
        assert!(inflate_limited(&hello, 16).is_err());
        assert_eq!(inflate_limited(&hello, 17).unwrap(), b"hello hello hello");
        // Stored block: 3 raw bytes.
        let stored = [0x01, 0x03, 0x00, 0xfc, 0xff, b'a', b'b', b'c'];
        assert!(inflate_limited(&stored, 2).is_err());
        assert_eq!(inflate_limited(&stored, 3).unwrap(), b"abc");
        assert!(inflate_limited(&stored, 0).is_err());
    }

    #[test]
    fn zlib_decompress_limited_caps_output() {
        let mut stream = vec![0x78, 0x9c];
        stream.extend_from_slice(&[0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00]);
        stream.extend_from_slice(&super::super::crc::adler32(b"hello hello hello").to_be_bytes());
        let e = zlib_decompress_limited(&stream, 5).unwrap_err();
        assert!(e.contains("size limit"), "got: {e}");
        assert_eq!(
            zlib_decompress_limited(&stream, 17).unwrap(),
            b"hello hello hello"
        );
        // Unlimited entry point still works (delegates with the default cap).
        assert_eq!(zlib_decompress(&stream).unwrap(), b"hello hello hello");
    }

    #[test]
    fn hostile_garbage_never_panics() {
        // Deterministic pseudo-random fuzz: must return (Ok or Err), not panic.
        let mut x: u64 = 0x243F_6A88_85A3_08D3;
        for len in [0usize, 1, 2, 3, 7, 16, 64, 257, 1024] {
            for _ in 0..50 {
                let buf: Vec<u8> = (0..len)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x as u8
                    })
                    .collect();
                let _ = inflate(&buf);
                let _ = zlib_decompress(&buf);
                let _ = inflate_limited(&buf, 0);
                let _ = inflate_limited(&buf, 64);
                let _ = zlib_decompress_limited(&buf, 0);
                let _ = zlib_decompress_limited(&buf, 64);
            }
        }
    }
}

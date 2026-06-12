//! Baseline JPEG (SOF0) decoding, from scratch.

use crate::image::{Image, ImageError};

fn err(msg: impl Into<String>) -> ImageError {
    ImageError(msg.into())
}

/// Zigzag scan position -> natural (row-major) coefficient index.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// ---------------------------------------------------------------------------
// Huffman tables (T.81 Annex C construction, Annex F DECODE procedure)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Huffman {
    /// Smallest code of each length (index 1..=16); meaningless if no codes.
    mincode: [i32; 17],
    /// Largest code of each length, or -1 if no codes of that length.
    maxcode: [i32; 17],
    /// Index into `values` of the first value with a code of each length.
    valptr: [usize; 17],
    values: Vec<u8>,
}

impl Huffman {
    /// Build a canonical table from BITS (16 counts) and HUFFVAL.
    fn build(bits: &[u8; 16], values: Vec<u8>) -> Result<Huffman, ImageError> {
        let mut h = Huffman {
            mincode: [0; 17],
            maxcode: [-1; 17],
            valptr: [0; 17],
            values,
        };
        let mut code: i32 = 0;
        let mut k = 0usize;
        for l in 1..=16usize {
            let n = bits[l - 1] as i32;
            if n > 0 {
                h.valptr[l] = k;
                h.mincode[l] = code;
                code += n;
                h.maxcode[l] = code - 1;
                k += n as usize;
            }
            if code > (1 << l) {
                return Err(err("jpeg: invalid Huffman table (code length overflow)"));
            }
            code <<= 1;
        }
        if k != h.values.len() {
            return Err(err("jpeg: Huffman table value count mismatch"));
        }
        Ok(h)
    }

    /// Decode one symbol from the bit stream.
    fn decode(&self, br: &mut BitReader) -> Result<u8, ImageError> {
        let mut code: i32 = 0;
        for l in 1..=16usize {
            code = (code << 1) | br.read_bit()? as i32;
            if code <= self.maxcode[l] {
                let off = code - self.mincode[l];
                if off < 0 {
                    break;
                }
                return self
                    .values
                    .get(self.valptr[l] + off as usize)
                    .copied()
                    .ok_or_else(|| err("jpeg: corrupt Huffman table"));
            }
        }
        Err(err("jpeg: invalid Huffman code in scan data"))
    }
}

// ---------------------------------------------------------------------------
// Entropy-coded data bit reader (MSB-first, 0xFF 0x00 byte stuffing)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> BitReader<'a> {
        BitReader {
            data,
            pos,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u32, ImageError> {
        if self.bit_cnt == 0 {
            let b = match self.data.get(self.pos) {
                Some(&b) => b,
                None => return Err(err("jpeg: scan data truncated")),
            };
            self.pos += 1;
            if b == 0xFF {
                match self.data.get(self.pos) {
                    Some(0x00) => self.pos += 1, // stuffed byte: data 0xFF
                    Some(&m) => {
                        // A real marker terminates the entropy data.
                        self.pos -= 1;
                        return Err(err(format!(
                            "jpeg: scan data ended early at marker 0xFF{m:02X}"
                        )));
                    }
                    None => return Err(err("jpeg: scan data truncated")),
                }
            }
            self.bit_buf = b as u32;
            self.bit_cnt = 8;
        }
        self.bit_cnt -= 1;
        Ok((self.bit_buf >> self.bit_cnt) & 1)
    }

    /// Read `n` bits MSB-first as an unsigned value.
    fn receive(&mut self, n: u32) -> Result<i32, ImageError> {
        let mut v = 0i32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()? as i32;
        }
        Ok(v)
    }

    /// Byte-align and consume the expected restart marker RSTn (n = expected).
    fn restart(&mut self, expected: u8) -> Result<(), ImageError> {
        self.bit_cnt = 0; // discard padding bits
        let mut p = self.pos;
        // Skip optional 0xFF fill bytes preceding the marker.
        while p + 1 < self.data.len() && self.data[p] == 0xFF && self.data[p + 1] == 0xFF {
            p += 1;
        }
        if p + 1 >= self.data.len() {
            return Err(err("jpeg: scan data truncated at restart marker"));
        }
        let m = self.data[p + 1];
        if self.data[p] != 0xFF || !(0xD0..=0xD7).contains(&m) {
            return Err(err("jpeg: expected restart marker in scan data"));
        }
        if m != 0xD0 + expected {
            return Err(err(format!(
                "jpeg: restart marker out of sequence (expected RST{}, found RST{})",
                expected,
                m - 0xD0
            )));
        }
        self.pos = p + 2;
        Ok(())
    }
}

/// Upsample one component plane to full image resolution.
///
/// For 2x ratios this uses the same triangle filter (3:1 weights, exact
/// rounding biases, edge replication) as libjpeg's "fancy" upsampling, so the
/// output matches libjpeg-decoded references closely even on sharp chroma
/// edges. Mirroring libjpeg's upsampler selection (jdsample.c), the
/// horizontally-filtered paths are only taken when the downsampled width is
/// greater than 2; below that libjpeg falls back to plain pixel replication,
/// and so do we. Ratios other than 2 (e.g. 3, 4 from 4:1:1) use replication,
/// matching libjpeg's `int_upsample`. `pw` is the (MCU-padded) plane stride;
/// `cw` x `ch` is the true component size — padding samples are never read.
#[allow(clippy::too_many_arguments)]
fn upsample(
    plane: &[u8],
    pw: usize,
    cw: usize,
    ch: usize,
    rx: usize,
    ry: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    let sample = |x: usize, y: usize| plane[y * pw + x] as i32;
    // libjpeg only uses the "fancy" (triangle) horizontal filter when the
    // downsampled width exceeds 2; otherwise it replicates pixels.
    let fancy = cw > 2;
    match (rx, ry) {
        (1, 1) => {
            for y in 0..height {
                for x in 0..width {
                    out[y * width + x] = plane[y * pw + x];
                }
            }
        }
        (2, 1) if fancy => {
            // out[2k]   = (3*in[k] + in[k-1] + 1) >> 2
            // out[2k+1] = (3*in[k] + in[k+1] + 2) >> 2
            for y in 0..height {
                for x in 0..width {
                    let k = x / 2;
                    let v = if x % 2 == 0 {
                        (3 * sample(k, y) + sample(k.saturating_sub(1), y) + 1) >> 2
                    } else {
                        (3 * sample(k, y) + sample((k + 1).min(cw - 1), y) + 2) >> 2
                    };
                    out[y * width + x] = v as u8;
                }
            }
        }
        (1, 2) => {
            for y in 0..height {
                let r = y / 2;
                let (adj, bias) = if y % 2 == 0 {
                    (r.saturating_sub(1), 1)
                } else {
                    ((r + 1).min(ch - 1), 2)
                };
                for x in 0..width {
                    out[y * width + x] = ((3 * sample(x, r) + sample(x, adj) + bias) >> 2) as u8;
                }
            }
        }
        (2, 2) if fancy => {
            // Vertical 3:1 column sums, then horizontal 3:1 with /16 rounding.
            let mut colsum = vec![0i32; cw];
            for y in 0..height {
                let r = y / 2;
                let adj = if y % 2 == 0 {
                    r.saturating_sub(1)
                } else {
                    (r + 1).min(ch - 1)
                };
                for (k, cs) in colsum.iter_mut().enumerate() {
                    *cs = 3 * sample(k, r) + sample(k, adj);
                }
                for x in 0..width {
                    let k = x / 2;
                    let v = if x % 2 == 0 {
                        (3 * colsum[k] + colsum[k.saturating_sub(1)] + 8) >> 4
                    } else {
                        (3 * colsum[k] + colsum[(k + 1).min(cw - 1)] + 7) >> 4
                    };
                    out[y * width + x] = v as u8;
                }
            }
        }
        _ => {
            // Pixel replication: 2x ratios at downsampled width <= 2 (libjpeg's
            // h2v1_upsample / h2v2_upsample) and ratios 3, 4 (int_upsample).
            for y in 0..height {
                for x in 0..width {
                    out[y * width + x] = plane[(y / ry) * pw + x / rx];
                }
            }
        }
    }
    out
}

/// How the decoded component planes map to output colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColorModel {
    Grayscale,
    YCbCr,
    Rgb,
}

/// Decide the color interpretation of a scan, following libjpeg's heuristic
/// (jdmaster.c): an Adobe APP14 transform byte takes precedence (0 = no
/// transform, i.e. RGB; 1 = YCbCr; anything else is treated as YCbCr);
/// without APP14, ASCII 'R','G','B' component IDs mark an RGB-coded JPEG.
fn color_model(n_comps: usize, app14_transform: Option<u8>, comp_ids: &[u8]) -> ColorModel {
    if n_comps == 1 {
        return ColorModel::Grayscale;
    }
    match app14_transform {
        Some(0) => ColorModel::Rgb,
        Some(_) => ColorModel::YCbCr,
        None if comp_ids == b"RGB" => ColorModel::Rgb,
        None => ColorModel::YCbCr,
    }
}

/// T.81 EXTEND: sign-extend a `t`-bit magnitude value.
fn extend(v: i32, t: u32) -> i32 {
    if t == 0 {
        return 0;
    }
    if v < (1 << (t - 1)) {
        v - (1 << t) + 1
    } else {
        v
    }
}

// ---------------------------------------------------------------------------
// Frame / scan structures
// ---------------------------------------------------------------------------

struct FrameComp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
}

struct Frame {
    width: usize,
    height: usize,
    comps: Vec<FrameComp>,
}

/// One component's state during the scan.
struct ScanComp {
    h: usize,
    v: usize,
    qtable: [u16; 64],
    dc: Huffman,
    ac: Huffman,
    pred: i32,
    /// Decoded plane, padded to whole MCUs: `pw` x `ph` samples.
    plane: Vec<u8>,
    pw: usize,
}

fn read_u16(data: &[u8], pos: usize) -> Result<usize, ImageError> {
    match data.get(pos..pos + 2) {
        Some(s) => Ok(((s[0] as usize) << 8) | s[1] as usize),
        None => Err(err("jpeg: unexpected end of file")),
    }
}

/// Decode one 8x8 block: Huffman + RLE -> dequantize -> de-zigzag -> IDCT,
/// writing 8-bit samples into the component plane at (x0, y0).
#[allow(clippy::too_many_arguments)]
fn decode_block(
    br: &mut BitReader,
    sc: &mut ScanComp,
    cos_tab: &[[f64; 8]; 8],
    x0: usize,
    y0: usize,
) -> Result<(), ImageError> {
    let mut zz = [0i32; 64];

    // DC coefficient.
    let t = sc.dc.decode(br)? as u32;
    if t > 15 {
        return Err(err("jpeg: invalid DC coefficient category"));
    }
    let diff = extend(br.receive(t)?, t);
    sc.pred = sc.pred.wrapping_add(diff);
    zz[0] = sc.pred;

    // AC coefficients (run-length coded, zigzag order).
    let mut k = 1usize;
    while k <= 63 {
        let rs = sc.ac.decode(br)?;
        let r = (rs >> 4) as usize;
        let s = (rs & 0x0F) as u32;
        if s == 0 {
            if r == 15 {
                k += 16; // ZRL: sixteen zeros
                continue;
            }
            break; // EOB
        }
        k += r;
        if k > 63 {
            return Err(err("jpeg: AC coefficient run exceeds block"));
        }
        zz[k] = extend(br.receive(s)?, s);
        k += 1;
    }

    // Dequantize in zigzag order, de-zigzag into natural order.
    let mut coef = [0i32; 64];
    for i in 0..64 {
        coef[ZIGZAG[i]] = zz[i] * sc.qtable[i] as i32;
    }

    // Separable IDCT (f64), level shift, clamp, store.
    let mut tmp = [0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut s = 0.0;
            for u in 0..8 {
                s += cos_tab[x][u] * coef[v * 8 + u] as f64;
            }
            tmp[v * 8 + x] = s;
        }
    }
    for (y, tab_row) in cos_tab.iter().enumerate() {
        let row = (y0 + y) * sc.pw + x0;
        for x in 0..8 {
            let mut s = 0.0;
            for (v, t) in tab_row.iter().enumerate() {
                s += t * tmp[v * 8 + x];
            }
            sc.plane[row + x] = (s.round() + 128.0).clamp(0.0, 255.0) as u8;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// Decode a baseline (sequential DCT, Huffman) JPEG/JFIF file.
/// Progressive (SOF2), arithmetic-coded, lossless and CMYK/YCCK (4-component)
/// JPEGs are rejected with a clear error. Restart markers, sampling factors
/// H,V in 1..=4 (4:4:4 / 4:2:2 / 4:2:0 / 4:1:1 / ...), and RGB-coded JPEGs
/// (Adobe APP14 transform 0 or 'R','G','B' component IDs) are supported.
pub fn decode(data: &[u8]) -> Result<Image, ImageError> {
    if data.len() < 2 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(err("jpeg: missing SOI marker"));
    }
    let mut pos = 2usize;

    let mut qtables: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dc_tables: [Option<Huffman>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<Huffman>; 4] = [None, None, None, None];
    let mut restart_interval = 0usize;
    let mut frame: Option<Frame> = None;
    let mut app14_transform: Option<u8> = None;

    loop {
        // Markers are 0xFF (one or more fill 0xFF allowed) + a non-zero code.
        if data.get(pos) != Some(&0xFF) {
            return Err(err("jpeg: expected marker"));
        }
        while data.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let marker = match data.get(pos) {
            Some(&m) if m != 0x00 => m,
            Some(_) => return Err(err("jpeg: invalid marker 0xFF00 in header")),
            None => return Err(err("jpeg: unexpected end of file")),
        };
        pos += 1;

        match marker {
            0xD9 => return Err(err("jpeg: reached EOI without image data")),
            0x01 | 0xD0..=0xD7 => return Err(err("jpeg: unexpected standalone marker in header")),
            0xC2 => return Err(err("jpeg: progressive JPEG (SOF2) is not supported")),
            0xC9..=0xCC => return Err(err("jpeg: arithmetic coding is not supported")),
            0xC3 | 0xC5..=0xC7 | 0xCD..=0xCF => {
                return Err(err(format!(
                    "jpeg: unsupported encoding process (SOF marker 0xFF{marker:02X}); \
                     only baseline sequential is supported"
                )))
            }
            _ => {}
        }

        let seg_len = read_u16(data, pos)?;
        if seg_len < 2 || pos + seg_len > data.len() {
            return Err(err("jpeg: segment length exceeds file size"));
        }
        let seg = &data[pos + 2..pos + seg_len];
        let seg_end = pos + seg_len;

        match marker {
            0xEE => {
                // APP14: Adobe color-transform hint. Data is 'Adobe', a
                // 2-byte version, 2x2 flag bytes, then the transform code
                // (segment offset 11): 0 = none (RGB/CMYK), 1 = YCbCr,
                // 2 = YCCK.
                if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                    app14_transform = Some(seg[11]);
                }
            }
            0xE0..=0xED | 0xEF | 0xFE => {} // other APPn / COM: skip
            0xDB => {
                // DQT: one or more quantization tables.
                let mut p = 0usize;
                while p < seg.len() {
                    let pq = (seg[p] >> 4) as usize;
                    let tq = (seg[p] & 0x0F) as usize;
                    p += 1;
                    if tq > 3 || pq > 1 {
                        return Err(err("jpeg: invalid quantization table header"));
                    }
                    let n = if pq == 0 { 64 } else { 128 };
                    if p + n > seg.len() {
                        return Err(err("jpeg: truncated quantization table"));
                    }
                    let mut q = [0u16; 64];
                    for (i, slot) in q.iter_mut().enumerate() {
                        *slot = if pq == 0 {
                            seg[p + i] as u16
                        } else {
                            ((seg[p + 2 * i] as u16) << 8) | seg[p + 2 * i + 1] as u16
                        };
                    }
                    qtables[tq] = Some(q);
                    p += n;
                }
            }
            0xC4 => {
                // DHT: one or more Huffman tables.
                let mut p = 0usize;
                while p < seg.len() {
                    if p + 17 > seg.len() {
                        return Err(err("jpeg: truncated Huffman table"));
                    }
                    let tc = (seg[p] >> 4) as usize;
                    let th = (seg[p] & 0x0F) as usize;
                    if tc > 1 || th > 3 {
                        return Err(err("jpeg: invalid Huffman table header"));
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[p + 1..p + 17]);
                    let total: usize = bits.iter().map(|&b| b as usize).sum();
                    if total > 256 || p + 17 + total > seg.len() {
                        return Err(err("jpeg: truncated Huffman table values"));
                    }
                    let values = seg[p + 17..p + 17 + total].to_vec();
                    let table = Huffman::build(&bits, values)?;
                    if tc == 0 {
                        dc_tables[th] = Some(table);
                    } else {
                        ac_tables[th] = Some(table);
                    }
                    p += 17 + total;
                }
            }
            0xDD => {
                if seg.len() < 2 {
                    return Err(err("jpeg: truncated DRI segment"));
                }
                restart_interval = ((seg[0] as usize) << 8) | seg[1] as usize;
            }
            0xC0 | 0xC1 => {
                // SOF0 / SOF1 (extended sequential decodes identically).
                if frame.is_some() {
                    return Err(err("jpeg: multiple SOF markers"));
                }
                if seg.len() < 6 {
                    return Err(err("jpeg: truncated SOF segment"));
                }
                let precision = seg[0];
                if precision != 8 {
                    return Err(err(format!(
                        "jpeg: unsupported sample precision {precision} (only 8-bit)"
                    )));
                }
                let height = ((seg[1] as usize) << 8) | seg[2] as usize;
                let width = ((seg[3] as usize) << 8) | seg[4] as usize;
                let nf = seg[5] as usize;
                if width == 0 || height == 0 {
                    return Err(err("jpeg: zero image dimensions in SOF"));
                }
                if nf == 4 {
                    return Err(err("jpeg: 4-component (CMYK/YCCK) JPEG is not supported"));
                }
                if nf != 1 && nf != 3 {
                    return Err(err(format!(
                        "jpeg: unsupported component count {nf} (only 1 or 3)"
                    )));
                }
                if seg.len() < 6 + 3 * nf {
                    return Err(err("jpeg: truncated SOF component list"));
                }
                let mut comps = Vec::with_capacity(nf);
                for c in 0..nf {
                    let id = seg[6 + 3 * c];
                    let hv = seg[7 + 3 * c];
                    let tq = (seg[8 + 3 * c] & 0x0F) as usize;
                    let (mut h, mut v) = ((hv >> 4) as usize, (hv & 0x0F) as usize);
                    if nf == 1 {
                        // A single-component scan is non-interleaved: the MCU
                        // is one data unit, sampling factors are irrelevant.
                        h = 1;
                        v = 1;
                    }
                    // T.81 B.2.2: H and V are 1..=4.
                    if !(1..=4).contains(&h) || !(1..=4).contains(&v) || tq > 3 {
                        return Err(err("jpeg: unsupported sampling factors in SOF"));
                    }
                    comps.push(FrameComp { id, h, v, tq });
                }
                // Every component must upsample by an integral ratio (libjpeg
                // has the same restriction: no fractional sampling).
                let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
                let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
                if comps.iter().any(|c| hmax % c.h != 0 || vmax % c.v != 0) {
                    return Err(err(
                        "jpeg: fractional sampling ratios in SOF are not supported",
                    ));
                }
                frame = Some(Frame {
                    width,
                    height,
                    comps,
                });
            }
            0xDA => {
                // SOS: scan header, then entropy-coded data.
                let f = frame.as_ref().ok_or_else(|| err("jpeg: SOS before SOF"))?;
                if seg.is_empty() {
                    return Err(err("jpeg: truncated SOS segment"));
                }
                let ns = seg[0] as usize;
                if ns != f.comps.len() {
                    return Err(err(
                        "jpeg: only a single interleaved scan (Ns == Nf) is supported",
                    ));
                }
                if seg.len() < 1 + 2 * ns + 3 {
                    return Err(err("jpeg: truncated SOS segment"));
                }
                let hmax = f.comps.iter().map(|c| c.h).max().unwrap_or(1);
                let vmax = f.comps.iter().map(|c| c.v).max().unwrap_or(1);
                let mcus_x = f.width.div_ceil(8 * hmax);
                let mcus_y = f.height.div_ceil(8 * vmax);

                // Build per-component scan state in scan order.
                let mut scs: Vec<ScanComp> = Vec::with_capacity(ns);
                let mut blocks_per_mcu = 0usize;
                for s in 0..ns {
                    let cid = seg[1 + 2 * s];
                    let td = (seg[2 + 2 * s] >> 4) as usize;
                    let ta = (seg[2 + 2 * s] & 0x0F) as usize;
                    let fc = f
                        .comps
                        .iter()
                        .find(|c| c.id == cid)
                        .ok_or_else(|| err("jpeg: SOS references unknown component"))?;
                    if td > 3 || ta > 3 {
                        return Err(err("jpeg: invalid Huffman table selector in SOS"));
                    }
                    let dc = dc_tables[td]
                        .clone()
                        .ok_or_else(|| err("jpeg: missing DC Huffman table"))?;
                    let ac = ac_tables[ta]
                        .clone()
                        .ok_or_else(|| err("jpeg: missing AC Huffman table"))?;
                    let qtable =
                        qtables[fc.tq].ok_or_else(|| err("jpeg: missing quantization table"))?;
                    blocks_per_mcu += fc.h * fc.v;
                    scs.push(ScanComp {
                        h: fc.h,
                        v: fc.v,
                        qtable,
                        dc,
                        ac,
                        pred: 0,
                        plane: Vec::new(), // allocated after the size check
                        pw: mcus_x * fc.h * 8,
                    });
                }

                // Plausibility check before any large allocation: every block
                // costs at least 2 bits (1-bit DC symbol + 1-bit EOB), so the
                // remaining file must hold at least this much entropy data.
                let scan_start = seg_end;
                let total_mcus = mcus_x.saturating_mul(mcus_y);
                let min_bits = total_mcus.saturating_mul(blocks_per_mcu).saturating_mul(2);
                let avail_bits = (data.len() - scan_start).saturating_mul(8);
                if min_bits > avail_bits {
                    return Err(err("jpeg: scan data too short for image dimensions"));
                }
                for sc in &mut scs {
                    sc.plane = vec![0u8; sc.pw * mcus_y * sc.v * 8];
                }

                // Precompute IDCT cosine table:
                // cos_tab[x][u] = C(u)/2 * cos((2x+1) * u * pi / 16), C(0)=1/sqrt(2).
                let mut cos_tab = [[0f64; 8]; 8];
                for (x, row) in cos_tab.iter_mut().enumerate() {
                    for (u, e) in row.iter_mut().enumerate() {
                        let c = if u == 0 {
                            std::f64::consts::FRAC_1_SQRT_2
                        } else {
                            1.0
                        };
                        *e = c / 2.0
                            * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
                    }
                }

                // MCU loop.
                let mut br = BitReader::new(data, scan_start);
                let mut mcu = 0usize;
                let mut rst = 0u8;
                for my in 0..mcus_y {
                    for mx in 0..mcus_x {
                        if restart_interval > 0 && mcu > 0 && mcu.is_multiple_of(restart_interval) {
                            br.restart(rst)?;
                            rst = (rst + 1) % 8;
                            for sc in &mut scs {
                                sc.pred = 0;
                            }
                        }
                        for sc in &mut scs {
                            for by in 0..sc.v {
                                for bx in 0..sc.h {
                                    let x0 = (mx * sc.h + bx) * 8;
                                    let y0 = (my * sc.v + by) * 8;
                                    decode_block(&mut br, sc, &cos_tab, x0, y0)?;
                                }
                            }
                        }
                        mcu += 1;
                    }
                }

                // Upsample each component to full resolution, then convert.
                let full: Vec<Vec<u8>> = scs
                    .iter()
                    .map(|sc| {
                        let cw = (f.width * sc.h).div_ceil(hmax);
                        let ch = (f.height * sc.v).div_ceil(vmax);
                        upsample(
                            &sc.plane,
                            sc.pw,
                            cw,
                            ch,
                            hmax / sc.h,
                            vmax / sc.v,
                            f.width,
                            f.height,
                        )
                    })
                    .collect();

                let ids: Vec<u8> = f.comps.iter().map(|c| c.id).collect();
                let model = color_model(f.comps.len(), app14_transform, &ids);
                let mut img = Image::new(f.width, f.height);
                for y in 0..f.height {
                    for x in 0..f.width {
                        let i = y * f.width + x;
                        let px = match model {
                            ColorModel::Grayscale => {
                                let g = full[0][i];
                                [g, g, g]
                            }
                            // RGB-coded JPEG: planes are already R, G, B.
                            ColorModel::Rgb => [full[0][i], full[1][i], full[2][i]],
                            ColorModel::YCbCr => {
                                // JFIF (full-range BT.601, ITU T.871) conversion.
                                let yy = full[0][i] as f64;
                                let cb = full[1][i] as f64 - 128.0;
                                let cr = full[2][i] as f64 - 128.0;
                                let r = yy + 1.402 * cr;
                                let g = yy - 0.344136 * cb - 0.714136 * cr;
                                let b = yy + 1.772 * cb;
                                [
                                    r.round().clamp(0.0, 255.0) as u8,
                                    g.round().clamp(0.0, 255.0) as u8,
                                    b.round().clamp(0.0, 255.0) as u8,
                                ]
                            }
                        };
                        img.set(x, y, px);
                    }
                }
                return Ok(img);
            }
            _ => return Err(err(format!("jpeg: unsupported marker 0xFF{marker:02X}"))),
        }
        pos = seg_end;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extend_matches_t81_semantics() {
        // Category t encodes values in [-(2^t - 1), -(2^(t-1))] u [2^(t-1), 2^t - 1].
        assert_eq!(extend(0, 0), 0);
        // t = 1: raw 0 -> -1, raw 1 -> 1
        assert_eq!(extend(0, 1), -1);
        assert_eq!(extend(1, 1), 1);
        // t = 2: raw 0..=1 -> -3, -2; raw 2..=3 -> 2, 3
        assert_eq!(extend(0, 2), -3);
        assert_eq!(extend(1, 2), -2);
        assert_eq!(extend(2, 2), 2);
        assert_eq!(extend(3, 2), 3);
        // t = 3: raw 0..=3 -> -7..=-4; raw 4..=7 -> 4..=7
        assert_eq!(extend(0, 3), -7);
        assert_eq!(extend(3, 3), -4);
        assert_eq!(extend(4, 3), 4);
        assert_eq!(extend(7, 3), 7);
        // t = 11 (max baseline DC category)
        assert_eq!(extend(0, 11), -2047);
        assert_eq!(extend(2047, 11), 2047);
    }

    #[test]
    fn canonical_huffman_from_known_bits_huffval() {
        // T.81 Annex K.3.1: standard luminance DC table.
        let bits = [0u8, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
        let values: Vec<u8> = (0..=11).collect();
        let h = Huffman::build(&bits, values).unwrap();
        // Canonical codes: 00 -> 0; 010..110 -> 1..5; 1110 -> 6; 11110 -> 7;
        // ... 111111110 -> 11.
        // Byte 0b00_010_011 decodes to symbols 0, 1, 2.
        let data = [0b0001_0011u8];
        let mut br = BitReader::new(&data, 0);
        assert_eq!(h.decode(&mut br).unwrap(), 0);
        assert_eq!(h.decode(&mut br).unwrap(), 1);
        assert_eq!(h.decode(&mut br).unwrap(), 2);
        // 111111110 (9 bits) -> symbol 11, crossing a byte boundary through a
        // stuffed 0xFF 0x00 pair.
        let data2 = [0xFF, 0x00, 0x00];
        let mut br2 = BitReader::new(&data2, 0);
        assert_eq!(h.decode(&mut br2).unwrap(), 11);
    }

    #[test]
    fn huffman_rejects_overfull_table() {
        // Three codes of length 1 cannot exist.
        let mut bits = [0u8; 16];
        bits[0] = 3;
        assert!(Huffman::build(&bits, vec![0, 1, 2]).is_err());
    }

    #[test]
    fn bit_reader_stuffing_and_markers() {
        // 0xFF 0x00 is a stuffed data byte 0xFF.
        let data = [0xFF, 0x00];
        let mut br = BitReader::new(&data, 0);
        assert_eq!(br.receive(8).unwrap(), 0xFF);
        assert!(br.read_bit().is_err()); // true EOF -> Err, no panic
                                         // 0xFF followed by a marker terminates the scan with an error.
        let data2 = [0xAB, 0xFF, 0xD9];
        let mut br2 = BitReader::new(&data2, 0);
        assert_eq!(br2.receive(8).unwrap(), 0xAB);
        assert!(br2.read_bit().is_err());
    }

    #[test]
    fn zigzag_is_a_permutation() {
        let mut seen = [false; 64];
        for &z in ZIGZAG.iter() {
            assert!(!seen[z]);
            seen[z] = true;
        }
    }

    fn fixture(name: &str) -> Vec<u8> {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        std::fs::read(p).unwrap()
    }

    #[test]
    fn truncation_at_every_boundary_errors_without_panic() {
        let full = fixture("jpeg_420.jpg");
        // Every strict prefix must decode without panicking; prefixes that end
        // inside the headers or early scan data must return Err.
        for len in 0..full.len() {
            let r = decode(&full[..len]);
            if len < full.len() * 3 / 4 {
                assert!(r.is_err(), "prefix of {len} bytes unexpectedly decoded");
            }
        }
        // The complete file decodes.
        assert!(decode(&full).is_ok());
    }

    #[test]
    fn truncated_restart_stream_errors() {
        let full = fixture("jpeg_restart.jpg");
        for len in [0, 1, 2, 100, 600, full.len() / 2, full.len() - 10] {
            assert!(decode(&full[..len]).is_err());
        }
        assert!(decode(&full).is_ok());
    }

    #[test]
    fn corrupted_inputs_error_without_panic() {
        // Hostile header values must never panic.
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![0xFF],
            vec![0xFF, 0xD8],
            vec![0xFF, 0xD8, 0xFF],
            vec![0xFF, 0xD8, 0xFF, 0xD9],
            vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x01], // bad length
            vec![0xFF, 0xD8, 0xFF, 0xC0, 0xFF, 0xFF], // length > file
            vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x03, 0x4A], // bad DQT id
            vec![0xFF, 0xD8, 0xFF, 0xC4, 0x00, 0x04, 0x00, 0x01], // short DHT
            // SOF claiming huge dimensions with no scan data behind it.
            vec![
                0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x01, 0x11,
                0x00,
            ],
        ];
        for (i, c) in cases.iter().enumerate() {
            assert!(decode(c).is_err(), "case {i} should error");
        }
    }

    #[test]
    fn huge_dimensions_with_tiny_scan_rejected_before_allocation() {
        // 65535 x 65535 4:2:0 frame followed by an SOS with almost no data:
        // the minimum-entropy-size check must reject it.
        let mut f = vec![0xFF, 0xD8];
        // DQT (all ones)
        f.extend([0xFF, 0xDB, 0x00, 0x43, 0x00]);
        f.extend([1u8; 64]);
        // DHT DC0: one 1-bit code -> value 0; DHT AC0: one 1-bit code -> 0 (EOB)
        for tc in [0x00u8, 0x10] {
            f.extend([0xFF, 0xC4, 0x00, 0x14, tc]);
            let mut bits = [0u8; 16];
            bits[0] = 1;
            f.extend(bits);
            f.push(0);
        }
        // SOF0 65535x65535, 3 comps, 2x2 + 1x1 + 1x1
        f.extend([
            0xFF, 0xC0, 0x00, 0x11, 0x08, 0xFF, 0xFF, 0xFF, 0xFF, 0x03, 1, 0x22, 0, 2, 0x11, 0, 3,
            0x11, 0,
        ]);
        // SOS
        f.extend([
            0xFF, 0xDA, 0x00, 0x0C, 0x03, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0,
        ]);
        f.extend([0x00; 16]); // a few bytes of "entropy data"
        let e = decode(&f).unwrap_err();
        assert!(e.to_string().contains("too short"), "got: {e}");
    }

    #[test]
    fn progressive_rejected_with_clear_message() {
        let e = decode(&fixture("jpeg_progressive.jpg")).unwrap_err();
        assert!(e.to_string().to_lowercase().contains("progressive"));
    }

    // -----------------------------------------------------------------------
    // RGB-coded JPEGs (Adobe APP14 transform = 0, or 'R','G','B' component
    // IDs) must skip the YCbCr->RGB conversion.
    // -----------------------------------------------------------------------

    #[test]
    fn color_model_heuristic_matches_libjpeg() {
        use ColorModel::*;
        assert_eq!(color_model(1, None, &[1]), Grayscale);
        assert_eq!(color_model(1, Some(0), &[1]), Grayscale);
        // No markers: component IDs decide; default is YCbCr.
        assert_eq!(color_model(3, None, &[1, 2, 3]), YCbCr);
        assert_eq!(color_model(3, None, b"RGB"), Rgb);
        assert_eq!(color_model(3, None, &[0, 1, 2]), YCbCr);
        // Adobe APP14 transform takes precedence over component IDs.
        assert_eq!(color_model(3, Some(0), &[1, 2, 3]), Rgb);
        assert_eq!(color_model(3, Some(1), b"RGB"), YCbCr);
        assert_eq!(color_model(3, Some(2), &[1, 2, 3]), YCbCr);
        // Unknown transform codes: assume YCbCr, like libjpeg.
        assert_eq!(color_model(3, Some(99), &[1, 2, 3]), YCbCr);
    }

    /// Build a minimal 8x8 baseline JPEG: three 1x1-sampled components whose
    /// planes hold the constant sample values `vals`, with the given SOF
    /// component IDs and an optional Adobe APP14 transform byte. Quantizer is
    /// all-ones, so each plane decodes to exactly `vals[c]` (DC-only blocks).
    fn synth_3comp_jpeg(ids: [u8; 3], app14: Option<u8>, vals: [u8; 3]) -> Vec<u8> {
        let mut f = vec![0xFF, 0xD8];
        if let Some(t) = app14 {
            f.extend([0xFF, 0xEE, 0x00, 0x0E]);
            f.extend(b"Adobe");
            f.extend([0x00, 0x65, 0, 0, 0, 0, t]); // version, flags0/1, transform
        }
        // DQT table 0: all ones.
        f.extend([0xFF, 0xDB, 0x00, 0x43, 0x00]);
        f.extend([1u8; 64]);
        // DHT DC 0: standard K.3.1 luminance DC table.
        f.extend([0xFF, 0xC4, 0x00, 0x1F, 0x00]);
        f.extend([0u8, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
        f.extend(0..=11u8);
        // DHT AC 0: a single 1-bit code -> symbol 0x00 (EOB).
        f.extend([0xFF, 0xC4, 0x00, 0x14, 0x10]);
        let mut bits = [0u8; 16];
        bits[0] = 1;
        f.extend(bits);
        f.push(0x00);
        // SOF0: 8x8, three 1x1 components.
        f.extend([0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03]);
        for &id in &ids {
            f.extend([id, 0x11, 0x00]);
        }
        // SOS.
        f.extend([0xFF, 0xDA, 0x00, 0x0C, 0x03]);
        for &id in &ids {
            f.extend([id, 0x00]);
        }
        f.extend([0x00, 0x3F, 0x00]);
        // Entropy data: per component one DC code + magnitude bits + AC EOB.
        // K.3.1 DC codes by category:
        const DC_CODES: [&str; 12] = [
            "00",
            "010",
            "011",
            "100",
            "101",
            "110",
            "1110",
            "11110",
            "111110",
            "1111110",
            "11111110",
            "111111110",
        ];
        let mut bitstr = String::new();
        for &v in &vals {
            // With an all-ones quantizer, DC coefficient 8*(v-128) decodes
            // (via the 1/8-gain DC-only IDCT and +128 level shift) to v.
            let diff = 8 * (v as i32 - 128);
            let cat = (32 - diff.unsigned_abs().leading_zeros()) as usize;
            let raw = if diff < 0 {
                diff + (1 << cat) - 1
            } else {
                diff
            };
            bitstr.push_str(DC_CODES[cat]);
            for b in (0..cat).rev() {
                bitstr.push(if (raw >> b) & 1 == 1 { '1' } else { '0' });
            }
            bitstr.push('0'); // AC EOB
        }
        while !bitstr.len().is_multiple_of(8) {
            bitstr.push('1'); // pad
        }
        for chunk in bitstr.as_bytes().chunks(8) {
            let mut byte = 0u8;
            for &c in chunk {
                byte = (byte << 1) | (c - b'0');
            }
            f.push(byte);
            if byte == 0xFF {
                f.push(0x00); // stuff
            }
        }
        f.extend([0xFF, 0xD9]);
        f
    }

    #[test]
    fn rgb_component_ids_skip_ycbcr_conversion() {
        let img = decode(&synth_3comp_jpeg(*b"RGB", None, [200, 100, 50])).unwrap();
        assert_eq!(img.get(0, 0), [200, 100, 50]);
        assert_eq!(img.get(7, 7), [200, 100, 50]);
    }

    #[test]
    fn app14_transform_zero_decodes_as_rgb() {
        let img = decode(&synth_3comp_jpeg([1, 2, 3], Some(0), [200, 100, 50])).unwrap();
        assert_eq!(img.get(3, 4), [200, 100, 50]);
    }

    #[test]
    fn ycbcr_paths_still_convert() {
        // Y=200 Cb=100 Cr=50 -> (90.64, 265.3, 150.4) -> [91, 255, 150].
        let img = decode(&synth_3comp_jpeg([1, 2, 3], None, [200, 100, 50])).unwrap();
        assert_eq!(img.get(0, 0), [91, 255, 150]);
        // APP14 transform=1 overrides even 'R','G','B' component IDs.
        let img = decode(&synth_3comp_jpeg(*b"RGB", Some(1), [200, 100, 50])).unwrap();
        assert_eq!(img.get(0, 0), [91, 255, 150]);
    }

    #[test]
    fn cmyk_still_rejected_clearly() {
        let e = decode(&sof_only(&[(1, 0x11), (2, 0x11), (3, 0x11), (4, 0x11)])).unwrap_err();
        assert!(e.to_string().contains("CMYK"), "got: {e}");
    }

    // -----------------------------------------------------------------------
    // Sampling factor validation (T.81 allows H,V in 1..=4).
    // -----------------------------------------------------------------------

    /// SOI + a single 8x8 SOF0 with the given (id, HV) component list.
    fn sof_only(comps: &[(u8, u8)]) -> Vec<u8> {
        let mut f = vec![
            0xFF,
            0xD8,
            0xFF,
            0xC0,
            0x00,
            (8 + 3 * comps.len()) as u8,
            0x08,
            0x00,
            0x08,
            0x00,
            0x08,
            comps.len() as u8,
        ];
        for &(id, hv) in comps {
            f.extend([id, hv, 0x00]);
        }
        f
    }

    #[test]
    fn sampling_factor_validation() {
        // H = 5 exceeds T.81's limit of 4.
        let e = decode(&sof_only(&[(1, 0x51), (2, 0x11), (3, 0x11)])).unwrap_err();
        assert!(e.to_string().contains("sampling factors"), "got: {e}");
        // H = 0 is invalid.
        let e = decode(&sof_only(&[(1, 0x01), (2, 0x11), (3, 0x11)])).unwrap_err();
        assert!(e.to_string().contains("sampling factors"), "got: {e}");
        // 3-vs-2 mixes produce non-integral ratios: rejected like libjpeg.
        let e = decode(&sof_only(&[(1, 0x32), (2, 0x21), (3, 0x11)])).unwrap_err();
        assert!(e.to_string().contains("fractional"), "got: {e}");
        // H,V in 3..=4 with 1x1 chroma pass SOF validation (the truncated
        // stream then fails later, for a non-sampling reason).
        for hv in [0x31u8, 0x41, 0x13, 0x14, 0x44] {
            let e = decode(&sof_only(&[(1, hv), (2, 0x11), (3, 0x11)])).unwrap_err();
            assert!(!e.to_string().contains("sampling"), "HV {hv:#x}: {e}");
        }
    }

    // -----------------------------------------------------------------------
    // Differential regressions against PIL/libjpeg-turbo references
    // (generated by tests/fixtures-style PIL scripts and cjpeg; embedded so
    // the suite needs no new fixture files). Tolerances match tests/codecs.rs.
    // -----------------------------------------------------------------------

    /// 1x16 (339 byte JPEG, PIL/libjpeg-turbo reference)
    const N_1X16_420_JPG: &str = "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d1414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc00011080010000103012200021101031101ffc400160001010100000000000000000000000000000506ffc4001e1000010304030000000000000000000000000506170453569496d3d5ffc4001501010100000000000000000000000000000506ffc40020110000020b00000000000000000000000000050102031416545591a1d1d2ffda000c03010002110311003f00d24a0f3b285c5dd1e70254c8978ed56f2af68275f4d69b967d0020a279545d7d8fffd9";
    const N_1X16_420_REF: &str = "44eb9b4bf2a266e3d3088575423144f4e3f6161500b9b8a3acb969687525e7eb58a3a7147f727b7d7079653c5e8b6284";
    /// 3x16 (355 byte JPEG, PIL/libjpeg-turbo reference)
    const N_3X16_420_JPG: &str = "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affdb004301020202020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0affc00011080010000303012200021101031101ffc400160001010100000000000000000000000000000608ffc40020100001020505000000000000000000000001000507081742610411243444ffc40014010100000000000000000000000000000008ffc40020110000040603000000000000000000000000020305060723264163084344ffda000c03010002110311003f00838312ea296b26fa1f10b72516f48312ec296b2704f48599288d917f262ec70addeae76182f6029c7633554f3219d441ffd9";
    const N_3X16_420_REF: &str = "370abc5124d6e916753f12c4592cdef01d7c3527ae4f41c8e833683d2fb65749d0f03b703744a0515ebaea505a3e4ba75865c1f15761386093527aadeb6c4c3f679a5981b4f27353357f824f999ce78a3c3d878a57a1a4ef9244369a7450b48ee8a62e3ea27c58bc96f0ae3638b76652d180eac3203fbe6d59d887f1ca2735d3584fed72e7df123ddb6057f57aefe71a";
    /// 4x16 (423 byte JPEG, PIL/libjpeg-turbo reference)
    const N_4X16_420_JPG: &str = "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d1414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc00011080010000403012200021101031101ffc4001500010100000000000000000000000000000005ffc40020100002030001050101000000000000000001020304051100061221221314ffc4001501010100000000000000000000000000000305ffc4002311000103030207000000000000000000000102031100053104611213214151c1f0ffda000c03010002110311003f009b959d72b5156a3da5b3a91cd24b23cb4b1a0be8affaba906584ba924287e0b12038f6c3866752eeddee7cad9d6832d9f7145b7fe9b5565f816470b3278cb3a32b2ba90c3eb9605bc8f97a748eaeda9591ab74073bf5707afbc9cd5336ab43c799a8654a59cab89a33bc9741339981b08affd9";
    const N_4X16_420_REF: &str = "ac55a66e176843545e5b6c76a24b9c9d469781929c93a4ae69847b3d584f3f6a615a857c536e6586a19859847b5f8a8187b1c72e586eecaec7ae7089113b510f394f9a5c75773952e5b29d97644fd5a5cb5b2b5186533e8f5c47a37399efbfe5cfbfc06454559c6c60c2928676666782727352221699695d9482b27c6a9a314c936580c74a3868584676647fc6314c93c66592c968955c31218c6151dc7ba8ffaedb8a5f4f5025158eabc944617f8f6c84916e86a7c4e203203e714e66a27f97";
    /// 3x16 (503 byte JPEG, PIL/libjpeg-turbo reference)
    const N_3X16_422_JPG: &str = "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d1414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc00011080010000303012100021101031101ffc400160001010100000000000000000000000000000506ffc40020100002020201050100000000000000000001020304051206000711131421ffc400160101010100000000000000000000000000070506ffc40027110100010303030207000000000000000001020304210511120022310614071316243572a2ffda000c03010002110311003f00a7c2bb615391f15c6dda38419cadeaf9d6f1e234e6dcc44c4ca1e48c390ac850071b00a03124125d5987c4cb2d2a269f2bd28b47b3e5caf2ac5871ede0c63063163b71631504d8533d60350b4f557bcaded45a7ca5c52342431ddd9252cc8dbc49cbe5cf59cb7dd4b543217a0cef37b1065d2d4df4c20d887d6c6463aeb0878ff01036577dbc6c59892c5d15fd3dea4bbfb8b5b0bb9d39f746512a24a2e4464ee8991729973d2a9ab6954c20d841db1f91a91fe62a47f5143c18ebffd9";
    const N_3X16_422_REF: &str = "4f3200a083251b11fd355f3198c294dabac57f4d8843114c01a3ae651e98d58eff2395dc65729296a3c37ee359e9a52abf7b0020aac4900159a6176f989d74576cec0b20a0faf819c7edff7197c4e3b0ac9fca19add82714ab04e378bc54002dff55346a2d2c622524e05542adaa737e7b442ca3490e4f474b8c8492c029ffc55d88430082300082c2544a8a1c003cf2";
    /// 3x3 (356 byte JPEG, PIL/libjpeg-turbo reference)
    const N_3X3_420_JPG: &str = "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affdb004301020202020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0affc00011080003000303012200021101031101ffc4001500010100000000000000000000000000000008ffc4001f1000010303050000000000000000000000000105080207172734435162ffc4001501010100000000000000000000000000000609ffc400221100000307050000000000000000000000020306000405164353620724253334ffda000c03010002110311003f00b32cc41e8978b5934258f649c55f6be80049f57ea0af66c8872cf3de6d736e0b366e8355aa24685ef8ef311547683937ffd9";
    const N_3X3_420_REF: &str = "1f208a393aa4cf2d445758c27172dcff657c3cdd5956f773ebea13";
    /// 17x13 (609 byte JPEG, PIL/libjpeg-turbo reference)
    const S411_17X13B_JPG: &str = "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d1414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc0001108000d001103014100021101031101ffc400190000020301000000000000000000000000000503040607ffc40028100002020103020407000000000000000002030104050012130611071721d114152356579395ffc4001501010100000000000000000000000000000504ffc4002411010002020201020700000000000000000102110304122131223205061315165161ffda000c03010002110311003f0082d65fe1598825a9795c1dff00a5176bda3b6a5471595a022621306a169ae6162e5cc72be3640c448b1cd2711d4adc23eaa6d4825858f3b49ba2ca60c9e214ab808cc54a861bc059232c858acd7cb113b55795b92fc7f5bf9197f6d1a5706bfc47345c7a7bf930717db04834f715e59b0a95e2d9a3c878f854fcb317caf08ebed6afd59ccb7bc6257a56a70c9ee45b8911abed5ab586cb57f119550938f5d0b598c1d3ca582bad3bca9196d6dcada73045dc5ab1dc4732309120d87d8e335d53d48de8ab79dc66390b4fca09b7cd8b3311b729244b0581ba63b326d847a7ac0a2027789761e45e7c7887f7333f407b68d5d3e1af9b20c2392d7de72ae2b1ebb2ad8abdbe7f9d8f2c5a1b047ee5ab0cc815e9884441a0e2f577e55fdab6bfffd9";
    const S411_17X13B_REF: &str = "73514fcfadabdebcba512f2da3bac0637a80859ca25e757b66437bd6b3ebb996ce9a77afb469bc914699803588994ea15f22ea9096744f55336f75538d9371de96aa9d5569a0586c9f576b769ccb557baa759bca0a305f56015c86318cdb86e1aa55b0d8351240819f66a7c521628076b7d5875453905d5cedbab9e3b0afffc68fa16831d59c65f5bc85b07668874d3f753b2d9e6456e6988197bdb0769c8f7fa5985e8477cfc999544e1ec5bf8f241e005d5a6dbfbccfadaabdd5d2e59d6d61b7877b9d6d61c59589d8300b405a7d46608391abce0721446f3d3c3e0c0beab8b7e2b0af88799addceef726384e7d8f94d1137c286acffc8ee72365c2766d8a6addb858cba8990be989fcd83a17d08260253714d567450a77189bb859d774159875169607de32b48ae314eb49ebbff48c47eb07f56cf9e75c392698c5b3230466b677da240567b7b91b6d4a577653608dfb082f3c4966751779a84aa685278bfa9cf2d5adb520b4f712a6ec982c6c47dc1c98cdc9356a6753888a96cbc87405e924b69803957a962806cf48e37bf590088224ad26c8cf5e68eb8e89fc9f9355f8f5781b1596e83adc2d72b405541566b8b5b81734369623258c696bc67b29d5faa9572bda8509b863dde9a7a546d8f698287617aa07a93c44982c54a83ff9cd5bc417aa875606c3924c3907b7d4a359c6f84a5788d592c41cc9fb48379d0f8b2e8d18bc1e29cd26d275d81bfd495d3e80034498ecce1689e50659b4d8dc3757db365b2a8b34a404b6f6570998f9a5f1989279b9a53c7c670e4e355c9c8b690d98862ab603a835f39824d7364789e8f5b8172284e3fe190ed8837947e2d8a8d3c99551b1a080d718a8ff37176da5b60c4513e40c3b0b2948183b3a0a2a8b5d87a87aa323f627b88ab1e1c1da09e9f615f602e2c2d2a3b4d";
    /// 17x13 (640 byte JPEG, PIL/libjpeg-turbo reference)
    const S140_17X13B_JPG: &str = "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d1414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc0001108000d001103011400021101031101ffc400190001000203000000000000000000000000000304050607ffc40028100002020103020407000000000000000002030104050012130611071721d114152356579395ffc4001801000203000000000000000000000000000103020406ffc4002911000202010302030900000000000000000102031104051231002114224113325153549293d1d2ffda000c03010002110311003f0082d65fe1598825a9795c1dff00a5176bda3b6a5471595a022621306a169ae6162e5cc72be3640c448cd86cb57f119550938f5d0b598c1d3ca582bad3bca9196d6dcada73045dc5ab1dc4732309120d87d8e1a6b51ace241a667a7b1404b48eb67e01617ed54079987a57956c7bdb9da39334f1a370d2106a85d63bca091c5ef8c1e3d580a07b5bcd2711d4adc23eaa6d4825858f3b49ba2ca60c9e214ab808cc54a861bc059232c858acd7cb113b74fea9ea46f455bcee331c85a7e504dbe6c59988db94922582c0dd31d9936c23d3d6051013bc4bb0b4d5418e31f234b365bc5ec2f75cbb4886bb0e051177dc026fa46166cd91a2e0e613b5a5972223b6d696259dd6a88376a2cb13c92b4688cdf95b92fc7f5bf9197f6d707f3e3c43fb999fa03db4d343727cb5fb47eba8f8acbfa997f2c9fd75ffd9";
    const S140_17X13B_REF: &str = "5f576693cca9a9d9b3383840e2b246965b9f81a67a8e579a474e94b5cdbde68d856d9684ac72a2984976793e6ca94f759a253f948c9b2b644152825c8c8c94dcac408f54985b80548e579a8990d6667e6ed47b730f3826480e3e873865ce93c1b45a80b13c56756d7c73ac8935653fa6a6ae9161008e5397b4d9addea7eac4cbff647c6ce68d85acd5c3a96f9f8f406d6f3462af557bfc87a1b4acbb6ba4817bab8576767ef3c3576c3175a6cb9f39024550579db0c8b8ec938bbae3d19d6393c677a49e6391dd83a9ad38527238a964546f9ab580360c3223682530074bc4ccb7ec9cfb7e808feacadfbf4260f5d7d52d1a5a75b871efc8ff0d666e277393cc92ff9787a286a16cbb91b76bb06d2e05496169549444a3818392ac8ca1a82b49795b598673b3246720623b987fd8e05eaacaa56bdcb0a0bb8faa757e547a1b601d9067ab515944bc6ccbabadbc533348ff90aee2c4c2624f8f68ab646e47a475ced6226e8e440a7b4f3f5a92ad78b389af7ec380865da1505843b464c356586778586da62947907270c6b3f364a760653e9b5fb8c09be7ff73c7dfecafb4266791a4608f705baa9ecec2541f936644677f6860426c18543b4eb4aa86b887a7ad8d5ca394f9857c9b9fa4c2247890a164693d7ea8b26e9d7a65b4558579dfaaff805e81937c74325c08ac93a66258349e6d8da484533b2c91b2a9c87f84a28fe3fbd0939885c6f06c2857b5a0efa3d3c73c077bd0aed1967f776e9844b9a0b3a59b77cb9aba60400f6859be968dac3439573a8ea6ce91968fd0fad08cbbaa95e456867a6631a5613f627760587da753836a7d4c421ed2a1c17656254f40a5625978252a48030b878a8efc539b6d744bef71342157ed94fb516ccc89d68ad29300c4be6f08dee25c8143072d1feb6894494d1b1ead35364b";
    /// 16x16 (244 byte JPEG, PIL/libjpeg-turbo reference)
    const RGB16B_JPG: &str = "ffd8ffee000e41646f626500640000000000ffdb004300030202020202030202020303030304060404040404080606050609080a0a090809090a0c0f0c0a0b0e0b09090d110d0e0f101011100a0c12131210130f101010ffc00011080010001003521100471100421100ffc400160001010100000000000000000000000000080900ffc40020100001010901010000000000000000000000070818233341445164a28182ffda000c03520047004200003f003233e5b78191df347912ca0a83363e6a53267cb6f933be68f219d41506647cd499acf96de14c9df34783282a0cc8f9a94c99f2dbe4cef9a3c066505419b1f353ffd9";
    const RGB16B_REF: &str = "1414eb2114e33114dc3f14d54d14cd5b14c76a14c07814b88614b19514aaa314a3b0149cc11494ce148ddc1487eb147f1422e42122dc3122d53f22ce4d22c65b22c06a22b97822b18622aa9522a3a3229cb02295c1228dce2286dc2280eb22781431dc2131d43131cd3f31c74d31bf5b31b86a31b17831a98631a395319ba33195b0318ec13186ce317fdc3178eb3171143ed5213ecd313ec63f3ec04d3eb85b3eb26a3eaa783ea3863e9c953e95a33e8eb03e87c13e7fce3e78dc3e71eb3e6a144dce214dc6314dbf3f4db84d4db15b4daa6a4da3784d9b864d94954d8da34d86b04d80c14d77ce4d71dc4d6aeb4d63145bc7215bbf315bb83f5bb24d5baa5b5ba36a5b9c785b94865b8e955b86a35b80b05b79c15b71ce5b6adc5b63eb5b5c146ac0216ab8316ab13f6aaa4d6aa25b6a9c6a6a95786a8d866a86956a7fa36a78b06a71c16a69ce6a62dc6a5ceb6a541478b92178b13178aa3f78a34d789b5b78956a788e78788686787f957878a37871b0786ac17862ce785bdc7855eb784d1486b12186aa3186a33f869c4d86945b868d6a868778867f868678958670a38669b08663c1865bce8654dc864deb86461495aa2195a331959c3f95954d958d5b95866a9580789578869571959569a39562b0955cc19554ce954ddc9546eb953e14a3a321a39b31a3953fa38e4da3865ba37f6aa37878a37186a36a95a362a3a35bb0a354c1a34ccea346dca33feba33714b19c21b19531b18e3fb1874db17f5bb1786ab17178b16a86b16395b15ba3b154b0b14dc1b146ceb13fdcb138ebb13014c19421c18d31c1863fc1804dc1775bc1716ac16a78c16386c15c95c154a3c14db0c146c1c13ecec138dcc131ebc12914ce8e21ce8631ce803fce794dce715bce6a6ace6378ce5c86ce5595ce4da3ce46b0ce3fc1ce38cece31dcce2aebce2214dc8621dc7f31dc783fdc714ddc695bdc626adc5c78dc5486dc4d95dc45a3dc3eb0dc38c1dc30cedc2adcdc22ebdc1b14eb7f21eb7831eb713feb6a4deb625beb5b6aeb5578eb4d86eb4695eb3ea3eb37b0eb31c1eb29ceeb22dceb1bebeb14";

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn assert_close_to_ref(jpg: &str, reference: &str, w: usize, h: usize, name: &str) {
        let img = decode(&unhex(jpg)).unwrap_or_else(|e| panic!("{name}: decode failed: {e}"));
        let reference = unhex(reference);
        assert_eq!(img.width, w, "{name}: width");
        assert_eq!(img.height, h, "{name}: height");
        let mut total = 0u64;
        let mut worst = 0i32;
        for i in 0..w * h {
            for c in 0..3 {
                let d = (img.pixels[i][c] as i32 - reference[3 * i + c] as i32).abs();
                worst = worst.max(d);
                total += d as u64;
            }
        }
        let mean = total as f64 / (w * h * 3) as f64;
        assert!(worst <= 6, "{name}: max channel diff {worst} > 6");
        assert!(mean <= 1.5, "{name}: mean abs diff {mean:.3} > 1.5");
    }

    #[test]
    fn narrow_chroma_width_matches_libjpeg_replication() {
        // Downsampled chroma width <= 2: libjpeg switches from the triangle
        // filter to plain replication, and so must we.
        assert_close_to_ref(N_1X16_420_JPG, N_1X16_420_REF, 1, 16, "1x16 4:2:0");
        assert_close_to_ref(N_3X16_420_JPG, N_3X16_420_REF, 3, 16, "3x16 4:2:0");
        assert_close_to_ref(N_4X16_420_JPG, N_4X16_420_REF, 4, 16, "4x16 4:2:0");
        assert_close_to_ref(N_3X16_422_JPG, N_3X16_422_REF, 3, 16, "3x16 4:2:2");
        assert_close_to_ref(N_3X3_420_JPG, N_3X3_420_REF, 3, 3, "3x3 4:2:0");
    }

    #[test]
    fn sampling_factor_4_decodes_like_libjpeg() {
        // cjpeg -sample 4x1 (4:1:1) and -sample 1x4 (vertical 4x).
        assert_close_to_ref(S411_17X13B_JPG, S411_17X13B_REF, 17, 13, "17x13 4x1");
        assert_close_to_ref(S140_17X13B_JPG, S140_17X13B_REF, 17, 13, "17x13 1x4");
    }

    #[test]
    fn cjpeg_rgb_jpeg_matches_libjpeg_reference() {
        // cjpeg -rgb output: Adobe APP14 transform=0, component IDs R,G,B.
        let raw = unhex(RGB16B_JPG);
        let adobe = raw.windows(5).position(|w| w == b"Adobe").unwrap();
        assert_eq!(raw[adobe + 11], 0, "fixture should carry transform=0");
        assert_close_to_ref(RGB16B_JPG, RGB16B_REF, 16, 16, "16x16 rgb");
    }
}

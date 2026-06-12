//! PNG decoding and encoding (from scratch, no external crates).

use crate::image::{Image, ImageError};

const SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

/// Adam7 pass tables (pass index 0..6).
const COL_START: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
const COL_STEP: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
const ROW_START: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
const ROW_STEP: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];

/// Hard cap on intermediate / output buffer sizes (~1 GiB).
const MAX_BUFFER: usize = 1 << 30;

fn err(msg: impl Into<String>) -> ImageError {
    ImageError(format!("png: {}", msg.into()))
}

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[derive(Clone, Copy)]
struct Ihdr {
    width: usize,
    height: usize,
    bit_depth: u8,
    color_type: u8,
    channels: usize,
    interlaced: bool,
}

enum Trns {
    None,
    Gray(u16),
    Rgb(u16, u16, u16),
    /// One alpha byte per palette entry (entries beyond the vec are opaque).
    Palette(Vec<u8>),
}

/// A (sub-)image pass: dimensions plus placement into the full image.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pass {
    w: usize,
    h: usize,
    col_start: usize,
    col_step: usize,
    row_start: usize,
    row_step: usize,
}

fn parse_ihdr(d: &[u8]) -> Result<Ihdr, ImageError> {
    if d.len() != 13 {
        return Err(err("IHDR must be 13 bytes"));
    }
    let width = be_u32(&d[0..4]) as usize;
    let height = be_u32(&d[4..8]) as usize;
    let bit_depth = d[8];
    let color_type = d[9];
    let compression = d[10];
    let filter = d[11];
    let interlace = d[12];
    if width == 0 || height == 0 {
        return Err(err("zero width or height"));
    }
    let channels = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        t => return Err(err(format!("unknown color type {t}"))),
    };
    let depth_ok = match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        _ => matches!(bit_depth, 8 | 16),
    };
    if !depth_ok {
        return Err(err(format!(
            "illegal bit depth {bit_depth} for color type {color_type}"
        )));
    }
    if compression != 0 {
        return Err(err("unknown compression method"));
    }
    if filter != 0 {
        return Err(err("unknown filter method"));
    }
    if interlace > 1 {
        return Err(err("unknown interlace method"));
    }
    // Cap the output pixel buffer (3 bytes per pixel) at ~1 GiB.
    let npix = width
        .checked_mul(height)
        .ok_or_else(|| err("image dimensions overflow"))?;
    if npix > MAX_BUFFER / 3 {
        return Err(err("image too large"));
    }
    Ok(Ihdr {
        width,
        height,
        bit_depth,
        color_type,
        channels,
        interlaced: interlace == 1,
    })
}

/// The list of filtered sub-images stored in the IDAT stream, in order.
fn passes(width: usize, height: usize, interlaced: bool) -> Vec<Pass> {
    if !interlaced {
        return vec![Pass {
            w: width,
            h: height,
            col_start: 0,
            col_step: 1,
            row_start: 0,
            row_step: 1,
        }];
    }
    (0..7)
        .map(|p| Pass {
            w: if width > COL_START[p] {
                (width - COL_START[p]).div_ceil(COL_STEP[p])
            } else {
                0
            },
            h: if height > ROW_START[p] {
                (height - ROW_START[p]).div_ceil(ROW_STEP[p])
            } else {
                0
            },
            col_start: COL_START[p],
            col_step: COL_STEP[p],
            row_start: ROW_START[p],
            row_step: ROW_STEP[p],
        })
        .collect()
}

/// Exact expected decompressed IDAT length; None on overflow / over cap.
fn expected_raw_len(passes: &[Pass], bits_per_pixel: usize) -> Option<usize> {
    let mut total = 0usize;
    for p in passes {
        if p.w == 0 || p.h == 0 {
            continue;
        }
        let row_bits = p.w.checked_mul(bits_per_pixel)?;
        let row_bytes = row_bits.checked_add(7)? / 8;
        let pass_bytes = p.h.checked_mul(row_bytes.checked_add(1)?)?;
        total = total.checked_add(pass_bytes)?;
        if total > MAX_BUFFER {
            return None;
        }
    }
    Some(total)
}

/// Exact Paeth predictor with the normative tie-break (a, then b, then c).
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (a as i16, b as i16, c as i16);
    let p = ia + ib - ic;
    let pa = (p - ia).abs();
    let pb = (p - ib).abs();
    let pc = (p - ic).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Reconstruct one scanline in place. `prev` is the reconstructed prior row
/// of the same pass (all zeros for the first row).
fn unfilter_row(ftype: u8, cur: &mut [u8], prev: &[u8], bpp: usize) -> Result<(), ImageError> {
    match ftype {
        0 => {}
        1 => {
            for x in 0..cur.len() {
                let a = if x >= bpp { cur[x - bpp] } else { 0 };
                cur[x] = cur[x].wrapping_add(a);
            }
        }
        2 => {
            for x in 0..cur.len() {
                cur[x] = cur[x].wrapping_add(prev[x]);
            }
        }
        3 => {
            for x in 0..cur.len() {
                let a = if x >= bpp { cur[x - bpp] } else { 0 };
                let b = prev[x];
                cur[x] = cur[x].wrapping_add(((a as u16 + b as u16) / 2) as u8);
            }
        }
        4 => {
            for x in 0..cur.len() {
                let a = if x >= bpp { cur[x - bpp] } else { 0 };
                let b = prev[x];
                let c = if x >= bpp { prev[x - bpp] } else { 0 };
                cur[x] = cur[x].wrapping_add(paeth(a, b, c));
            }
        }
        t => return Err(err(format!("unknown filter type {t}"))),
    }
    Ok(())
}

/// Raw sample (full precision) for pixel `pixel`, channel `ch` of a
/// reconstructed scanline. Sub-byte samples are unpacked MSB-first.
fn sample_at(row: &[u8], pixel: usize, ch: usize, channels: usize, depth: u8) -> u16 {
    match depth {
        8 => row[pixel * channels + ch] as u16,
        16 => {
            let o = (pixel * channels + ch) * 2;
            ((row[o] as u16) << 8) | row[o + 1] as u16
        }
        d => {
            // depth 1/2/4 implies a single channel (gray or palette index).
            let bit = pixel * d as usize;
            let shift = 8 - d - (bit % 8) as u8;
            ((row[bit / 8] >> shift) & ((1u16 << d) - 1) as u8) as u16
        }
    }
}

/// Scale a raw sample at the given bit depth to 8 bits. Never used for
/// palette indices.
fn scale_to_8(v: u16, depth: u8) -> u8 {
    match depth {
        1 => (v * 255) as u8,
        2 => (v * 85) as u8,
        4 => (v * 17) as u8,
        8 => v as u8,
        _ => (v >> 8) as u8,
    }
}

/// Composite `fg` with alpha `a` over white, rounding: (fg*a + 255*(255-a) + 127)/255.
fn composite_over_white(fg: [u8; 3], a: u8) -> [u8; 3] {
    if a == 255 {
        return fg;
    }
    let a = a as u32;
    let mut out = [0u8; 3];
    for (o, &f) in out.iter_mut().zip(fg.iter()) {
        *o = ((f as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
    }
    out
}

/// Convert one pixel's raw samples into a composited RGB value.
fn samples_to_rgb(
    samples: &[u16],
    ihdr: &Ihdr,
    palette: Option<&Vec<[u8; 3]>>,
    trns: &Trns,
) -> Result<[u8; 3], ImageError> {
    let d = ihdr.bit_depth;
    let (rgb, alpha) = match ihdr.color_type {
        0 => {
            let g = scale_to_8(samples[0], d);
            let a = match trns {
                Trns::Gray(t) if *t == samples[0] => 0,
                _ => 255,
            };
            ([g, g, g], a)
        }
        2 => {
            let rgb = [
                scale_to_8(samples[0], d),
                scale_to_8(samples[1], d),
                scale_to_8(samples[2], d),
            ];
            let a = match trns {
                Trns::Rgb(tr, tg, tb)
                    if *tr == samples[0] && *tg == samples[1] && *tb == samples[2] =>
                {
                    0
                }
                _ => 255,
            };
            (rgb, a)
        }
        3 => {
            let idx = samples[0] as usize;
            let pal = palette.ok_or_else(|| err("missing PLTE for palette image"))?;
            let rgb = *pal
                .get(idx)
                .ok_or_else(|| err(format!("palette index {idx} out of range")))?;
            let a = match trns {
                Trns::Palette(alphas) => alphas.get(idx).copied().unwrap_or(255),
                _ => 255,
            };
            (rgb, a)
        }
        4 => {
            let g = scale_to_8(samples[0], d);
            ([g, g, g], scale_to_8(samples[1], d))
        }
        _ => {
            let rgb = [
                scale_to_8(samples[0], d),
                scale_to_8(samples[1], d),
                scale_to_8(samples[2], d),
            ];
            (rgb, scale_to_8(samples[3], d))
        }
    };
    Ok(composite_over_white(rgb, alpha))
}

fn parse_trns(
    data: &[u8],
    ihdr: &Ihdr,
    palette: Option<&Vec<[u8; 3]>>,
) -> Result<Trns, ImageError> {
    // tRNS for color types 0 and 2 holds 16-bit fields compared against the
    // raw samples at the image's bit depth: only the low `bit_depth` bits are
    // significant (at depth 16 the full raw sample is compared, before any
    // reduction to 8 bits).
    let mask = if ihdr.bit_depth == 16 {
        0xFFFF
    } else {
        (1u16 << ihdr.bit_depth) - 1
    };
    match ihdr.color_type {
        0 => {
            if data.len() != 2 {
                return Err(err("tRNS for grayscale must be 2 bytes"));
            }
            let v = ((data[0] as u16) << 8) | data[1] as u16;
            Ok(Trns::Gray(v & mask))
        }
        2 => {
            if data.len() != 6 {
                return Err(err("tRNS for RGB must be 6 bytes"));
            }
            Ok(Trns::Rgb(
                (((data[0] as u16) << 8) | data[1] as u16) & mask,
                (((data[2] as u16) << 8) | data[3] as u16) & mask,
                (((data[4] as u16) << 8) | data[5] as u16) & mask,
            ))
        }
        3 => {
            let pal = palette.ok_or_else(|| err("tRNS before PLTE"))?;
            if data.len() > pal.len() {
                return Err(err("tRNS longer than palette"));
            }
            Ok(Trns::Palette(data.to_vec()))
        }
        _ => Err(err("tRNS not allowed for images with an alpha channel")),
    }
}

/// Decode a PNG file. Supports color types 0 (gray), 2 (RGB), 3 (palette),
/// 4 (gray+alpha), 6 (RGBA); bit depths 1/2/4/8/16; tRNS; Adam7 interlace;
/// multiple IDAT chunks. Alpha is composited over white. 16-bit samples are
/// reduced to 8-bit.
pub fn decode(data: &[u8]) -> Result<Image, ImageError> {
    if data.len() < 8 || data[..8] != SIGNATURE {
        return Err(err("bad signature"));
    }

    let mut pos = 8usize;
    let mut ihdr: Option<Ihdr> = None;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut trns = Trns::None;
    let mut idat: Vec<u8> = Vec::new();
    let mut seen_idat = false;
    let mut seen_iend = false;

    while pos < data.len() {
        if data.len() - pos < 12 {
            return Err(err("truncated chunk header"));
        }
        let len = be_u32(&data[pos..pos + 4]) as usize;
        if len > 0x7FFF_FFFF || data.len() - pos - 12 < len {
            return Err(err("truncated chunk data"));
        }
        let ctype: [u8; 4] = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        if !ctype.iter().all(|b| b.is_ascii_alphabetic()) {
            return Err(err("invalid chunk type"));
        }
        let cdata = &data[pos + 8..pos + 8 + len];
        let stored_crc = be_u32(&data[pos + 8 + len..pos + 12 + len]);
        let computed_crc = crate::codec::crc::crc32(&data[pos + 4..pos + 8 + len]);
        if stored_crc != computed_crc {
            return Err(err(format!(
                "crc mismatch in {} chunk",
                String::from_utf8_lossy(&ctype)
            )));
        }
        pos += 12 + len;

        if ihdr.is_none() && &ctype != b"IHDR" {
            return Err(err("first chunk is not IHDR"));
        }
        match &ctype {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err(err("duplicate IHDR"));
                }
                ihdr = Some(parse_ihdr(cdata)?);
            }
            b"PLTE" => {
                let h = ihdr.as_ref().unwrap();
                if palette.is_some() {
                    return Err(err("duplicate PLTE"));
                }
                if seen_idat {
                    return Err(err("PLTE after IDAT"));
                }
                if h.color_type == 0 || h.color_type == 4 {
                    return Err(err("PLTE not allowed for grayscale images"));
                }
                if len == 0 || !len.is_multiple_of(3) || len > 768 {
                    return Err(err("invalid PLTE length"));
                }
                palette = Some(cdata.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
            }
            b"tRNS" => {
                if seen_idat {
                    return Err(err("tRNS after IDAT"));
                }
                trns = parse_trns(cdata, ihdr.as_ref().unwrap(), palette.as_ref())?;
            }
            b"IDAT" => {
                seen_idat = true;
                idat.extend_from_slice(cdata);
            }
            b"IEND" => {
                if len != 0 {
                    return Err(err("IEND must be empty"));
                }
                seen_iend = true;
                break;
            }
            _ => {
                // Bit 5 of the first type byte: lowercase = ancillary (skip),
                // uppercase = critical (must understand).
                if ctype[0] & 0x20 == 0 {
                    return Err(err(format!(
                        "unknown critical chunk {}",
                        String::from_utf8_lossy(&ctype)
                    )));
                }
            }
        }
    }

    let ihdr = ihdr.ok_or_else(|| err("missing IHDR"))?;
    if !seen_iend {
        return Err(err("missing IEND"));
    }
    if !seen_idat {
        return Err(err("missing IDAT"));
    }
    if ihdr.color_type == 3 && palette.is_none() {
        return Err(err("missing PLTE for palette image"));
    }

    let bits_per_pixel = ihdr.bit_depth as usize * ihdr.channels;
    let bpp = std::cmp::max(1, bits_per_pixel / 8);
    let pass_list = passes(ihdr.width, ihdr.height, ihdr.interlaced);
    let expected =
        expected_raw_len(&pass_list, bits_per_pixel).ok_or_else(|| err("image too large"))?;

    // Cap decompression at the exact expected size so a hostile high-ratio
    // stream cannot balloon memory before the length check below.
    let raw = crate::codec::inflate::zlib_decompress_limited(&idat, expected)
        .map_err(|e| err(format!("idat: {e}")))?;

    if raw.len() != expected {
        return Err(err(format!(
            "decompressed data is {} bytes, expected {expected}",
            raw.len()
        )));
    }

    let mut img = Image::new(ihdr.width, ihdr.height);
    let mut offset = 0usize;
    let mut samples = [0u16; 4];
    for pass in &pass_list {
        if pass.w == 0 || pass.h == 0 {
            continue;
        }
        let row_bytes = (pass.w * bits_per_pixel).div_ceil(8);
        let mut prev = vec![0u8; row_bytes];
        let mut cur = vec![0u8; row_bytes];
        for j in 0..pass.h {
            let ftype = raw[offset];
            cur.copy_from_slice(&raw[offset + 1..offset + 1 + row_bytes]);
            offset += 1 + row_bytes;
            unfilter_row(ftype, &mut cur, &prev, bpp)?;
            for i in 0..pass.w {
                for (ch, s) in samples.iter_mut().enumerate().take(ihdr.channels) {
                    *s = sample_at(&cur, i, ch, ihdr.channels, ihdr.bit_depth);
                }
                let px = samples_to_rgb(&samples[..ihdr.channels], &ihdr, palette.as_ref(), &trns)?;
                img.set(
                    pass.col_start + i * pass.col_step,
                    pass.row_start + j * pass.row_step,
                    px,
                );
            }
            std::mem::swap(&mut prev, &mut cur);
        }
    }
    Ok(img)
}

/// Filter one row with filter `ftype` (encoder direction: filt = raw - predictor).
fn apply_filter(ftype: u8, cur: &[u8], prev: &[u8], bpp: usize) -> Vec<u8> {
    (0..cur.len())
        .map(|x| {
            let a = if x >= bpp { cur[x - bpp] } else { 0 };
            let b = prev[x];
            let c = if x >= bpp { prev[x - bpp] } else { 0 };
            match ftype {
                0 => cur[x],
                1 => cur[x].wrapping_sub(a),
                2 => cur[x].wrapping_sub(b),
                3 => cur[x].wrapping_sub(((a as u16 + b as u16) / 2) as u8),
                _ => cur[x].wrapping_sub(paeth(a, b, c)),
            }
        })
        .collect()
}

/// Pick the filter with the minimum sum of absolute differences (bytes read
/// as signed); ties go to the lowest filter type.
fn best_filter(cur: &[u8], prev: &[u8], bpp: usize) -> (u8, Vec<u8>) {
    let mut best_type = 0u8;
    let mut best_row = apply_filter(0, cur, prev, bpp);
    let mut best_score = msad(&best_row);
    for ftype in 1..=4u8 {
        let row = apply_filter(ftype, cur, prev, bpp);
        let score = msad(&row);
        if score < best_score {
            best_score = score;
            best_type = ftype;
            best_row = row;
        }
    }
    (best_type, best_row)
}

fn msad(row: &[u8]) -> u64 {
    row.iter().map(|&b| (b as i8).unsigned_abs() as u64).sum()
}

fn push_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut typed = Vec::with_capacity(4 + data.len());
    typed.extend_from_slice(ctype);
    typed.extend_from_slice(data);
    out.extend_from_slice(&typed);
    out.extend_from_slice(&crate::codec::crc::crc32(&typed).to_be_bytes());
}

/// Encode an Image as an 8-bit RGB (color type 2) non-interlaced PNG.
pub fn encode(img: &Image) -> Vec<u8> {
    let row_len = img.width * 3;
    let mut filtered = Vec::with_capacity(img.height * (row_len + 1));
    let mut prev = vec![0u8; row_len];
    let mut cur = vec![0u8; row_len];
    for y in 0..img.height {
        for x in 0..img.width {
            let px = img.get(x, y);
            cur[x * 3..x * 3 + 3].copy_from_slice(&px);
        }
        let (ftype, row) = best_filter(&cur, &prev, 3);
        filtered.push(ftype);
        filtered.extend_from_slice(&row);
        std::mem::swap(&mut prev, &mut cur);
    }
    let compressed = crate::codec::deflate::zlib_compress(&filtered);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(img.width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(img.height as u32).to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter method
    ihdr[12] = 0; // no interlace

    let mut out = Vec::with_capacity(compressed.len() + 64);
    out.extend_from_slice(&SIGNATURE);
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &compressed);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------- pure-function vectors ----------

    #[test]
    fn paeth_predictor_vectors() {
        // basics
        assert_eq!(paeth(0, 0, 0), 0);
        assert_eq!(paeth(7, 7, 7), 7);
        assert_eq!(paeth(100, 100, 100), 100);
        // asymmetric neighbors
        assert_eq!(paeth(3, 9, 5), 9);
        assert_eq!(paeth(9, 3, 5), 9);
        assert_eq!(paeth(10, 20, 15), 15);
        assert_eq!(paeth(20, 10, 15), 15);
        assert_eq!(paeth(255, 0, 128), 128);
        assert_eq!(paeth(200, 100, 150), 150);
        assert_eq!(paeth(100, 200, 150), 150);
        // ties: pa == pb <= pc must pick a (only reachable with a == b, but
        // the branch order is normative), pb == pc < pa must pick b over c.
        assert_eq!(paeth(1, 1, 0), 1); // pa == pb == 1, pc == 2 -> a branch
        assert_eq!(paeth(0, 3, 1), 3); // pa == 2, pb == pc == 1 -> b over c
        assert_eq!(paeth(4, 2, 3), 3); // pc strictly smallest -> c
        assert_eq!(paeth(0, 0, 1), 0); // p < all: pa == pb == 1 < pc -> a
        assert_eq!(paeth(0, 1, 0), 1); // pa == 1, pb == 0 -> b
        assert_eq!(paeth(1, 0, 0), 1); // pa == 0 -> a
    }

    // ---------- unfilter vectors (bpp = 3, two rows each) ----------

    fn unfilter2(f0: u8, r0: [u8; 6], f1: u8, r1: [u8; 6]) -> ([u8; 6], [u8; 6]) {
        let mut row0 = r0;
        unfilter_row(f0, &mut row0, &[0; 6], 3).unwrap();
        let mut row1 = r1;
        unfilter_row(f1, &mut row1, &row0, 3).unwrap();
        (row0, row1)
    }

    #[test]
    fn unfilter_sub_then_up() {
        let (r0, r1) = unfilter2(1, [1, 2, 3, 4, 5, 6], 2, [10; 6]);
        assert_eq!(r0, [1, 2, 3, 5, 7, 9]);
        assert_eq!(r1, [11, 12, 13, 15, 17, 19]);
    }

    #[test]
    fn unfilter_average() {
        let (r0, r1) = unfilter2(3, [10, 20, 30, 40, 50, 60], 3, [1; 6]);
        assert_eq!(r0, [10, 20, 30, 45, 60, 75]);
        assert_eq!(r1, [6, 11, 16, 26, 36, 46]);
    }

    #[test]
    fn unfilter_paeth() {
        let (r0, r1) = unfilter2(4, [5, 10, 15, 20, 25, 30], 4, [1, 2, 3, 4, 5, 6]);
        assert_eq!(r0, [5, 10, 15, 25, 35, 45]);
        assert_eq!(r1, [6, 12, 18, 29, 40, 51]);
    }

    #[test]
    fn unfilter_none_and_bad_type() {
        let mut row = [9u8, 8, 7];
        unfilter_row(0, &mut row, &[1, 1, 1], 1).unwrap();
        assert_eq!(row, [9, 8, 7]);
        assert!(unfilter_row(5, &mut row, &[1, 1, 1], 1).is_err());
    }

    // ---------- Adam7 placement for a 5x5 image ----------

    #[test]
    fn adam7_placement_5x5() {
        let pl = passes(5, 5, true);
        let mut covered = vec![vec![None; 5]; 5];
        let mut expected_pixels = Vec::new();
        for (pi, p) in pl.iter().enumerate() {
            let mut pix = Vec::new();
            for j in 0..p.h {
                for i in 0..p.w {
                    let (x, y) = (p.col_start + i * p.col_step, p.row_start + j * p.row_step);
                    assert!(x < 5 && y < 5, "pass {pi} out of bounds at ({x},{y})");
                    assert!(covered[y][x].is_none(), "pixel ({x},{y}) covered twice");
                    covered[y][x] = Some(pi);
                    pix.push((x, y));
                }
            }
            expected_pixels.push(pix);
        }
        // each pixel covered exactly once
        assert!(covered.iter().flatten().all(|c| c.is_some()));
        assert_eq!(expected_pixels[0], vec![(0, 0)]);
        assert_eq!(expected_pixels[1], vec![(4, 0)]);
        assert_eq!(expected_pixels[2], vec![(0, 4), (4, 4)]);
        assert_eq!(expected_pixels[3], vec![(2, 0), (2, 4)]);
        assert_eq!(expected_pixels[4], vec![(0, 2), (2, 2), (4, 2)]);
        assert_eq!(
            expected_pixels[5],
            vec![(1, 0), (3, 0), (1, 2), (3, 2), (1, 4), (3, 4)]
        );
        assert_eq!(
            expected_pixels[6],
            vec![
                (0, 1),
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (0, 3),
                (1, 3),
                (2, 3),
                (3, 3),
                (4, 3)
            ]
        );
    }

    #[test]
    fn adam7_zero_size_passes() {
        // 1x1: only pass 0 has pixels; raw stream must be just that pass.
        let pl = passes(1, 1, true);
        let nonempty: Vec<usize> = pl
            .iter()
            .enumerate()
            .filter(|(_, p)| p.w > 0 && p.h > 0)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(nonempty, vec![0]);
        // RGB8: pass 0 is one row of 1 filter byte + 3 bytes.
        assert_eq!(expected_raw_len(&pl, 24), Some(4));
        // 4x4: passes 1 (col start 4) and 2 (row start 4) are empty.
        let pl = passes(4, 4, true);
        assert_eq!(pl[1].w, 0);
        assert_eq!(pl[2].h, 0);
    }

    #[test]
    fn expected_len_non_interlaced() {
        // 5x3 RGB8: 3 * (1 + 15)
        assert_eq!(expected_raw_len(&passes(5, 3, false), 24), Some(48));
        // 5x3 gray1: 3 * (1 + ceil(5/8))
        assert_eq!(expected_raw_len(&passes(5, 3, false), 1), Some(6));
        // 2x2 RGBA16: 2 * (1 + 16)
        assert_eq!(expected_raw_len(&passes(2, 2, false), 64), Some(34));
    }

    // ---------- sub-byte / 16-bit sample extraction ----------

    #[test]
    fn sample_extraction() {
        // 1-bit, MSB first: 0b1010_0110
        let row = [0b1010_0110u8];
        let bits: Vec<u16> = (0..8).map(|i| sample_at(&row, i, 0, 1, 1)).collect();
        assert_eq!(bits, [1, 0, 1, 0, 0, 1, 1, 0]);
        // 2-bit: 0b11_01_00_10
        let row = [0b1101_0010u8];
        let v: Vec<u16> = (0..4).map(|i| sample_at(&row, i, 0, 1, 2)).collect();
        assert_eq!(v, [3, 1, 0, 2]);
        // 4-bit
        let row = [0xAB, 0xCD];
        let v: Vec<u16> = (0..4).map(|i| sample_at(&row, i, 0, 1, 4)).collect();
        assert_eq!(v, [0xA, 0xB, 0xC, 0xD]);
        // 16-bit big-endian, 3 channels
        let row = [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC];
        assert_eq!(sample_at(&row, 0, 0, 3, 16), 0x1234);
        assert_eq!(sample_at(&row, 0, 2, 3, 16), 0x9ABC);
        // scaling
        assert_eq!(scale_to_8(1, 1), 255);
        assert_eq!(scale_to_8(2, 2), 170);
        assert_eq!(scale_to_8(15, 4), 255);
        assert_eq!(scale_to_8(0x1234, 16), 0x12);
    }

    #[test]
    fn composite_white_rounding() {
        assert_eq!(composite_over_white([10, 20, 30], 255), [10, 20, 30]);
        assert_eq!(composite_over_white([10, 20, 30], 0), [255, 255, 255]);
        // (0*128 + 255*127 + 127)/255 = (32385+127)/255 = 127 (floor of 127.498)
        assert_eq!(composite_over_white([0, 0, 0], 128), [127, 127, 127]);
        // (255*1 + 255*254 + 127)/255 = 255
        assert_eq!(composite_over_white([255, 255, 255], 1), [255, 255, 255]);
    }

    // ---------- encoder filter heuristic ----------

    #[test]
    fn filter_heuristic_prefers_flat_residuals() {
        // Constant row, zero prior row: Sub gives [v,0,0,...] which beats None.
        let cur = [200u8; 9];
        let prev = [0u8; 9];
        let (ft, row) = best_filter(&cur, &prev, 3);
        assert_eq!(ft, 1);
        assert_eq!(&row[3..], &[0u8; 6][..]);
        // Row equal to previous row: Up wins with all-zero residuals.
        let prev = [7u8, 99, 3, 7, 99, 3, 7, 99, 3];
        let (ft, row) = best_filter(&prev, &prev, 3);
        assert_eq!(ft, 2);
        assert_eq!(row, vec![0u8; 9]);
        // round-trip: unfiltering the filtered row restores the original.
        let cur = [1u8, 250, 3, 17, 99, 200, 31, 7, 65];
        let prev = [9u8, 8, 7, 6, 5, 4, 3, 2, 1];
        for ft in 0..=4u8 {
            let mut f = apply_filter(ft, &cur, &prev, 3);
            unfilter_row(ft, &mut f, &prev, 3).unwrap();
            assert_eq!(f, cur, "filter {ft} round-trip");
        }
    }

    // ---------- malformed input (no panics) ----------
    //
    // The chunk-builder below uses a local, test-only CRC32/Adler32 so these
    // tests do not depend on src/codec/crc.rs for *constructing* files.
    // decode() itself calls crate::codec::crc — these tests require that
    // module to be implemented (it is built in parallel).

    fn ref_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    0xEDB8_8320 ^ (crc >> 1)
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn ref_adler32(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    /// zlib stream holding `data` in a single stored deflate block.
    fn stored_zlib(data: &[u8]) -> Vec<u8> {
        assert!(data.len() <= 0xFFFF);
        let mut out = vec![0x78, 0x01, 0x01];
        out.extend_from_slice(&(data.len() as u16).to_le_bytes());
        out.extend_from_slice(&(!(data.len() as u16)).to_le_bytes());
        out.extend_from_slice(data);
        out.extend_from_slice(&ref_adler32(data).to_be_bytes());
        out
    }

    fn chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        let mut typed = ctype.to_vec();
        typed.extend_from_slice(data);
        out.extend_from_slice(&typed);
        out.extend_from_slice(&ref_crc32(&typed).to_be_bytes());
        out
    }

    fn ihdr_bytes(w: u32, h: u32, depth: u8, color: u8) -> [u8; 13] {
        let mut d = [0u8; 13];
        d[0..4].copy_from_slice(&w.to_be_bytes());
        d[4..8].copy_from_slice(&h.to_be_bytes());
        d[8] = depth;
        d[9] = color;
        d
    }

    #[test]
    fn rejects_bad_signature_and_truncation() {
        assert!(decode(&[]).is_err());
        assert!(decode(&[0x89, b'P', b'N', b'G', 0, 1, 2, 3, 4]).is_err());
        assert!(decode(&SIGNATURE).is_err()); // no chunks at all
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&[0, 0, 0, 13, b'I', b'H', b'D', b'R']); // header only
        assert!(decode(&f).is_err());
        // length larger than remaining data
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&[0, 0, 1, 0, b'I', b'H', b'D', b'R', 1, 2, 3, 4]);
        assert!(decode(&f).is_err());
    }

    #[test]
    fn rejects_bad_crc() {
        let mut f = SIGNATURE.to_vec();
        let mut c = chunk(b"IHDR", &ihdr_bytes(1, 1, 8, 2));
        let n = c.len();
        c[n - 1] ^= 0xFF; // corrupt CRC
        f.extend_from_slice(&c);
        let e = decode(&f).unwrap_err();
        assert!(e.to_string().contains("crc"), "got: {e}");
    }

    #[test]
    fn rejects_bad_ihdr() {
        for ihdr in [
            ihdr_bytes(0, 1, 8, 2),  // zero width
            ihdr_bytes(1, 0, 8, 2),  // zero height
            ihdr_bytes(1, 1, 3, 2),  // bad depth
            ihdr_bytes(1, 1, 16, 3), // palette can't be 16-bit
            ihdr_bytes(1, 1, 4, 2),  // RGB can't be 4-bit
            ihdr_bytes(1, 1, 8, 7),  // bad color type
        ] {
            let mut f = SIGNATURE.to_vec();
            f.extend_from_slice(&chunk(b"IHDR", &ihdr));
            assert!(decode(&f).is_err(), "ihdr {ihdr:?} should be rejected");
        }
        // huge dimensions must be rejected without allocating
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(0x7FFF_FFFF, 0x7FFF_FFFF, 8, 2)));
        assert!(decode(&f).is_err());
    }

    #[test]
    fn rejects_unknown_critical_chunk_skips_ancillary() {
        let base = |extra: &[u8]| {
            let mut f = SIGNATURE.to_vec();
            f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(1, 1, 8, 2)));
            f.extend_from_slice(extra);
            f.extend_from_slice(&chunk(b"IDAT", &stored_zlib(&[0, 1, 2, 3])));
            f.extend_from_slice(&chunk(b"IEND", &[]));
            f
        };
        // unknown ancillary chunk -> skipped, decodes fine
        let img = decode(&base(&chunk(b"tEXt", b"k\0v"))).unwrap();
        assert_eq!(img.pixels, vec![[1, 2, 3]]);
        // unknown critical chunk -> error
        let e = decode(&base(&chunk(b"KRIT", b"xx"))).unwrap_err();
        assert!(e.to_string().contains("critical"), "got: {e}");
    }

    #[test]
    fn rejects_palette_index_out_of_range() {
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(1, 1, 8, 3)));
        f.extend_from_slice(&chunk(b"PLTE", &[10, 20, 30, 40, 50, 60])); // 2 entries
        f.extend_from_slice(&chunk(b"IDAT", &stored_zlib(&[0, 5]))); // index 5
        f.extend_from_slice(&chunk(b"IEND", &[]));
        let e = decode(&f).unwrap_err();
        assert!(e.to_string().contains("palette index"), "got: {e}");
    }

    #[test]
    fn rejects_wrong_decompressed_length() {
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(2, 1, 8, 2)));
        // expected raw = 1 + 6 = 7 bytes; supply 5
        f.extend_from_slice(&chunk(b"IDAT", &stored_zlib(&[0, 1, 2, 3, 4])));
        f.extend_from_slice(&chunk(b"IEND", &[]));
        assert!(decode(&f).is_err());
    }

    #[test]
    fn decodes_minimal_handmade_png() {
        // 2x2 RGB8, filter None on both rows, via two IDAT chunks split
        // mid-stream to exercise concatenation.
        let raw = [
            0u8, 255, 0, 0, 0, 255, 0, // row 0: red, green
            0, 0, 0, 255, 9, 9, 9, // row 1: blue, gray
        ];
        let z = stored_zlib(&raw);
        let (z1, z2) = z.split_at(5);
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(2, 2, 8, 2)));
        f.extend_from_slice(&chunk(b"IDAT", z1));
        f.extend_from_slice(&chunk(b"IDAT", z2));
        f.extend_from_slice(&chunk(b"IEND", &[]));
        let img = decode(&f).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.get(0, 0), [255, 0, 0]);
        assert_eq!(img.get(1, 0), [0, 255, 0]);
        assert_eq!(img.get(0, 1), [0, 0, 255]);
        assert_eq!(img.get(1, 1), [9, 9, 9]);
    }

    #[test]
    fn trns_rgb16_requires_full_16bit_match() {
        // 2x1 RGB16, tRNS = (0x1234, 0x5678, 0x9ABC).
        // Pixel 0 matches all 16 bits -> transparent -> white.
        // Pixel 1 matches only in the high bytes (which is all that survives
        // the 16->8 reduction) -> must stay opaque.
        let raw = [
            0u8, // filter None
            0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, // pixel 0
            0x12, 0xFF, 0x56, 0xFF, 0x9A, 0xFF, // pixel 1
        ];
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(2, 1, 16, 2)));
        f.extend_from_slice(&chunk(b"tRNS", &[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC]));
        f.extend_from_slice(&chunk(b"IDAT", &stored_zlib(&raw)));
        f.extend_from_slice(&chunk(b"IEND", &[]));
        let img = decode(&f).unwrap();
        assert_eq!(img.get(0, 0), [255, 255, 255]); // exact match -> transparent
        assert_eq!(img.get(1, 0), [0x12, 0x56, 0x9A]); // high-bytes-only -> opaque
    }

    #[test]
    fn trns_gray16_requires_full_16bit_match() {
        // 2x1 gray16, tRNS = 0x1234: exact match transparent, high-byte-only
        // match opaque (same rule as the RGB path).
        let raw = [0u8, 0x12, 0x34, 0x12, 0xFF];
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(2, 1, 16, 0)));
        f.extend_from_slice(&chunk(b"tRNS", &[0x12, 0x34]));
        f.extend_from_slice(&chunk(b"IDAT", &stored_zlib(&raw)));
        f.extend_from_slice(&chunk(b"IEND", &[]));
        let img = decode(&f).unwrap();
        assert_eq!(img.get(0, 0), [255, 255, 255]);
        assert_eq!(img.get(1, 0), [0x12, 0x12, 0x12]);
    }

    #[test]
    fn trns_rgb8_ignores_high_bytes_like_gray() {
        // At depth 8 only the low byte of each 16-bit tRNS field is
        // significant; out-of-spec nonzero high bytes are masked off, matching
        // the grayscale path (and libpng).
        let raw = [0u8, 10, 20, 30];
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(1, 1, 8, 2)));
        f.extend_from_slice(&chunk(b"tRNS", &[0xAA, 10, 0xBB, 20, 0xCC, 30]));
        f.extend_from_slice(&chunk(b"IDAT", &stored_zlib(&raw)));
        f.extend_from_slice(&chunk(b"IEND", &[]));
        let img = decode(&f).unwrap();
        assert_eq!(img.get(0, 0), [255, 255, 255]); // low bytes match -> transparent
    }

    #[test]
    fn idat_amplification_capped_at_expected_len() {
        // 1x1 gray8 expects 2 raw bytes, but the IDAT zlib stream (120 bytes,
        // python3 zlib.compress(b"\x00" * 100000, 9)) expands to 100 000.
        // Decompression must stop at the cap instead of materializing it all.
        let bomb: [u8; 120] = [
            0x78, 0xDA, 0xED, 0xC1, 0x31, 0x01, 0x00, 0x00, 0x00, 0xC2, 0xA0, 0xF5, 0x4F, 0x6D,
            0x0D, 0x0F, 0xA0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x80, 0x57, 0x03, 0x86, 0xAF, 0x00, 0x01,
        ];
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(1, 1, 8, 0)));
        f.extend_from_slice(&chunk(b"IDAT", &bomb));
        f.extend_from_slice(&chunk(b"IEND", &[]));
        let e = decode(&f).unwrap_err();
        assert!(e.to_string().contains("size limit"), "got: {e}");
    }

    #[test]
    fn trns_composites_over_white() {
        // 2x1 gray8 with tRNS marking value 50 as transparent.
        let raw = [0u8, 50, 100];
        let mut f = SIGNATURE.to_vec();
        f.extend_from_slice(&chunk(b"IHDR", &ihdr_bytes(2, 1, 8, 0)));
        f.extend_from_slice(&chunk(b"tRNS", &[0, 50]));
        f.extend_from_slice(&chunk(b"IDAT", &stored_zlib(&raw)));
        f.extend_from_slice(&chunk(b"IEND", &[]));
        let img = decode(&f).unwrap();
        assert_eq!(img.get(0, 0), [255, 255, 255]); // transparent -> white
        assert_eq!(img.get(1, 0), [100, 100, 100]);
    }
}

//! BMP decode (24/32-bit uncompressed BITMAPINFOHEADER) and 24-bit encode.

use crate::image::{Image, ImageError};

fn u16_le(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

fn u32_le(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn i32_le(data: &[u8], off: usize) -> i32 {
    u32_le(data, off) as i32
}

pub fn decode(data: &[u8]) -> Result<Image, ImageError> {
    // --- 14-byte file header ---
    if data.len() < 14 {
        return Err(ImageError("bmp: file too short for file header".into()));
    }
    if &data[0..2] != b"BM" {
        return Err(ImageError("bmp: missing 'BM' signature".into()));
    }
    let pixel_offset = u32_le(data, 10) as usize;

    // --- info header: BITMAPINFOHEADER (40) or any later, larger variant ---
    if data.len() < 18 {
        return Err(ImageError(
            "bmp: file too short for info header size".into(),
        ));
    }
    let header_size = u32_le(data, 14) as usize;
    if header_size < 40 {
        return Err(ImageError(format!(
            "bmp: unsupported info header size {header_size} (need BITMAPINFOHEADER, >= 40)"
        )));
    }
    let headers_end = 14usize
        .checked_add(header_size)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| ImageError("bmp: truncated info header".into()))?;
    // header_size >= 40 and headers_end <= data.len(), so bytes 14..54 exist.

    let width = i32_le(data, 18);
    let raw_height = i32_le(data, 22);
    let bpp = u16_le(data, 28);
    let compression = u32_le(data, 30);

    if compression != 0 {
        return Err(ImageError(format!(
            "bmp: unsupported compression {compression} (only uncompressed BI_RGB supported)"
        )));
    }
    if bpp != 24 && bpp != 32 {
        return Err(ImageError(format!(
            "bmp: unsupported bit depth {bpp} (only 24-bit BGR and 32-bit BGRX supported)"
        )));
    }
    if width <= 0 {
        return Err(ImageError(format!("bmp: invalid width {width}")));
    }
    if raw_height == 0 {
        return Err(ImageError("bmp: invalid height 0".into()));
    }
    let top_down = raw_height < 0; // negative height = rows stored top-down
    let w = width as usize;
    let h = raw_height.unsigned_abs() as usize;
    let bytes_pp = usize::from(bpp / 8);

    // Rows are padded to 4-byte multiples.
    let stride = w
        .checked_mul(bytes_pp)
        .and_then(|row| row.checked_next_multiple_of(4))
        .ok_or_else(|| ImageError(format!("bmp: row size overflow for width {w}")))?;
    let needed = stride
        .checked_mul(h)
        .ok_or_else(|| ImageError(format!("bmp: pixel data size overflow for {w}x{h}")))?;
    if pixel_offset < headers_end {
        return Err(ImageError(format!(
            "bmp: pixel data offset {pixel_offset} overlaps headers (end {headers_end})"
        )));
    }
    let end = pixel_offset
        .checked_add(needed)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| {
            ImageError(format!(
                "bmp: truncated pixel data: need {needed} bytes at offset {pixel_offset}, file is {} bytes",
                data.len()
            ))
        })?;
    debug_assert!(end <= data.len());
    w.checked_mul(h)
        .ok_or_else(|| ImageError(format!("bmp: dimensions {w}x{h} overflow")))?;

    let mut img = Image::new(w, h);
    for y in 0..h {
        let src_row = if top_down { y } else { h - 1 - y };
        let row = pixel_offset + src_row * stride;
        for x in 0..w {
            let p = row + x * bytes_pp;
            // Stored as BGR (24-bit) or BGRX (32-bit).
            img.set(x, y, [data[p + 2], data[p + 1], data[p]]);
        }
    }
    Ok(img)
}

pub fn encode(img: &Image) -> Vec<u8> {
    let w = img.width;
    let h = img.height;
    let row_bytes = w * 3;
    let stride = row_bytes.next_multiple_of(4);
    let pixel_data_size = stride * h;
    let file_size = 54 + pixel_data_size;

    let mut out = Vec::with_capacity(file_size);
    // File header (14 bytes).
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 4]); // reserved
    out.extend_from_slice(&54u32.to_le_bytes()); // pixel data offset

    // BITMAPINFOHEADER (40 bytes).
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes()); // positive: bottom-up
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&24u16.to_le_bytes()); // bits per pixel
    out.extend_from_slice(&0u32.to_le_bytes()); // compression = BI_RGB
    out.extend_from_slice(&(pixel_data_size as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes()); // x pixels/metre (72 DPI)
    out.extend_from_slice(&2835i32.to_le_bytes()); // y pixels/metre
    out.extend_from_slice(&0u32.to_le_bytes()); // colors used
    out.extend_from_slice(&0u32.to_le_bytes()); // colors important

    // Pixel data: bottom-up rows, BGR, zero-padded to 4-byte stride.
    let pad = [0u8; 3];
    for y in (0..h).rev() {
        for x in 0..w {
            let [r, g, b] = img.get(x, y);
            out.extend_from_slice(&[b, g, r]);
        }
        out.extend_from_slice(&pad[..stride - row_bytes]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a BMP file: 14-byte file header + `header_size` info header
    /// (extra bytes zeroed) + `gap` filler bytes + pixel data, with the
    /// pixel-data offset pointing past the gap.
    fn build_bmp(
        width: i32,
        height: i32,
        bpp: u16,
        compression: u32,
        header_size: u32,
        gap: usize,
        pixel_data: &[u8],
    ) -> Vec<u8> {
        let offset = 14 + header_size as usize + gap;
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&((offset + pixel_data.len()) as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        out.extend_from_slice(&header_size.to_le_bytes());
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&bpp.to_le_bytes());
        out.extend_from_slice(&compression.to_le_bytes());
        out.extend_from_slice(&[0u8; 20]); // image size, ppm, colors used/important
        out.extend_from_slice(&vec![0u8; (header_size as usize).saturating_sub(40) + gap]);
        out.extend_from_slice(pixel_data);
        out
    }

    // 3x2 image: row 0 = (1,2,3)(4,5,6)(7,8,9), row 1 = (10,11,12)(13,14,15)(16,17,18).
    // 24-bit stride = 12 (3 pad bytes). Bottom-up: file row 0 = image row 1.
    const PX_3X2_BOTTOM_UP: [u8; 24] = [
        12, 11, 10, 15, 14, 13, 18, 17, 16, 0, 0, 0, // image row 1
        3, 2, 1, 6, 5, 4, 9, 8, 7, 0, 0, 0, // image row 0
    ];

    fn assert_3x2(img: &Image) {
        assert_eq!((img.width, img.height), (3, 2));
        assert_eq!(img.get(0, 0), [1, 2, 3]);
        assert_eq!(img.get(1, 0), [4, 5, 6]);
        assert_eq!(img.get(2, 0), [7, 8, 9]);
        assert_eq!(img.get(0, 1), [10, 11, 12]);
        assert_eq!(img.get(1, 1), [13, 14, 15]);
        assert_eq!(img.get(2, 1), [16, 17, 18]);
    }

    #[test]
    fn decodes_24bit_bottom_up_with_padding() {
        let img = decode(&build_bmp(3, 2, 24, 0, 40, 0, &PX_3X2_BOTTOM_UP)).unwrap();
        assert_3x2(&img);
    }

    #[test]
    fn decodes_negative_height_top_down() {
        let pixel_data = [
            3, 2, 1, 6, 5, 4, 9, 8, 7, 0, 0, 0, // image row 0 first
            12, 11, 10, 15, 14, 13, 18, 17, 16, 0, 0, 0,
        ];
        let img = decode(&build_bmp(3, -2, 24, 0, 40, 0, &pixel_data)).unwrap();
        assert_3x2(&img);
    }

    #[test]
    fn decodes_32bit_bgrx() {
        // 2x2: row 0 = (1,2,3)(4,5,6), row 1 = (7,8,9)(10,11,12); X byte = 0x99.
        let pixel_data = [
            9, 8, 7, 0x99, 12, 11, 10, 0x99, // image row 1 (bottom-up)
            3, 2, 1, 0x99, 6, 5, 4, 0x99, // image row 0
        ];
        let img = decode(&build_bmp(2, 2, 32, 0, 40, 0, &pixel_data)).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.get(0, 0), [1, 2, 3]);
        assert_eq!(img.get(1, 0), [4, 5, 6]);
        assert_eq!(img.get(0, 1), [7, 8, 9]);
        assert_eq!(img.get(1, 1), [10, 11, 12]);
    }

    #[test]
    fn honors_pixel_offset_and_larger_header() {
        // BITMAPV5HEADER-sized info header plus an 8-byte gap before pixels.
        let img = decode(&build_bmp(3, 2, 24, 0, 124, 8, &PX_3X2_BOTTOM_UP)).unwrap();
        assert_3x2(&img);
    }

    #[test]
    fn rejects_truncated_files() {
        let full = build_bmp(3, 2, 24, 0, 40, 0, &PX_3X2_BOTTOM_UP);
        assert!(decode(&full[..full.len() - 1]).is_err()); // missing last pad byte
        assert!(decode(&full[..54]).is_err()); // headers only
        assert!(decode(&full[..20]).is_err()); // mid info header
        assert!(decode(&full[..10]).is_err()); // mid file header
        assert!(decode(b"").is_err());
        assert!(decode(b"BM").is_err());
    }

    #[test]
    fn rejects_unsupported_bpp_and_compression() {
        let err = decode(&build_bmp(3, 2, 8, 0, 40, 0, &[0u8; 8])).unwrap_err();
        assert!(err.to_string().contains("bit depth"), "{err}");
        let err = decode(&build_bmp(3, 2, 24, 1, 40, 0, &PX_3X2_BOTTOM_UP)).unwrap_err();
        assert!(err.to_string().contains("compression"), "{err}");
        let err = decode(&build_bmp(3, 2, 24, 3, 40, 0, &PX_3X2_BOTTOM_UP)).unwrap_err();
        assert!(err.to_string().contains("compression"), "{err}");
    }

    #[test]
    fn rejects_hostile_headers_without_panicking() {
        assert!(decode(&build_bmp(0, 2, 24, 0, 40, 0, &[])).is_err()); // zero width
        assert!(decode(&build_bmp(-3, 2, 24, 0, 40, 0, &[])).is_err()); // negative width
        assert!(decode(&build_bmp(3, 0, 24, 0, 40, 0, &[])).is_err()); // zero height
        assert!(decode(&build_bmp(i32::MAX, i32::MAX, 24, 0, 40, 0, &[])).is_err());
        assert!(decode(&build_bmp(3, i32::MIN, 24, 0, 40, 0, &[0u8; 24])).is_err());
        assert!(decode(&build_bmp(3, 2, 24, 0, 39, 0, &PX_3X2_BOTTOM_UP)).is_err());

        // Pixel offset pointing into the headers.
        let mut bad = build_bmp(3, 2, 24, 0, 40, 0, &PX_3X2_BOTTOM_UP);
        bad[10..14].copy_from_slice(&4u32.to_le_bytes());
        assert!(decode(&bad).is_err());
        // Pixel offset beyond end of file.
        let mut bad = build_bmp(3, 2, 24, 0, 40, 0, &PX_3X2_BOTTOM_UP);
        bad[10..14].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(&bad).is_err());
        // Huge claimed info header size.
        let mut bad = build_bmp(3, 2, 24, 0, 40, 0, &PX_3X2_BOTTOM_UP);
        bad[14..18].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode(&bad).is_err());
    }

    #[test]
    fn encode_header_fields() {
        let mut img = Image::new(3, 2);
        for y in 0..2 {
            for x in 0..3 {
                img.set(x, y, [(y * 3 + x) as u8 * 3 + 1, 0, 0]);
            }
        }
        let enc = encode(&img);
        assert_eq!(enc.len(), 54 + 12 * 2); // stride 12 for width 3
        assert_eq!(&enc[0..2], b"BM");
        assert_eq!(
            u32::from_le_bytes(enc[2..6].try_into().unwrap()) as usize,
            enc.len()
        );
        assert_eq!(u32::from_le_bytes(enc[10..14].try_into().unwrap()), 54); // offset
        assert_eq!(u32::from_le_bytes(enc[14..18].try_into().unwrap()), 40); // header size
        assert_eq!(i32::from_le_bytes(enc[18..22].try_into().unwrap()), 3); // width
        assert_eq!(i32::from_le_bytes(enc[22..26].try_into().unwrap()), 2); // bottom-up
        assert_eq!(u16::from_le_bytes(enc[28..30].try_into().unwrap()), 24); // bpp
        assert_eq!(u32::from_le_bytes(enc[30..34].try_into().unwrap()), 0); // BI_RGB

        // First stored row is the bottom image row, BGR order.
        assert_eq!(&enc[54..57], &[0, 0, 10]); // pixel (0,1) = [10,0,0] -> B,G,R
    }

    #[test]
    fn encode_decode_roundtrip() {
        for (w, h) in [(1usize, 1usize), (3, 2), (4, 4), (5, 3), (2, 7)] {
            let mut img = Image::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    img.set(
                        x,
                        y,
                        [(x * 37 + y) as u8, ((y * 91) ^ x) as u8, (x * y + 5) as u8],
                    );
                }
            }
            let enc = encode(&img);
            let dec = decode(&enc).unwrap_or_else(|e| panic!("roundtrip {w}x{h}: {e}"));
            assert_eq!(dec, img, "roundtrip {w}x{h}");
        }
    }
}

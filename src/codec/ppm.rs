//! PPM (P6, binary) decode and encode.

use crate::image::{Image, ImageError};

/// Whitespace as defined by the Netpbm spec: space, TAB, CR, LF, VT, FF.
fn is_ppm_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Header tokenizer: tokens are runs of non-whitespace bytes; `#` starts a
/// comment running to end-of-line and is legal between any two tokens.
struct Tokens<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Tokens<'a> {
    fn skip_whitespace_and_comments(&mut self) {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if is_ppm_whitespace(b) {
                self.pos += 1;
            } else if b == b'#' {
                while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn token(&mut self) -> Result<&'a [u8], ImageError> {
        self.skip_whitespace_and_comments();
        let start = self.pos;
        while self.pos < self.data.len()
            && !is_ppm_whitespace(self.data[self.pos])
            && self.data[self.pos] != b'#'
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(ImageError("ppm: unexpected end of header".into()));
        }
        Ok(&self.data[start..self.pos])
    }

    fn number(&mut self, what: &str) -> Result<u64, ImageError> {
        let tok = self.token()?;
        let s = std::str::from_utf8(tok)
            .map_err(|_| ImageError(format!("ppm: invalid {what} token (not ASCII)")))?;
        s.parse::<u64>()
            .map_err(|_| ImageError(format!("ppm: invalid {what}: {s:?}")))
    }
}

/// Scale a sample in 0..=maxval to 0..=255 with rounding.
fn scale(v: u32, maxval: u32) -> u8 {
    ((v * 255 + maxval / 2) / maxval).min(255) as u8
}

pub fn decode(data: &[u8]) -> Result<Image, ImageError> {
    let mut t = Tokens { data, pos: 0 };
    let magic = t.token()?;
    if magic != b"P6" {
        return Err(ImageError(format!(
            "ppm: bad magic {:?}: only binary P6 supported",
            String::from_utf8_lossy(magic)
        )));
    }
    let width = t.number("width")?;
    let height = t.number("height")?;
    let maxval = t.number("maxval")?;
    if width == 0 || height == 0 {
        return Err(ImageError(format!(
            "ppm: dimensions must be positive, got {width}x{height}"
        )));
    }
    if maxval == 0 || maxval > 65535 {
        return Err(ImageError(format!(
            "ppm: maxval {maxval} out of range (1-65535)"
        )));
    }
    // Exactly one whitespace byte separates the maxval from the binary data.
    if t.pos >= data.len() || !is_ppm_whitespace(data[t.pos]) {
        return Err(ImageError(
            "ppm: expected a single whitespace byte after maxval".into(),
        ));
    }
    let body = &data[t.pos + 1..];

    let w =
        usize::try_from(width).map_err(|_| ImageError(format!("ppm: width {width} too large")))?;
    let h = usize::try_from(height)
        .map_err(|_| ImageError(format!("ppm: height {height} too large")))?;
    let bytes_per_sample: usize = if maxval > 255 { 2 } else { 1 };
    let needed = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .ok_or_else(|| ImageError(format!("ppm: image dimensions {w}x{h} overflow")))?;
    if body.len() < needed {
        return Err(ImageError(format!(
            "ppm: truncated pixel data: need {needed} bytes, have {}",
            body.len()
        )));
    }

    let maxval = maxval as u32;
    let mut img = Image::new(w, h);
    if bytes_per_sample == 1 {
        for (px, chunk) in img.pixels.iter_mut().zip(body.chunks_exact(3)) {
            *px = [
                scale(u32::from(chunk[0]), maxval),
                scale(u32::from(chunk[1]), maxval),
                scale(u32::from(chunk[2]), maxval),
            ];
        }
    } else {
        // 2-byte big-endian samples.
        for (px, chunk) in img.pixels.iter_mut().zip(body.chunks_exact(6)) {
            let s = |i: usize| (u32::from(chunk[2 * i]) << 8) | u32::from(chunk[2 * i + 1]);
            *px = [
                scale(s(0), maxval),
                scale(s(1), maxval),
                scale(s(2), maxval),
            ];
        }
    }
    Ok(img)
}

pub fn encode(img: &Image) -> Vec<u8> {
    let header = format!("P6\n{} {}\n255\n", img.width, img.height);
    let mut out = Vec::with_capacity(header.len() + img.pixels.len() * 3);
    out.extend_from_slice(header.as_bytes());
    for px in &img.pixels {
        out.extend_from_slice(px);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_basic_p6() {
        let mut data = b"P6\n2 2\n255\n".to_vec();
        data.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30]);
        let img = decode(&data).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.get(0, 0), [255, 0, 0]);
        assert_eq!(img.get(1, 0), [0, 255, 0]);
        assert_eq!(img.get(0, 1), [0, 0, 255]);
        assert_eq!(img.get(1, 1), [10, 20, 30]);
    }

    #[test]
    fn decodes_with_comments_and_whitespace_variants() {
        let mut data =
            b"P6 # magic comment\n# full line\n  2\t# width\n\r\n2 # height\n255\n".to_vec();
        data.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        let img = decode(&data).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.get(0, 0), [1, 2, 3]);
        assert_eq!(img.get(1, 1), [10, 11, 12]);
    }

    #[test]
    fn data_starts_immediately_after_single_whitespace() {
        // First data byte is 0x0A (LF) — must be read as data, not skipped.
        let mut data = b"P6\n1 1\n255\n".to_vec();
        data.extend_from_slice(b"\n #");
        assert_eq!(decode(&data).unwrap().get(0, 0), [10, 32, 35]);
    }

    #[test]
    fn decodes_maxval_65535_with_rounding() {
        // Expectations from python: (v*255 + 32767) // 65535
        let mut data = b"P6\n2 1\n65535\n".to_vec();
        data.extend_from_slice(&[
            0xff, 0xff, // 65535 -> 255
            0x80, 0x00, // 32768 -> 128
            0x01, 0x01, // 257   -> 1
            0x00, 0x00, // 0     -> 0
            0x00, 0x01, // 1     -> 0
            0x7f, 0xff, // 32767 -> 127
        ]);
        let img = decode(&data).unwrap();
        assert_eq!(img.get(0, 0), [255, 128, 1]);
        assert_eq!(img.get(1, 0), [0, 0, 127]);
    }

    #[test]
    fn decodes_small_maxval_scaling() {
        // maxval 100: (v*255 + 50) / 100
        let mut data = b"P6\n2 1\n100\n".to_vec();
        data.extend_from_slice(&[100, 50, 0, 1, 99, 100]);
        let img = decode(&data).unwrap();
        assert_eq!(img.get(0, 0), [255, 128, 0]);
        assert_eq!(img.get(1, 0), [3, 252, 255]);
    }

    #[test]
    fn clamps_samples_above_maxval() {
        // Hostile input: sample 200 with maxval 100 must clamp, not overflow.
        let mut data = b"P6\n1 1\n100\n".to_vec();
        data.extend_from_slice(&[200, 0, 0]);
        assert_eq!(decode(&data).unwrap().get(0, 0), [255, 0, 0]);
    }

    #[test]
    fn rejects_p3_and_bad_magic() {
        let err = decode(b"P3\n1 1\n255\n255 0 0\n").unwrap_err();
        assert!(
            err.to_string().contains("only binary P6 supported"),
            "{err}"
        );
        let err = decode(b"XX\n1 1\n255\n\0\0\0").unwrap_err();
        assert!(
            err.to_string().contains("only binary P6 supported"),
            "{err}"
        );
    }

    #[test]
    fn rejects_bad_maxval() {
        assert!(decode(b"P6\n1 1\n0\n\0\0\0").is_err());
        assert!(decode(b"P6\n1 1\n65536\n\0\0\0\0\0\0").is_err());
        assert!(decode(b"P6\n1 1\n-1\n\0\0\0").is_err());
    }

    #[test]
    fn rejects_short_data() {
        assert!(decode(b"P6\n2 2\n255\n\xff\x00").is_err());
        assert!(decode(b"P6\n2 2\n255\n").is_err());
        let mut data = b"P6\n2 2\n65535\n".to_vec();
        data.extend_from_slice(&[0u8; 23]); // needs 24
        assert!(decode(&data).is_err());
    }

    #[test]
    fn rejects_truncated_or_malformed_header() {
        assert!(decode(b"").is_err());
        assert!(decode(b"P6").is_err());
        assert!(decode(b"P6\n2").is_err());
        assert!(decode(b"P6\n2 2").is_err());
        assert!(decode(b"P6\n2 2\n255").is_err()); // no whitespace after maxval
        assert!(decode(b"P6\nab cd\n255\n\0\0\0").is_err());
        assert!(decode(b"P6\n0 5\n255\n").is_err());
        assert!(decode(b"P6\n2 2\n255#c\n\0\0\0").is_err()); // '#' right after maxval
    }

    #[test]
    fn rejects_dimension_overflow_without_panicking() {
        let data = format!("P6\n{} {}\n255\n", u64::MAX, u64::MAX);
        assert!(decode(data.as_bytes()).is_err());
        let data = format!("P6\n{} {}\n255\n", 1u64 << 40, 1u64 << 40);
        assert!(decode(data.as_bytes()).is_err());
    }

    #[test]
    fn encode_format_and_roundtrip() {
        let mut img = Image::new(5, 4);
        for y in 0..4 {
            for x in 0..5 {
                img.set(x, y, [(x * 50) as u8, (y * 60) as u8, (x * y * 17) as u8]);
            }
        }
        let enc = encode(&img);
        assert!(enc.starts_with(b"P6\n5 4\n255\n"));
        assert_eq!(enc.len(), b"P6\n5 4\n255\n".len() + 5 * 4 * 3);
        assert_eq!(decode(&enc).unwrap(), img);
    }
}

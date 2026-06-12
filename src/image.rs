//! Core image type and format dispatch.

use std::path::Path;

/// An 8-bit RGB image, row-major, no padding.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// width * height pixels, each [r, g, b].
    pub pixels: Vec<[u8; 3]>,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Image {
        Image {
            width,
            height,
            pixels: vec![[0, 0, 0]; width * height],
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [u8; 3] {
        self.pixels[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, px: [u8; 3]) {
        self.pixels[y * self.width + x] = px;
    }

    /// Nearest-neighbor integer upscale.
    pub fn upscale(&self, factor: usize) -> Image {
        assert!(factor >= 1);
        if factor == 1 {
            return self.clone();
        }
        let mut out = Image::new(self.width * factor, self.height * factor);
        for y in 0..out.height {
            for x in 0..out.width {
                out.set(x, y, self.get(x / factor, y / factor));
            }
        }
        out
    }
}

/// Image decode/encode errors with a human-readable message.
#[derive(Debug)]
pub struct ImageError(pub String);

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ImageError {}

impl From<std::io::Error> for ImageError {
    fn from(e: std::io::Error) -> Self {
        ImageError(format!("i/o error: {e}"))
    }
}

/// Load an image, detecting the format from its magic bytes.
/// Supports PNG, baseline JPEG, BMP (24/32-bit uncompressed) and PPM (P6).
pub fn load(path: &Path) -> Result<Image, ImageError> {
    let data = std::fs::read(path)
        .map_err(|e| ImageError(format!("cannot read {}: {e}", path.display())))?;
    if data.len() >= 8 && data[..8] == [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'] {
        crate::codec::png::decode(&data)
    } else if data.len() >= 2 && data[..2] == [0xff, 0xd8] {
        crate::codec::jpeg::decode(&data)
    } else if data.len() >= 2 && &data[..2] == b"BM" {
        crate::codec::bmp::decode(&data)
    } else if data.len() >= 2 && &data[..2] == b"P6" {
        crate::codec::ppm::decode(&data)
    } else if data.len() >= 2 && &data[..2] == b"P3" {
        Err(ImageError(format!(
            "{}: ASCII PPM (P3) is not supported; convert to binary PPM (P6)",
            path.display()
        )))
    } else {
        Err(ImageError(format!(
            "{}: unrecognized image format (supported: PNG, baseline JPEG, BMP, PPM)",
            path.display()
        )))
    }
}

/// Save an image; the format is chosen by the file extension
/// (.png, .bmp, .ppm — default PNG for unknown extensions).
pub fn save(img: &Image, path: &Path) -> Result<(), ImageError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let bytes = match ext.as_str() {
        "bmp" => crate::codec::bmp::encode(img),
        "ppm" => crate::codec::ppm::encode(img),
        "jpg" | "jpeg" => {
            return Err(ImageError(
                "JPEG output is not supported; use .png, .bmp or .ppm".into(),
            ))
        }
        _ => crate::codec::png::encode(img),
    };
    std::fs::write(path, bytes)
        .map_err(|e| ImageError(format!("cannot write {}: {e}", path.display())))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write `data` to a unique temp file, run `f` on its path, then clean up.
    fn with_temp_file<R>(name: &str, data: &[u8], f: impl FnOnce(&Path) -> R) -> R {
        let path =
            std::env::temp_dir().join(format!("img2px-image-test-{}-{name}", std::process::id()));
        std::fs::write(&path, data).expect("write temp file");
        let r = f(&path);
        let _ = std::fs::remove_file(&path);
        r
    }

    #[test]
    fn load_p3_ppm_gives_specific_error() {
        let p3 = b"P3\n2 2\n255\n0 0 0 255 255 255 0 0 0 255 255 255\n";
        with_temp_file("p3.ppm", p3, |path| {
            let err = load(path).expect_err("P3 must be rejected");
            assert!(
                err.to_string()
                    .contains("ASCII PPM (P3) is not supported; convert to binary PPM (P6)"),
                "unexpected message: {err}"
            );
        });
    }

    #[test]
    fn load_unknown_format_gives_generic_error() {
        with_temp_file("junk.bin", b"not an image at all", |path| {
            let err = load(path).expect_err("junk must be rejected");
            let msg = err.to_string();
            assert!(msg.contains("unrecognized image format"), "got: {msg}");
            assert!(!msg.contains("P3"), "got: {msg}");
        });
    }
}

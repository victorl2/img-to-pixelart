use img_to_pixelart::{cli, image, pixelate};

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match cli::parse(&argv) {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("run with --help for usage");
            return ExitCode::from(2);
        }
    };

    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &cli::Args) -> Result<(), String> {
    // Validate the output path up front: an unsupported extension should
    // fail immediately, not after the whole pixelation pipeline has run.
    let out_path = args
        .output
        .clone()
        .unwrap_or_else(|| default_output_name(&args.input));
    validate_output_extension(&out_path)?;

    let input = image::load(Path::new(&args.input)).map_err(|e| e.to_string())?;

    // Resolve output dimensions: keep aspect ratio when only one is given;
    // default to width 64 when neither is given.
    let (ow, oh) = resolve_size(input.width, input.height, args.width, args.height)?;

    // Image::upscale multiplies dimensions and allocates w*h pixels;
    // guard against overflow before any work is done.
    if ow
        .checked_mul(args.upscale)
        .zip(oh.checked_mul(args.upscale))
        .and_then(|(w, h)| w.checked_mul(h))
        .is_none()
    {
        return Err("output dimensions overflow".into());
    }

    let opts = pixelate::Options {
        out_width: ow,
        out_height: oh,
        palette_size: args.colors,
        saturation: args.saturation,
        verbose: args.verbose,
        ..pixelate::Options::default()
    };

    let result = pixelate::pixelate(&input, &opts);

    if args.verbose {
        let hex: Vec<String> = result
            .palette
            .iter()
            .map(|c| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]))
            .collect();
        eprintln!("palette ({} colors): {}", hex.len(), hex.join(" "));
    }

    let out_img = result.image.upscale(args.upscale);
    image::save(&out_img, Path::new(&out_path)).map_err(|e| e.to_string())?;
    println!("{out_path}");
    Ok(())
}

fn resolve_size(
    in_w: usize,
    in_h: usize,
    w: Option<usize>,
    h: Option<usize>,
) -> Result<(usize, usize), String> {
    if in_w == 0 || in_h == 0 {
        return Err("input image is empty".into());
    }
    // Derive the missing dimension as round(a * num / den) with checked
    // arithmetic: absurd -w/-H values must not overflow.
    let derive = |a: usize, num: usize, den: usize| -> Result<usize, String> {
        a.checked_mul(num)
            .and_then(|p| p.checked_add(den / 2))
            .map(|p| p / den)
            .ok_or_else(|| "output dimensions overflow".to_string())
    };
    let (ow, oh) = match (w, h) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => (w, derive(w, in_h, in_w)?),
        (None, Some(h)) => (derive(h, in_w, in_h)?, h),
        (None, None) => {
            let w = 64usize.min(in_w);
            (w, derive(w, in_h, in_w)?)
        }
    };
    let (ow, oh) = (ow.max(1), oh.max(1));
    if ow > in_w || oh > in_h {
        return Err(format!(
            "output size {ow}x{oh} exceeds input size {in_w}x{in_h}; \
             pixelation requires downscaling"
        ));
    }
    if ow.checked_mul(oh).is_none() {
        return Err("output dimensions overflow".into());
    }
    Ok((ow, oh))
}

/// Reject output extensions we cannot encode. Unknown extensions fall back
/// to PNG in image::save, so only .jpg/.jpeg (which users would expect to
/// produce actual JPEG bytes) are errors. Case-insensitive.
fn validate_output_extension(path: &str) -> Result<(), String> {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(ext.as_str(), "jpg" | "jpeg") {
        return Err("JPEG output is not supported; use .png, .bmp or .ppm".into());
    }
    Ok(())
}

fn default_output_name(input: &str) -> String {
    let p = Path::new(input);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    match p.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            format!("{}/{stem}-pixelart.png", dir.display())
        }
        _ => format!("{stem}-pixelart.png"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_size_keeps_aspect() {
        assert_eq!(resolve_size(200, 150, None, None), Ok((64, 48)));
        assert_eq!(resolve_size(200, 150, Some(48), None), Ok((48, 36)));
        assert_eq!(resolve_size(200, 150, None, Some(30)), Ok((40, 30)));
        assert_eq!(resolve_size(200, 150, Some(50), Some(10)), Ok((50, 10)));
        // Default width is clamped to the input width.
        assert_eq!(resolve_size(10, 10, None, None), Ok((10, 10)));
    }

    #[test]
    fn resolve_size_rejects_upscaling() {
        let e = resolve_size(97, 63, Some(96), Some(64)).unwrap_err();
        assert!(e.contains("exceeds input size 97x63"));
        assert!(e.contains("output size 96x64"));
    }

    #[test]
    fn resolve_size_huge_width_is_clean_error_not_overflow() {
        // Regression: w * in_h used to overflow (panic in debug builds,
        // garbage derived height in release error messages).
        let e = resolve_size(100, 40, Some(usize::MAX), None).unwrap_err();
        assert_eq!(e, "output dimensions overflow");
        let e = resolve_size(100, 40, None, Some(usize::MAX)).unwrap_err();
        assert_eq!(e, "output dimensions overflow");
        // Large but not multiply-overflowing: the derived height in the
        // message must be the true rounded value, not a wrapped one.
        let e = resolve_size(100, 40, Some(99_999_999_999_999_999), None).unwrap_err();
        assert!(
            e.contains("output size 99999999999999999x40000000000000000 exceeds"),
            "got: {e}"
        );
        // Huge but non-overflowing values still get the exceeds-input error
        // with the exact values the user passed.
        let e = resolve_size(100, 40, Some(1_000_000), Some(1_000_000)).unwrap_err();
        assert!(e.contains("output size 1000000x1000000 exceeds input size 100x40"));
    }

    #[test]
    fn resolve_size_rejects_empty_input() {
        assert!(resolve_size(0, 10, None, None).is_err());
        assert!(resolve_size(10, 0, None, None).is_err());
    }

    #[test]
    fn validate_output_extension_rejects_jpeg_only() {
        let e = validate_output_extension("out.jpg").unwrap_err();
        assert_eq!(e, "JPEG output is not supported; use .png, .bmp or .ppm");
        assert!(validate_output_extension("out.jpeg").is_err());
        assert!(validate_output_extension("OUT.JPG").is_err());
        assert!(validate_output_extension("dir/photo.JPEG").is_err());
        // png/bmp/ppm, no extension, and unknown extensions are accepted
        // (unknown falls back to PNG in image::save).
        assert!(validate_output_extension("out.png").is_ok());
        assert!(validate_output_extension("out.bmp").is_ok());
        assert!(validate_output_extension("out.ppm").is_ok());
        assert!(validate_output_extension("out").is_ok());
        assert!(validate_output_extension("out.gif").is_ok());
    }

    #[test]
    fn default_output_name_paths() {
        assert_eq!(default_output_name("photo.jpg"), "photo-pixelart.png");
        assert_eq!(
            default_output_name("a/b/photo.png"),
            "a/b/photo-pixelart.png"
        );
    }
}

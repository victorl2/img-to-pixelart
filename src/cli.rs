//! Command-line argument parsing (std-only, no external crates).

/// Parsed command-line arguments.
#[derive(Debug, Clone)]
pub struct Args {
    pub input: String,
    pub output: Option<String>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub colors: usize,
    pub upscale: usize,
    pub saturation: f64,
    pub verbose: bool,
}

/// Parse argv. Returns Ok(None) if help/version was printed and the program
/// should exit successfully; Err(message) on invalid usage.
pub fn parse(argv: &[String]) -> Result<Option<Args>, String> {
    let mut output: Option<String> = None;
    let mut width: Option<usize> = None;
    let mut height: Option<usize> = None;
    let mut colors: usize = 8;
    let mut upscale: usize = 1;
    let mut saturation: f64 = 1.1;
    let mut verbose = false;
    let mut positionals: Vec<String> = Vec::new();

    let mut options_done = false;
    let mut i = 0;
    while i < argv.len() {
        let arg = argv[i].as_str();
        i += 1;

        // A lone "-" is treated as a (file) path, not an option.
        if options_done || arg == "-" || !arg.starts_with('-') {
            positionals.push(arg.to_string());
            continue;
        }
        if arg == "--" {
            options_done = true;
            continue;
        }

        // Support both "--flag value" and "--flag=value" (also for short flags).
        let (flag, inline) = match arg.find('=') {
            Some(eq) => (&arg[..eq], Some(arg[eq + 1..].to_string())),
            None => (arg, None),
        };

        match flag {
            "-h" | "--help" => {
                reject_inline(flag, &inline)?;
                print_help();
                return Ok(None);
            }
            "-V" | "--version" => {
                reject_inline(flag, &inline)?;
                println!("img-to-pixelart {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "-v" | "--verbose" => {
                reject_inline(flag, &inline)?;
                verbose = true;
            }
            "-o" | "--output" => {
                output = Some(take_value(flag, inline, argv, &mut i)?);
            }
            "-w" | "--width" => {
                let v = take_value(flag, inline, argv, &mut i)?;
                width = Some(parse_dimension(&v, flag)?);
            }
            "-H" | "--height" => {
                let v = take_value(flag, inline, argv, &mut i)?;
                height = Some(parse_dimension(&v, flag)?);
            }
            "-k" | "--colors" => {
                let v = take_value(flag, inline, argv, &mut i)?;
                colors = parse_usize_in_range(&v, flag, 1, 256)?;
            }
            "-u" | "--upscale" => {
                let v = take_value(flag, inline, argv, &mut i)?;
                upscale = parse_usize_in_range(&v, flag, 1, 64)?;
            }
            "--saturation" => {
                let v = take_value(flag, inline, argv, &mut i)?;
                saturation = parse_saturation(&v, flag)?;
            }
            _ => return Err(format!("unrecognized option '{flag}'")),
        }
    }

    let mut positionals = positionals.into_iter();
    let input = positionals
        .next()
        .ok_or_else(|| "missing required <input> argument".to_string())?;
    if let Some(extra) = positionals.next() {
        return Err(format!(
            "unexpected extra argument '{extra}' \
             (only one input is accepted; use -o/--output to set the output path)"
        ));
    }

    Ok(Some(Args {
        input,
        output,
        width,
        height,
        colors,
        upscale,
        saturation,
        verbose,
    }))
}

/// Consume the value for `flag`: either the inline "=value" part or the next
/// argv element.
fn take_value(
    flag: &str,
    inline: Option<String>,
    argv: &[String],
    i: &mut usize,
) -> Result<String, String> {
    if let Some(v) = inline {
        return Ok(v);
    }
    if *i < argv.len() {
        let v = argv[*i].clone();
        *i += 1;
        Ok(v)
    } else {
        Err(format!("option '{flag}' requires a value"))
    }
}

fn reject_inline(flag: &str, inline: &Option<String>) -> Result<(), String> {
    if inline.is_some() {
        Err(format!("option '{flag}' does not take a value"))
    } else {
        Ok(())
    }
}

fn parse_dimension(value: &str, flag: &str) -> Result<usize, String> {
    let n: usize = value.parse().map_err(|_| {
        format!("invalid value '{value}' for '{flag}': expected a positive integer")
    })?;
    if n == 0 {
        return Err(format!(
            "invalid value '0' for '{flag}': must be at least 1"
        ));
    }
    Ok(n)
}

fn parse_usize_in_range(value: &str, flag: &str, min: usize, max: usize) -> Result<usize, String> {
    let n: usize = value.parse().map_err(|_| {
        format!("invalid value '{value}' for '{flag}': expected an integer in {min}..={max}")
    })?;
    if (min..=max).contains(&n) {
        Ok(n)
    } else {
        Err(format!(
            "value '{n}' for '{flag}' is out of range: must be in {min}..={max}"
        ))
    }
}

fn parse_saturation(value: &str, flag: &str) -> Result<f64, String> {
    let x: f64 = value.parse().map_err(|_| {
        format!("invalid value '{value}' for '{flag}': expected a number in 0.0..=3.0")
    })?;
    if x.is_finite() && (0.0..=3.0).contains(&x) {
        Ok(x)
    } else {
        Err(format!(
            "value '{value}' for '{flag}' is out of range: must be in 0.0..=3.0"
        ))
    }
}

pub fn print_help() {
    print!(
        "\
img-to-pixelart {version}
Convert images to pixel art (Gerstner et al., \"Pixelated Image Abstraction\", NPAR 2012).

USAGE:
    img-to-pixelart <input> [options]

ARGS:
    <input>               Input image: PNG, baseline JPEG, BMP, or PPM (P6)

OPTIONS:
    -o, --output <PATH>   Output file; format chosen by extension (.png, .bmp, .ppm)
                          [default: <input stem>-pixelart.png next to the input]
    -w, --width <N>       Output width in pixels, before upscaling
                          [default: 64, or derived from --height to keep aspect]
    -H, --height <N>      Output height in pixels, before upscaling
                          [default: derived from --width to keep aspect]
    -k, --colors <N>      Maximum palette size, 1..=256 [default: 8]
    -u, --upscale <N>     Integer nearest-neighbor upscale factor, 1..=64 [default: 1]
        --saturation <X>  Post-process saturation multiplier, 0.0..=3.0 [default: 1.1]
    -v, --verbose         Print progress details and the final palette to stderr
    -h, --help            Print this help and exit
    -V, --version         Print version and exit

Values may be given as '--flag value' or '--flag=value'.
A '--' marks the end of options; anything after it is taken as the input path.

EXAMPLES:
    img-to-pixelart photo.jpg
        Defaults: 64 px wide, 8 colors -> photo-pixelart.png

    img-to-pixelart photo.png -w 32 -k 4 -o icon.png
        32 px wide with a 4-color retro palette, written to icon.png

    img-to-pixelart art.png -w 96 -H 96 -u 8
        Force a 96x96 grid, then upscale 8x (768x768) for sharing

    img-to-pixelart scan.ppm --colors=16 --saturation=1.4 -o out.bmp
        16 colors, boosted saturation, BMP output
",
        version = env!("CARGO_PKG_VERSION")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(args: &[&str]) -> Result<Option<Args>, String> {
        let argv: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        parse(&argv)
    }

    fn ok(args: &[&str]) -> Args {
        p(args).expect("expected Ok").expect("expected Some(Args)")
    }

    fn err(args: &[&str]) -> String {
        p(args).expect_err("expected Err")
    }

    #[test]
    fn defaults() {
        let a = ok(&["in.png"]);
        assert_eq!(a.input, "in.png");
        assert_eq!(a.output, None);
        assert_eq!(a.width, None);
        assert_eq!(a.height, None);
        assert_eq!(a.colors, 8);
        assert_eq!(a.upscale, 1);
        assert!((a.saturation - 1.1).abs() < 1e-12);
        assert!(!a.verbose);
    }

    #[test]
    fn output_long_short_and_equals() {
        assert_eq!(
            ok(&["in.png", "-o", "x.bmp"]).output.as_deref(),
            Some("x.bmp")
        );
        assert_eq!(
            ok(&["in.png", "--output", "x.ppm"]).output.as_deref(),
            Some("x.ppm")
        );
        assert_eq!(
            ok(&["in.png", "--output=y.png"]).output.as_deref(),
            Some("y.png")
        );
        assert_eq!(ok(&["in.png", "-o=z.png"]).output.as_deref(), Some("z.png"));
    }

    #[test]
    fn width_and_height() {
        let a = ok(&["in.png", "-w", "32", "-H", "24"]);
        assert_eq!(a.width, Some(32));
        assert_eq!(a.height, Some(24));
        let a = ok(&["in.png", "--width", "10", "--height", "20"]);
        assert_eq!(a.width, Some(10));
        assert_eq!(a.height, Some(20));
        let a = ok(&["in.png", "--width=128", "--height=96"]);
        assert_eq!(a.width, Some(128));
        assert_eq!(a.height, Some(96));
    }

    #[test]
    fn width_zero_and_malformed() {
        assert!(err(&["in.png", "-w", "0"]).contains("at least 1"));
        assert!(err(&["in.png", "-H", "0"]).contains("at least 1"));
        assert!(err(&["in.png", "-w", "abc"]).contains("positive integer"));
        assert!(err(&["in.png", "--width="]).contains("positive integer"));
        assert!(err(&["in.png", "-w", "-5"]).contains("positive integer"));
    }

    #[test]
    fn colors_flag() {
        assert_eq!(ok(&["in.png", "-k", "1"]).colors, 1);
        assert_eq!(ok(&["in.png", "--colors", "256"]).colors, 256);
        assert_eq!(ok(&["in.png", "--colors=16"]).colors, 16);
        assert!(err(&["in.png", "-k", "0"]).contains("1..=256"));
        assert!(err(&["in.png", "-k", "257"]).contains("1..=256"));
        assert!(err(&["in.png", "-k", "1.5"]).contains("1..=256"));
    }

    #[test]
    fn upscale_flag() {
        assert_eq!(ok(&["in.png", "-u", "8"]).upscale, 8);
        assert_eq!(ok(&["in.png", "--upscale", "64"]).upscale, 64);
        assert_eq!(ok(&["in.png", "--upscale=2"]).upscale, 2);
        assert!(err(&["in.png", "-u", "0"]).contains("1..=64"));
        assert!(err(&["in.png", "-u", "65"]).contains("1..=64"));
        assert!(err(&["in.png", "-u", "two"]).contains("1..=64"));
    }

    #[test]
    fn saturation_flag() {
        assert!((ok(&["in.png", "--saturation", "0.0"]).saturation - 0.0).abs() < 1e-12);
        assert!((ok(&["in.png", "--saturation=3.0"]).saturation - 3.0).abs() < 1e-12);
        assert!((ok(&["in.png", "--saturation", "1.5"]).saturation - 1.5).abs() < 1e-12);
        assert!(err(&["in.png", "--saturation", "-0.1"]).contains("0.0..=3.0"));
        assert!(err(&["in.png", "--saturation", "3.1"]).contains("0.0..=3.0"));
        assert!(err(&["in.png", "--saturation", "nan"]).contains("0.0..=3.0"));
        assert!(err(&["in.png", "--saturation", "inf"]).contains("0.0..=3.0"));
        assert!(err(&["in.png", "--saturation", "abc"]).contains("expected a number"));
    }

    #[test]
    fn verbose_flag() {
        assert!(ok(&["in.png", "-v"]).verbose);
        assert!(ok(&["in.png", "--verbose"]).verbose);
        assert!(err(&["in.png", "--verbose=yes"]).contains("does not take a value"));
    }

    #[test]
    fn missing_value() {
        assert!(err(&["in.png", "-o"]).contains("requires a value"));
        assert!(err(&["in.png", "--width"]).contains("requires a value"));
        assert!(err(&["in.png", "--saturation"]).contains("requires a value"));
    }

    #[test]
    fn missing_input() {
        assert!(err(&[]).contains("missing required <input>"));
        assert!(err(&["-v", "-k", "4"]).contains("missing required <input>"));
    }

    #[test]
    fn extra_positional_suggests_output_flag() {
        let e = err(&["a.png", "b.png"]);
        assert!(e.contains("b.png"));
        assert!(e.contains("-o"));
    }

    #[test]
    fn unknown_flag() {
        assert!(err(&["in.png", "--bogus"]).contains("unrecognized option '--bogus'"));
        assert!(err(&["in.png", "-z"]).contains("unrecognized option '-z'"));
        // '=' form reports just the flag part.
        assert!(err(&["in.png", "--bogus=3"]).contains("unrecognized option '--bogus'"));
    }

    #[test]
    fn double_dash_ends_options() {
        let a = ok(&["--", "-weird-name.png"]);
        assert_eq!(a.input, "-weird-name.png");
        let a = ok(&["-k", "4", "--", "--input.png"]);
        assert_eq!(a.input, "--input.png");
        assert_eq!(a.colors, 4);
        // Positionals after "--" still count toward the one-input limit.
        assert!(err(&["--", "a.png", "b.png"]).contains("-o"));
        // A flag-looking token after "--" is not parsed as an option.
        assert!(err(&["in.png", "--", "--verbose"]).contains("--verbose"));
    }

    #[test]
    fn lone_dash_is_positional() {
        assert_eq!(ok(&["-"]).input, "-");
    }

    #[test]
    fn help_and_version_return_none() {
        assert!(p(&["-h"]).unwrap().is_none());
        assert!(p(&["--help"]).unwrap().is_none());
        assert!(p(&["-V"]).unwrap().is_none());
        assert!(p(&["--version"]).unwrap().is_none());
        // Help/version win even when an input is present.
        assert!(p(&["in.png", "--help"]).unwrap().is_none());
    }

    #[test]
    fn short_h_is_help_uppercase_h_is_height() {
        assert!(p(&["-h"]).unwrap().is_none());
        assert_eq!(ok(&["in.png", "-H", "12"]).height, Some(12));
    }

    #[test]
    fn last_occurrence_wins() {
        let a = ok(&["in.png", "-k", "4", "-k", "9"]);
        assert_eq!(a.colors, 9);
    }
}

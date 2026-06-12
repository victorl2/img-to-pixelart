# img-to-pixelart

Convert ordinary images into pixel art from the command line. Instead of naively
downscaling (which produces muddy, washed-out results), `img-to-pixelart`
implements the algorithm from the paper
[*Pixelated Image Abstraction*](https://gfx.cs.princeton.edu/pubs/Gerstner_2012_PIA/Gerstner_2012_PIA_full.pdf)
(Gerstner et al., NPAR 2012): it jointly computes a superpixel segmentation of
the input and a small optimized color palette, producing crisp, deliberate
pixel art with a retro look. The tool reads PNG, baseline JPEG, BMP, and PPM,
writes PNG/BMP/PPM, and ships as a single zero-dependency static binary — all
image codecs are implemented from scratch, no external libraries required.

## Installation

### Option A: prebuilt binaries

Download a binary for your platform from the
[GitHub Releases page](https://github.com/victorl2/img-to-pixelart/releases).
Each release contains one archive per target, named
`img-to-pixelart-<tag>-<target>.tar.gz` (`.zip` on Windows) with the bare
binary inside, plus a `SHA256SUMS` file for verification.

| OS      | CPU            | Target                       | Archive   |
|---------|----------------|------------------------------|-----------|
| Linux   | x86_64         | `x86_64-unknown-linux-musl`  | `.tar.gz` |
| Linux   | ARM64          | `aarch64-unknown-linux-musl` | `.tar.gz` |
| macOS   | Intel          | `x86_64-apple-darwin`        | `.tar.gz` |
| macOS   | Apple Silicon  | `aarch64-apple-darwin`       | `.tar.gz` |
| Windows | x86_64         | `x86_64-pc-windows-msvc`     | `.zip`    |

**Linux / macOS** — pick your target from the table, then:

```sh
repo=victorl2/img-to-pixelart
target=aarch64-apple-darwin   # <-- change to your target
tag=$(curl -fsSL "https://api.github.com/repos/${repo}/releases/latest" \
      | grep -m1 '"tag_name"' | cut -d '"' -f4)
[ -n "$tag" ] || { echo "no release found"; exit 1; }
curl -fsSL "https://github.com/${repo}/releases/download/${tag}/img-to-pixelart-${tag}-${target}.tar.gz" \
  | sudo tar -xz -C /usr/local/bin img-to-pixelart
```

No `sudo`? Install into your user bin instead (make sure it is on your `PATH`):

```sh
repo=victorl2/img-to-pixelart
target=aarch64-apple-darwin   # <-- change to your target
tag=$(curl -fsSL "https://api.github.com/repos/${repo}/releases/latest" \
      | grep -m1 '"tag_name"' | cut -d '"' -f4)
[ -n "$tag" ] || { echo "no release found"; exit 1; }
mkdir -p ~/.local/bin
curl -fsSL "https://github.com/${repo}/releases/download/${tag}/img-to-pixelart-${tag}-${target}.tar.gz" \
  | tar -xz -C ~/.local/bin img-to-pixelart
```

To verify a download, fetch `SHA256SUMS` from the same release and run
`shasum -a 256 -c` (macOS) or `sha256sum -c` (Linux) against it.

**macOS Gatekeeper:** if macOS blocks the binary as coming from an
unidentified developer, clear the quarantine attribute:

```sh
xattr -d com.apple.quarantine /usr/local/bin/img-to-pixelart
```

**Windows:** download the `x86_64-pc-windows-msvc` `.zip` from the releases
page, extract `img-to-pixelart.exe`, and place it in a folder that is on your
`PATH` (or run it directly from the extraction folder).

### Option B: build from source

Any stable Rust toolchain works; there are no dependencies to fetch.

```sh
git clone https://github.com/victorl2/img-to-pixelart.git
cd img-to-pixelart
cargo build --release
```

The binary lands in `target/release/img-to-pixelart`.

## Usage

```
img-to-pixelart <input> [options]
```

| Option | Description | Default |
|---|---|---|
| `-o, --output <PATH>` | Output file; format chosen by extension (`.png`, `.bmp`, `.ppm`) | `<input stem>-pixelart.png` next to the input |
| `-w, --width <N>` | Output width in pixels (before upscaling) | `64` (clamped to the input width), or derived from `--height` to keep aspect |
| `-H, --height <N>` | Output height in pixels (before upscaling) | derived from `--width` to keep aspect |
| `-k, --colors <N>` | Maximum palette size, `1..=256` | `8` |
| `-u, --upscale <N>` | Integer nearest-neighbor upscale factor, `1..=64` | `1` |
| `--saturation <X>` | Post-process saturation multiplier, `0.0..=3.0` | `1.1` |
| `-v, --verbose` | Print progress and the final palette to stderr | off |
| `-h, --help` | Print help and exit | |
| `-V, --version` | Print version and exit | |

Values may be given as `--flag value` or `--flag=value`. A `--` ends option
parsing, which lets you pass input paths that start with a dash.

The output grid must be no larger than the input image (the tool only
downscales); when neither `-w` nor `-H` is given, the width defaults to 64 or
the input width, whichever is smaller.

### Examples

Basic conversion — 64 px wide, 8 colors, saved as `photo-pixelart.png`:

```sh
img-to-pixelart photo.jpg
```

Custom grid size (height is derived to keep the aspect ratio unless you set
both):

```sh
img-to-pixelart photo.jpg -w 48
img-to-pixelart photo.jpg -w 96 -H 64
```

Fewer colors for a chunky retro look:

```sh
img-to-pixelart portrait.png -w 32 -k 4
```

Upscale the result for sharing — each art pixel becomes an 8x8 block, so a
64-wide grid becomes a crisp 512-wide image:

```sh
img-to-pixelart photo.jpg -u 8 -o photo-big.png
```

Write a BMP instead of PNG (format follows the output extension):

```sh
img-to-pixelart scan.ppm --colors=16 --saturation=1.4 -o out.bmp
```

## Supported formats

| Direction | Format | Notes |
|---|---|---|
| Input | PNG | All standard color types (grayscale, RGB, palette, with/without alpha), including interlaced (Adam7) images |
| Input | JPEG | Baseline only; **progressive JPEG is not supported** |
| Input | BMP | 24-bit and 32-bit, uncompressed (`BI_RGB`) only |
| Input | PPM | Binary `P6` |
| Output | PNG | Default; used when the output extension is `.png` or anything unrecognized; `.jpg`/`.jpeg` output is rejected with an error |
| Output | BMP | Output path ends in `.bmp` |
| Output | PPM | Output path ends in `.ppm` |

## How it works

The converter implements *Pixelated Image Abstraction* (Gerstner et al., NPAR
2012). The input is segmented into one **superpixel** per output pixel using a
modified SLIC clustering in CIELAB space, so each output pixel represents a
coherent, irregularly-shaped region of the original image rather than a fixed
rectangular block. This is what keeps thin features and important edges
recognizable even at very small output sizes.

At the same time, a limited color palette is optimized with
**mass-constrained deterministic annealing**: the palette starts as a single
averaged color at high "temperature" and progressively splits into more colors
as the temperature cools, while superpixels and palette repeatedly refine each
other. A final saturation boost gives the output the vivid look typical of
hand-made pixel art. The full implementation spec, including every constant
and the choices the paper leaves open, lives in
[`docs/algorithm.md`](docs/algorithm.md); the original paper is available
[here](https://gfx.cs.princeton.edu/pubs/Gerstner_2012_PIA/Gerstner_2012_PIA_full.pdf).

## Releases and CI

Maintainer note: pushing a tag matching `vX.Y.Z` triggers the release
workflow, which builds the static binaries for all supported targets, packages
them with checksums, and publishes a GitHub Release automatically.

## License

[MIT](LICENSE) — © Victor Ferreira Teixeira da Silva

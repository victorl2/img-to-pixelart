//! sRGB <-> CIELAB color conversion (D65 white point).

/// A color in CIELAB space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Lab {
    pub l: f64,
    pub a: f64,
    pub b: f64,
}

impl Lab {
    #[inline]
    pub fn dist2(&self, o: &Lab) -> f64 {
        let dl = self.l - o.l;
        let da = self.a - o.a;
        let db = self.b - o.b;
        dl * dl + da * da + db * db
    }

    #[inline]
    pub fn dist(&self, o: &Lab) -> f64 {
        self.dist2(o).sqrt()
    }
}

/// D65 reference white.
const XN: f64 = 0.95047;
const YN: f64 = 1.0;
const ZN: f64 = 1.08883;
/// CIELAB transfer-function knee, delta = 6/29.
const DELTA: f64 = 6.0 / 29.0;

/// sRGB gamma decode (IEC 61966-2-1): 8-bit channel -> linear [0, 1].
#[inline]
fn srgb_to_linear(c: u8) -> f64 {
    let c = f64::from(c) / 255.0;
    if c > 0.04045 {
        ((c + 0.055) / 1.055).powf(2.4)
    } else {
        c / 12.92
    }
}

/// sRGB gamma encode: linear -> 8-bit channel, clamping out-of-gamut values.
#[inline]
fn linear_to_srgb(c: f64) -> u8 {
    let c = if c.is_nan() { 0.0 } else { c.clamp(0.0, 1.0) };
    let s = if c > 0.0031308 {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    } else {
        12.92 * c
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// CIELAB forward transfer function f(t).
#[inline]
fn lab_f(t: f64) -> f64 {
    if t > DELTA * DELTA * DELTA {
        t.cbrt()
    } else {
        t / (3.0 * DELTA * DELTA) + 4.0 / 29.0
    }
}

/// Inverse of `lab_f`.
#[inline]
fn lab_f_inv(u: f64) -> f64 {
    if u > DELTA {
        u * u * u
    } else {
        3.0 * DELTA * DELTA * (u - 4.0 / 29.0)
    }
}

/// Convert an 8-bit sRGB pixel to CIELAB (proper sRGB gamma, D65).
pub fn srgb_to_lab(px: [u8; 3]) -> Lab {
    let r = srgb_to_linear(px[0]);
    let g = srgb_to_linear(px[1]);
    let b = srgb_to_linear(px[2]);
    // Linear sRGB -> XYZ (sRGB matrix, D65).
    let x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    let fx = lab_f(x / XN);
    let fy = lab_f(y / YN);
    let fz = lab_f(z / ZN);
    Lab {
        l: 116.0 * fy - 16.0,
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
    }
}

/// Convert CIELAB back to 8-bit sRGB, clamping out-of-gamut values.
pub fn lab_to_srgb(lab: Lab) -> [u8; 3] {
    let fy = (lab.l + 16.0) / 116.0;
    let fx = fy + lab.a / 500.0;
    let fz = fy - lab.b / 200.0;
    let x = XN * lab_f_inv(fx);
    let y = YN * lab_f_inv(fy);
    let z = ZN * lab_f_inv(fz);
    // XYZ -> linear sRGB (inverse sRGB matrix, D65).
    let r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_is_l100_neutral() {
        let lab = srgb_to_lab([255, 255, 255]);
        assert!((lab.l - 100.0).abs() < 0.01, "L = {}", lab.l);
        assert!(lab.a.abs() < 0.01, "a = {}", lab.a);
        assert!(lab.b.abs() < 0.01, "b = {}", lab.b);
    }

    #[test]
    fn black_is_zero() {
        let lab = srgb_to_lab([0, 0, 0]);
        assert!(lab.l.abs() < 0.01, "L = {}", lab.l);
        assert!(lab.a.abs() < 0.01, "a = {}", lab.a);
        assert!(lab.b.abs() < 0.01, "b = {}", lab.b);
    }

    #[test]
    fn srgb_red_reference_values() {
        let lab = srgb_to_lab([255, 0, 0]);
        assert!((lab.l - 53.2).abs() < 0.1, "L = {}", lab.l);
        assert!((lab.a - 80.1).abs() < 0.2, "a = {}", lab.a);
        assert!((lab.b - 67.2).abs() < 0.2, "b = {}", lab.b);
    }

    #[test]
    fn roundtrip_6x6x6_grid_within_one() {
        for r in (0..=255u16).step_by(51) {
            for g in (0..=255u16).step_by(51) {
                for b in (0..=255u16).step_by(51) {
                    let px = [r as u8, g as u8, b as u8];
                    let back = lab_to_srgb(srgb_to_lab(px));
                    for i in 0..3 {
                        let diff = (i32::from(back[i]) - i32::from(px[i])).abs();
                        assert!(diff <= 1, "{px:?} -> {back:?} (channel {i})");
                    }
                }
            }
        }
    }
}

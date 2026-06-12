//! Pixelated Image Abstraction (Gerstner et al., NPAR 2012).
//!
//! Jointly solves for a superpixel segmentation of the input (one superpixel
//! per output pixel, via a modified SLIC) and a limited color palette (via
//! mass-constrained deterministic annealing), so segmentation and palette
//! inform each other.

use crate::color::{lab_to_srgb, srgb_to_lab, Lab};
use crate::image::Image;

/// Parameters for the conversion.
#[derive(Clone, Debug)]
pub struct Options {
    /// Output width in pixels.
    pub out_width: usize,
    /// Output height in pixels.
    pub out_height: usize,
    /// Maximum number of palette colors (K).
    pub palette_size: usize,
    /// Post-process saturation multiplier applied to Lab a/b channels
    /// (paper uses 1.1; 1.0 disables).
    pub saturation: f64,
    /// Hard cap on annealing iterations (safety valve).
    pub max_iterations: usize,
    /// Print progress to stderr.
    pub verbose: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            out_width: 64,
            out_height: 64,
            palette_size: 8,
            saturation: 1.1,
            max_iterations: 1000,
            verbose: false,
        }
    }
}

/// Result of the conversion: the pixel-art image (out_width x out_height)
/// and the palette actually used, as sRGB colors.
pub struct PixelArt {
    pub image: Image,
    pub palette: Vec<[u8; 3]>,
}

/// SLIC color/space tradeoff weight `m` (paper Sec. 4.2).
const SLIC_M: f64 = 45.0;
/// Laplacian smoothing factor for superpixel centers (paper Sec. 4.2).
const SMOOTH_FACTOR: f64 = 0.4;
/// Annealing/cooling factor alpha (paper Sec. 4.3).
const ALPHA: f64 = 0.7;
/// Final temperature T_f (paper Sec. 4.3).
const T_FINAL: f64 = 1.0;
/// Palette convergence threshold (total LAB change; implementation choice).
const EPS_PALETTE: f64 = 1.0;
/// Sub-cluster split threshold in LAB (implementation choice).
///
/// Must exceed the 2 * PERTURB = 1.6 separation that every temperature drop
/// re-creates (expand_palette re-perturbs each pair to rep +/- PERTURB), so
/// that a split indicates genuine annealing divergence rather than
/// perturbation residue. With a smaller value (e.g. the former 0.25) the
/// split test fires while pairs are still re-converging from the forced
/// perturbation, filling the palette with duplicates of the mean and
/// merging genuinely distinct input colors.
const EPS_CLUSTER: f64 = 2.0;
/// Sub-cluster perturbation along a unit principal axis (choice).
const PERTURB: f64 = 0.8;
/// Bilateral filter spatial sigma (3x3 kernel; choice).
const SIGMA_SPACE: f64 = 1.0;
/// Bilateral filter color sigma in LAB (choice).
const SIGMA_COLOR: f64 = 4.0;
/// Power-iteration steps for the principal axis.
const POWER_ITERATIONS: usize = 50;
/// Below this probability mass, Eq. 4 keeps the old palette color.
const PROB_EPS: f64 = 1e-12;

/// One sub-cluster: a palette entry `k` in Eqs. 2-4.
#[derive(Clone, Copy)]
struct Sub {
    color: Lab,
    prob: f64,
}

/// A palette color: two sub-clusters while annealing can still expand the
/// palette, a single one after sub-clusters are eliminated.
#[derive(Clone)]
struct Cluster {
    subs: Vec<Sub>,
}

impl Cluster {
    /// Representative color: average of the sub-cluster pair (or the color
    /// itself once sub-clusters are eliminated).
    fn rep(&self) -> Lab {
        let n = self.subs.len() as f64;
        let mut l = 0.0;
        let mut a = 0.0;
        let mut b = 0.0;
        for s in &self.subs {
            l += s.color.l;
            a += s.color.a;
            b += s.color.b;
        }
        Lab {
            l: l / n,
            a: a / n,
            b: b / n,
        }
    }

    fn mass(&self) -> f64 {
        self.subs.iter().map(|s| s.prob).sum()
    }
}

fn mean_lab(pts: &[Lab]) -> Lab {
    let n = pts.len() as f64;
    let mut l = 0.0;
    let mut a = 0.0;
    let mut b = 0.0;
    for p in pts {
        l += p.l;
        a += p.a;
        b += p.b;
    }
    Lab {
        l: l / n,
        a: a / n,
        b: b / n,
    }
}

/// 3x3 covariance matrix of LAB points around `mean` (normalized by n).
fn covariance(pts: &[Lab], mean: Lab) -> [[f64; 3]; 3] {
    let mut c = [[0.0f64; 3]; 3];
    for p in pts {
        let d = [p.l - mean.l, p.a - mean.a, p.b - mean.b];
        for (row, ci) in c.iter_mut().enumerate() {
            for (col, cij) in ci.iter_mut().enumerate() {
                *cij += d[row] * d[col];
            }
        }
    }
    let n = pts.len() as f64;
    for ci in c.iter_mut() {
        for cij in ci.iter_mut() {
            *cij /= n;
        }
    }
    c
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Dominant eigenvector and eigenvalue of a symmetric 3x3 matrix via power
/// iteration (deterministic: fixed start vector, fixed iteration count).
/// Falls back to the L axis (1, 0, 0) for a ~zero (monochrome) matrix.
fn principal_axis(cov: &[[f64; 3]; 3]) -> ([f64; 3], f64) {
    let magnitude: f64 = cov.iter().flatten().map(|v| v.abs()).sum();
    if !magnitude.is_finite() || magnitude < 1e-12 {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    let mut v = [1.0 / f64::sqrt(3.0); 3];
    for _ in 0..POWER_ITERATIONS {
        let w = mat_vec(cov, v);
        let n = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        if n < 1e-30 {
            return ([1.0, 0.0, 0.0], 0.0);
        }
        v = [w[0] / n, w[1] / n, w[2] / n];
    }
    let w = mat_vec(cov, v);
    let lambda = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
    (v, lambda.max(0.0))
}

fn offset(c: Lab, axis: [f64; 3], amount: f64) -> Lab {
    Lab {
        l: c.l + amount * axis[0],
        a: c.a + amount * axis[1],
        b: c.b + amount * axis[2],
    }
}

/// Input geometry plus the precomputed LAB image.
struct Grid {
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    lab: Vec<Lab>,
}

impl Grid {
    /// Fixed initial-grid cell of an input pixel.
    #[inline]
    fn cell_of(&self, x: usize, y: usize) -> (usize, usize) {
        (x * self.out_w / self.in_w, y * self.out_h / self.in_h)
    }

    /// One modified-SLIC step (paper Sec. 4.2, Eq. 1). `sp_color` is each
    /// superpixel's currently associated palette color. Updates `centers`
    /// (mean position + Laplacian smoothing) and `ms` (mean LAB).
    fn slic_step(
        &self,
        sp_color: &[Lab],
        slic_weight: f64,
        centers: &mut [(f64, f64)],
        ms: &mut [Lab],
    ) {
        let n_sp = self.out_w * self.out_h;
        let mut count = vec![0.0f64; n_sp];
        let mut sum_x = vec![0.0f64; n_sp];
        let mut sum_y = vec![0.0f64; n_sp];
        let mut sum_c = vec![[0.0f64; 3]; n_sp];
        for y in 0..self.in_h {
            for x in 0..self.in_w {
                let (cx, cy) = self.cell_of(x, y);
                let px = self.lab[y * self.in_w + x];
                let pxx = x as f64 + 0.5;
                let pxy = y as f64 + 0.5;
                let mut best = f64::INFINITY;
                let mut best_s = cy * self.out_w + cx;
                // Search the 3x3 neighborhood of grid cells around the pixel.
                for ny in cy.saturating_sub(1)..=(cy + 1).min(self.out_h - 1) {
                    for nx in cx.saturating_sub(1)..=(cx + 1).min(self.out_w - 1) {
                        let s = ny * self.out_w + nx;
                        // Eq. 1: d_c + m * sqrt(N/M) * d_p, plain Euclidean.
                        let dc = px.dist(&sp_color[s]);
                        let ddx = pxx - centers[s].0;
                        let ddy = pxy - centers[s].1;
                        let dp = (ddx * ddx + ddy * ddy).sqrt();
                        let d = dc + slic_weight * dp;
                        if d < best {
                            best = d;
                            best_s = s;
                        }
                    }
                }
                count[best_s] += 1.0;
                sum_x[best_s] += pxx;
                sum_y[best_s] += pxy;
                sum_c[best_s][0] += px.l;
                sum_c[best_s][1] += px.a;
                sum_c[best_s][2] += px.b;
            }
        }
        // Mean positions; empty superpixels keep their previous center.
        let mut mean_centers: Vec<(f64, f64)> = centers.to_vec();
        for s in 0..n_sp {
            if count[s] > 0.0 {
                mean_centers[s] = (sum_x[s] / count[s], sum_y[s] / count[s]);
            }
        }
        // Laplacian smoothing: 40% toward the fixed 4-neighbor average.
        for sy in 0..self.out_h {
            for sx in 0..self.out_w {
                let s = sy * self.out_w + sx;
                let mut ax = 0.0;
                let mut ay = 0.0;
                let mut an = 0.0;
                if sx > 0 {
                    let t = mean_centers[s - 1];
                    ax += t.0;
                    ay += t.1;
                    an += 1.0;
                }
                if sx + 1 < self.out_w {
                    let t = mean_centers[s + 1];
                    ax += t.0;
                    ay += t.1;
                    an += 1.0;
                }
                if sy > 0 {
                    let t = mean_centers[s - self.out_w];
                    ax += t.0;
                    ay += t.1;
                    an += 1.0;
                }
                if sy + 1 < self.out_h {
                    let t = mean_centers[s + self.out_w];
                    ax += t.0;
                    ay += t.1;
                    an += 1.0;
                }
                let c = mean_centers[s];
                centers[s] = if an > 0.0 {
                    (
                        c.0 + SMOOTH_FACTOR * (ax / an - c.0),
                        c.1 + SMOOTH_FACTOR * (ay / an - c.1),
                    )
                } else {
                    c
                };
            }
        }
        // Mean colors; empty superpixels resample the input at their center.
        for s in 0..n_sp {
            if count[s] > 0.0 {
                ms[s] = Lab {
                    l: sum_c[s][0] / count[s],
                    a: sum_c[s][1] / count[s],
                    b: sum_c[s][2] / count[s],
                };
            } else {
                let xi = (centers[s].0.floor().max(0.0) as usize).min(self.in_w - 1);
                let yi = (centers[s].1.floor().max(0.0) as usize).min(self.in_h - 1);
                ms[s] = self.lab[yi * self.in_w + xi];
            }
        }
    }

    /// 3x3 bilateral filter over the out_w x out_h grid of superpixel means.
    fn bilateral(&self, ms: &[Lab]) -> Vec<Lab> {
        let w = self.out_w;
        let h = self.out_h;
        let mut out = vec![Lab::default(); w * h];
        for y in 0..h {
            for x in 0..w {
                let c = ms[y * w + x];
                let mut sw = 0.0;
                let mut sl = 0.0;
                let mut sa = 0.0;
                let mut sb = 0.0;
                for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        let o = ms[ny * w + nx];
                        let dx = nx as f64 - x as f64;
                        let dy = ny as f64 - y as f64;
                        let ws = (-(dx * dx + dy * dy) / (2.0 * SIGMA_SPACE * SIGMA_SPACE)).exp();
                        let wc = (-c.dist2(&o) / (2.0 * SIGMA_COLOR * SIGMA_COLOR)).exp();
                        let wt = ws * wc;
                        sw += wt;
                        sl += wt * o.l;
                        sa += wt * o.a;
                        sb += wt * o.b;
                    }
                }
                // sw >= 1 (the center sample has weight 1), never zero.
                out[y * w + x] = Lab {
                    l: sl / sw,
                    a: sa / sw,
                    b: sb / sw,
                };
            }
        }
        out
    }
}

/// Associate (Eqs. 2-3) and refine (Eq. 4) the palette against the filtered
/// superpixel colors `msf` at temperature `t`. Hard-assigns each superpixel
/// to its argmax entry in `sp_assign` as (cluster, sub) and returns the total
/// LAB change of all palette entries.
fn associate_and_refine(
    clusters: &mut [Cluster],
    msf: &[Lab],
    t: f64,
    sp_assign: &mut [(usize, usize)],
) -> f64 {
    let entries: Vec<(usize, usize)> = clusters
        .iter()
        .enumerate()
        .flat_map(|(j, cl)| (0..cl.subs.len()).map(move |i| (j, i)))
        .collect();
    let ke = entries.len();
    let colors: Vec<Lab> = entries
        .iter()
        .map(|&(j, i)| clusters[j].subs[i].color)
        .collect();
    let lnp: Vec<f64> = entries
        .iter()
        .map(|&(j, i)| {
            let p = clusters[j].subs[i].prob;
            if p > 0.0 {
                p.ln()
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let inv_n = 1.0 / msf.len() as f64; // uniform prior P(p_s) = 1/N
    let mut new_prob = vec![0.0f64; ke];
    let mut num = vec![[0.0f64; 3]; ke];
    let mut row = vec![0.0f64; ke];
    for (s, c) in msf.iter().enumerate() {
        // Eq. 2 in log space with max-shift for numerical stability:
        // P(c_k | p_s) ~ P(c_k) * exp(-||m_s' - c_k|| / T)   (plain norm).
        let mut emax = f64::NEG_INFINITY;
        for k in 0..ke {
            let e = lnp[k] - c.dist(&colors[k]) / t;
            row[k] = e;
            if e > emax {
                emax = e;
            }
        }
        let mut z = 0.0;
        if emax == f64::NEG_INFINITY {
            // All entries have zero mass; fall back to uniform.
            for v in row.iter_mut() {
                *v = 1.0;
            }
            z = ke as f64;
        } else {
            for v in row.iter_mut() {
                *v = (*v - emax).exp();
                z += *v;
            }
        }
        let mut best_k = 0usize;
        let mut best_p = -1.0f64;
        for k in 0..ke {
            let p = row[k] / z;
            // Eq. 3 accumulation and Eq. 4 numerator.
            new_prob[k] += p * inv_n;
            num[k][0] += p * inv_n * c.l;
            num[k][1] += p * inv_n * c.a;
            num[k][2] += p * inv_n * c.b;
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        sp_assign[s] = entries[best_k];
    }
    let mut change = 0.0;
    for k in 0..ke {
        let (j, i) = entries[k];
        let old = clusters[j].subs[i].color;
        // Eq. 4; keep the old color when P(c_k) ~ 0.
        let newc = if new_prob[k] > PROB_EPS {
            Lab {
                l: num[k][0] / new_prob[k],
                a: num[k][1] / new_prob[k],
                b: num[k][2] / new_prob[k],
            }
        } else {
            old
        };
        change += old.dist(&newc);
        clusters[j].subs[i].color = newc;
        clusters[j].subs[i].prob = new_prob[k];
    }
    change
}

/// Palette expansion at a temperature drop: promote separated sub-cluster
/// pairs to full palette colors (capped at `k_max`), then either eliminate
/// sub-clusters (palette full) or re-perturb each pair along its cluster's
/// own principal LAB axis. Returns whether sub-clusters are still active.
fn expand_palette(
    clusters: &mut Vec<Cluster>,
    k_max: usize,
    msf: &[Lab],
    sp_assign: &mut [(usize, usize)],
) -> bool {
    if clusters.len() < k_max {
        let mut count = clusters.len();
        let mut result: Vec<Cluster> = Vec::with_capacity(count + 1);
        let mut map: Vec<[usize; 2]> = Vec::with_capacity(count);
        for cl in clusters.iter() {
            let s0 = cl.subs[0];
            let s1 = cl.subs[1];
            if count < k_max && s0.color.dist(&s1.color) > EPS_CLUSTER {
                // Promote both sub-clusters to separate palette colors; each
                // keeps its probability mass, split evenly across its new pair.
                let j0 = result.len();
                result.push(Cluster {
                    subs: vec![
                        Sub {
                            color: s0.color,
                            prob: s0.prob / 2.0,
                        };
                        2
                    ],
                });
                let j1 = result.len();
                result.push(Cluster {
                    subs: vec![
                        Sub {
                            color: s1.color,
                            prob: s1.prob / 2.0,
                        };
                        2
                    ],
                });
                map.push([j0, j1]);
                count += 1;
            } else {
                let j = result.len();
                result.push(cl.clone());
                map.push([j, j]);
            }
        }
        *clusters = result;
        for a in sp_assign.iter_mut() {
            let (j, i) = *a;
            *a = (map[j][i.min(1)], 0);
        }
    }
    if clusters.len() >= k_max {
        // Palette is full: eliminate sub-clusters (one entry per color).
        for cl in clusters.iter_mut() {
            let rep = cl.rep();
            let mass = cl.mass();
            cl.subs = vec![Sub {
                color: rep,
                prob: mass,
            }];
        }
        for a in sp_assign.iter_mut() {
            a.1 = 0;
        }
        false
    } else {
        // Re-perturb each pair along its cluster's own principal LAB axis.
        for (j, cl) in clusters.iter_mut().enumerate() {
            let pts: Vec<Lab> = sp_assign
                .iter()
                .enumerate()
                .filter(|&(_, &(cj, _))| cj == j)
                .map(|(s, _)| msf[s])
                .collect();
            let axis = if pts.len() >= 2 {
                principal_axis(&covariance(&pts, mean_lab(&pts))).0
            } else {
                [1.0, 0.0, 0.0]
            };
            let rep = cl.rep();
            cl.subs[0].color = offset(rep, axis, PERTURB);
            cl.subs[1].color = offset(rep, axis, -PERTURB);
        }
        true
    }
}

/// Run the full algorithm on `input`.
pub fn pixelate(input: &Image, opts: &Options) -> PixelArt {
    let out_w = opts.out_width;
    let out_h = opts.out_height;
    let k_max = opts.palette_size.max(1);
    let in_w = input.width;
    let in_h = input.height;
    let m_pix = in_w * in_h;
    let n_sp = out_w * out_h;
    if m_pix == 0 || n_sp == 0 || input.pixels.len() != m_pix {
        return PixelArt {
            image: Image::new(out_w, out_h),
            palette: Vec::new(),
        };
    }

    let lab: Vec<Lab> = input.pixels.iter().map(|p| srgb_to_lab(*p)).collect();
    let grid = Grid {
        in_w,
        in_h,
        out_w,
        out_h,
        lab,
    };

    // --- Initialization (Sec. 4.1) ---
    let mean = mean_lab(&grid.lab);
    let cov = covariance(&grid.lab, mean);
    let (axis, lambda) = principal_axis(&cov);
    // T_0 = 1.1 * T_c, T_c = 2 * lambda_max; degenerate inputs start at T_f.
    let mut t = 1.1 * 2.0 * lambda;
    if !t.is_finite() || t <= T_FINAL {
        t = T_FINAL;
    }

    let mut clusters = vec![Cluster {
        subs: vec![
            Sub {
                color: offset(mean, axis, PERTURB),
                prob: 0.5,
            },
            Sub {
                color: offset(mean, axis, -PERTURB),
                prob: 0.5,
            },
        ],
    }];
    let mut subclusters = true;

    let mut centers: Vec<(f64, f64)> = (0..n_sp)
        .map(|s| {
            let sx = s % out_w;
            let sy = s / out_w;
            (
                (sx as f64 + 0.5) * in_w as f64 / out_w as f64,
                (sy as f64 + 0.5) * in_h as f64 / out_h as f64,
            )
        })
        .collect();
    let mut ms = vec![mean; n_sp];
    // Every superpixel starts assigned to the single mean color.
    let mut sp_assign: Vec<(usize, usize)> = vec![(0, 0); n_sp];

    let slic_weight = SLIC_M * ((n_sp as f64) / (m_pix as f64)).sqrt();

    let mut iters = 0usize;
    let mut temp_iters = 0usize;
    let mut converged = false;

    while iters < opts.max_iterations {
        iters += 1;
        temp_iters += 1;

        // --- [a] superpixel refinement: one modified-SLIC step ---
        let reps: Vec<Lab> = clusters.iter().map(Cluster::rep).collect();
        let sp_color: Vec<Lab> = sp_assign.iter().map(|&(j, _)| reps[j]).collect();
        grid.slic_step(&sp_color, slic_weight, &mut centers, &mut ms);
        let msf = grid.bilateral(&ms);

        // --- [b] associate + [c] palette refinement ---
        let change = associate_and_refine(&mut clusters, &msf, t, &mut sp_assign);

        // --- [d] convergence / expansion ---
        if change < EPS_PALETTE {
            if opts.verbose {
                eprintln!(
                    "T={t:.4} palette={} iterations={temp_iters}",
                    clusters.len()
                );
            }
            temp_iters = 0;
            if t <= T_FINAL {
                converged = true;
                break;
            }
            t = (ALPHA * t).max(T_FINAL);
            if subclusters {
                subclusters = expand_palette(&mut clusters, k_max, &msf, &mut sp_assign);
            }
        }
    }
    if opts.verbose && !converged {
        eprintln!(
            "stopped after {iters} iterations (cap {}) at T={t:.4}",
            opts.max_iterations
        );
    }

    // --- post-process (Sec. 4.4) ---
    let cluster_srgb: Vec<[u8; 3]> = clusters
        .iter()
        .map(|cl| {
            let mut c = cl.rep();
            c.a *= opts.saturation;
            c.b *= opts.saturation;
            lab_to_srgb(c)
        })
        .collect();
    let mut image = Image::new(out_w, out_h);
    for (s, a) in sp_assign.iter().enumerate() {
        image.pixels[s] = cluster_srgb[a.0];
    }
    let mut palette: Vec<[u8; 3]> = Vec::new();
    for c in &cluster_srgb {
        if !palette.contains(c) {
            palette.push(*c);
        }
    }
    PixelArt { image, palette }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::srgb_to_lab;

    fn opts(w: usize, h: usize, k: usize) -> Options {
        Options {
            out_width: w,
            out_height: h,
            palette_size: k,
            saturation: 1.0,
            max_iterations: 1000,
            verbose: false,
        }
    }

    fn solid(w: usize, h: usize, c: [u8; 3]) -> Image {
        Image {
            width: w,
            height: h,
            pixels: vec![c; w * h],
        }
    }

    /// 64x64: top-left red, top-right green, bottom-left blue,
    /// bottom-right white.
    fn quadrants() -> Image {
        let mut img = Image::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let c = match (x < 32, y < 32) {
                    (true, true) => [255, 0, 0],
                    (false, true) => [0, 255, 0],
                    (true, false) => [0, 0, 255],
                    (false, false) => [255, 255, 255],
                };
                img.set(x, y, c);
            }
        }
        img
    }

    /// 120x80: six 20px-wide vertical bands of well-separated colors.
    fn six_bands() -> (Image, [[u8; 3]; 6]) {
        let colors = [
            [230u8, 30, 30], // red
            [30, 200, 40],   // green
            [40, 60, 230],   // blue
            [240, 220, 40],  // yellow
            [150, 40, 200],  // purple
            [20, 20, 20],    // black
        ];
        let mut img = Image::new(120, 80);
        for y in 0..80 {
            for x in 0..120 {
                img.set(x, y, colors[x / 20]);
            }
        }
        (img, colors)
    }

    /// Regression test for EPS_CLUSTER: with the old value (0.25, below the
    /// 2*PERTURB = 1.6 re-perturbation separation) the sub-cluster split
    /// test fired on perturbation residue instead of genuine annealing
    /// divergence, filling the palette with duplicates of the mean and
    /// merging green+yellow and blue+purple into single blends (only 4
    /// distinct output colors). Six well-separated bands with K=8 must
    /// reproduce all six input colors.
    #[test]
    fn six_bands_k8_recovers_all_six_colors() {
        let (img, colors) = six_bands();
        let art = pixelate(&img, &opts(12, 8, 8));
        assert_eq!(art.image.width, 12);
        assert_eq!(art.image.height, 8);
        let d = distinct_colors(&art.image);
        assert_eq!(d.len(), 6, "expected exactly 6 output colors, got {d:?}");
        // Each output column covers exactly one band (2 columns per band)
        // and must map to a color near that band's input color.
        for x in 0..12 {
            let src = srgb_to_lab(colors[x / 2]);
            for y in 0..8 {
                let out = art.image.get(x, y);
                let dist = srgb_to_lab(out).dist(&src);
                assert!(
                    dist < 10.0,
                    "column {x}: output {out:?} vs band {:?}, LAB dist {dist}",
                    colors[x / 2]
                );
            }
        }
    }

    fn distinct_colors(img: &Image) -> Vec<[u8; 3]> {
        let mut seen = Vec::new();
        for p in &img.pixels {
            if !seen.contains(p) {
                seen.push(*p);
            }
        }
        seen
    }

    /// Minimal test-local P6 reader (single whitespace after maxval, no
    /// comments — matches the fixture files).
    fn read_p6(path: &str) -> Image {
        let data = std::fs::read(path).unwrap();
        assert_eq!(&data[..2], b"P6");
        let mut pos = 2;
        let mut vals = [0usize; 3];
        for v in vals.iter_mut() {
            while data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            while data[pos].is_ascii_digit() {
                *v = *v * 10 + (data[pos] - b'0') as usize;
                pos += 1;
            }
        }
        pos += 1; // single whitespace byte after maxval
        let (w, h) = (vals[0], vals[1]);
        let pixels = data[pos..pos + w * h * 3]
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        Image {
            width: w,
            height: h,
            pixels,
        }
    }

    #[test]
    fn solid_color_gives_single_palette_entry() {
        let img = solid(64, 64, [90, 140, 200]);
        for k in [1, 3, 8] {
            let art = pixelate(&img, &opts(8, 8, k));
            assert_eq!(art.image.width, 8);
            assert_eq!(art.image.height, 8);
            let d = distinct_colors(&art.image);
            assert_eq!(d.len(), 1, "K={k}: expected one output color, got {d:?}");
            assert_eq!(art.palette.len(), 1, "K={k}");
            let dist = srgb_to_lab(d[0]).dist(&srgb_to_lab([90, 140, 200]));
            assert!(dist < 3.0, "K={k}: color drifted: {d:?} (dist {dist})");
        }
    }

    #[test]
    fn quadrants_k8_gives_exactly_four_colors() {
        let img = quadrants();
        let art = pixelate(&img, &opts(8, 8, 8));
        assert_eq!(art.image.width, 8);
        assert_eq!(art.image.height, 8);
        let d = distinct_colors(&art.image);
        assert_eq!(d.len(), 4, "expected 4 output colors, got {d:?}");
        let quads = [
            (0, 0, [255u8, 0u8, 0u8]),
            (1, 0, [0, 255, 0]),
            (0, 1, [0, 0, 255]),
            (1, 1, [255, 255, 255]),
        ];
        for (qx, qy, src) in quads {
            let c0 = art.image.get(qx * 4, qy * 4);
            for y in 0..4 {
                for x in 0..4 {
                    assert_eq!(
                        art.image.get(qx * 4 + x, qy * 4 + y),
                        c0,
                        "quadrant ({qx},{qy}) not uniform"
                    );
                }
            }
            let dist = srgb_to_lab(c0).dist(&srgb_to_lab(src));
            assert!(
                dist < 10.0,
                "quadrant ({qx},{qy}): {c0:?} vs {src:?}, LAB dist {dist}"
            );
        }
    }

    #[test]
    fn quadrants_k2_gives_exactly_two_colors() {
        let art = pixelate(&quadrants(), &opts(8, 8, 2));
        let d = distinct_colors(&art.image);
        assert_eq!(d.len(), 2, "expected 2 output colors, got {d:?}");
        assert!(art.palette.len() <= 2);
    }

    #[test]
    fn quadrants_k1_gives_one_color() {
        let art = pixelate(&quadrants(), &opts(8, 8, 1));
        let d = distinct_colors(&art.image);
        assert_eq!(d.len(), 1, "expected 1 output color, got {d:?}");
        assert_eq!(art.palette.len(), 1);
    }

    #[test]
    fn deterministic_across_runs() {
        let img = quadrants();
        let a = pixelate(&img, &opts(8, 8, 8));
        let b = pixelate(&img, &opts(8, 8, 8));
        assert_eq!(a.image.pixels, b.image.pixels);
        assert_eq!(a.palette, b.palette);
    }

    #[test]
    fn degenerate_sizes_work() {
        let img = quadrants();
        let one = pixelate(&img, &opts(1, 1, 4));
        assert_eq!((one.image.width, one.image.height), (1, 1));
        assert_eq!(distinct_colors(&one.image).len(), 1);

        let small = solid(8, 8, [10, 200, 30]);
        let same = pixelate(&small, &opts(8, 8, 4));
        assert_eq!((same.image.width, same.image.height), (8, 8));
        assert_eq!(same.palette.len(), 1);
    }

    #[test]
    fn photo_end_to_end() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/photo.ref.ppm");
        let img = read_p6(path);
        let art = pixelate(&img, &opts(32, 24, 8));
        assert_eq!(art.image.width, 32);
        assert_eq!(art.image.height, 24);
        let d = distinct_colors(&art.image);
        assert!(
            (2..=8).contains(&d.len()),
            "expected 2..=8 output colors, got {}",
            d.len()
        );
        let sky = srgb_to_lab(img.get(10, 10));
        let best = art
            .palette
            .iter()
            .map(|c| srgb_to_lab(*c).dist(&sky))
            .fold(f64::INFINITY, f64::min);
        assert!(
            best < 20.0,
            "no palette entry near sky color (best LAB dist {best})"
        );
    }
}

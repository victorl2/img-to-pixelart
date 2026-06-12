# Pixelated Image Abstraction — implementation spec

This document is the implementation reference for the algorithm from:

> Timothy Gerstner, Doug DeCarlo, Marc Alexa, Adam Finkelstein, Yotam Gingold,
> Andrew Nealen. *Pixelated Image Abstraction*. NPAR 2012.
> https://gfx.cs.princeton.edu/pubs/Gerstner_2012_PIA/Gerstner_2012_PIA_full.pdf

It jointly solves for a **superpixel segmentation** of the input (one
superpixel per output pixel, via a modified SLIC) and a **limited color
palette** (via mass-constrained deterministic annealing, MCDA), so that the
segmentation and the palette inform each other.

All equation/constant claims below were verified directly against the paper.
Items the paper leaves unspecified are marked *(choice)* with the convention
this implementation uses.

## Definitions

- Input: `w_in x h_in` image, `M = w_in * h_in` input pixels `p_i`.
- Output: `w_out x h_out`, `N = w_out * h_out` output pixels; `K` = max
  palette size (user parameter).
- `N` superpixels `p_s` partition the input; there is a fixed 1:1
  superpixel-to-output-pixel mapping from the initialization grid.
- All color math happens in CIELAB (sRGB, D65 *(choice)*); all distances are
  plain (non-squared) Euclidean unless noted.

## Constants (paper-specified)

| Constant | Value | Source |
|---|---|---|
| `m` (SLIC color/space weight) | 45 | Sec. 4.2 |
| Laplacian smoothing factor | 0.4 (40% toward 4-neighbor average) | Sec. 4.2 |
| `alpha` (annealing/cooling factor) | 0.7 | Sec. 4.3 |
| `T_0` (initial temperature) | `1.1 * T_c` | Sec. 4.1 |
| `T_c` (critical temperature) | `2 * lambda_max` of the LAB covariance of all input pixels (variance along the major principal axis) | Sec. 4.1 |
| `T_f` (final temperature) | 1 | Sec. 4.3 |
| `beta` (saturation boost on LAB a,b) | 1.1 | Sec. 4.4 |
| `P(p_s)` (superpixel prior) | uniform `1/N` | Sec. 4.3 |

## Pipeline

```text
convert input sRGB -> LAB

# --- Initialization (Sec 4.1) ---
place N superpixel centers on a regular w_out x h_out grid (cell centers);
  assign each input pixel to its grid cell
record the fixed 4-connected superpixel neighborhoods
palette <- { c1 = mean LAB of all M input pixels }, stored as a sub-cluster
  pair (c11, c12) both equal to the mean; P(c1) = 1 (0.5 per sub-cluster)
assign every superpixel the color c1   # paper: "All superpixels are
                                       # assigned this mean color"
perturb the sub-cluster pair along the principal LAB axis of the input
T <- max(T_f, 1.1 * 2 * lambda_max(LAB covariance of input pixels))
                                       # (choice) degenerate/monochrome
                                       # inputs (lambda_max ~ 0) start at T_f

loop:                                   # Algorithm 1
    # --- [a] superpixel refinement: ONE modified-SLIC step (Sec 4.2) ---
    for each input pixel p_i:
        assign to superpixel minimizing
            d(p_i, p_s) = d_c(p_i, p_s) + m * sqrt(N / M) * d_p(p_i, p_s)   (Eq. 1)
        # d_c = || LAB(p_i) - palette_color(p_s) ||  <- the superpixel's
        #   CURRENTLY ASSOCIATED PALETTE COLOR, not its mean color (this is
        #   the key modification vs. plain SLIC); while sub-clusters exist,
        #   palette_color = average of the cluster's sub-cluster pair
        # d_p = || xy(p_i) - center(p_s) ||
        # (choice) only the 3x3 neighborhood of grid cells around p_i is
        #   searched, like SLIC's 2S x 2S window
    center(p_s) <- mean (x, y) of assigned pixels
    center(p_s) <- center + 0.4 * (avg(centers of fixed 4-neighbors) - center)
    m_s <- mean LAB of assigned pixels
    # (choice) a superpixel with no assigned pixels keeps its previous
    #   center and resamples m_s from the input at that center
    build the w_out x h_out image of m_s values and bilateral-filter it
      -> m_s'   # (choice) 3x3 kernel, sigma_space = 1, sigma_color = 4

    # --- [b] associate (Sec 4.3); sub-clusters are separate entries k ---
    P(c_k | p_s) = P(c_k) * exp(-||m_s' - c_k|| / T) / Z_s                  (Eq. 2)
        # NOTE: plain Euclidean norm in the exponent, NOT squared
    P(c_k) = sum_s P(c_k | p_s) * P(p_s)                                    (Eq. 3)
    assign each p_s (hard) to argmax_k P(c_k | p_s)   # drives the next SLIC
                                                      # step and final output
    # --- [c] palette refinement ---
    c_k = [ sum_s m_s' * P(c_k | p_s) * P(p_s) ] / P(c_k)                   (Eq. 4)

    # --- [d] convergence / expansion ---
    if sum_k ||c_k_new - c_k_old|| < eps_palette:      # (choice) 1.0
        if T == T_f: break                             # fully converged
        T <- max(T_f, alpha * T)
        if #distinct colors < K:
            for each color whose sub-clusters satisfy
                    ||c_k1 - c_k2|| > eps_cluster:     # (choice) 2.0
                promote c_k1 and c_k2 to separate palette colors, each
                getting its own new sub-cluster pair; the promoted color
                keeps its sub-cluster's probability mass, split evenly
                between its two new sub-clusters
        if #distinct colors >= K:
            eliminate sub-clusters (one entry per color, no more splits)
        else:
            perturb each color's sub-clusters along that cluster's own
            principal LAB axis    # (choice) +/- 0.8 * unit eigenvector

# --- post-process (Sec 4.4) ---
output pixel o <- palette color argmax_k P(c_k | p_s) of its superpixel
multiply the a, b channels of each palette color by beta = 1.1
convert LAB -> sRGB, emit
```

A safety cap on total iterations *(choice: 1000)* guards against
non-convergence; the paper reports convergence "generally less than a
minute" on 2012 hardware without one.

## Implementation-defined choices (paper is silent)

| Item | This implementation |
|---|---|
| `eps_palette` (palette convergence) | 1.0 total LAB change |
| `eps_cluster` (sub-cluster split threshold) | 2.0 LAB — must exceed the 2 × 0.8 = 1.6 separation that every temperature drop re-creates via re-perturbation, so a split indicates genuine annealing divergence, not perturbation residue (smaller values, e.g. 0.25, fire on residue and fill the palette with duplicates of the mean) |
| Sub-cluster perturbation | ±0.8 × unit principal eigenvector of the cluster's own associated colors |
| Initial temperature | `T_0 = max(T_f, 1.1 * 2 * lambda_max)`; degenerate/monochrome inputs (`lambda_max ~ 0`) start at `T_f` instead of dividing by zero in Eq. 2 |
| Bilateral filter | 3×3, `sigma_space = 1`, `sigma_color = 4` (LAB) |
| SLIC search window | 3×3 grid-cell neighborhood per input pixel |
| Empty superpixels | keep previous center, resample `m_s` from input |
| Temperature floor | `T = max(T_f, alpha * T)`; stop at first convergence at `T_f` |
| RGB↔LAB | standard sRGB (IEC 61966-2-1) ↔ CIELAB, D65 white |

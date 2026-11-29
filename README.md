# decam-artifact-flags

Two rule-based flags for DECam transient candidates:

- **Dipoles**: a positive and a negative lobe side by side in the **difference** image.
- **Diffraction spikes**: a thin 45 / 135 degrees line from a bright star, passing through the
  candidate, in the **reference** image.

## Install

    pip install numpy scipy sep

Then copy the artifact_flags/ folder next to your code.

## Input

Every function takes a **stack of stamps**: a NumPy array of shape (N, L, L), one square
cut-out per candidate, with the candidate at the centre pixel. Any size works (tested on
63×63 and 31×31). Off-chip pixels may be NaN. Each stamp's sky and noise are estimated
from its own outer ring, so no pre-scaling is needed.

## Quick start

    from artifact_flags import is_dipole, is_spike

    dipole = is_dipole(diff)   # diff: (N, L, L) difference stamps  -> (N,) bool
    spike  = is_spike(ref)     # ref:  (N, L, L) reference stamps   -> (N,) bool

## Dipole functions (difference stamps)

| Function | Arguments | Returns |
|---|---|---|
| **dip_sig(diff, r_core=12)** | r_core: radius (px) of the disc around the centre | (N,) float: light in the weaker lobe, in noise units |
| **dip_sep(diff, r_core=12, k=2.0)** | k: pixels above +k σ / below −k σ form the lobes | (N,) float: distance (px) between the two lobe centres |
| **dip_angle(diff, r_core=12, k=2.0)** | as dip_sep | (N,) float: direction (degrees) from the negative to the positive lobe; 0 = positive lobe to the right |
| **is_dipole(diff, sig_cut=10.0, sep_cut=3.0)** | the two thresholds | (N,) bool: dip_sig > sig_cut and dip_sep > sep_cut |

How to read them:

- dip_sig sums the light above the sky and the light missing below the sky within
  r_core px, keeps the smaller total and divides by σ√N (the typical size of a sum of N
  noise pixels). Pure noise gives about **8.5**; a source with no negative lobe stays near
  that, however bright; clear dipoles give **20–40**.
- dip_sep separates real dipoles (lobes side by side, a few px apart) from a source with
  a negative **ring** around it (both lobe centres on top of each other, ≈ 0 px).

## Spike functions (reference stamps)

| Function | Arguments | Returns |
|---|---|---|
| **line_score(ref, min_len=30, k=6, max_off=None)** | min_len: shortest diagonal scored (px); k: ridge-filter spacing (px); max_off: limit diagonals to this many steps from the centre (None = all) | tuple of two (N,) floats: diag, the best 45°/135° line; straight, the best row/column line (readout bands) |
| **centre_line_frac(ref, half=15, max_off=12, k=6, t=1.0, cap=5)** | max_off=12 ≈ lines within 8 px of the centre; t: σ a point must stand out by; cap: pixel cap in σ | (N,) float 0–1: best share of points standing out on a line through the candidate |
| **is_spike_line(ref, centre_cut=0.5, line_cut=0.3)** | the two thresholds | (N,) bool: centre_line_frac > centre_cut and line_score diag > line_cut |
| **ref_axis_spike(ref, thresh=1.5, minarea=5, a_min=4.0, ell_min=0.6, ang_tol=10.0, dmin=3.0, dmax=9.0)** | SEP detection settings and the shape / angle / distance limits | tuple: (N,) bool flag, and (N,) float distance (px) from the centre to the spike's axis (NaN if not flagged) |
| **is_spike(ref)** | — | (N,) bool: either detector |

How they work:

- **Line score**: pixels in noise units, capped at +5σ (so a saturated star is no brighter
  than a spike); each pixel minus the brighter of the pixels k px to its left and right
  (positive on a thin line, ≈ 0 in a broad blob); each diagonal scored by its 30th
  percentile, so the line must stand out along ~70% of its length.
- **SEP axis**: flags an object that is long (a > a_min), thin (ellipticity > ell_min),
  within ang_tol of 45° or 135°, reaches the stamp edge, and whose axis passes
  dmin–dmax px from the candidate. The lower limit keeps out elongated galaxies.
  Catches broad saturated spikes the line score misses.

## Helpers

| Function | Returns |
|---|---|
| **robust_bkg(imgs, mask)** | sky (median) and noise σ (1.4826 × MAD) of each stamp from the pixels in mask |
| **geom(L)** | dict for an L×L stamp: centre index c, grids xx/yy, distance map r, masks core (r ≤ 8) and outer (sky ring) |


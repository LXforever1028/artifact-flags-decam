"""Diffraction-spike measures on reference-image stamps.

A diffraction spike is a thin straight line at 45 or 135 degrees from a bright star.
It belongs to the star in the template, so it is measured on the reference stamp;
a line that is also in the reference cannot be a satellite trail.

Two independent detectors:

line score:  is_spike_line = (centre_line_frac > 0.5) & (line_score diag > 0.3)
SEP axis:    a long, thin, diagonal object reaching the stamp edge whose axis
               passes 3-9 px from the candidate (``ref_axis_spike``)

The line score misses broad saturated spikes (every pixel on and beside them is
capped at +5 sigma); the SEP detector misses spikes merged with their star.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from .geometry import geom, robust_bkg


def _shift_x(a, s):
    """Move every image s px sideways, filling the gap with NaN."""
    out = np.full_like(a, np.nan)
    if s > 0:
        out[:, :, s:] = a[:, :, :-s]
    else:
        out[:, :, :s] = a[:, :, -s:]
    return out


def _shift_y(a, s):
    out = np.full_like(a, np.nan)
    if s > 0:
        out[:, s:, :] = a[:, :-s, :]
    else:
        out[:, :s, :] = a[:, -s:, :]
    return out


def _noise_units(img, cap=5):
    g = geom(img.shape[-1])
    bkg, sigma = robust_bkg(img, g["outer"])
    z = (img - bkg[:, None, None]) / sigma[:, None, None]
    return np.clip(np.nan_to_num(z), -3, cap)


def line_stat(lines, q=0.3, smooth=5):
    """Score of each line: q-quantile of the ridge values after a smooth-px
    running mean along the line. With q = 0.3 the line must stand out along ~70% of
    its length, so a chain of separate stars (with gaps) scores low."""
    sm = uniform_filter1d(lines, size=smooth, axis=1)
    return np.quantile(sm, q, axis=1)


def line_score(img, min_len=30, k=6, max_off=None):
    """Strongest thin diagonal line and strongest thin row/column line in each stamp.

    Pixels are put in noise units and clipped to [-3, +5] sigma. Each pixel minus the 
    brighter of the pixels k px to its left and right is scored along every diagonal 
    at least min_len px long, in both directions, with line_stat.

    Returns:
    diag : array (N,)      best diagonal line
    straight : array (N,)  best row or column line (catches readout bands)
    """
    z = _noise_units(img)
    N, L = len(z), img.shape[-1]
    offs = (range(-(L - min_len), L - min_len + 1) if max_off is None
            else range(-max_off, max_off + 1))
    R = z - np.fmax(_shift_x(z, k), _shift_x(z, -k))
    Rv = z - np.fmax(_shift_y(z, k), _shift_y(z, -k))

    def best_diag(stack):
        return np.array([line_stat(np.diagonal(stack, offset=o, axis1=1, axis2=2))
                         for o in offs]).max(axis=0)

    diag = np.maximum(best_diag(R), best_diag(R[:, :, ::-1]))
    rows = line_stat(Rv.reshape(N * L, L)).reshape(N, L).max(axis=1)
    cols = line_stat(R.transpose(0, 2, 1).reshape(N * L, L)).reshape(N, L).max(axis=1)
    return diag, np.maximum(rows, cols)


def centre_line_frac(img, half=15, max_off=12, k=6, t=1.0, cap=5):
    """Spike score for lines passing near the candidate.

    For diagonals within max_off steps of the centre, over the central 
    (2*half+1)^2 window, the fraction of usable points whose ridge value 
    exceeds t sigma. Points deep inside a saturated star are not usable.
    Returns the best fraction (0..1) over both diagonal directions.
    """
    z = _noise_units(img, cap)
    c = geom(img.shape[-1])["c"]
    left, right = _shift_x(z, k), _shift_x(z, -k)
    R = z - np.fmax(left, right)
    inside = (z >= cap) & (np.nan_to_num(left) >= cap) & (np.nan_to_num(right) >= cap)
    sl = slice(max(c - half, 0), c + half + 1)
    hit = ((R > t) & ~inside)[:, sl, sl].astype(np.float32)
    valid = (~inside)[:, sl, sl].astype(np.float32)
    best = np.zeros(len(z), dtype=np.float32)
    for H, V in [(hit, valid), (hit[:, :, ::-1], valid[:, :, ::-1])]:
        for o in range(-max_off, max_off + 1):
            h = np.diagonal(H, o, 1, 2).sum(axis=1)
            v = np.diagonal(V, o, 1, 2).sum(axis=1)
            best = np.maximum(best, np.where(v >= 10, h / np.maximum(v, 1), 0))
    return best


def is_spike_line(ref, centre_cut=0.5, line_cut=0.3):
    """Line-score spike flag: a line within about 8 px of the candidate
    (centre_line_frac > 0.5) and a real line in the stamp (line_score > 0.3)."""
    ref = ref.astype(np.float32)
    return (centre_line_frac(ref) > centre_cut) & (line_score(ref)[0] > line_cut)


def ref_axis_spike(ref, thresh=1.5, minarea=5, a_min=4.0, ell_min=0.6,
                   ang_tol=10.0, dmin=3.0, dmax=9.0):
    """SEP spike flag on reference stamps.

    Flag a stamp when SEP finds an object that is long (a > a_min px), thin
    (ellipticity > ell_min), within ang_tol deg of 45 or 135 deg, reaches the
    stamp edge, and whose long axis passes dmin-dmax px from the centre.
    The lower limit keeps out elongated galaxies, whose candidate sits on the axis.

    Returns:
    flag : bool array (N,)
    dist : float array (N,)  axis-to-centre distance of the flagging object (NaN if none)
    """
    import sep
    g = geom(ref.shape[-1])
    L, c = ref.shape[-1], g["c"]
    flag = np.zeros(len(ref), dtype=bool)
    dist = np.full(len(ref), np.nan)
    for i, img in enumerate(ref):
        data = np.ascontiguousarray(img, dtype=np.float64)
        mask = ~np.isfinite(data)
        data = np.where(mask, 0.0, data)
        b, s = robust_bkg(data[None], g["outer"])
        b, s = float(b[0]), float(s[0])
        if not np.isfinite(s) or s <= 0:
            continue
        objs = sep.extract(data - b, thresh, err=s, mask=mask, minarea=minarea)
        for o in objs:
            if o["a"] <= a_min or 1 - o["b"] / o["a"] <= ell_min:
                continue
            ang = np.degrees(o["theta"]) % 180
            if min(abs(ang - 45), abs(ang - 135)) > ang_tol:
                continue
            if not (o["xmin"] == 0 or o["ymin"] == 0 or o["xmax"] == L - 1 or o["ymax"] == L - 1):
                continue
            d = abs(-(c - o["x"]) * np.sin(o["theta"]) + (c - o["y"]) * np.cos(o["theta"]))
            if dmin <= d <= dmax:
                flag[i], dist[i] = True, d
                break
    return flag, dist


def is_spike(ref):
    """Combined spike flag: either detector."""
    return is_spike_line(ref) | ref_axis_spike(ref)[0]

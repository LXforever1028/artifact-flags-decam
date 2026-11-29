"""Dipole measures on difference-image stamps.

    is_dipole = (dip_sig > 10) & (dip_sep > 3)

dip_sig asks "is there a real negative lobe, not just noise?";
dip_sep asks "are the two lobes side by side?" (to filter out a source with 
a negative ring around it).
"""
import numpy as np
from .geometry import geom, robust_bkg


def dip_sig(diff, r_core=12):
    """Light in the weaker lobe within r_core px of the centre, in noise units.

    Sky-subtract each pixel, sum the positive pixels and (separately) the negative
    pixels inside the disc, take the smaller of the two totals and divide by
    sigma * sqrt(N), the typical size of a sum of N pure-noise pixels.
    """
    g = geom(diff.shape[-1])
    core_m = g["r"] <= r_core
    bkg, sigma = robust_bkg(diff, g["outer"])
    pix = diff[:, core_m] - bkg[:, None]
    neg = -np.nansum(np.where(pix < 0, pix, 0), axis=1)
    posf = np.nansum(np.where(pix > 0, pix, 0), axis=1)
    return np.minimum(neg, posf) / (sigma * np.sqrt(core_m.sum()))


def _lobe_centres(diff, r_core=12, k=2.0):
    g = geom(diff.shape[-1])
    bkg, sigma = robust_bkg(diff, g["outer"])
    z = np.nan_to_num((diff - bkg[:, None, None]) / sigma[:, None, None])
    z = np.where(g["r"][None] <= r_core, z, 0)
    p = np.where(z > k, z, 0)            
    n = np.where(z < -k, -z, 0)        

    def cen(w):
        s = np.maximum(w.sum(axis=(1, 2)), 1e-9)
        return (w * g["xx"]).sum(axis=(1, 2)) / s, (w * g["yy"]).sum(axis=(1, 2)) / s

    px, py = cen(p)
    nx, ny = cen(n)
    return px, py, nx, ny


def dip_sep(diff, r_core=12, k=2.0):
    """Distance (px) between the brightness-weighted centres of the positive
    (> +k sigma) and negative (< -k sigma) lobes within r_core px."""
    px, py, nx, ny = _lobe_centres(diff, r_core, k)
    return np.hypot(px - nx, py - ny)


def dip_angle(diff, r_core=12, k=2.0):
    """Direction (degrees) from the negative-lobe centre to the positive-lobe centre;
    0 = positive lobe to the right, +-180 = to the left."""
    px, py, nx, ny = _lobe_centres(diff, r_core, k)
    return np.degrees(np.arctan2(py - ny, px - nx))


def is_dipole(diff, sig_cut=10.0, sep_cut=3.0):
    """Dipole flag: weaker lobe above sig_cut and lobes more than sep_cut px apart."""
    return (dip_sig(diff) > sig_cut) & (dip_sep(diff) > sep_cut)

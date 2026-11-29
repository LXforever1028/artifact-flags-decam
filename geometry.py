"""Stamp geometry and robust background/noise estimates, for square stamps of any size."""
import numpy as np

_GEO = {}


def geom(L):
    """Geometry of an L x L stamp.

    Returns a dict with the centre index c, coordinate grids xx / yy,
    the distance map r (pixels from the centre), the 8 px core mask and the
    outer ring used for sky and noise (r >= 20 px for 63 x 63 stamps,
    r >= 11 px for smaller ones such as 31 x 31).
    """
    if L not in _GEO:
        c = (L - 1) // 2
        yy, xx = np.mgrid[0:L, 0:L]
        r = np.hypot(xx - c, yy - c)
        _GEO[L] = dict(c=c, xx=xx, yy=yy, r=r, core=r <= 8,
                       outer=r >= (20 if L >= 63 else 11))
    return _GEO[L]


def outer_of(imgs):
    """Noise-ring mask matching the size of a stamp stack (N, L, L)."""
    return geom(imgs.shape[-1])["outer"]


def robust_bkg(imgs, mask):
    """Sky level and noise of each stamp from the pixels in mask.

    Sky = median of the ring pixels; noise sigma = 1.4826 x median absolute
    deviation (equals the standard deviation for Gaussian noise, but is not
    pulled up by a star or chip edge in the ring). NaN pixels are ignored.

    Parameters:
    imgs : array (N, L, L)
    mask : bool array (L, L)

    Returns:
    sky, sigma : arrays (N,)
    """
    pix = imgs[:, mask]
    med = np.nanmedian(pix, axis=1)
    mad = np.nanmedian(np.abs(pix - med[:, None]), axis=1)
    return med, 1.4826 * mad

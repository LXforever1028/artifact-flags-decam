"""Rule-based flags for two common artifacts among CNN-positive DECam transient
candidates: dipoles (difference image) and diffraction spikes (reference image)."""
from .geometry import geom, robust_bkg
from .dipoles import dip_sig, dip_sep, dip_angle, is_dipole
from .spikes import line_score, centre_line_frac, is_spike_line, ref_axis_spike, is_spike

__all__ = ["geom", "robust_bkg", "dip_sig", "dip_sep", "dip_angle", "is_dipole",
           "line_score", "centre_line_frac", "is_spike_line", "ref_axis_spike", "is_spike"]

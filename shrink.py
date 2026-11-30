"""Shrinkage analysis: placeholder for the next stage.

Planned (kept here so the window and the rest of the code already have a place for it):
  - predicted sintering shrinkage per axis for the part as oriented (empirical model from
    measured parts first, then a physics baseline with corrections)
  - X, Y, Z scaling factors to print with, written back to the process profile
    (material.print_scale_xyz), which the fit check and the exports already use
  - scaled print STL export
  - compare the nominal, the scaled print model and the measured (SIR) dimensions

Until then, status() explains the plan in the log bar and apply_scale() is the one
working piece: it scales a copy of the vertices about the setter point.
"""
# Part of AM_analyze (built on DimViewer). Copyright (c) 2026 Abdul Khader Khan.
# Free for noncommercial use. License and contact details are in README.md.

import numpy as np

PLANNED = [
    "SHRINKAGE ANALYSIS  (coming next, placeholder)",
    "  Planned tools on this tab:",
    "  - Predict: sintering shrinkage per axis for the part as oriented",
    "  - Factors: X, Y, Z print scaling factors, saved to the process profile",
    "  - Scaled STL: export the scaled print model",
    "  - Compare: nominal vs scaled print model vs measured (SIR) dimensions",
    "",
    "  Already linked: the print scale in Settings (material.print_scale_xyz) is used",
    "  by the build fit check and by the exports.",
]


def status(prof):
    """Text for the log bar."""
    sx, sy, sz = prof.scale()
    return PLANNED + ["", "  Print scale now: X %.4f, Y %.4f, Z %.4f%s" % (
        sx, sy, sz, "  (model is already scaled)" if prof.material.get("model_is_scaled") else "")]


def apply_scale(V, factors, about=None):
    """Copy of vertices V scaled by (sx, sy, sz) about the point `about` (default: the
    middle of the footprint at the lowest point, so the part stays on the setter)."""
    V = np.asarray(V, float)
    if about is None:
        lo, hi = V.min(0), V.max(0)
        about = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return (V - about) * np.asarray(factors, float) + about


def predict(m, prof):
    """Placeholder for the shrinkage prediction. Returns None until the model is built."""
    return None

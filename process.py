"""Process profile: the machine and the design rules that every check and score uses.

All numbers live here, in one place, with the source each one came from. They are
starting values for metal binder jetting followed by sintering, not HP's own released
limits. Change them to match your process: the first run writes am_analyze_profile.json next
to this file, and the Settings button (or editing that file) overrides any value below.

Sources
  [HP]   HP Metal Jet S100 product information: effective build volume
         430 x 309 x 170 mm (S100), 100 mm (S100P), 40 mm (S100D); layer 35-140 um.
  [DM]   Desktop Metal Binder Jet Design Guide 81-00239 Rev01 (Dec 2022): min wall 0.75 mm,
         walls 0.75-2 mm fragile when depowdering, max wall 25 mm (not in more than two
         axes), wall aspect 4:1 (under 1 mm) and 8:1, pillars 8:1, min hole 0.75 mm, hole
         depth 4 x D (D <= 2 mm) and 8 x D, slots 0.5 mm (0.2-0.5 may not clear),
         overhangs over 7.5 mm, bridges over 20 mm, faces more than 30 deg from vertical
         and horizontal holes over 15 mm need sinter support; acute angles under 70 deg;
         inside fillet about the wall thickness and over 1 mm; up to 20 % shrinkage.
  [BS]   Blunk and Seibel, Design guidelines for metal binder jetting, Progress in
         Additive Manufacturing (2023), doi 10.1007/s40964-023-00475-y: walls up to 8 x their
         width high, blind holes 6 x D, through holes 12 x D deep (17-4 PH).
  [EX]   ExOne, Manufacturing Guidelines for Metal Sintered Parts (2020): minimum main wall
         by part size (1 mm to 75 mm, 1.5 mm to 150 mm, 2 mm to 200 mm, 3 mm to 300 mm),
         supports for most features over 25 mm, inside fillets about the wall thickness,
         knife edges R1 mm, drain holes about 1.5 mm for internal cavities, consistent
         cross sections, thin links between thick walls distort ("dumbbell").
  [HU]   Hubs, How to design parts for binder jetting: holes 1.5 mm, escape holes 5 mm,
         unsupported walls 3 mm, unsupported edges no longer than 20 mm, fillets R1 mm.
  [MIM]  Metal injection moulding practice: uniform walls, coring of thick sections, gradual
         thickness transitions (sintering behaves alike).
  [HPL]  HP Labs, Support-free sintering of 3D printed binder jet components: unsupported
         spans and overhangs sag under gravity while sintering; 316 spans of 33 mm sagged
         13 deg (5.7 mm thick) and 16 deg (2.8 mm thick).
"""
# Part of AM_analyze (built on DimViewer). Copyright (c) 2026 Abdul Khader Khan.
# Free for noncommercial use. License and contact details are in README.md.

import copy
import json
import os

PROFILE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "am_analyze_profile.json")

DEFAULT = {
    "name": "HP Metal Jet S100 (starting values, edit to suit)",
    "machine": {
        "build_x_mm": 430.0, "build_y_mm": 309.0, "build_z_mm": 170.0,     # [HP] S100
        "layer_um": 50.0,                                                   # [HP] range 35-140
        "edge_clearance_mm": 5.0,                                           # keep-out at the build unit walls
    },
    "material": {
        "name": "316L",                     # the material selected (316L is the default)
        "density_g_cm3": 7.95,              # wrought 316L, for the sintered mass
        "print_scale_xyz": [1.0, 1.0, 1.0], # set your X, Y, Z scaling factors (the shrinkage tool will supply them)
        "model_is_scaled": False,           # True when the file is already the scaled print model
    },
    # Materials, in two groups. status: "released" (printable now), "review" (needs a review
    # of availability and qualification before it is quoted), "request" (not offered yet),
    # "placeholder" (listed for later; the checks here do not cover its process yet).
    # Change the status here when a material is released on your machine. Densities are
    # handbook values (wrought alloy, or the bulk polymer), used for the part mass.
    "materials": [
        {"name": "316L", "group": "Metal", "density_g_cm3": 7.95, "status": "released",
         "note": "stainless steel, HP Metal Jet"},
        {"name": "17-4 PH", "group": "Metal", "density_g_cm3": 7.78, "status": "review",
         "note": "precipitation-hardening stainless, HP Metal Jet"},
        {"name": "PA 12 (nylon)", "group": "Plastic", "density_g_cm3": 1.01, "status": "placeholder",
         "note": "nylon, HP Multi Jet Fusion"},
    ],
    "rules": {
        "min_wall_mm": 0.75,            # [DM] below this: FAIL
        "fragile_wall_mm": 2.0,         # [DM] 0.75-2 mm: WARN, fragile when depowdering
        "max_wall_mm": 25.0,            # [DM]
        "wall_ratio_warn": 4.0,         # typical over thinnest wall: uneven shrinkage
        "min_hole_mm": 0.75,            # [DM]
        "hole_depth_small": 4.0,        # [DM] depth / D for D <= 2 mm
        "hole_depth_large": 8.0,        # [DM] depth / D for D > 2 mm
        "min_gap_mm": 0.5,              # [DM] narrower may not depowder
        "fail_gap_mm": 0.2,             # [DM] narrower will not resolve
        "min_fillet_mm": 1.0,           # [DM] inside fillet
        "acute_angle_deg": 70.0,        # [DM]
        "edge_radius_mm": 1.0,          # [EX] knife and pointed edges
        "good_hole_mm": 1.5,            # [EX][HU] holes under this are hard to clear (WARN)
        "drain_hole_mm": 1.5,           # [EX] powder drain hole for an internal cavity
        "dumbbell_ratio": 6.0,          # thickest section over thinnest wall (AM_analyze default, not from a guide)
        "wall_aspect_thin": 4.0,        # [DM] height / thickness, walls under 1 mm
        "wall_aspect": 8.0,             # [DM] walls over 1 mm, pillars, slots
        "part_aspect": 8.0,             # height over narrowest base width
        "sinter_face_from_vertical_deg": 30.0,   # [DM] down faces leaning more than this need support...
        "sinter_overhang_mm": 7.5,      # [DM] ...when they reach out further than this
        "sinter_bridge_mm": 20.0,       # [DM] bridges longer than this need support
        "horizontal_hole_mm": 15.0,     # [DM] horizontal holes larger than this need support
        "stair_step_deg": 20.0,         # faces flatter than this from level show layer steps
        "contact_tol_mm": 0.05,         # faces within this of the lowest point rest on the setter
        "tip_angle_deg": 15.0,          # centre of mass must stay this far inside the footprint
    },
    "supports": {
        "gap_mm": 0.2,                  # space between part and setter, for the ceramic coating
        "min_height_mm": 0.5,           # where the part is closer to the setter than this, no block
        "base_mm": 1.0,                 # thickness of the base plate under the part
        "base_margin_mm": 2.0,          # base plate margin around the footprint
        "cell_mm": 0,                   # setter grid step; 0 = automatic (part size / 250, 0.25 to 2 mm)
        "only_needed": False,           # True: setter only under the faces that need support
    },
    "weights": {                        # orientation score, 0-100; weights are normalised
        "supports": 30, "sag": 15, "stability": 20, "contact": 10,
        "height": 10, "holes": 10, "surface": 5,
    },
    "assess_weights": {                 # printability score categories; weights are normalised
        "sintering": 30, "shrinkage": 20, "strength": 20, "depowder": 15, "cracking": 15,
    },
    "weakest_link": 0.4,                # share of the printability score taken from the weakest category
    "map_samples": 400,                 # directions tried for the orientation map
}


def _merge(base, over):
    """Copy of base with the values in over laid on top (nested dicts merged, unknown keys kept)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Profile:
    """The active process profile. Reads am_analyze_profile.json when it changes on disk."""

    def __init__(self, path=PROFILE_FILE):
        self.path = path
        self._mtime = None
        self.data = copy.deepcopy(DEFAULT)
        self.error = ""
        self.reload()

    def reload(self):
        """Read the profile file if it changed. Returns True when values changed."""
        if not os.path.exists(self.path):
            return False
        mt = os.path.getmtime(self.path)
        if mt == self._mtime:
            return False
        self._mtime = mt
        try:
            with open(self.path, encoding="utf-8") as fh:
                self.data = _merge(DEFAULT, json.load(fh))
            self.error = ""
        except (OSError, ValueError) as exc:
            self.error = "Could not read %s: %s (defaults used)" % (os.path.basename(self.path), exc)
            self.data = copy.deepcopy(DEFAULT)
        return True

    def write_default(self):
        """Write the profile file (current values) so it can be edited. Returns its path."""
        if not os.path.exists(self.path):
            data = copy.deepcopy(self.data)
            data["material"]["name"] = DEFAULT["material"]["name"]          # the default, not this session's pick
            data["material"]["density_g_cm3"] = DEFAULT["material"]["density_g_cm3"]
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
        return self.path

    # short-hand access
    @property
    def machine(self):
        return self.data["machine"]

    @property
    def material(self):
        return self.data["material"]

    @property
    def rules(self):
        return self.data["rules"]

    @property
    def supports(self):
        return self.data["supports"]

    @property
    def weights(self):
        return self.data["weights"]

    @property
    def materials(self):
        return self.data.get("materials", DEFAULT["materials"])

    def selected(self):
        """The selected material: dict(name, density_g_cm3, status, note)."""
        name = self.material.get("name", "316L")
        for mt in self.materials:
            if mt["name"].lower() == str(name).lower():
                return mt
        return dict(name=name, group="Metal", density_g_cm3=self.material.get("density_g_cm3", 7.95),
                    status="request", note="")

    def select(self, name):
        """Select a material by name (for this session; Settings keeps the default)."""
        for mt in self.materials:
            if mt["name"].lower() == str(name).lower():
                self.material["name"] = mt["name"]
                self.material["density_g_cm3"] = mt["density_g_cm3"]
                return mt
        raise KeyError("Unknown material %r. Known: %s" % (name, ", ".join(x["name"] for x in self.materials)))

    def released(self):
        """Names of the materials that can be printed now."""
        return [mt["name"] for mt in self.materials if mt.get("status") == "released"]

    def scale(self):
        """Factors from the model to the printed (green) part, per machine axis."""
        if self.material.get("model_is_scaled"):
            return (1.0, 1.0, 1.0)
        return tuple(float(x) for x in self.material.get("print_scale_xyz", (1, 1, 1)))

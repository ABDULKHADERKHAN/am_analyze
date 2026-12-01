#!/usr/bin/env python3
"""
AM_analyze: 3D printing part assessment and analysis for HP Metal Jet (metal binder jetting)
=========================================================================
A lightweight CAD-style window. One line of tabs along the top:

  Orientation      rank build directions for printing and sintering, orientation map,
                   lay a face flat, turn by steps or exact angles
  Supports         find the faces that will sag in the furnace (cantilevers, bridges),
                   build the sinter support (negative) solids and a setter plate, export STL
  Part Assessment  printability score from the binder jet design rules, and how the score
                   changes if the part is turned
  Dimension Analysis  every DimViewer measuring tool: edges, faces, measure, caliper, datum,
                   wall thickness map, part info, two-sheet drawing
  View             standard views, shaded / wireframe / mesh / edges, plate, axes,
                   units, copy and save the log, settings
  Shrinkage        placeholder for the shrinkage tools (next stage)

Files:    STL (binary or ASCII), 3MF, AMF. STEP if cadquery-ocp is installed.

Run:      python main.py part.stl
          python main.py                         (opens the window; Open loads a file)
          python main.py part.stl --assess       (scorecard as text, no window)
          python main.py part.stl --orient       (orientation ranking as text)
          python main.py part.stl --orient --apply 1 --export out   (turn to #1, write STLs)

Needs:    pip install -r requirements.txt   (numpy, vtk, psutil, scipy)

How the code is organised
  main.py      this file: command line, starts the window or a text output
  viewer.py    the window: workbench tabs, tools, 3D view, log bar (VTK)
  process.py   machine and design-rule profile, with sources (editable JSON)
  orient.py    orientation measures, score, candidates, orientation map
  supports.py  sinter support patches and support / setter solids
  assess.py    printability rules and score, orientation sensitivity
  shrink.py    shrinkage placeholder
  readers.py, model.py, measure.py, dfam.py, drawing.py   from DimViewer
"""
import argparse
import os
import sys

from model import Model, Units, mem_mb
from process import Profile

# Copyright (c) 2026 Abdul Khader Khan. Free for noncommercial use; see README.md.
__version__ = "0.0.1"
__author__ = "Abdul Khader Khan"
__email__ = "khaderkhan76@gmail.com"


def main():
    ap = argparse.ArgumentParser(description="AM_analyze: 3D printing part assessment and analysis for metal binder jetting")
    ap.add_argument("file", nargs="?", help="STL, 3MF, AMF or STEP file to open at start (optional)")
    ap.add_argument("--units", choices=["mm", "in"], default="mm", help="units the STL is in (default mm)")
    ap.add_argument("--display", choices=["mm", "in"], help="units to show first")
    ap.add_argument("--angle", type=float, default=30.0, help="edge angle for surface recognition, degrees")
    ap.add_argument("--mem-warn", type=float, default=1024, help="warn above this memory use, MB")
    ap.add_argument("--profile", help="process profile JSON (default: am_analyze_profile.json next to main.py)")
    ap.add_argument("--assess", action="store_true", help="print the part assessment, no window")
    ap.add_argument("--material", help="material to assess for (default 316L), e.g. \"17-4 PH\"")
    ap.add_argument("--orient", action="store_true", help="print the orientation ranking, no window")
    ap.add_argument("--apply", type=int, metavar="N", help="with --orient: turn the part to candidate N")
    ap.add_argument("--export", metavar="BASE", help="write BASE_oriented.stl and BASE_setter.stl")
    ap.add_argument("--no-plate", action="store_true", help="with --export: separate setter blocks, no base plate")
    ap.add_argument("--map", metavar="HTML", help="with --orient: write the orientation map page")
    ap.add_argument("--version", action="version", version="AM_analyze %s, by %s <%s>" % (__version__, __author__, __email__))
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    prof = Profile(args.profile) if args.profile else Profile()
    if prof.error:
        print(prof.error)
    if args.material:
        try:
            prof.select(args.material)
        except KeyError as exc:
            sys.exit(str(exc))

    if args.assess or args.orient or args.export:
        if not args.file:
            ap.error("--assess, --orient and --export need a model file")
        try:
            m = Model(args.file, angle=args.angle)
        except (ValueError, RuntimeError, OSError) as exc:
            sys.exit(str(exc))
        if m.units is None and args.units == "in":
            m.units = "in"                               # --units in: the STL is in inches
        import numpy as np
        import orient
        U = Units(m.units or args.units, args.display or m.units or args.units)
        g = orient.geo(m)
        res = None
        if args.orient:
            res = orient.analyse(m, prof)
            print("\n".join(orient.table(res, prof, g, U)))
            for i, e in enumerate(res["ranked"][:3]):
                print()
                print("\n".join(orient.describe(e, prof, g, U, i + 1)))
            if args.map:
                print("Wrote " + orient.map_html(res, args.map, "Orientation map: " + os.path.basename(args.file)))
            if args.apply:
                if not 1 <= args.apply <= len(res["ranked"]):
                    sys.exit("--apply must be between 1 and %d" % len(res["ranked"]))
                e = res["ranked"][args.apply - 1]
                c = (m.lo + m.hi) / 2.0
                m.transform(e["R"], c - e["R"] @ c)
                m.transform(np.eye(3), np.array([0.0, 0.0, -m.lo[2]]))
                print("\nTurned the part to candidate #%d (%s)." % (args.apply, e["name"]))
        if args.assess:
            from assess import assess, report, sensitivity, six_orientations
            a = assess(m, prof, six=six_orientations(m, prof))
            res = res or orient.analyse(m, prof)
            sens = sensitivity(m, prof, [dict(e, R=e["R"] @ getattr(m, "placement", np.eye(3)).T) for e in res["ranked"]]) \
                if not args.apply else None
            print()
            print("\n".join(report(m, prof, a, U, sens)))
        if args.export:
            from readers import write_stl
            from supports import build
            write_stl(args.export + "_oriented.stl", m.V, m.F, "AM_analyze part")
            s = build(m, prof, plate=not args.no_plate)
            if len(s["F"]):
                write_stl(args.export + "_setter.stl", s["V"], s["F"], "AM_analyze setter")
            print("Wrote %s_oriented.stl%s" % (args.export, " and %s_setter.stl (%d bodies)" % (args.export, s["bodies"])
                                                if len(s["F"]) else " (no supports needed)"))
        mb = mem_mb()
        if mb is not None:
            print("Peak memory about %.0f MB" % mb)
        return

    try:
        from viewer import Viewer
        viewer = Viewer(args, prof)
    except ImportError:
        sys.exit("The window needs VTK. Install it with:  pip install vtk")
    viewer.start(args.file)                              # the window opens empty unless a file was given


if __name__ == "__main__":
    main()

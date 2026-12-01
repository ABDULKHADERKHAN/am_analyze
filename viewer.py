"""The window: a CAD-style tab layout on a VTK 3D view.

  Top line     Open, Save STL, then the tabs: Orientation | Supports | Part Assessment |
               Dimension Analysis | View | Shrinkage Analysis
  Second line  the tools of the selected tab only
  Bottom       the log bar: results for the selected tab

Loading and every long analysis run in a background thread, so the window never freezes;
a timer picks up the result and redraws.
"""
# Part of AM_analyze (built on DimViewer). Copyright (c) 2026 Abdul Khader Khan.
# Free for noncommercial use. License and contact details are in README.md.

import math
import os
import time

import numpy as np

from model import DEG, Units, mem_mb
from readers import FILE_TYPES

APP = "AM_analyze"
APP_LONG = "AM_analyze - 3D Printing Part Assessment and Analysis"

FILE_ROW = [("Open", "o"), ("Save STL", "file:save"), ("Help", "help"), ("|", None)]
TABS = [("Orientation", "tab:orient"), ("Supports", "tab:support"), ("Part Assessment", "tab:assess"),
        ("Dimension Analysis", "tab:dim"), ("View", "tab:view"), ("Shrinkage Analysis", "tab:shrink")]
SIX = [("+Z up", (0, 0, 1)), ("-Z up", (0, 0, -1)), ("+Y up", (0, 1, 0)), ("-Y up", (0, -1, 0)),
       ("+X up", (1, 0, 0)), ("-X up", (-1, 0, 0))]    # build-up direction, in the file's axes
ADV = ("|", None), ("Advanced log", "advlog")
TOOLS = {
    "orient": [("Build:", None)] + [(nm, "or:ax:%d" % i) for i, (nm, _) in enumerate(SIX)]
              + [("|", None), ("Best orientation", "or:best"), ("Lay flat", "or:flat"), ("Rotate...", "or:custom"),
                 ("Reset", "or:reset"), ("Map", "or:map"), *ADV],
    "support": [("Find", "su:find"), ("Generate setter", "su:gen"), ("Only red areas", "su:only"),
                ("Base plate", "su:plate"), ("Show setter", "su:show"), ("Export STL", "su:export"),
                ("Clear", "su:clear"), *ADV],
    "assess": [("Assess", "as:run"), ("If turned", "as:sens"), ("Issue map", "as:map"), *ADV],
    "dim": [("Select:", None), ("Auto", "sel:auto"), ("Edges", "sel:edges"), ("Faces", "sel:faces"),
            ("Circles", "sel:circles"), ("Points", "sel:points"), ("|", None), ("Measure", "t"), ("Caliper", "k"),
            ("Datum A", "d"), ("Thickness", "x"), ("Part info", "a"), ("Colour", "c"), ("Drawing", "g")],
    "view": [("Front", "1"), ("Back", "2"), ("Top", "3"), ("Bottom", "4"), ("Right", "5"), ("Left", "6"),
             ("Iso", "7"), ("Fit", "r"), ("|", None), ("Shaded", "v:shaded"), ("Wireframe", "f"), ("Mesh", "w"),
             ("Edges", "e"), ("|", None), ("Plate", "p"), ("Axes", "b"), ("mm/in", "u"), ("STL in inches", "v:units"), ("|", None),
             ("Copy log", "l"), ("Save log", "s"), ("Settings", "file:settings"), ("Keys", "h"), *ADV],
    "shrink": [("Predict", "sh:soon"), ("Factors", "sh:soon"), ("Scaled STL", "sh:soon"), ("Compare", "sh:soon"),
               ("|", None), ("Print scale...", "file:settings")],
}
# actions that only change the picture; they work while a long job runs in the background
LIGHT = {"1", "2", "3", "4", "5", "6", "7", "r", "u", "e", "w", "f", "p", "b", "h", "i", "l", "s", "q",
         "v:shaded", "escape", "file:settings", "sh:soon", "advlog", "help"}

HELP = """Left-drag rotate, wheel zoom
Middle-drag or Shift+drag pan
F1-F6: the tabs along the top
Orientation: Analyse ranks build
  directions; Prev / Next steps through
  them; Lay flat then click a face
  puts that face on the setter
Supports: Find shows down faces that
  need sinter support (red), Generate
  builds support solids, Export STL
Part Assessment: printability score;
  If turned: score per orientation
Dimension Analysis: click edges and faces
  T measure, K caliper, D datum,
  X thickness, A part info, G drawing
View tab: views, shaded / wireframe /
  mesh / edges, plate, axes, units, log
1-7 views, R fit, U units, P plate
L copy log, S save log, O open, Q quit"""

VIEWS = {"1": ((0, -1, 0), (0, 0, 1)), "2": ((0, 1, 0), (0, 0, 1)),
         "3": ((0, 0, 1), (0, 1, 0)), "4": ((0, 0, -1), (0, 1, 0)),
         "5": ((1, 0, 0), (0, 0, 1)), "6": ((-1, 0, 0), (0, 0, 1)),
         "7": ((1, -1, 1), (0, 0, 1))}
BASE, SEL, SEL2, DATUM = (205, 208, 212), (255, 150, 40), (80, 190, 255), (120, 220, 140)
NEED, OVER, CONTACT, FAILC, WARNC = (220, 50, 50), (250, 170, 60), (90, 200, 110), (215, 48, 39), (250, 170, 60)
TYPECOL = {"plane": (176, 196, 222), "cyl": (240, 196, 130), "cone": (200, 170, 225),
           "sphere": (160, 215, 175), "free": (205, 205, 205)}
STEPS = [90.0, 45.0, 15.0, 5.0]


def _nice(x):
    """Smallest of 1, 2, 5 x 10^n that is not below x."""
    e = 10.0 ** math.floor(math.log10(x))
    return next(f * e for f in (1, 2, 5, 10) if f * e >= x * 0.999999)


def _tk():
    """A hidden Tk root for dialogs, or None."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        return root
    except Exception:
        return None


def ask_save(default, title="Save", types=(("STL", "*.stl"),), ext=".stl"):
    """File dialog for saving. Returns a path, "" if cancelled, None if no dialog is available."""
    root = _tk()
    if root is None:
        return None
    from tkinter import filedialog
    p = filedialog.asksaveasfilename(title=title, defaultextension=ext,
                                     initialdir=os.path.dirname(default) or ".",
                                     initialfile=os.path.basename(default), filetypes=list(types))
    root.destroy()
    return p or ""


def ask_open():
    """File dialog for opening a model. Returns a path, or None."""
    root = _tk()
    if root is None:
        return None
    from tkinter import filedialog
    p = filedialog.askopenfilename(title="Open model", filetypes=FILE_TYPES)
    root.destroy()
    return p or None


def ask_yes(title, message):
    """Yes / no dialog. Returns True, False, or None if no dialog is available."""
    root = _tk()
    if root is None:
        return None
    from tkinter import messagebox
    ok = messagebox.askyesno(title, message, parent=root)
    root.destroy()
    return bool(ok)


def ask_text(title, prompt, initial=""):
    """One line of text from a small dialog, or None."""
    root = _tk()
    if root is None:
        return None
    from tkinter import simpledialog
    s = simpledialog.askstring(title, prompt, initialvalue=initial, parent=root)
    root.destroy()
    return s


def write_help():
    """Turn README.md into help.html next to the program and return its path (None on failure).
    A small Markdown reader: headings, paragraphs, lists, tables, code blocks, bold, code."""
    import html
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
            md = fh.read().splitlines()
    except OSError:
        return None

    def inline(t):
        t = html.escape(t)
        t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
        t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
        return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    out, i = [], 0
    while i < len(md):
        ln = md[i]
        if ln.startswith("```") or ln.startswith("    ") and ln.strip():
            fence = ln.startswith("```")
            i += 1 if fence else 0
            block = []
            while i < len(md) and (not md[i].startswith("```") if fence else (md[i].startswith("    ") or not md[i].strip())):
                block.append(md[i] if fence else md[i][4:])
                i += 1
            i += 1 if fence else 0
            out.append("<pre>%s</pre>" % html.escape("\n".join(block).rstrip()))
            continue
        h = re.match(r"(#+) (.*)", ln)
        if h:
            out.append("<h%d>%s</h%d>" % (len(h.group(1)), inline(h.group(2)), len(h.group(1))))
        elif ln.startswith("|"):
            rows = []
            while i < len(md) and md[i].startswith("|"):
                if not re.match(r"^\|[-| :]+\|$", md[i]):
                    rows.append([c.strip() for c in md[i].strip("|").split("|")])
                i += 1
            if rows:
                out.append("<table><tr>%s</tr>%s</table>" % (
                    "".join("<th>%s</th>" % inline(c) for c in rows[0]),
                    "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % inline(c) for c in r) for r in rows[1:])))
            continue
        elif re.match(r"\s*([-*]|\d+\.) ", ln):
            items = []
            while i < len(md) and re.match(r"\s*([-*]|\d+\.) ", md[i]):
                txt = re.sub(r"\s*([-*]|\d+\.) ", "", md[i], count=1)
                i += 1
                while i < len(md) and md[i].startswith("  ") and md[i].strip() and not re.match(r"\s*([-*]|\d+\.) ", md[i]):
                    txt += " " + md[i].strip()
                    i += 1
                items.append("<li>%s</li>" % inline(txt))
            out.append("<ul>%s</ul>" % "".join(items))
            continue
        elif ln.strip():
            para = [ln]
            while i + 1 < len(md) and md[i + 1].strip() and not re.match(r"(#|\||```|\s*([-*]|\d+\.) )", md[i + 1]):
                i += 1
                para.append(md[i])
            out.append("<p>%s</p>" % inline(" ".join(para)))
        i += 1
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>%s help</title><style>"
            "body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222;line-height:1.45}"
            "pre{background:#f3f4f6;padding:10px;overflow:auto}code{background:#f3f4f6;padding:1px 4px}"
            "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;text-align:left;vertical-align:top}"
            "th{background:#eef1f5}h1,h2{border-bottom:1px solid #ddd;padding-bottom:4px}</style></head><body>%s</body></html>"
            % (APP, "\n".join(out)))
    path = os.path.join(here, "help.html")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(page)
    except OSError:
        return None
    return path


def _open_file(path):
    """Open a file in its default program."""
    try:
        if hasattr(os, "startfile"):
            os.startfile(path)
        else:
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(path))
    except Exception:
        pass


class Viewer:
    """The application window: the open model, the active workbench and its results."""

    def __init__(self, args, prof):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        self.vtk, self.n2v, self.n2id = vtk, numpy_to_vtk, numpy_to_vtkIdTypeArray
        self.args, self.prof = args, prof
        self.U = Units(args.units, args.display or args.units)
        self.model = None
        self.tab = "view"
        # Dimension Analysis state (as in DimViewer)
        self.sel = self.sel2 = self.datum = None
        self.p1 = self.p2 = None
        self.measure = self.caliper = self.thick = self.adv = False
        self._gap, self._adv = (None, None), (None, None)
        self._thick_note = ""
        self.by_type = False
        self.mode = "auto"
        # orientation state
        self.ores = None                 # result of orient.analyse
        self.ocur = -1                   # index of the candidate shown
        self.rel = np.eye(3)             # rotation of the part since the analysis was run
        self.step = 0
        self.flat_pick = False
        self._eval = None                # evaluation of the current orientation
        # supports and assessment state
        self.sup = None                  # support solids (dict from supports.build)
        self.sup_plate = True            # the setter blocks are joined by a base plate
        self.sup_show = True
        self._ass = None                 # (key, assessment)
        self.sens = None
        self.issue_map = True
        # display state
        self.frame = self.wire = False
        self.show_edges = self.show_axes = self.show_plate = True
        self.show_help = self.show_info = False
        self.log_full = self.note = ""
        self._info_rows, self._log_rows, self._shift = 0, (0, 19), 0.0
        self.press, self.swallow = None, False
        self._size = None
        self._bar_h = 100
        self.last_mem = 0.0
        self._job = None                 # long job running in the background (see _bg)
        self._progress = ""
        self._ticks = 0
        self._eval_err = None
        self._failed = set()             # background jobs that failed for this part (not retried)
        self.six = None                  # scores of the six axis orientations
        self.adv_log = False             # log bar: brief (False) or every detail (True)
        self.sup_only = False            # setter only under the faces that need support

        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.09, 0.10, 0.12)
        self.ren.SetBackground2(0.24, 0.26, 0.30)
        self.ren.GradientBackgroundOn()
        self.rw = vtk.vtkRenderWindow()
        self.rw.AddRenderer(self.ren)
        self.rw.SetSize(1360, 860)
        self.rw.SetWindowName(APP_LONG)
        self.iren = vtk.vtkRenderWindowInteractor()
        self.iren.SetRenderWindow(self.rw)
        style = vtk.vtkInteractorStyleTrackballCamera()
        style.AddObserver("CharEvent", lambda o, e: None)       # switch off VTK's own hot keys
        self.iren.SetInteractorStyle(style)
        self.style = style
        self.ren.GetActiveCamera().ParallelProjectionOn()

        self.mesh_actor = self.edge_actor = self.circ_actor = None
        self.scale_actors, self._scale_key = [], None
        self.hi_actors = [self._line_actor(SEL, 5.0), self._line_actor(SEL2, 5.0), self._line_actor(DATUM, 4.0)]
        self.log_poly = vtk.vtkPolyData()
        lm = vtk.vtkPolyDataMapper2D()
        lm.SetInputData(self.log_poly)
        self.log_back = vtk.vtkActor2D()
        self.log_back.SetMapper(lm)
        self.log_back.GetProperty().SetColor(0.05, 0.06, 0.08)
        self.log_back.SetVisibility(0)
        self._add(self.log_back)
        self.t_title = self._text(0.01, 0.9, top=True, size=15)
        self.t_title.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        self.t_info = self._text(0.01, 0.01)
        self.t_sel = self._text(0.01, 0.01, color=(1.0, 0.86, 0.55))
        for t, y in ((self.t_info, 10), (self.t_sel, 136)):
            t.GetPositionCoordinate().SetCoordinateSystemToDisplay()
            t.GetPositionCoordinate().SetValue(12, y)
        self.t_help = self._text(0.99, 0.90, top=True, right=True, size=13, color=(0.72, 0.76, 0.80))
        self.t_help.GetPositionCoordinate().SetCoordinateSystemToDisplay()

        # build plate, envelope, centre of mass, supports
        self.plate_actor = self._surf_actor((120, 128, 140), 0.35)
        self.env_actor = self._line_actor((120, 140, 170), 1.0)
        self.cg_actor = self._surf_actor((90, 200, 110), 1.0)
        self.cg_line = self._line_actor((90, 200, 110), 2.0)
        self.sup_actor = self._surf_actor((70, 140, 230), 0.55)
        self.tip_actor = self._line_actor((255, 80, 80), 3.0)
        self.btn_texts, self.btn_spec, self.btn = [], [], []
        self.btn_poly = vtk.vtkPolyData()
        mapper = vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(self.btn_poly)
        self.btn_back = vtk.vtkActor2D()
        self.btn_back.SetMapper(mapper)
        self._add(self.btn_back)
        self._build_toolbar()
        self.labels = [self._label(SEL), self._label(SEL2)]
        self.gap_actor = self._line_actor((255, 230, 60), 3.0)
        self.gap_label = self._label((255, 230, 60))
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOn()

        self.axes = vtk.vtkAxesActor()
        self.marker = vtk.vtkOrientationMarkerWidget()
        self.marker.SetOrientationMarker(self.axes)
        self.marker.SetInteractor(self.iren)
        self.marker.SetViewport(0.86, 0.0, 1.0, 0.18)
        self.marker.SetEnabled(1)
        self.marker.InteractiveOff()

        style.AddObserver("LeftButtonPressEvent", self.on_press)
        style.AddObserver("LeftButtonReleaseEvent", self.on_release)
        style.AddObserver("EndInteractionEvent", self.on_end)
        self.ren.AddObserver("StartEvent", lambda o, e: self._layout())
        self.iren.AddObserver("KeyPressEvent", self.on_key)
        self.iren.AddObserver("TimerEvent", self.on_timer)

    # -- small VTK builders ---------------------------------------------------
    def _add(self, prop):
        (getattr(self.ren, "AddViewProp", None) or self.ren.AddActor)(prop)

    def _remove(self, prop):
        (getattr(self.ren, "RemoveViewProp", None) or self.ren.RemoveActor)(prop)

    def _text(self, x, y, top=False, right=False, size=15, color=(0.93, 0.94, 0.95)):
        t = self.vtk.vtkTextActor()
        tp = t.GetTextProperty()
        tp.SetFontFamilyToCourier()
        tp.SetFontSize(size)
        tp.SetColor(*color)
        if top:
            tp.SetVerticalJustificationToTop()
        if right:
            tp.SetJustificationToRight()
        t.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        t.GetPositionCoordinate().SetValue(x, y)
        self._add(t)
        return t

    def _label(self, rgb):
        t = self.vtk.vtkTextActor()
        tp = t.GetTextProperty()
        tp.SetFontSize(18)
        tp.BoldOn()
        tp.SetColor(1, 1, 1)
        tp.SetBackgroundColor(rgb[0] / 400.0, rgb[1] / 400.0, rgb[2] / 400.0)
        tp.SetBackgroundOpacity(0.85)
        t.GetPositionCoordinate().SetCoordinateSystemToWorld()
        t.SetVisibility(0)
        self._add(t)
        return t

    def _idt(self):
        return np.int64 if self.vtk.vtkIdTypeArray().GetDataTypeSize() == 8 else np.int32

    def _poly(self, pts, cells):
        """Numpy points and cells (triangles or segments) to VTK geometry."""
        vtk = self.vtk
        pd = vtk.vtkPolyData()
        vp = vtk.vtkPoints()
        vp.SetData(self.n2v(np.ascontiguousarray(pts, dtype=np.float32), deep=True))
        pd.SetPoints(vp)
        cells = np.asarray(cells)
        n, k = cells.shape
        conn = np.empty((n, k + 1), self._idt())
        conn[:, 0] = k
        conn[:, 1:] = cells
        ca = vtk.vtkCellArray()
        ca.SetCells(n, self.n2id(conn.ravel(), deep=True))
        if k == 3:
            pd.SetPolys(ca)
        else:
            pd.SetLines(ca)
        return pd

    def _seg_poly(self, s0, s1):
        P = np.empty((2 * len(s0), 3))
        P[0::2], P[1::2] = s0, s1
        return self._poly(P, np.arange(2 * len(s0)).reshape(-1, 2))

    def _line_actor(self, rgb, width):
        a = self.vtk.vtkActor()
        a.SetMapper(self.vtk.vtkPolyDataMapper())
        pr = a.GetProperty()
        pr.SetColor(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        pr.SetLineWidth(width)
        pr.LightingOff()
        a.PickableOff()
        a.SetVisibility(0)
        self._add(a)
        return a

    def _surf_actor(self, rgb, opacity):
        a = self.vtk.vtkActor()
        a.SetMapper(self.vtk.vtkPolyDataMapper())
        pr = a.GetProperty()
        pr.SetColor(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        pr.SetOpacity(opacity)
        a.PickableOff()
        a.SetVisibility(0)
        self._add(a)
        return a

    # -- toolbar -------------------------------------------------------------
    def _rows(self):
        tools = list(TOOLS[self.tab])
        if self.tab == "assess":                        # material picker by group, from the process profile
            groups = []
            for mt in self.prof.materials:
                g = mt.get("group", "Metal")
                if g not in groups:
                    groups.append(g)
            for g in groups:
                tools += [("|", None), (g + ":", None)] + [(mt["name"], "mat:%d" % i) for i, mt in
                                                          enumerate(self.prof.materials) if mt.get("group", "Metal") == g]
        return [FILE_ROW + TABS, tools]

    def _build_toolbar(self):
        """Make the text of every button for the active tab. Positions are set in _layout."""
        vtk = self.vtk
        for t in self.btn_texts:
            self._remove(t)
        self.btn_texts, self.btn_spec = [], []
        for r, row in enumerate(self._rows()):
            for label, act in row:
                t = vtk.vtkTextActor()
                t.SetInput(label)
                tp = t.GetTextProperty()
                tp.SetFontFamilyToCourier()
                tp.SetFontSize(14)
                tp.BoldOn() if (act or "").startswith("tab:") else tp.BoldOff()
                dim = act is None or act == "sh:soon"
                tp.SetColor(*((0.62, 0.66, 0.70) if dim else (0.95, 0.96, 0.97)))
                tp.SetJustificationToCentered()
                tp.SetVerticalJustificationToCentered()
                self._add(t)
                self.btn_texts.append(t)
                w = 9 * len(label) + (18 if act else 6)
                self.btn_spec.append((r, w, act, t))
        n = sum(1 for b in self.btn_spec if b[2])
        conn = np.empty((n, 5), self._idt())
        conn[:, 0] = 4
        conn[:, 1:] = np.arange(4 * n).reshape(n, 4)
        ca = vtk.vtkCellArray()
        ca.SetCells(n, self.n2id(conn.ravel(), deep=True))
        self.btn_poly.SetPolys(ca)
        self._size = None
        self._layout()
        self._paint_buttons()

    def _layout(self):
        """Place the buttons left to right from the top left corner, wrapping to a new line
        when a row is wider than the window."""
        W, H = self.rw.GetSize()[:2]
        if (W, H) == self._size or W < 2 or H < 2:
            return
        self._size = (W, H)
        self.btn, quads = [], []
        x, y, row = 10, H - 8, 0
        for r, w, act, t in self.btn_spec:
            if r != row:
                x, y, row = 10, y - (36 if r == 1 else 32), r
            elif x + w > W - 10 and x > 10:
                x, y = 10, y - 30
            y0 = y - 26
            t.SetDisplayPosition(int(x + w // 2), int(y0 + 13))
            if act:
                self.btn.append((x, y0, x + w, y, act))
                quads += [(x, y0, 0), (x + w, y0, 0), (x + w, y, 0), (x, y, 0)]
            x += w + 5
        vp = self.vtk.vtkPoints()
        vp.SetData(self.n2v(np.array(quads, np.float32), deep=True))
        self.btn_poly.SetPoints(vp)
        self._bar_h = H - (y - 26)
        self.t_title.GetPositionCoordinate().SetValue(12, H - self._bar_h - 8)
        self.t_help.GetPositionCoordinate().SetValue(W - 12, H - self._bar_h - 8)

    def _button_on(self, act):
        if act.startswith("tab:"):
            return self.tab == act[4:]
        if act.startswith("sel:"):
            return self.mode == act[4:]
        if act.startswith("mat:"):
            mats = self.prof.materials
            i = int(act[4:])
            return i < len(mats) and mats[i]["name"] == self.prof.selected()["name"]
        return {"u": self.U.display == "in", "w": self.wire, "c": self.by_type, "b": self.show_axes,
                "e": self.show_edges, "h": self.show_help, "i": self.show_info, "t": self.measure,
                "k": self.caliper, "x": self.thick, "d": self.datum is not None, "a": self.adv, "f": self.frame,
                "p": self.show_plate, "or:flat": self.flat_pick, "su:plate": self.sup_plate,
                "su:show": self.sup_show and self.sup is not None,
                "su:only": self.sup_only, "advlog": self.adv_log,
                "v:units": bool(self.model is not None and self.model.units == "in"), "as:map": self.issue_map,
                "as:sens": self.sens is not None}.get(act, False)

    def _paint_buttons(self):
        cols = []
        for b in self.btn:
            act = b[4]
            if self._button_on(act):
                cols.append((214, 120, 40) if act.startswith("tab:") else (64, 132, 190))
            elif act.startswith("tab:"):
                cols.append((44, 50, 60))
            elif act.startswith("mat:") and int(act[4:]) < len(self.prof.materials) \
                    and self.prof.materials[int(act[4:])].get("status") == "released":
                cols.append((46, 120, 70))                  # released material: highlighted green
            elif act == "sh:soon":
                cols.append((48, 50, 55))
            else:
                cols.append((62, 66, 76))
        arr = self.n2v(np.array(cols, np.uint8).reshape(-1, 3), deep=True, array_type=self.vtk.VTK_UNSIGNED_CHAR)
        arr.SetName("colors")
        self.btn_poly.GetCellData().SetScalars(arr)

    def _button_at(self, pos):
        for x0, y0, x1, y1, act in self.btn:
            if x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1:
                return act
        return None

    # -- loading and showing the model ---------------------------------------
    def load(self, path):
        """Open a model file: first a quick look at its size with a heads-up for big files,
        then the loading itself in the background so the window stays live."""
        from readers import file_stats
        try:
            st = file_stats(path)
        except OSError as exc:
            self.note = "Could not open %s: %s" % (path, exc)
            self.update()
            return False
        mb = st["bytes"] / 1e6
        if st.get("tris") is not None:
            lo_s, hi_s = st["load_s"]
            head = ("%s: %.1f MB, %s%s triangles. Expect about %.0f to %.0f s to load and %.0f MB of memory "
                    "(up to %.0f MB during orientation analysis and assessment)."
                    % (os.path.basename(path), mb, "" if st["exact"] else "about ", format(st["tris"], ","),
                       lo_s, hi_s, st["load_mb"], st["peak_mb"]))
            big = st["tris"] > 500000 or st["peak_mb"] > self.args.mem_warn
        else:
            head = "%s: %.1f MB. The triangle count is known once it is read." % (os.path.basename(path), mb)
            big = mb > 50
        if big:
            ok = ask_yes("Large file", head + "\n\nThis is a heavy file: loading and the analyses will take "
                         "a while and use a lot of memory. Open it?")
            if ok is False:
                self.note = "Not opened: " + head
                self.update()
                return False
        self.load_note = ("HEADS-UP (large file): " if big else "") + head

        def work():
            from model import Model
            from orient import geo
            from readers import load_mesh
            m = Model.__new__(Model)                     # the steps of Model(), one by one, so the
            m.path, t0 = path, time.time()               # status line can say which one is running
            stages = [("reading the file", lambda: setattr(m, "_mesh", load_mesh(path))),
                      ("cleaning the mesh", lambda: (setattr(m, "V", m._mesh[0]), setattr(m, "F", m._mesh[1]),
                                                     setattr(m, "units", m._mesh[2]), m._prep())),
                      ("finding surfaces", lambda: m._segment(self.args.angle)),
                      ("finding edges", m._build_chains),
                      ("finding the footprint and centre of mass", lambda: geo(m))]
            times = []
            for name, step in stages:
                self._progress = name
                t = time.time()
                step()
                times.append("%s %.1f s" % (name, time.time() - t))
            del m._mesh
            m.units_from_file = m.units is not None
            m.load_seconds = time.time() - t0
            print("Load times: " + ", ".join(times))
            m.load_times = times
            return m

        def done(model):
            self.model = model
            if not model.units_from_file and self.args.units == "in":
                model.units = "in"                       # --units in: the STL is in inches
            self.U.model = model.units or "mm"
            self.ores, self.ocur, self.rel = None, -1, np.eye(3)
            self.sens, self.six = None, None
            self._changed()
            self.rw.SetWindowName("%s - %s" % (APP_LONG, os.path.basename(path)))
            self.set_view("7")
            self.note = "Loaded %s in %.1f s: %s triangles, %d surfaces." % (
                os.path.basename(path), model.load_seconds, format(len(model.F), ","), len(model.regs))
            warn = []
            size = float((model.hi - model.lo).max())
            if not model.units_from_file and size < 8.0:
                warn.append("The part is only %.2f mm across. If the STL was saved in inches, click 'STL in inches' "
                            "on the View tab." % size)
            if model.open_edges:
                warn.append("The mesh is not closed (%d open edges): wall thickness and volume may be wrong. "
                            "Export it again as a closed solid if results look odd." % model.open_edges)
            if warn:
                self.note += "  HEADS-UP: " + " ".join(warn)
        return self._bg("Loading " + os.path.basename(path), work, done, head=self.load_note)

    # -- background jobs ------------------------------------------------------
    def _bg(self, label, work, done, head=""):
        """Run work() in a background thread; done(result) runs in the window when it ends.
        Only one job at a time. Returns False if another job is still running."""
        import threading
        if self._job is not None:
            self.note = "Still busy: %s. Please wait." % self._job["label"]
            return False
        job = dict(label=label, done=done, t0=time.time(), head=head, res=None, err=None)

        def run():
            try:
                job["res"] = work()
            except Exception as exc:                     # reported in the window, never lost
                import traceback
                traceback.print_exc()
                job["err"] = exc
        self._progress = ""
        job["thread"] = threading.Thread(target=run, daemon=True)
        self._job = job
        job["thread"].start()
        self._show_busy()
        return True

    def _show_busy(self):
        """Status line while a job runs: what, how long so far, and the heads-up."""
        j = self._job
        lines = ["WORKING: %s ... %.0f s%s" % (j["label"], time.time() - j["t0"],
                                               ("   (" + self._progress + ")") if self._progress else "")]
        if j["head"]:
            lines.append(j["head"])
        lines.append("The window stays responsive while this runs (turning the view is slower until it ends).")
        self._show_log([lines])
        self._log_strip()
        self._make_room()
        self.rw.Render()

    def _job_check(self):
        """Called by the timer: finish the job when its thread is done."""
        j = self._job
        if j is None:
            return
        # Wait a moment for the job with the interpreter lock released. The VTK event loop can
        # hold that lock between callbacks, which would starve the worker thread; waiting
        # here hands it over. Window events are handled between these short waits.
        j["thread"].join(0.2)
        if j["thread"].is_alive():
            self._show_busy()
            return
        self._job = None
        if j["err"] is not None:
            self._failed.add(j["label"])
            self.note = "%s failed: %s" % (j["label"], j["err"])
            if j["label"].startswith("Checking the orientation"):
                self._eval_err = str(j["err"])
        else:
            try:
                j["done"](j["res"])
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.note = "%s failed: %s" % (j["label"], exc)
        self.update()

    def _changed(self):
        """The part moved or was loaded: rebuild what is drawn and drop results tied to its position."""
        m, vtk = self.model, self.vtk
        for a in (self.mesh_actor, self.edge_actor, self.circ_actor):
            if a is not None:
                self._remove(a)
        self.poly = self._poly(m.V, m.F)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(self.poly)
        self.mesh_actor = vtk.vtkActor()
        self.mesh_actor.SetMapper(mapper)
        pr = self.mesh_actor.GetProperty()
        pr.SetInterpolationToFlat()
        pr.SetAmbient(0.25)
        pr.SetDiffuse(0.75)
        pr.SetSpecular(0.08)
        if self.wire:
            pr.SetRepresentationToWireframe()
        self._add(self.mesh_actor)
        self.picker.InitializePickList()
        self.picker.AddPickList(self.mesh_actor)
        self.edge_actor = self._line_actor((35, 38, 45), 1.5)
        if len(m.feat):
            ev = m.ev[m.feat]
            self.edge_actor.GetMapper().SetInputData(self._seg_poly(m.V[ev[:, 0]], m.V[ev[:, 1]]))
        self.circ_actor = None
        self._scale_key = None
        self.sel = self.sel2 = self.datum = None
        self._gap, self._adv = (None, None), (None, None)
        self._eval, self._ass, self.sup = None, None, None
        self._eval_err = None
        self._failed = set()
        self._build_plate()

    def _build_plate(self):
        """Build plate (machine X x Y) under the part, the build height limit as a wire box,
        and the centre of mass with a drop line."""
        m = self.model
        from orient import mm_per_unit, geo
        k = mm_per_unit(m)
        mach = self.prof.machine
        sx, sy, sz = self.prof.scale()
        X, Y, Zh = mach["build_x_mm"] / k / sx, mach["build_y_mm"] / k / sy, mach["build_z_mm"] / k / sz
        c = (m.lo + m.hi) / 2.0
        z0 = float(m.lo[2])
        x0, y0 = c[0] - X / 2, c[1] - Y / 2
        P = np.array([[x0, y0, z0], [x0 + X, y0, z0], [x0 + X, y0 + Y, z0], [x0, y0 + Y, z0]])
        self.plate_actor.GetMapper().SetInputData(self._poly(P, np.array([[0, 1, 2], [0, 2, 3]])))
        top = P + [0, 0, Zh]
        s0 = np.vstack([P, top, P])
        s1 = np.vstack([np.roll(P, -1, 0), np.roll(top, -1, 0), top])
        self.env_actor.GetMapper().SetInputData(self._seg_poly(s0, s1))
        g = geo(m)
        sph = self.vtk.vtkSphereSource()
        sph.SetCenter(*g.cg)
        sph.SetRadius(0.018 * m.diag)
        sph.SetThetaResolution(18)
        sph.SetPhiResolution(12)
        sph.Update()
        self.cg_actor.GetMapper().SetInputData(sph.GetOutput())
        self.cg_line.GetMapper().SetInputData(self._seg_poly(g.cg[None], np.array([[g.cg[0], g.cg[1], z0]])))

    def _rotate(self, D, note="", rel=None):
        """Turn the part by rotation D about its middle and set it back on the plate. The
        work runs in the background; rel (if given) is the new rotation since the analysis."""
        m = self.model
        if m is None:
            return

        def work():
            from orient import geo
            c = (m.lo + m.hi) / 2.0
            m.transform(D, c - D @ c)
            m.transform(np.eye(3), np.array([0.0, 0.0, -m.lo[2]]))     # lowest point on the plate (z = 0)
            geo(m)

        def done(_):
            self.rel = D @ self.rel if rel is None else rel
            self._changed()
            self.note = note
            self.fit()
        self._bg("Turning the part", work, done)

    def _build_scale(self):
        """Box around the part with size ticks on X, Y and Z (as in DimViewer)."""
        vtk, m, U = self.vtk, self.model, self.U
        for a in self.scale_actors:
            self._remove(a)
        self.scale_actors = []
        self._scale_key = (U.model, U.display)
        lo, size = m.lo, m.hi - m.lo
        f = 1.0 if U.display == U.model else ((1.0 / 25.4) if U.display == "in" else 25.4)
        step = _nice(max(float(size.max()) * f, 1e-12) / 5.0) / f
        tick = 0.012 * m.diag
        s0, s1 = [], []
        corners = [np.array([i, j, kk], float) for i in (0, 1) for j in (0, 1) for kk in (0, 1)]
        for a in corners:
            for ax in range(3):
                if a[ax] == 0:
                    b = a.copy()
                    b[ax] = 1
                    s0.append(lo + a * size)
                    s1.append(lo + b * size)
        outward = (np.array([0, -1.0, 0]), np.array([-1.0, 0, 0]), np.array([-0.7071, -0.7071, 0]))
        dec = 3 if U.display == "mm" else 4
        for ax in range(3):
            vals = [v for v in np.arange(0.0, size[ax], step) if size[ax] - v > 0.45 * step] or [0.0]
            vals.append(float(size[ax]))
            for j, v in enumerate(vals):
                p = lo.copy()
                p[ax] += v
                s0.append(p)
                s1.append(p + outward[ax] * tick)
                if j == len(vals) - 1:
                    txt = "%s %.*f %s" % ("XYZ"[ax], dec, v * f, U.display)
                elif v == 0.0 and (ax > 0 or size[ax] < 0.6 * step):
                    continue
                else:
                    txt = "%g" % round(v * f, 6)
                t = vtk.vtkTextActor()
                t.SetInput(txt)
                tp = t.GetTextProperty()
                tp.SetFontFamilyToCourier()
                tp.SetFontSize(13)
                tp.SetColor(0.80, 0.84, 0.88)
                tp.SetJustificationToCentered()
                tp.SetVerticalJustificationToCentered()
                t.GetPositionCoordinate().SetCoordinateSystemToWorld()
                q = p + outward[ax] * tick * 3.5
                t.GetPositionCoordinate().SetValue(float(q[0]), float(q[1]), float(q[2]))
                self._add(t)
                self.scale_actors.append(t)
        box = self._line_actor((150, 158, 168), 1.0)
        box.GetMapper().SetInputData(self._seg_poly(np.array(s0), np.array(s1)))
        self.scale_actors.append(box)

    # -- results for the workbenches ------------------------------------------
    def _wait(self, msg):
        self.t_sel.SetInput(msg)
        self.rw.Render()

    def _profile_check(self):
        """Pick up edits to the profile file."""
        if self.prof.reload():
            self._eval, self._ass, self.sup = None, None, None
            self.ores, self.sens, self.six = None, None, None
            self._failed = set()
            self._eval_err = None
            if self.model is not None:
                self._build_plate()
            self._build_toolbar()
            self.note = self.prof.error or "Settings reloaded from %s" % os.path.basename(self.prof.path)

    def evaluation(self):
        """Orientation measures for the part as it lies now, or None while they are worked
        out in the background (the window redraws when they are ready)."""
        if self._eval is None and self.model is not None and self._eval_err is None and self._job is None:
            from orient import evaluate
            m, prof = self.model, self.prof

            def done(e):
                self._eval = e
            self._bg("Checking the orientation", lambda: evaluate(m, prof), done)
        return self._eval

    def assessment(self):
        """Printability assessment, or None while it runs in the background."""
        if self._ass is None and self.model is not None and self._job is None \
                and "Assessing the part" not in self._failed:
            e = self.evaluation()
            if e is None:
                return None
            from assess import assess, six_orientations
            m, prof, six = self.model, self.prof, self.six

            def work():
                s6 = six
                if s6 is None:
                    self._progress = "scoring the six orientations"
                    s6 = six_orientations(m, prof)
                else:                                    # directions in the part's current position
                    P = getattr(m, "placement", np.eye(3))
                    s6 = [dict(r, u=P @ np.array(r["d"], float)) for r in s6]
                self._progress = "checking walls, holes, gaps, corners and overhangs"
                return assess(m, prof, e, six=s6)

            def done(a):
                self._ass = a
            self._bg("Assessing the part", work, done)
        return self._ass

    def _show_candidate(self, i):
        """Turn the part to candidate i of the orientation analysis."""
        if not self.ores:
            return
        n = len(self.ores["ranked"])
        self.ocur = i % n
        e = self.ores["ranked"][self.ocur]
        D = e["R"] @ self.rel.T
        self._rotate(D, "Showing candidate #%d of %d: %s, score %.0f" % (self.ocur + 1, n, e["name"], e["total"]),
                     rel=e["R"].copy())

    # -- colouring -----------------------------------------------------------
    def _recolor(self):
        m = self.model
        col = np.empty((len(m.F), 3), np.uint8)
        col[:] = BASE
        self._thick_note = ""
        if self.tab in ("orient", "support") and self._eval is not None:
            e = self._eval
            col[e["q"]["masks"]["over"]] = OVER
            col[e["q"]["masks"]["contact"]] = CONTACT
            for p in e["q"]["patches"]:
                if p["needs"]:
                    col[p["tris"]] = NEED
        elif self.tab == "assess" and self.issue_map and self._ass is not None:
            for st, rgb in (("WARN", WARNC), ("FAIL", FAILC)):
                for r in self._ass["rules"]:
                    if r["status"] == st and r["tris"] is not None and len(r["tris"]):
                        col[np.asarray(r["tris"], np.int64)] = rgb
        elif self.tab == "dim":
            if self.thick:
                col[:] = self._thickness_colours()
            elif (self.by_type or self.mode == "faces") and not m.lazy:
                lut = np.array([TYPECOL[m.sfit(i)["kind"]] for i in range(len(m.regs))], np.uint8)
                col[:] = lut[m.labels]
            for s, rgb in ((self.datum, DATUM), (self.sel2, SEL2), (self.sel, SEL)):
                if s and s[0] == "surf":
                    col[m.regs[s[1]]] = rgb
        arr = self.n2v(col, deep=True, array_type=self.vtk.VTK_UNSIGNED_CHAR)
        arr.SetName("colors")
        self.poly.GetCellData().SetScalars(arr)

    def _thickness_colours(self):
        from measure import thickness_map
        m, U = self.model, self.U
        t, measured = thickness_map(m)
        good = np.isfinite(t)
        col = np.empty((len(t), 3), np.uint8)
        col[:] = BASE
        if not good.any():
            self._thick_note = "Wall thickness: nothing to measure (open or flat mesh)"
            return col
        lo, hi = float(t[good].min()), float(np.percentile(t[good], 95))
        f = np.clip((t[good] - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        stops = np.array([(215, 48, 39), (253, 174, 97), (255, 255, 160), (116, 196, 118), (49, 104, 189)], float)
        x = f * (len(stops) - 1)
        i = np.minimum(x.astype(np.int64), len(stops) - 2)
        col[good] = (stops[i] + (stops[i + 1] - stops[i]) * (x - i)[:, None]).astype(np.uint8)
        self._thick_note = ("Wall thickness map: red %s (thinnest), yellow %s, blue %s and above"
                            % (U.one(lo), U.one((lo + hi) / 2.0), U.L(hi)))
        return col

    # -- redraw --------------------------------------------------------------
    def update(self):
        """Redraw everything for the current tab, selection, units and switches."""
        m, U = self.model, self.U
        if self._job is not None:                        # a long job owns the model: only redraw the status
            self._paint_buttons()
            self.t_help.SetInput(HELP if self.show_help else "")
            self._show_busy()
            return
        self._profile_check()
        if m is None:
            self.t_title.SetInput("%s\nNo file loaded. Click Open (or press O) to open an STL, 3MF, AMF or STEP file."
                                  % APP_LONG)
            self.t_info.SetInput("")
            self.t_help.SetInput(HELP if self.show_help else "")
            self._show_log([[self.note]] if self.note else [])
            self._paint_buttons()
            self.rw.Render()
            return
        self._recolor()
        self._paint_buttons()
        dim = self.tab == "dim"
        all_edges = dim and self.mode == "edges"
        frame = self.frame and len(m.feat) > 0
        pr = self.edge_actor.GetProperty()
        pr.SetColor(*((0.25, 0.90, 1.0) if all_edges else (0.92, 0.94, 0.97) if frame else (0.14, 0.15, 0.18)))
        pr.SetLineWidth(3.0 if all_edges else 2.0 if frame else 1.5)
        self.edge_actor.SetVisibility(1 if (len(m.feat) and (self.show_edges or all_edges or frame)) else 0)
        self.mesh_actor.GetProperty().SetOpacity(0.07 if frame else 1.0)
        if dim and self.mode == "circles" and self.circ_actor is None:
            self.circ_actor = self._line_actor((255, 225, 60), 4.0)
            cc = m.circle_chains()
            if cc:
                s0, s1 = zip(*(m.segs(c) for c in cc))
                self.circ_actor.GetMapper().SetInputData(self._seg_poly(np.concatenate(s0), np.concatenate(s1)))
        if self.circ_actor is not None:
            self.circ_actor.SetVisibility(1 if (dim and self.mode == "circles" and m.circle_chains()) else 0)
        if self._scale_key != (U.model, U.display):
            self._build_scale()
        for a in self.scale_actors:
            a.SetVisibility(1 if self.show_axes else 0)
        build_view = self.tab in ("orient", "support", "assess", "shrink")
        self.plate_actor.SetVisibility(1 if (self.show_plate and build_view) else 0)
        self.env_actor.SetVisibility(1 if (self.show_plate and build_view) else 0)
        if self.tab in ("orient", "support", "assess"):
            self.evaluation()                            # starts the check in the background if needed
            if self._job is not None:
                self._paint_buttons()
                self._show_busy()
                return
        show_cg = self.tab in ("orient", "support") and self._eval is not None
        if show_cg:
            e = self._eval
            ok = e["q"]["tip_deg"] >= self.prof.rules["tip_angle_deg"]
            rgb = (0.35, 0.80, 0.43) if ok else (0.95, 0.30, 0.30)
            self.cg_actor.GetProperty().SetColor(*rgb)
            self.cg_line.GetProperty().SetColor(*rgb)
        self.cg_actor.SetVisibility(1 if show_cg else 0)
        self.cg_line.SetVisibility(1 if show_cg else 0)
        self.sup_actor.SetVisibility(1 if (self.tab == "support" and self.sup_show and self.sup is not None
                                           and len(self.sup["F"])) else 0)

        sections = []
        if dim:
            sections = self._dim_sections()
        else:
            for a in self.hi_actors + self.labels + [self.gap_actor, self.gap_label]:
                a.SetVisibility(0)
            if self.tab == "orient":
                sections = self._orient_sections()
            elif self.tab == "support":
                sections = self._support_sections()
            elif self.tab == "assess":
                sections = self._assess_sections()
            elif self.tab == "view":
                sections = self._view_sections()
            elif self.tab == "shrink":
                from shrink import status
                sections = [status(self.prof)]
        self._show_log(sections)
        self.t_help.SetInput(HELP if self.show_help else "")
        self._info()
        self._make_room()
        self.rw.Render()

    def _view_sections(self):
        m, U = self.model, self.U
        out = [["PART  %s" % os.path.basename(m.path)] + ["  " + ln for ln in m.summary(U)]]
        if self.adv_log:
            out[0].append("  %s triangles, %d surfaces, %d edges" % (format(len(m.F), ","), len(m.regs), len(m.chains)))
            if getattr(self, "load_note", ""):
                out.append(["FILE", "  " + self.load_note] + ["  Load times: " + ", ".join(getattr(m, "load_times", []))])
        return out

    # orientation ------------------------------------------------------------
    def _up_in_file(self):
        """Build-up direction (+Z now) expressed in the coordinates of the file as loaded."""
        P = getattr(self.model, "placement", np.eye(3))
        return P.T @ np.array([0.0, 0.0, 1.0])

    def _current_name(self):
        u = self._up_in_file()
        for nm, d in SIX:
            if float(np.dot(u, d)) > 0.9998:
                return nm
        return "custom"

    def _six(self):
        """Scores for the six axis orientations (worked out once per part, in the background)."""
        if self.six is None and self.model is not None and self._job is None and self._eval is not None \
                and "Scoring the six axis orientations" not in self._failed:
            from orient import evaluate, geo, placement
            m, prof = self.model, self.prof
            P = getattr(m, "placement", np.eye(3))

            def work():
                g, out = geo(m), []
                for nm, d in SIX:
                    self._progress = nm
                    R = placement(g, P @ np.array(d, float))
                    e = evaluate(m, prof, R)
                    out.append(dict(name=nm, d=d, u=P @ np.array(d, float), total=e["total"], q=e["q"]))
                return out

            def done(res):
                self.six = res
            self._bg("Scoring the six axis orientations", work, done)
        return self.six

    def _orient_sections(self):
        from orient import describe, geo, table, mm_per_unit
        m, U = self.model, self.U
        e = self._eval
        if e is None:
            return [["Orientation check could not run: %s" % self._eval_err if self._eval_err else "Checking..."]]
        q, k = e["q"], mm_per_unit(m)
        name = self._current_name()
        stab = "stable" if q["tip_deg"] >= self.prof.rules["tip_angle_deg"] else "may tip"
        head = ["ORIENTATION  %s   score %.0f / 100%s" % (name, e["total"], "" if q["fits"] else "   DOES NOT FIT"),
                "  Sinter support: %d area(s), %s  |  longest overhang %s  |  height %s  |  %s"
                % (q["support_patches"], U.A(q["support_area"]),
                   U.one(max(q["worst_cantilever"], q["worst_bridge"])), U.one(q["height"]), stab),
                "  Red = needs support, orange = leans but short enough, green = on the setter."]
        if self.flat_pick:
            head.insert(0, "LAY FLAT: click the face that should rest on the setter")
        out = [head]
        six = self._six()
        if six:
            best = max(six, key=lambda r: (r["q"]["fits"], r["total"]))
            rows = ["SIX ORIENTATIONS  (click a button above to turn the part)",
                    "  build     score   support areas   share   height     stability"]
            for r in six:
                rq = r["q"]
                rows.append("  %-7s %6.0f   %8d       %5.1f%%  %10s   %s%s%s"
                            % (r["name"], r["total"], rq["support_patches"], 100 * rq["support_area"] / rq["area"],
                               U.one(rq["height"]), "stable" if rq["tip_deg"] >= self.prof.rules["tip_angle_deg"] else "may tip",
                               "" if rq["fits"] else "  NO FIT", "   <- now" if r["name"] == name else ""))
            rows.append("  Best of the six: %s (%.0f). Best orientation also tries tilted directions." % (best["name"], best["total"]))
            out.append(rows)
        if self.ores and self.ocur >= 0:
            e1 = self.ores["ranked"][self.ocur]
            out.append(["BEST ORIENTATION  %s, score %.0f%s" % (e1["name"], e1["total"],
                        "" if e1.get("square") else " (tilted: not square to the machine axes)")])
        if self.adv_log:
            g = geo(m)
            out.append(["DETAIL (current)"] + ["  " + ln for ln in describe(e, self.prof, g, U)[1:]])
            if self.ores:
                out.append(table(self.ores, self.prof, g, U))
        return out

    def _support_sections(self):
        from supports import describe
        from orient import mm_per_unit
        m, U = self.model, self.U
        e = self._eval
        if e is None:
            return [["Support check could not run: %s" % self._eval_err if self._eval_err else "Checking..."]]
        q = e["q"]
        s = self.prof.supports
        out = [["SINTER SUPPORT  %d area(s) need support: %s (%.1f%% of surface)"
                % (q["support_patches"], U.A(q["support_area"]), 100 * q["support_area"] / q["area"]),
                "  Longest cantilever %s, longest bridge %s (limits %.1f and %.0f mm)"
                % (U.one(q["worst_cantilever"]), U.one(q["worst_bridge"]),
                   self.prof.rules["sinter_overhang_mm"], self.prof.rules["sinter_bridge_mm"])]]
        if self.sup is not None:
            out.append(["SETTER  %d block(s), %s, gap %.2f mm to the part, grid %.2f mm%s"
                        % (self.sup["bodies"], U.Vol(self.sup["volume"]), s["gap_mm"], self.sup["cell"] * mm_per_unit(m),
                           ", with base plate" if self.sup["plate"] else ""),
                        "  Export STL writes the setter as its own part, next to the part as placed."])
        else:
            out.append(["Generate setter: a solid block under the part (a cradle), %.2f mm below it for the"
                        % s["gap_mm"], "  ceramic coating. Only red areas limits it to the faces that need support."])
        if self.adv_log:
            out.append(describe(q["patches"], U, mm_per_unit(m), self.prof))
        return out

    def _assess_sections(self):
        from assess import brief, report
        a = self.assessment()
        if a is None:
            if "Assessing the part" in self._failed:
                return [["The assessment could not run on this part (see the message above). "
                         "Click Assess to try again."]]
            return [["Assessing..."]]
        lines = report(self.model, self.prof, a, self.U, self.sens) if self.adv_log else brief(self.model, self.prof, a, self.U)
        out, part = [], []
        for ln in lines:
            if ln:
                part.append(ln)
            elif part:
                out.append(part)
                part = []
        if part:
            out.append(part)
        if self.sens and not self.adv_log:
            rows = ["IF TURNED", "  printability  orientation   build direction"]
            for e, s in self.sens[:6]:
                rows.append("  %8.0f%s %10.0f      %s" % (s["score"], "" if s["printable"] else " NO", e["total"], e["name"]))
            out.append(rows)
        if self.issue_map:
            out.append(["Issue map: red = FAIL, orange = WARN. Advanced log: every rule and its numbers."])
        return out

    def _dim_sections(self):
        """Selection, measure and part info text: the DimViewer behaviour."""
        m, U = self.model, self.U
        for actor, s in zip(self.hi_actors, (self.sel, self.sel2, self.datum)):
            if s and s[0] == "edge":
                actor.GetMapper().SetInputData(self._seg_poly(*m.segs(s[1])))
                actor.SetVisibility(1)
            else:
                actor.SetVisibility(0)
        sections = []
        for tag, s, p, lab in (("1", self.sel, self.p1, self.labels[0]), ("2", self.sel2, self.p2, self.labels[1])):
            if not s:
                lab.SetVisibility(0)
                continue
            title, lines, short = m.describe(s, U)
            if self.sel2 and "Y14.5 controls that apply:" in lines:
                lines = lines[:lines.index("Y14.5 controls that apply:")]
            if s[0] == "pt":
                p = m.V[s[1]]
            sections.append(["[%s] %s" % (tag, title)] + ["  " + ln for ln in lines])
            lab.SetInput(" %s " % short)
            lab.GetPositionCoordinate().SetValue(float(p[0]), float(p[1]), float(p[2]))
            lab.SetVisibility(1)
        if self.sel and self.sel2 and self.sel != self.sel2:
            from measure import headline, symmetry
            if self._gap[0] != (self.sel, self.sel2):
                self._gap = ((self.sel, self.sel2), m.closest(self.sel, self.sel2))
            dist, pa, pb = self._gap[1]
            head = headline(m, self.sel, self.sel2, U, self._gap[1])
            res = ["RESULT  [1] to [2]"] + ["  %-18s %s" % (k + ":", val) for k, val in head]
            ax, outside, inside, p_lo, p_hi = m.caliper(self.sel, self.sel2)
            res.append("  %-18s %s outside along %s%s" % ("Caliper:", U.L(outside), "XYZ"[ax],
                                                        "" if inside is None else ", %s inside" % U.L(inside)))
            sections.insert(0, res)
            more = [ln for ln in m.relate(self.sel, self.sel2, U)
                    if not ln.startswith(("Angle between", "Normal distance, centre of [2]", "Feature centre to plane"))]
            if self.datum and self.datum not in (self.sel, self.sel2):
                more += symmetry(m, self.datum, self.sel, self.sel2, U)
            if more:
                sections.insert(1, ["MORE ON THIS PAIR"] + ["  " + ln for ln in more])
            if self.caliper:
                end = p_lo.copy()
                end[ax] = p_hi[ax]
                self.gap_actor.GetMapper().SetInputData(self._seg_poly(np.array([p_lo, end]), np.array([end, p_hi])))
                mid, dist = (p_lo + end) / 2.0, outside
            else:
                self.gap_actor.GetMapper().SetInputData(self._seg_poly(pa[None, :], pb[None, :]))
                mid = (pa + pb) / 2.0
            self.gap_actor.SetVisibility(1)
            angle = head[0][1].split(DEG)[0] + DEG if DEG in head[0][1] else ""
            self.gap_label.SetInput(" %s%s " % (U.one(dist), "   angle " + angle if angle else ""))
            self.gap_label.GetPositionCoordinate().SetValue(float(mid[0]), float(mid[1]), float(mid[2]))
            self.gap_label.SetVisibility(1)
        else:
            self.gap_actor.SetVisibility(0)
            self.gap_label.SetVisibility(0)
            if self.measure:
                sections.append(["Measure: click the %s feature" % ("second" if self.sel else "first")])
        if self._thick_note:
            sections.append(self._thick_note.split("\n"))
        if self.datum:
            d = ["Datum A = %s" % m.name(self.datum)]
            if self.sel and self.sel != self.datum:
                d += ["  " + ln for ln in m.relate(self.datum, self.sel, U)]
            sections.append(d)
        if self.adv:
            sections, part = [], []
            for ln in self._part_info():
                if ln:
                    part.append(ln)
                elif part:
                    sections.append(part)
                    part = []
            if part:
                sections.append(part)
        if not sections:
            sections = [["Click an edge or a face to measure it. Measure (T) for two features."]]
        return sections

    def _part_info(self):
        key = (id(self.model), self.U.model, self.U.display, self.model.lo.tobytes())
        if self._adv[0] != key:
            from dfam import part_info
            r = self.prof.rules
            try:
                lines = part_info(self.model, self.U, r["fragile_wall_mm"], r["min_hole_mm"],
                                  90.0 - r["sinter_face_from_vertical_deg"])
            except Exception as exc:
                lines = ["Part info could not be worked out: %s" % exc]
            self._adv = (key, lines)
        return self._adv[1]

    # -- log bar (as in DimViewer) ---------------------------------------------
    def _show_log(self, sections):
        import textwrap
        sections = [list(b) for b in sections if b]
        self.log_full = "\n\n".join("\n".join(b) for b in sections)
        if self.note:
            sections.insert(0, [self.note])
        W, H = (self._size or (1360, 860))
        size = 13
        pitch, charw = size + 4, 0.6 * size
        usable = int((0.85 * W - 24) / charw)
        ncol = max(1, min(len(sections), 3 if usable >= 180 else 2 if usable >= 100 else 1))
        wrap = max(30, min(100, usable // ncol - 3))
        blocks = []
        for b in sections:
            out = []
            for ln in b:
                pad = " " * (len(ln) - len(ln.lstrip()) + 4)
                out += textwrap.wrap(ln, wrap, subsequent_indent=pad) or [""]
            blocks.append(out)
        total = sum(len(b) for b in blocks) + len(blocks) - 1
        target = max(-(-total // ncol), max([len(b) for b in blocks] + [0]))
        cols = [[]]
        for b in blocks:
            if cols[-1] and len(cols[-1]) + 1 + len(b) > target and len(cols) < ncol:
                cols.append([])
            cols[-1] += ([""] if cols[-1] else []) + b
        rows = max(len(c) for c in cols) if blocks else 0
        most = max(3, int(0.45 * H) // pitch)
        if rows > most:
            cols = [c[:most - 1] + ["... more: use Copy log or Save log"] if len(c) > most else c for c in cols]
            rows = most
        widths = [max([len(ln) for ln in c] + [0]) + 3 for c in cols]
        shown = ["".join((c[r] if r < len(c) else "").ljust(w) for c, w in zip(cols, widths)).rstrip()
                 for r in range(rows)]
        self.t_sel.GetTextProperty().SetFontSize(size)
        self.t_sel.SetInput("\n".join(shown))
        self._log_rows = (len(shown), pitch)

    def _log_strip(self):
        n, pitch = self._log_rows
        rows_px = n * pitch + 19 * self._info_rows
        if rows_px == 0:
            self.log_back.SetVisibility(0)
            return
        W = (self._size or (1360, 860))[0]
        top = rows_px + 24
        vp = self.vtk.vtkPoints()
        vp.SetData(self.n2v(np.array([(0, 0, 0), (W, 0, 0), (W, top, 0), (0, top, 0)], np.float32), deep=True))
        self.log_poly.SetPoints(vp)
        if self.log_poly.GetNumberOfCells() != 1:
            ca = self.vtk.vtkCellArray()
            ca.SetCells(1, self.n2id(np.array([4, 0, 1, 2, 3], self._idt()), deep=True))
            self.log_poly.SetPolys(ca)
        self.log_poly.Modified()
        self.log_back.SetVisibility(1)

    def _make_room(self):
        """Keep the part centred in the space between the toolbar and the log bar."""
        n, pitch = self._log_rows
        H = (self._size or (1360, 860))[1]
        px = n * pitch + 19 * self._info_rows
        low = (px + 24) / float(H) if px else 0.0
        high = self._bar_h / float(H)
        f = min(0.6, low + high)
        shift = (low - high)
        key = (round(f, 4), round(shift, 4))
        if key == getattr(self, "_room", None):
            return
        cam = self.ren.GetActiveCamera()
        cam.SetParallelScale(cam.GetParallelScale() * (1.0 - self._shift) / max(1.0 - f, 0.2))
        cam.SetWindowCenter(0.0, -shift)
        self._shift, self._room = f, key

    def fit(self):
        """Zoom so that the whole part fits in the free space."""
        if self.model is None:
            return
        lo, hi = self.model.lo, self.model.hi
        self.ren.ResetCamera(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))
        cam = self.ren.GetActiveCamera()
        cam.SetParallelScale(cam.GetParallelScale() / max(1.0 - self._shift, 0.2))
        self.ren.ResetCameraClippingRange()

    def set_view(self, key):
        if self.model is None:
            return
        d, up = VIEWS[key]
        d = np.array(d, float) / np.linalg.norm(d)
        c = (self.model.lo + self.model.hi) / 2.0
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + d * max(self.model.diag, 1e-9) * 3.0))
        cam.SetViewUp(*up)
        self.fit()
        self.rw.Render()

    def copy_log(self):
        import subprocess
        import sys
        text = self.log_full
        try:
            if sys.platform.startswith("win"):
                subprocess.run(["clip"], input=text.encode("utf-16"), check=True)
            elif sys.platform == "darwin":
                subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
            else:
                subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"), check=True)
            return True
        except Exception:
            pass
        root = _tk()
        if root is None:
            return False
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
        return True

    def save_log(self):
        base = os.path.splitext(self.model.path)[0] if self.model else "am_analyze"
        path = "%s_%s.txt" % (base, self.tab)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.log_full + "\n")
        except OSError:
            return None
        _open_file(path)
        return path

    def _info(self):
        m, U = self.model, self.U
        if m is None:
            return
        tabname = dict((b[4:], a) for a, b in TABS)[self.tab]
        if self.adv_log:
            self.t_title.SetInput("%s   [%s]\n%s triangles, %d surfaces, %d edges"
                                  % (os.path.basename(m.path), tabname, format(len(m.F), ","), len(m.regs), len(m.chains)))
        else:
            self.t_title.SetInput("%s   [%s]" % (os.path.basename(m.path), tabname))
        lines = []
        if self.show_info:
            lines.append("Model units: %s (%s)   Display: %s"
                         % (U.model, "from file" if m.units else "assumed, STL has none, M to change", U.display))
            lines += m.summary(U)
            sx, sy, sz = self.prof.scale()
            lines.append("Process: %s   print scale %.4g, %.4g, %.4g" % (self.prof.data["name"], sx, sy, sz))
        mb = mem_mb()
        if mb is not None:
            over = mb > self.args.mem_warn
            if over:
                lines.append("Memory: %.0f MB   ** ABOVE %d MB LIMIT **" % (mb, self.args.mem_warn))
            elif self.show_info:
                lines.append("Memory: %.0f MB" % mb)
            self.last_mem = mb
        self.t_info.SetInput("\n".join(lines))
        self.t_sel.GetPositionCoordinate().SetValue(12, 12 + 19 * len(lines) + (10 if lines else 0))
        self._info_rows = len(lines)
        self._log_strip()

    # -- file actions ----------------------------------------------------------
    def _scaled(self, V):
        """Vertices at the print scale, when one is set and the model is not already scaled."""
        from shrink import apply_scale
        f = self.prof.scale()
        if all(abs(x - 1.0) < 1e-12 for x in f):
            return V, ""
        lo, hi = self.model.lo, self.model.hi
        about = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        return apply_scale(V, f, about), "_scaled"

    def save_part(self):
        from readers import write_stl
        m = self.model
        if m is None:
            return
        V, tag = self._scaled(m.V)
        default = os.path.splitext(m.path)[0] + "_oriented%s.stl" % tag
        p = ask_save(default, "Save the part as placed")
        if p == "":
            return
        p = p or default
        write_stl(p, V, m.F, "AM_analyze part")
        self.note = "Saved %s%s" % (p, " (at the print scale)" if tag else "")

    def export_supports(self):
        from readers import write_stl
        m = self.model
        if m is None:
            return
        if self.sup is None or not len(self.sup["F"]):
            self.note = "No support solids yet: click Generate first."
            return
        Vp, tag = self._scaled(m.V)
        Vs, _ = self._scaled(self.sup["V"])
        base = os.path.splitext(m.path)[0]
        default = base + "_setter%s.stl" % tag
        p = ask_save(default, "Save the setter")
        if p == "":
            return
        p = p or default
        write_stl(p, Vs, self.sup["F"], "AM_analyze setter")
        part = os.path.join(os.path.dirname(p), os.path.basename(base) + "_oriented%s.stl" % tag)
        write_stl(part, Vp, m.F, "AM_analyze part")
        self.note = "Saved %s and %s%s" % (os.path.basename(p), os.path.basename(part),
                                          " (at the print scale)" if tag else "")

    def open_settings(self):
        p = self.prof.write_default()
        _open_file(p)
        self.note = "Settings: edit %s, save it, then click any button to reload." % p

    def save_drawing(self):
        if self.model is None:
            return
        default = os.path.splitext(self.model.path)[0] + "_drawing.html"
        path = ask_save(default, "Save drawing", (("Drawing, all sheets in one file", "*.html"),
                                                  ("SVG, one file per sheet", "*.svg")), ".html")
        if path == "":
            return
        path = path or default
        from drawing import make_drawing
        m, U = self.model, Units(self.U.model, self.U.display)

        def done(info):
            self.note = "Drawing saved (%d sheets): %s" % (info["sheets"], path)
            _open_file(path)
        self._bg("Making the drawing", lambda: make_drawing(m, U, path), done)

    # -- events ----------------------------------------------------------------
    def on_press(self, obj, event):
        self._layout()
        pos = self.iren.GetEventPosition()
        act = self._button_at(pos)
        if act:
            self.press, self.swallow = None, True
            self.do(act)
            return
        self.press, self.swallow = pos, False
        self.style.OnLeftButtonDown()

    def on_release(self, obj, event):
        if self.swallow:
            self.swallow = False
            return
        self.style.OnLeftButtonUp()
        self._clicked()

    def on_end(self, obj, event):
        self._clicked()

    def _pick(self):
        """Triangle and point under the mouse, or (None, None)."""
        pos = self.iren.GetEventPosition()
        if not self.picker.Pick(pos[0], pos[1], 0, self.ren) or self.picker.GetCellId() < 0:
            return None, None
        return int(self.picker.GetCellId()), np.array(self.picker.GetPickPosition(), float)

    def _clicked(self):
        press, self.press = self.press, None
        if press is None or self.model is None or self._job is not None:
            return
        pos = self.iren.GetEventPosition()
        if abs(pos[0] - press[0]) > 3 or abs(pos[1] - press[1]) > 3:
            return
        if self.tab == "orient" and self.flat_pick:
            cell, p = self._pick()
            if cell is None:
                return
            self.lay_flat(cell)
            self.update()
            return
        if self.tab != "dim":
            return
        shift = bool(self.iren.GetShiftKey())
        cell, p = self._pick()
        if cell is None:
            if not shift:
                self.sel = self.sel2 = None
                self.update()
            return
        cam = self.ren.GetActiveCamera()
        tol = 8.0 * 2.0 * cam.GetParallelScale() / max(1, self.rw.GetSize()[1])
        hit = self.model.pick(cell, p, tol, self.mode)
        self.adv = False
        self.note = ""
        if self.sel and (shift or (self.measure and not self.sel2)):
            self.sel2, self.p2 = hit, p
        else:
            self.sel, self.p1, self.sel2 = hit, p, None
        self.update()

    def _set_progress(self, text):
        """Progress text from a background job (shown by the timer)."""
        self._progress = text

    def lay_flat(self, cell):
        """Turn the part so the clicked face rests on the setter."""
        from orient import geo, placement
        m = self.model
        rid = int(m.labels[cell])
        f = m.sfit(rid)
        n = f["normal"] if f["kind"] == "plane" else m.N[cell]
        D = placement(geo(m), -np.asarray(n, float))
        self.flat_pick = False
        self.ocur = -1
        self._rotate(D, "Laid flat on the clicked face.")

    def on_key(self, obj, event):
        k = self.iren.GetKeySym() or ""
        k = k[3:] if k.startswith("KP_") else k
        if k in ("F1", "F2", "F3", "F4", "F5", "F6"):
            self.do(TABS[int(k[1]) - 1][1])
            return
        self.do(k.lower())

    def do(self, k):
        """Carry out one action: a key press or an on-screen button."""
        if self._job is not None and not (k in LIGHT or k.startswith("tab:")):
            self.note = ""
            self._show_busy()                            # the model is busy: ignore actions that need it
            return
        self.note = ""
        m = self.model
        dim_keys = ("t", "k", "d", "x", "a", "c", "g", "space")
        if (k in dim_keys or k.startswith("sel:")) and self.tab != "dim" and m is not None:
            self.tab = "dim"                             # a measuring key jumps to Dimension Analysis
            self._build_toolbar()
        if k.startswith("tab:"):
            if self.tab != k[4:]:
                self.tab = k[4:]
                self.flat_pick = False
                self._build_toolbar()
                self.fit()
        elif k.startswith("sel:"):
            self.mode = k[4:]
        elif k in VIEWS:
            self.set_view(k)
        elif k == "r":
            self.fit()
        elif k == "u":
            self.U.display = "in" if self.U.display == "mm" else "mm"
        elif k in ("m", "v:units") and m is not None and getattr(m, "units_from_file", False):
            self.note = "This file states its units (%s): nothing to switch." % m.units
        elif k in ("m", "v:units") and m is not None:
            m.units = "in" if (m.units or "mm") == "mm" else "mm"   # STL has no units: let the user say
            self.U.model = m.units
            for name in ("_jp_cache", "_assess"):
                m.__dict__.pop(name, None)
            self._eval, self._ass, self.sup, self._eval_err = None, None, None, None
            self.six, self.ores, self.sens = None, None, None
            self._failed = set()
            self._scale_key = None
            self._build_plate()
            self.note = "The STL is now read as %s. Scores and checks are worked out again." % (
                "inches" if m.units == "in" else "millimetres")
        elif k == "e":
            self.show_edges = not self.show_edges
        elif k == "w" and self.mesh_actor is not None:
            self.wire = not self.wire
            pr = self.mesh_actor.GetProperty()
            pr.SetRepresentationToWireframe() if self.wire else pr.SetRepresentationToSurface()
        elif k == "f":
            self.frame = not self.frame
        elif k == "v:shaded":
            self.frame = False
            if self.wire and self.mesh_actor is not None:
                self.wire = False
                self.mesh_actor.GetProperty().SetRepresentationToSurface()
        elif k == "p":
            self.show_plate = not self.show_plate
        elif k == "b":
            self.show_axes = not self.show_axes
        elif k == "h":
            self.show_help = not self.show_help
        elif k == "i":
            self.show_info = not self.show_info
        elif k == "l":
            n = self.log_full.count("\n") + 1 if self.log_full else 0
            self.note = ("Copied %d lines to the clipboard." % n) if (n and self.copy_log()) else "Nothing copied."
        elif k == "s":
            p = self.save_log() if self.log_full else None
            self.note = ("Saved the log to %s" % p) if p else "Nothing saved."
        elif k == "o":
            p = ask_open()
            if p:
                self.load(p)
            else:
                self.update()
            return
        elif k == "q":
            self.rw.Finalize()
            self.iren.TerminateApp()
            return
        elif k == "file:settings":
            self.open_settings()
        elif m is None:
            self.note = "Open a model first."
        elif k == "file:save":
            self.save_part()
        # ---- Orientation
        elif k == "or:analyse":
            from orient import analyse
            t0, prof = time.time(), self.prof

            def done(res):
                self.ores, self.rel, self.ocur = res, np.eye(3), -1
                self.note = "Ranked %d candidate orientations in %.1f s. Next > shows #1." % (
                    len(res["all"]), time.time() - t0)
            self._bg("Trying build directions", lambda: analyse(m, prof, progress=self._set_progress), done)
        elif k in ("or:next", "or:prev"):
            if not self.ores:
                self.note = "Click Analyse first."
            else:
                self._show_candidate(self.ocur + (1 if k == "or:next" else -1) if self.ocur >= 0 else 0)
        elif k == "or:map":
            if not self.ores:
                self.note = "Click Analyse first."
            else:
                from orient import map_html
                p = os.path.splitext(m.path)[0] + "_orientation_map.html"
                try:
                    map_html(self.ores, p, "Orientation map: " + os.path.basename(m.path))
                    _open_file(p)
                    self.note = "Orientation map saved: " + p
                except OSError as exc:
                    self.note = "Could not write the map: %s" % exc
        elif k.startswith("or:ax:"):
            from orient import geo, placement
            nm, d = SIX[int(k[6:])]
            P = getattr(m, "placement", np.eye(3))
            self.ocur = -1
            self._rotate(placement(geo(m), P @ np.array(d, float)), "Build direction %s." % nm)
        elif k == "or:best":
            if self.ores and self.ocur == 0:
                e0 = self.ores["ranked"][0]
                self.note = "Already in the best orientation (%s, score %.0f). Map shows the score of every direction." % (
                    e0["name"], e0["total"])
            elif self.ores:
                self._show_candidate(0)
            else:
                from orient import analyse
                prof = self.prof

                def done(res):
                    self.ores, self.rel, self.ocur = res, np.eye(3), -1
                    self._show_candidate(0)
                self._bg("Searching for the best orientation", lambda: analyse(m, prof, progress=self._set_progress), done)
        elif k.startswith("mat:"):
            from assess import material_status, set_material
            self.prof.select(self.prof.materials[int(k[4:])]["name"])
            if self._ass is not None:                    # the geometry score does not change
                set_material(self._ass, self.prof)
            if self.sens:
                for _, s in self.sens:
                    set_material(s, self.prof)
            self.note = "Material: " + material_status(self.prof)["text"]
        elif k in ("help", "question"):
            p = write_help()
            if p:
                _open_file(p)
                self.note = "Help opened in your browser: " + p
            else:
                self.note = "Could not write the help page; see README.md in the program folder."
        elif k == "advlog":
            self.adv_log = not self.adv_log
        elif k == "or:flat":
            self.flat_pick = not self.flat_pick
        elif k in ("or:x+", "or:x-", "or:y+", "or:y-", "or:z+", "or:z-"):
            from orient import rot_axis
            ax = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[k[3]]
            deg = STEPS[self.step] * (1 if k[4] == "+" else -1)
            self.ocur = -1
            self._rotate(rot_axis(ax, deg), "Turned %+.0f%s about %s." % (deg, DEG, k[3].upper()))
        elif k == "or:step":
            self.step = (self.step + 1) % len(STEPS)
            self.note = "Rotation step %.0f%s" % (STEPS[self.step], DEG)
        elif k == "or:custom":
            s = ask_text("Rotate", "Degrees about X, Y, Z (applied in that order), e.g.  30 0 -45", "0 0 0")
            if s:
                try:
                    from orient import rot_axis
                    ax, ay, az = [float(v) for v in s.replace(",", " ").split()[:3]]
                    D = rot_axis((0, 0, 1), az) @ rot_axis((0, 1, 0), ay) @ rot_axis((1, 0, 0), ax)
                    self.ocur = -1
                    self._rotate(D, "Turned X %.1f, Y %.1f, Z %.1f%s." % (ax, ay, az, DEG))
                except ValueError:
                    self.note = "Give three numbers, for example: 30 0 -45"
        elif k == "or:reset":
            P = getattr(m, "placement", np.eye(3))
            self.ocur = -1
            self._rotate(P.T, "Back to the orientation in the file.")
        # ---- Supports
        elif k == "su:find":
            self.tab = "support"
            self.note = "Red faces need sinter support."
        elif k in ("su:gen", "su:plate", "su:only"):
            if k == "su:plate":
                self.sup_plate = not self.sup_plate
            if k == "su:only":
                self.sup_only = not self.sup_only
            if k == "su:gen" and self._eval is None:
                self.note = "The support check has not finished for this orientation yet; try again in a moment."
            if (k == "su:gen" or self.sup is not None) and self._eval is not None:
                from supports import build
                prof, plate, pl, only = self.prof, self.sup_plate, self._eval["q"]["patches"], self.sup_only

                def done(sup):
                    self.sup = sup
                    if len(sup["F"]):
                        self.sup_actor.GetMapper().SetInputData(self._poly(sup["V"], sup["F"]))
                        self.sup_show = True
                        self.note = "Setter built: %d block(s)%s." % (sup["bodies"], " with a base plate" if plate else "")
                    else:
                        self.note = "No setter needed: the part rests on the setter surface everywhere."
                self._bg("Building the setter", lambda: build(m, prof, plate=plate, patch_list=pl, only_needed=only), done)
        elif k == "su:show":
            self.sup_show = not self.sup_show
        elif k == "su:export":
            self.export_supports()
        elif k == "su:clear":
            self.sup = None
        # ---- Assessment
        elif k == "as:run":
            self._ass = None
            self._failed.discard("Assessing the part")
            self.assessment()
        elif k == "as:sens":
            if self.sens is not None:
                self.sens = None
            else:
                from assess import sensitivity
                from orient import analyse
                prof, ores, rel = self.prof, self.ores, self.rel.copy()

                def work():
                    res = ores
                    if not res:
                        self._progress = "trying build directions first"
                        res = analyse(m, prof, progress=self._set_progress)
                    self._progress = "assessing each orientation"
                    cands = [dict(e, R=e["R"] @ (rel.T if ores else np.eye(3))) for e in res["ranked"]]
                    return res, sensitivity(m, prof, cands)

                def done(r):
                    if not ores:
                        self.ores, self.rel, self.ocur = r[0], np.eye(3), -1
                    self.sens = r[1]
                self._bg("Scoring each orientation", work, done)
        elif k == "as:map":
            self.issue_map = not self.issue_map
        elif k == "sh:soon":
            self.note = "Shrinkage tools come in the next stage. Print scale is in Settings."
        # ---- Dimension Analysis (as in DimViewer)
        elif k == "d":
            self.datum = None if (self.sel is None or self.sel == self.datum) else self.sel
            if self.datum:
                self.sel = self.sel2 = None
        elif k == "c":
            self.by_type = not self.by_type
        elif k == "t":
            self.measure = not self.measure
            self.sel = self.sel2 = None
        elif k == "k":
            self.caliper = not self.caliper
            if self.caliper and not self.measure:
                self.measure = True
                self.sel = self.sel2 = None
        elif k == "x":
            if not self.thick and not hasattr(m, "_tmap"):
                from measure import thickness_map

                def done(_):
                    self.thick = True
                self._bg("Measuring wall thickness", lambda: thickness_map(m), done)
            else:
                self.thick = not self.thick
        elif k == "a":
            if self.adv:
                self.adv = False
            else:
                def done(_):
                    self.adv = True
                self._bg("Counting features for part info", self._part_info, done)
        elif k == "g":
            self.save_drawing()
        elif k == "escape":
            self.sel = self.sel2 = None
            self.flat_pick = False
        elif k == "space":
            self.press = self.iren.GetEventPosition()
            self._clicked()
            return
        else:
            return
        self.update()

    def on_timer(self, obj, event):
        """Several times a second: let the background job run and finish it when done;
        every few seconds: refresh the memory readout."""
        self._ticks += 1
        if self._job is not None:
            self._job_check()
        elif self._ticks % 60 == 0:
            self._info()
            self.rw.Render()

    def start(self, path):
        self.iren.Initialize()
        if path:
            self.load(path)
        self.update()
        self.iren.CreateRepeatingTimer(50)
        self.iren.Start()

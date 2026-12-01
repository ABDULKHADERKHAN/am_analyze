# AM_analyze: 3D Printing Part Assessment and Analysis

Part assessment, orientation, sinter supports and dimension checks for HP Metal Jet
(metal binder jetting followed by sintering). A lightweight CAD-style window in Python,
built on DimViewer.

## Install

Python 3.10 to 3.12 is recommended.

    pip install -r requirements.txt

To open STEP files, also run `pip install cadquery-ocp`.

## Run

    python main.py                 (opens the window; click Open to load a part)
    python main.py part.stl        (opens the window with that part)

Before a file loads, AM_analyze reads its header and tells you the size, the number of
triangles, and roughly how long it will take and how much memory it will use. Files over
500,000 triangles (or above the memory limit, `--mem-warn`, default 1024 MB) ask before
opening. Loading and every long analysis run in the background: the window stays live,
the log bar shows what is running and for how long, and you can still turn and zoom.

## The window

**Help** (top line) opens this guide in your browser.

One line along the top: **Open**, **Save STL**, **Help**, then the tabs **Orientation**,
**Supports**, **Part Assessment**, **Dimension Analysis**, **View** and **Shrinkage
Analysis** (keys F1 to F6). The line under it holds the tools of the selected tab only.
Results go to the log bar at the bottom. The window opens on the View tab.

| Tab | Tools |
|---|---|
| **Orientation** | +Z up, -Z up, +Y up, -Y up, +X up, -X up, Best orientation, Lay flat, Rotate..., Reset, Map, Advanced log |
| **Supports** | Find, Generate setter, Only red areas, Base plate, Show setter, Export STL, Clear, Advanced log |
| **Part Assessment** | Assess, If turned, Issue map, Advanced log |
| **Dimension Analysis** | Auto, Edges, Faces, Circles, Points, Measure, Caliper, Datum A, Thickness, Part info, Colour, Drawing |
| **View** | Front, Back, Top, Bottom, Right, Left, Iso, Fit, Shaded, Wireframe, Mesh, Edges, Plate, Axes, mm/in, STL in inches (for STL files saved in inches), Copy log, Save log, Settings, Keys, Advanced log |
| **Shrinkage Analysis** | placeholder for the next stage (Print scale... opens the settings) |

The log bar is brief by default: the score, the support areas, what failed. **Advanced log**
shows every detail (surface counts, every rule, every support area, the full ranking).

The part is shown on the build plate (430 x 309 mm, with the 170 mm height limit as a wire
box; **Plate** switches it). In Orientation and Supports the faces are coloured: red needs
sinter support, orange leans past the limit but is short enough, green rests on the setter.
The ball is the centre of mass, red when the part may tip.

### Orientation

The six buttons set the build-up direction along the file's axes (+Z up puts the XY plane on
the setter, and so on). The log bar shows the score of the current one and a table of all
six: score, support areas, height and stability, with the best of the six named.
**Best orientation** also tries tilted directions (every large flat face and 400 directions
in all) and turns the part to the best. Orientations square to the machine axes are
preferred when they score within 3 points of a tilted one, and the six axis buttons turn the
part in quarter turns only, so it stays lined up with the axes on screen. Clicking Best
again keeps the part where it is. **Map** writes an
HTML page with the score of every direction. **Lay flat**, then a click on a face, sets that
face on the setter.

The orientation score (0 to 100) is a weighted sum of:

| Part | What it rewards |
|---|---|
| supports | little down-facing area that needs sinter support |
| sag | short cantilevers and bridges, few flat ceilings |
| stability | centre of mass well inside the footprint (tip angle) |
| contact | a real flat face on the setter |
| height | a low part (less load on the bottom while hot, fewer layers) |
| holes | holes upright; no big horizontal holes |
| surface | few gently sloping faces (layer steps) |

### Supports (setter)

Down faces leaning more than 30 degrees from vertical are grouped into areas and measured
from where they are held: cantilever (held on one side) or bridge (held on both sides). A
cantilever over 7.5 mm or a bridge over 20 mm needs support (red).

**Generate setter** builds solid setter blocks for the part as it lies, to go into the
furnace with it in the same orientation:

- a cradle that fills the space from the setter surface up to the part's underside,
- inserts in pockets of the part (under a ledge that hangs over another part of the part),
  where the face above needs support,
- all of it 0.2 mm clear of the part (Settings: `supports.gap_mm`) for the ceramic coating.

**Base plate** (on by default) joins all the blocks into one solid setter on a flat plate
under the whole footprint; switch it off for separate blocks. **Only red areas** limits the
cradle to the faces that need support. **Export STL** writes the setter as its own part
(`<name>_setter.stl`) next to the part as placed (`<name>_oriented.stl`). The setter is built
on a grid (part size / 250, between 0.25 and 2 mm; Settings: `supports.cell_mm`); it takes
about a second even on large parts.

### Part Assessment

**Assess** recognises the features that matter and gives a short report:

    finned.stl: finned / ribbed part, 60 x 40 x 30 mm, 18.0 cm3, fills 25% of its box
    Features: 5 ribs, thin under 2.0 mm: 5 walls/fins, 10 sharp inside edges
    Walls: thinnest 1.20 mm, typical 1.20 mm, thickest section 5.0 mm

    PRINTABILITY  53 / 100   DFM improvements needed before printing
      Sintering 100   Shrinkage 100   Green 17   Depowdering 100   Cracking 60

    RECOMMENDED CHANGES
      1. Thicken the 5 thin wall(s)/fin(s) (now down to 1.2 mm) to 2.0 mm, or tie them in with ribs or fillets.
      2. Thicken the tall walls, add ribs, or lay the part so they lie flat.
      3. Fillet the 10 sharp inside corner(s) with a radius about the wall thickness ...

**How the score works.** Every rule gets a severity from 0 (fine) to 1 (as bad as it gets),
growing with how far and how widely it is broken (one thin spot costs less than thin walls
all over). Rules are grouped in five categories, each scored 0-100:

| Category (weight) | Rules |
|---|---|
| Sintering distortion (30) | overhangs needing sinter support (area and span), big horizontal holes, stability, slenderness |
| Shrinkage uniformity (20) | thickest section (largest ball inside), wall uniformity, thin links between thick sections |
| Green strength and fit (20) | minimum wall for the part size, thin walls and fins, standing walls too tall for their thickness, knife edges, fits the build unit |
| Depowdering (15) | enclosed voids, smallest hole, hole depth, narrowest gap |
| Cracking risk (15) | sharp inside corners, small fillets |

The printability score is 60% the weighted mean and 40% the weakest category, so one very
weak area pulls the part down. A critical failure (enclosed powder, wall or hole too small
to print, gap that fuses, part too big) caps it at 40: "not printable as is".

| Score | Verdict |
|---|---|
| 85 and up | Ready to print |
| 70 to 85 | Printable: small DFM changes suggested |
| 50 to 70 | DFM improvements needed before printing |
| under 50 | Redesign advised |

**Material.** The Part Assessment tab has a material picker in two groups:

| Group | Material | Status |
|---|---|---|
| Metal | 316L | released (default, highlighted green): "released, good to print" |
| Metal | 17-4 PH | needs review (material availability and qualification); print in 316L for now |
| Plastic | PA 12 (nylon) | placeholder for HP Multi Jet Fusion; the checks here are for metal binder jetting, so the score does not apply to it yet |

Switching material keeps the geometry score and changes the verdict and the part mass.
Add materials or change a status in Settings (`materials`); a new group gets its own label
on the tool row. From the command line: `python main.py part.stl --assess --material "17-4 PH"`.

Recommendations are listed most effective first, with the numbers to aim for. When one of
the six axis orientations scores clearly higher, the first recommendation is to turn the
part, with the score it would get. **Advanced log** shows every rule with the measured value,
the limit, the points it costs and the source. **If turned** scores every ranked orientation.
**Issue map** colours the faces each rule points to. Weights and limits are in Settings.

### Dimension Analysis

All DimViewer tools, unchanged. Click an edge or a face; see the DimViewer README.

## Settings

**Settings** writes `am_analyze_profile.json` next to `main.py` and opens it. Change any value,
save, and click a button: the window picks it up. It holds the machine (build volume),
the material (density, X/Y/Z print scale), every rule limit, the support gap and plate,
and the score weights.

The default limits are starting values from published binder jetting guidance, not HP's
released limits for your machine. Sources are listed in `process.py`:

- HP Metal Jet S100 product information (build volume, layer thickness)
- Desktop Metal Binder Jet Design Guide 81-00239 Rev01 (wall, hole, slot, overhang, bridge rules)
- Blunk and Seibel, Design guidelines for metal binder jetting, Progress in Additive Manufacturing (2023)
- HP Labs, Support-free sintering of 3D printed binder jet components (sag of unsupported spans)

## Troubleshooting

| What you see | Likely cause and fix |
|---|---|
| The whole part is red in Part Assessment, or the size looks tiny | The STL was saved in inches (STL files carry no units, so they are read as mm). Click **STL in inches** on the View tab, or start with `--units in`. The log warns when a part is under 8 mm across. |
| "The mesh is not closed (N open edges)" | Faces do not join into one solid. Corners closer than a millionth of the part size are stitched on loading; anything larger is a real gap. Export the part again as a closed solid. |
| A step takes long | The log bar shows which step runs and for how long. Very large files ask before opening. |
| A check failed with a message | It is not retried automatically for that part. Click its button again (for example **Assess**) after fixing the cause. |

## Without the window

    python main.py part.stl --assess                     scorecard and the "if turned" table
    python main.py part.stl --orient --map map.html      orientation ranking and map page
    python main.py part.stl --orient --apply 1 --export out
                                                         (add --no-plate for separate setter blocks)
                                                         turn to #1, write out_oriented.stl and out_setter.stl

## Files

| File | Contents |
|---|---|
| `main.py` | Start-up and command-line options |
| `viewer.py` | The window: tabs, tools, 3D view, log bar |
| `process.py` | Machine and rule profile, with sources |
| `orient.py` | Orientation measures, score, candidates, map |
| `supports.py` | Sinter support areas and the setter solid |
| `assess.py` | Printability rules, score, orientation sensitivity |
| `shrink.py` | Shrinkage placeholder |
| `readers.py`, `model.py`, `measure.py`, `dfam.py`, `drawing.py` | From DimViewer: reading, feature recognition, measuring, part info, drawing |

## Limits

- Sag is judged by span length against limits, not simulated. A sintering simulation
  would also weigh thickness, temperature and the setter friction.
- The setter follows the part from straight below, on a grid; faces steeper than the grid can
  follow get a wider gap.
- The thickest-section check needs SciPy. Coarse meshes give coarse results.
- Rules are checked on the model as loaded. With a print scale set, the fit check and
  the exports use the scaled size.

## Author and contact

Abdul Khader Khan, khaderkhan76@gmail.com

## License

Copyright (c) 2026 Abdul Khader Khan. Free for noncommercial use under the PolyForm
Noncommercial License 1.0.0; see `LICENSE` and `NOTICE`. Commercial use needs a separate
license from the author.

Third-party packages (installed separately): NumPy, VTK, psutil, SciPy (BSD);
cadquery-ocp, optional (Apache 2.0 wrapper around Open CASCADE, LGPL 2.1 with exception).

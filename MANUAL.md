# ND2Studios V4 (NodeLab) — User Manual

**ND2Studios_Blender** is a Blender-geometry-nodes-style node editor for microscopy image
analysis. You build an **acquire → enhance → segment → measure → track** pipeline by wiring
nodes on a canvas, tune each node in the inspector, and *pull* a node to see its result in a
live multi-channel viewer or as a table.

The engine is [`nodegraph/`](nodegraph/) (Qt-free); the editor is
[`nodelab_v2/`](nodelab_v2/). For how it works internally, see
[CodeLog/Architecture/ENGINEERING_NOTES.md](CodeLog/Architecture/ENGINEERING_NOTES.md).

> **V4.00 — Workspaces (delivered 2026-10-06).** ND2Studios V4 turns the single canvas into a workspace of typed node-graph pages (Image Input → Image Refinement → Image Processing → Analysis) with named outputs flowing between them, linked pages that share a master's nodes with their own parameter values, pop-out dockable panels with several instances, and an analysis toolkit of plot and table nodes. The design record and step list are in [CodeLog/ClaudesPlan/V4.00_workspaces.md](CodeLog/ClaudesPlan/V4.00_workspaces.md); [§2b](#2b-a-multi-page-analysis-step-by-step-v400) walks through one analysis across pages. The version number lives in `nodelab_v2/version.py` and nowhere else.

> **State:** node counts and gate results now live in
> [codemap/STATE.md](codemap/STATE.md), generated from the live registry — it is the only file
> in this repo allowed to carry a number, because for a while this paragraph said 76 while the
> engineering notes said 55. What follows is the narrative of how it got here. V2.27 made the card's
> **footprint band a control** ([§8d](#8d-the-footprint-band-choosing-the-statistics-population-v227)): clicking the footprint chooses the *statistics population* a data-derived level comes from — per plane, per volume, per series, per dataset, or **per label / per ROI**, which cuts each cell against its own histogram. That folded the separate Threshold Per Label node into `analysis.threshold` and `analysis.histogram_threshold` as one shared vocabulary. V3.00 opened the **write
> end**: `io.write_tiff` ([§11](#11-spreadsheet--export)) streams the Dataset on a wire to an
> OME/ImageJ/plain TIFF one plane at a time, carrying the wire's own calibration out verbatim. V2.12 folded Watershed +
> StarDist into the one **Segmentation** node and added CellSAM; V2.13 ported the last of
> Cell-Tracker's processing — Flatten Illumination, Temporal Gain, Remove Blobs, Object
> Metrics, Object Field — and **Stitch (M→1)** put the first node behind the `MULTI_VIEW`
> footprint; V2.14–V2.21 added the machine-aware run and the optional CUDA path
> ([§6](#tuning-the-run-to-your-machine-v214)), parameter picking
> ([§8b](#8b-picking-parameters-off-the-image-v216)), docking
> ([§12b](#12b-docking-bake-a-chain-to-disk-and-free-the-memory-v218)), parameter iteration
> ([§12c](#12c-iterating-a-parameter-sweeps-and-searches-v219-segment-rewrite-v222)) and live node editing
> ([§12d](#12d-editing-a-node-while-nodelab-is-running-v220)). The gates are listed in
> [codemap/STATE.md](codemap/STATE.md) with the exact pass strings; the catalog baseline was
> re-blessed on 2026-08-05 after every one of its 968 differences was attributed to the two
> new `SocketSpec` fields and the seven nodes added since V2.22, so it guards refactors again,
> and running it bare now *checks* rather than silently re-blessing. On Windows, run them all
> under `PYTHONUTF8=1` — they print `σ`/`→` and a cp1252 console raises
> `UnicodeEncodeError` inside the reporting line itself, which reads like a failure but is
> not one. There is exactly one editor — the first-generation `nodelab`/`pipeline_kit` app
> was removed on 2026-07-29 and `--legacy` no longer exists.

---

## Contents

1. [Install & launch](#1-install--launch)
2. [The window](#2-the-window)
   - [A multi-page analysis, step by step](#2b-a-multi-page-analysis-step-by-step-v400)
3. [Your first graph in five minutes](#3-your-first-graph-in-five-minutes)
4. [Loading data](#4-loading-data)
5. [Building graphs](#5-building-graphs)
6. [Running: pull, progress, errors](#6-running-pull-progress-errors)
7. [The Viewer](#7-the-viewer)
8. [The Inspector — parameters, units, auto/pinned](#8-the-inspector--parameters-units-autopinned)
   - [Picking parameters off the image](#8b-picking-parameters-off-the-image-v216)
   - [Zooming into a big image — detail on demand](#8c-zooming-into-a-big-image--detail-on-demand)
   - [What does this node do? — the demo window](#8e-what-does-this-node-do--the-demo-window)
9. [The 2D/3D lever](#9-the-2d3d-lever)
10. [Domains, layers and the layer picker](#10-domains-layers-and-the-layer-picker)
11. [Spreadsheet & export](#11-spreadsheet--export)
12. [Organising a big graph: frames, reroutes, groups, zones](#12-organising-a-big-graph-frames-reroutes-groups-zones)
    - [Docking: bake a chain to disk and free the memory](#12b-docking-bake-a-chain-to-disk-and-free-the-memory-v218)
    - [Iterating a parameter: sweeps and searches](#12c-iterating-a-parameter-sweeps-and-searches-v219-segment-rewrite-v222)
    - [Editing a node while NodeLab is running](#12d-editing-a-node-while-nodelab-is-running-v220)
13. [Saving & loading](#13-saving--loading)
14. [Keyboard & mouse reference](#14-keyboard--mouse-reference)
15. [Node reference](#15-node-reference)
16. [Worked workflows](#16-worked-workflows)
17. [Headless / scripted use](#17-headless--scripted-use)
    - [LabLink mode — serve the lab, or send work out](#17b-lablink-mode--serve-the-lab-or-send-work-out)
18. [Troubleshooting](#18-troubleshooting)
19. [Verifying a build](#19-verifying-a-build)

---

## 1. Install & launch

```bash
pip install -r requirements.txt
python run.py
```

Python 3.13 is the tested interpreter. Required: PySide6, numpy, scipy, scikit-image,
PyWavelets, opencv-python, nd2 + dask, tifffile, blosc2, pyarrow.

**Optional, feature-gated at import.** The app launches and the *whole palette registers*
without these; the node raises a friendly install hint only when you pull it:

| Extra | Unlocks |
|---|---|
| `scikit-learn` | `analysis.cluster_points` (GMM / KMeans + BIC) |
| `numba`, `pandas` | `track.objects` (the 5-method tracker) |
| `al-dic` | `analysis.dic_correlate` (2D DIC, pyALDIC) |
| `openpiv` | `analysis.piv` (2D PIV, multipass window deformation; GPLv3) |
| `pivuq` | `analysis.piv` → `uncertainty` (per-vector µm error bars, Sciacchitano image matching). Install with `pip install pivuq --no-deps` — its pinned numba fails to build here; the packages already present satisfy it |
| `stardist`, `tensorflow`, `csbdeep` | `analysis.segment` → method **stardist** |
| `cellSAM` (+ `torch`) | `analysis.segment` → method **cellsam**; the weights also need
  `DEEPCELL_ACCESS_TOKEN` from <https://users.deepcell.org> (non-commercial academic
  licence), or point `model_path` at a local `.pt` |
| `zarr` | only `scripts/_bench_provider_granularity.py` |
| `cupy` | optional CUDA path for the ndimage filters — install with `python scripts/setup_cupy.py`, which picks the build matching your driver + GPU. Off unless `NODEGRAPH_GPU=auto`; see [§6](#tuning-the-run-to-your-machine-v214) |

### Setting up CellSAM (once per machine)

The weights are ~1.7 GB and licensed for **non-commercial academic use** through an
authenticated endpoint, so they cannot ship with the repo — every user fetches their own:

```bash
pip install git+https://github.com/vanvalenlab/cellSAM.git
python scripts/setup_cellsam.py     # downloads + verifies the weights
python scripts/_cellsam_smoke.py    # proves the whole path: model -> node -> labels
```

`setup_cellsam.py` asks for a token from <https://users.deepcell.org> the first time and
tells you exactly how to set it. **After that, loading is fully offline** — the token is
never consulted again, including from the GUI, because `get_model()` returns early once
`~/.deepcell/models/cellsam_v<ver>/` exists.

> **If your machine intercepts HTTPS** (corporate proxy, or antivirus with HTTPS scanning),
> Python's downloader will fail with `CERTIFICATE_VERIFY_FAILED` even though your browser
> and `pip` work — the interceptor's root is trusted by the OS but absent from certifi, and
> on Python 3.13 adding it to a CA bundle does **not** help either (verification is strict
> and rejects most antivirus-generated roots). `setup_cellsam.py` detects this and tells you
> to `pip install truststore`, which routes verification through the OS trust store; it then
> retries automatically. This was the actual experience on the development machine (Norton
> HTTPS scanning) — see [`nodegraph/kernels/cellsam_segment.md`](nodegraph/kernels/cellsam_segment.md) §8.

**Once the weights are on disk, CellSAM needs neither a token nor a network** — verified
with the token removed from the environment and a socket-level tripwire armed: 0 network
calls, model load + segmentation unaffected. That applies to the GUI too, which runs the
same kernel.

**Second machine, no token at all.** The weights directory is portable. Copy
`~/.deepcell/models/cellsam_v<ver>/` (or just `cellsam_general.pt`) to the other machine
and either drop it at the same path, or point the node's **`model_path`** socket at the
file — that calls `get_local_model` and skips the download, the token and the network
entirely. Verified to give bit-identical results to the downloaded copy. Respect the
non-commercial academic licence when you copy them.

Reference timings on a CPU-only torch build: model load ~1.5 s, then ~10 s per image
(matching the paper's benchmark; cost scales with cell count because the mask decoder runs
once per detected cell). A CUDA torch build is picked up automatically
(`NODELAB_CELLSAM_DEVICE=cpu|cuda|auto` overrides).

**Environment switches**

| Variable | Effect |
|---|---|
| `NODELAB_GL=0` | force the CPU viewer path (skip requesting a GL context) |
| `NODELAB_OVERLAYS=<path>` | read/write overlay settings from one explicit JSON file |
| `PYTHONUTF8=1` | needed on a cp1252 Windows console for the gates' `µ`/`σ`/`↔` glyphs |

---

## 2. The window

NodeLab opens on the **Image Input page** of a fresh workspace of four pages — Image Input,
Image Refinement, Image Processing, Analysis (**Pages**, below) — with a start card: *Load
image… / Load sequence… / Example graph*. Two rows of **tabs** run along the top of the canvas
— one per page kind, and under it the pages of that kind — and the **Pages** panel (left,
above Nodes) lists every page by kind. The **Viewer** sits above the canvas from the start and
shows what you load or pull; under it sit its **Playback** panel (the M / T / Z strips and play
buttons) and its **Channels** panel (a column per channel: toggle, histogram, black and white
point). The Nodes palette is on the left, Properties on the right with the Spreadsheet and
LabLink as tabs above it. A panel popped out with **⇱** is a frameless window with a thin edge
in the theme's colour.

```
┌──────────────────────────────────────────────────────────────────────┐
│ File  Edit  Run  Graph  View  Help          [Normal|Troubleshooting] │
├──────────┬───────────────────────────────────────────┬───────────────┤
│ Pages    │              VIEWER  (the image)          │ Properties ·  │
│──────────│─────────────────┬─────────────────────────┤ Spreadsheet · │
│ Palette  │ PLAYBACK        │ CHANNELS                │ LabLink (tabs)│
│ (search, │ M/T/Z strips ▶  │ Auto Fit Split Overlays │               │
│  grouped │                 │ one column per channel  │  Properties   │
│  by      │─────────────────┴─────────────────────────┤  (inspector)  │
│  stage)  │ kind tabs · page tabs                     │               │
│          │              NODE CANVAS              [⛶] │               │
│          │  cards · wires · frames · mini-map        │               │
├──────────┴───────────────────────────────────────────┴───────────────┤
│ Console (log + full tracebacks, Copy all / Clear)                    │
├──────────────────────────────────────────────────────────────────────┤
│ status:  ● LED   node · progress · wall time                          │
└──────────────────────────────────────────────────────────────────────┘
```

* **Palette** — searchable, grouped by **pipeline stage → role** (Acquire & organize,
  Prepare the image, Find structure, Quantify, Control & present; roles such as
  Image restoration, Segmentation & labeling, Tracking). The nodes usual on the active
  page's kind fill the bands at the top; every other node sits under one **More nodes**
  band at the bottom, grouped the same way (any node can go on any page). Every band
  starts **collapsed** — click one to open it, or **Expand all** / **Collapse all** beside
  the page-kind chip; a search opens whatever it finds. Every node row carries **dots**:
  on the left what flows *in* (the attribute domains it reads from its Dataset, then its
  parameter types), on the right what flows *out* (the domains it adds, then value
  outputs), in the same colours the canvas uses for wires and domain rails; hover a dot
  column for the words. **Click any row** and the bottom third of the panel shows the
  **overview**: what the node is for, its stage and role, every socket with type, unit and
  default, its modes, its footprint and 2D/3D support, and how it works — all read live
  from the registry. **One click on a stage or role header opens or closes that section** and
  shows the group's description. Double-click a node row to place the node at the view
  centre, or drag it onto the canvas.
* **Node canvas** — pan by dragging empty space, zoom with the wheel, `Home` fits the graph.
  The `⛶` button in the top-right (or `Ctrl+Space`) maximises it; the button beside it **fits
  the view to the nodes**, as `Home` does.
* **Normal | Troubleshooting** — the switch at the right end of the menu bar: which mode the
  pulls run in, always in sight. *Troubleshooting* (lit amber) is
  [troubleshooting mode](#troubleshooting-mode-analyse-the-frames-you-pick--f9), the same as
  `F9`; *Normal* runs the whole series.
* **Viewer** — the pulled node's image. See [§7](#7-the-viewer).
* **Playback / Channels** — the active Viewer's M / T / Z strips and play buttons, and its
  channel toggles, histograms and LUT tools, each a panel of its own. See [§7](#7-the-viewer).
* **Properties (Inspector)** — the selected node's parameters. See [§8](#8-the-inspector--parameters-units-autopinned).
* **Spreadsheet** — the pulled node's structure tables (Label / Point / Track / Mesh).
* **Console** — a selectable log; every failed pull lands here with its **full traceback**
  and a *Copy all* button. This is where you look when a node goes red.
* **Status bar** — a pulsing LED (idle / busy / error) plus the current node and timing.

**Panels** (V4.00). Every panel — the Viewers, Playback, Channels, Pages, Nodes, Properties,
Spreadsheet, LabLink, Console, Movie Editor — has its own title bar: **⇱** pops it out into its own window (double-clicking
the title does the same), **⇲** docks it back, **✕** closes it, and **View ▸ Panels** brings
a closed one back where it was. Drag a panel by its title to another edge, or onto another
panel's title to tab them together — a group of tabbed panels carries its **tabs along the
top**. The arrangement — what is where, what floats, what is
closed, and the window size — is remembered between sessions in
`~/.nd2studios/layout.json`; **View ▸ Reset layout** puts everything back as a fresh install
has it. A layout file that is damaged, or was written by another version of the layout format
— an older build's, too: V4.00 changed the default layout — is set aside as
`layout.json.rejected` once (the app opens on the default layout, says so in the status bar
and writes a fresh one on quit). A panel your saved layout has never heard of — one a newer
build added, like Playback and Channels — opens in its default place and the rest of your
arrangement stays;
`NODELAB_LAYOUT=0` turns the memory off, and `NODELAB_LAYOUT_FILE` points it at another file.

**Pages** (V4.00). A file holds several node graphs — **pages** — each of a kind: **Image
Input** (load and organise the data), **Image Refinement** (prepare the image, find structure),
**Image Processing** (find and measure objects), **Analysis**, or **Free** (anything; a file
from before V4 opens as one Free page). **File → New holds the four standard pages**, one of
each kind in that order, Image Input active. The button in a canvas's top-left corner is the
**page switcher**: it names the page shown and lists every page by kind; its menu adds a page
of any kind, duplicates, renames or deletes one, or opens it in a new canvas. Its **Load all
outputs from “<previous page>”** puts a **Page Input for every output the previous page
publishes** that this page does not read yet. The previous page is the nearest earlier page
with a named output, the one a new Page Input reads by default. The Inputs stack in a column
at the left, under any Inputs the page already has, and are selected. The entry says how many
it will add and greys out, with the reason, when there is nothing to add: on Image Input, or
when every output is already read. Run it again after the earlier page gains an output and it
adds only that one. On a linked page it first asks how the edit applies, like any change to
the graph. **Keeping track
of pages:** every canvas has **two rows of tabs** along its top edge. The top row has a tab per
page **kind** in pipeline order (*Image Input · Image Refinement · Image Processing · Analysis*,
then *Free*), with a count when a kind holds several pages; click one to show that kind's
page. The row under it has the **pages of the kind shown** — click one to show it, drag to
reorder those pages, double-click to rename, right-click for the same menu, **+** for *New
page…* of that kind, and **✕ to close the tab**. Closing a tab **keeps the page**: it leaves the
tab row and nothing else — the Pages panel still lists it (in italics, *tab closed*), and
clicking it there, or the kind's tab when every page of that kind is closed, shows the page and
brings its tab back (the page menu has *Close tab* too; the last open tab has no ✕). The
**Pages** panel lists every page grouped by kind in pipeline order, and under each page **its
graph as a hierarchy** (V4.00 step 11e): where data enters first — its Page Inputs (`⇤ Image
Input · raw`, with a dot in the colour of the page kind they read), then its Load cards — and
from each the chain it feeds, a branch nesting one level under the node it leaves. The page's
**Outputs** stand out: a row tinted in the page kind's colour, the **variable name** in bold
(`⇥ mask`) and which pages read it. Every node that can be switched off has an **on/off switch**
in the right-hand column (untick to mute it — its input is passed straight through; a node
switched off is struck through); a Threshold, a Label or a plot has none, and its tooltip
says why (see *Mute* in §5). A master page carries ★, a linked one names its master and what
it keeps of its own (*modified*, its own nodes marked `+`). Click a page to show it, a node to
show it selected on the canvas; double-click a page to rename, right-click for the menu. A new page is placed after the last page of its kind (or an earlier one), so the pages
stay in pipeline order however they were added. `Ctrl+PgDn` /
`Ctrl+PgUp` step through the pages. The **palette, the link-drag search and the Ready-to-run
suggestions lead with the nodes of the page's kind** (a chip above the palette's search says
which) **and offer every other node after them** — in the palette under a collapsed **More
nodes** band at the bottom, grouped by stage and role like the rest. Any node can go on any
page; an Image Input page leads with the loaders and organisers — Split Channels, Split
Positions, Merge, Stitch (M→1), Stack (T→1), Z Project — a Free page lists every node at the
top. Every band of the palette starts **collapsed** — **one click** on a band or role heading
opens it, another closes it; **Expand all** / **Collapse all** beside the chip fold the whole
list, and a search opens whatever it finds.

Pages hand data on **by name — and the app does the naming for you.** **Loading an image puts
its card on the Image Input page** (the canvas switches there, whatever page you were on) **and
publishes it as a Page Output named after the file**; a **new Refinement, Processing or
Analysis page starts with a Page Input already reading the nearest earlier page's newest
Output**, and an empty one gets that Input the first time you open it (once: delete it and
it stays deleted). An empty page shows a **start card** for its kind: a load on Image Input;
on a later page a banner along the bottom that names what its Page Input reads and offers the
kind's **page recipes** as buttons, *More recipes…*, *Link to a master…* and *Start empty* —
or *Go to Image Input* while there is nothing to read. **✕** or *Start empty* hides it for
that page; File → New brings the cards back. A **Page Output** names
a Dataset as a variable of its page (its card reads `Output · raw`; placed by hand it is named
`out`, `out2`, …) — and **takes its name from its first wire** while it is still that
placeholder (V4.00 step 11h): `B03` from a position socket, `Cy5` from a channel, `mask`
from a part, `gaussian_blur` from a node (§4 *A stream knows where it came from*); a name
you typed is kept. A Page Output can **collect several items** (V4.00 step 11f): wire more
into it — a new slot appears under the last one wired, up to eight — and the variable holds
several ITEMS, each kept separate (nothing is merged): another branch, a node's mask on its
own (a part socket), a position. Name them in its **Items** field (`smooth, mask, cells`,
in wiring order); a blank entry takes a name from its wire — the part it carries, or the
node it comes from — and the card's slots read as the item names (`Output · work · 3
items`). A Page Input reading such a variable offers **each item on a socket of its own**
(`item · mask`) beside `out`, which carries the first. **Variable names are unique across
the pages** (V4.00 step 11e): a name
another Output already has becomes `raw2` as it arrives, and the status bar says so — only the
linked copies of one master share its names, by design. A **Page Input** on a later page reads
one (`Input · Image Input · raw`; placed by hand it binds to the nearest Output). Its
**Source** is a menu — click the pill on the card, or use Properties — listing every Output it
may read as `<page> · <variable>`, each with a dot in the colour of its page's **kind** (the
colours of the page tabs), the one it reads ticked; the pill is edged in that colour too —
an Input page feeds Refinement, Refinement feeds Processing, and so on, while a Free page may
feed or read any page. The palette leads with a **Pages** band holding both nodes, and dragging
a wire into empty canvas offers *Page Output* first. A boundary that cannot work says so on its
card — `Input · (unbound)`, `Output · (unnamed)` — and the **Ready to run** block offers the fix
as one button: *Bind to <page · name>*, *Name it*, or *+ Page Output* after a page's last node
or a loader nothing publishes yet (a hint, never a blocker), with *Go to <page>* under the
Source menu. A pull reaches across pages: the upstream page's nodes run (or are served from
memory) under ids like `pg1/n3`. **More
canvases**: View ▸ New ▸ Canvas (or the switcher's *Open in a new canvas*) adds a canvas panel
that can show another page side by side or pop out; the canvas you last clicked is the one
the palette, Properties and every edit follow, and the window title names its page. The main
canvas always stays in the window's centre. Work started on one page stays with it when you
click another canvas: a pick armed on a node is applied to that page's node, the Movie Editor
keeps editing the Export Movie of the page it was opened on (its title names the page), and
**Shift+F5** pulls again whatever the active Viewer shows, on its own page. A page's kind
decides what the menus *lead with*; it is not a lock — every node is offered on every page,
a node dragged from the palette onto a canvas lands on that canvas's page whatever its kind,
and a loaded image is the one thing routed to the Image Input page. The welcome card's **Example graph** builds one analysis across the
four pages — load → `raw`; blur → threshold → `mask`; label → measure → `cells`; a plot and a
Viewer — every boundary already named and bound.

**Region tabs** (2026-10-07) are linked pages of ONE FRAME of a page rather than the whole
page: draw a box around a set of nodes (`R`) and *Duplicate region as a linked tab* — each tab
has the region's nodes, its own Page Inputs and Outputs at the region's ports, and its own
values. See §12 *Regions*.

**Linked pages** (V4.00). The switcher's *Duplicate as linked page* makes a page that follows
another — its **master** — card for card: the same nodes, wires and positions, and every
later change to the master's graph arrives on it. What it keeps of its own are **values**:
change a parameter or a mode there and it becomes that page's **override**, marked by a bar
on its row in Properties (hover for the master's value; right-click → *Reset to master*);
every value it does not override follows the master. That is how one workflow is tuned per
position or condition without copying it — and a linked page re-uses everything its master
computed up to the first node it overrides. **Switching a node on or off** (M, the menu, the
Pages panel) is a value of the same kind: that page's own, the master untouched. **Changing its
graph asks first** (V4.00 step 11e) — the first time you add, delete or rewire a node there, a
dialog offers three answers:

* **Make unique** — the page gets a graph of its own, holding what it has now; the master's
  edits stop reaching it.
* **Keep the change on this page** — a **modified** linked page: this change and every later
  one stay on it (its own nodes are marked `+` in the Pages panel, its title says *modified*),
  while every other edit of the master keeps arriving. Where both wire the same single input,
  this page's wire wins. The file keeps it; the switcher's *Drop this page's own changes*
  returns to the master's graph.
* **Add it to the master, switched off** — the master gets the change with the node it adds
  **switched off**, so it and its other linked pages compute exactly as before; on this page
  the node is on (switch it on elsewhere from the Pages panel). Wiring that node in or out goes
  to the master too; anything that would change what the master computes — deleting or
  rewiring a node that is on there — is refused with a hint, and so is a node that cannot be
  switched off. It lasts until the app closes (*Stop sending edits to the master* in the
  switcher asks again).

Cancel changes nothing. Frames, groups and zones stay the master's (only *Make unique* is
offered for them). Moving or folding a card moves it on both pages. Properties shows a **Linked page** banner (`Linked to "Refinement" · 2 overrides`)
with **Go to master** and **Make unique**; *Make unique* (also in the switcher) turns it into
a page of its own, keeping its graph and values. Deleting a master asks first, then turns its
linked pages into pages of their own. A file stores a linked page as its master and its
overrides. A value you set on a linked page stays its own until you reset it, even if the
master later reaches the same value. A **Dock** keeps its checkpoint per page: baking or
holding it on a linked page uses that page's own folder and never the master's, and a Load
pointed at another file describes only its own page.

**Page recipes and masters** (V4.00). The switcher's **New page…** settles a page before it
exists: its kind and name, how it **starts** — *Empty page* (one Page Input, bound), *Page
recipe*, or *Linked to a master page* — and which earlier **Output** its Page Input reads
(more Inputs can be added on the page at any time). A **page recipe** is a prebuilt page
graph: built-ins such as *Smooth & threshold* (Refinement), *Label & measure* and *Track
objects* (Processing), *Plot over time* and *Distribution* (Analysis), plus any page you keep
with **Save as page recipe…** (the switcher, or Graph ▸ *Save page as a page recipe…*), stored
in `~/.nd2studios/page_recipes/`; a saved recipe with a built-in's name replaces it in the list.
A page recipe is *not* a LabLink recipe (§17b) — one is a starting point for a page of this
editor, the other a whole graph published for a hub. **Set as master page** (the switcher)
marks a page with ★ and offers it first when a new page is *linked to a master*; any plain
page can still be chosen, and the linked page's switcher label reads `(linked · N overrides)`.
The start card of an empty Refinement, Processing or Analysis page offers the kind's recipes
as buttons (and *More recipes…*), and a Page Output's right-click menu offers *New page from
this output…*.

**Several Viewers** (V4.00). **+** on a Viewer's title bar, or **View ▸ New ▸ Viewer**, opens
another Viewer beside it; pop one out onto a second screen with **⇱**. Each Viewer keeps
showing the node it was given, and its title bar names it (`Viewer · n3 · Gaussian Blur`). The
Viewer you last clicked in — its title bar carries the accent stripe — is the **active** one:
a pull (double-click a card, `F5`), click-to-preview, and selecting a Viewer or plot card all
show there, and parameter picking, troubleshooting mode (`F9`) and the Spreadsheet follow
it. Selecting a **Viewer node** (or any other card that exists to be looked at) shows it in the
active Viewer straight away, even with *Preview clicked node* off. Every Viewer closes with
its **✕** — the last one too: the next pull opens a fresh one. Two Viewers can show the same
node at different frames; each draws only the frames its own cursor asks for.

Light theme: **View → Light theme**.

---

## 2b. A multi-page analysis, step by step (V4.00)

The pieces are described in §2 (**Pages**, **Linked pages**, **Panels**, **Several Viewers**);
this is one way to put them together — two dishes of one experiment, segmented with one
workflow tuned per dish, compared on one plot.

1. **Input page.** File → New gives the four standard pages, Image Input active. Load the
   file: its card lands here, published as a **Page Output** named after the file. For two
   dishes, Split Positions and wire each position into its own Page Output (one placed by
   hand is named `out`, `out2`, … — rename them `dishA`, `dishB`). To see the dish names in
   the final table, type the same text in each Output's **Condition** — a typed condition
   survives every blank Output after it.
2. **Refinement page.** Open the Image Refinement page (the switcher, or `Ctrl+PgDn`): it
   arrives with a **Page Input** reading the newest Output — set its **Source** to
   `Image Input · dishA` → Gaussian Blur → Threshold → a Page Output named `mask` (the
   Ready-to-run block on Threshold offers *+ Page Output*; rename it). Or let the start
   card's *Smooth & threshold* button fill the page and set its Source.
3. **A variant.** The switcher's *Duplicate as linked page*. On the copy, change Threshold's
   level and point its Page Input at `dishB` — both become that page's **overrides** (a bar
   on the row). Adding or rewiring a node there is refused: edit the master, and both follow.
4. **Processing pages.** Open the Image Processing page. Its Page Input arrives bound to
   the NEWEST Refinement page — the linked copy from step 3 — so set its Source to
   `Image Refinement · mask` first → Connected Components → Measure → Page Output `cells`
   (or *New page… ▸ Page recipe ▸ Label & measure*). Duplicate it as a linked page — or
   *New page… ▸ Linked to a master page* — and point its input at
   `Image Refinement (linked) · mask`.
5. **Analysis page.** *New page ▸ Analysis*: two Page Inputs (`Image Processing · cells`,
   `Image Processing (linked) · cells`) → **Table Concat** (a `condition` column names each row's
   source) → **Table Aggregate** (Table `combined` — Table Concat passes the first input's own table on too — Group by `condition,t`) → **Plot XY** (Table `summary`,
   X `t`, Y `area_mean`, Group by `condition`) → **Export Figure** (SVG for the paper).
6. **Look.** Double-click any card to see it. A pull reaches back across pages, and a result
   one page already computed is reused by every page that reads it — the Console shows those
   steps as cached. Pop the Viewer out with **⇱**, open a second with **+** to compare.
7. **Save.** One `.nd2graph.json` holds every page (§13); the panel arrangement comes back on
   the next launch by itself.
8. **Send it out.** *Graph ▸ Publish as a LabLink recipe…* on the Analysis page publishes the
   page together with every page it reads, as one graph, so a remote run computes exactly this (§17b).

---

## 2c. Figures — the Analysis page is a figure (V5.00)

Since V5.00 an **Analysis** page is not a node canvas: it opens the **Figure Editor** — a
journal-sized page you place things on. What it can show is whatever the pages before it
*publish* as Page Outputs, read from their metadata before anything is computed.

**The Analysis workspace** (2026-11-05). Showing an Analysis page gives the page the whole
centre: the docked **Viewer**, **Playback** and **Channels** panels step aside (hidden, not
closed — a floating one stays where you put it), the **Nodes** panel on the left shows the
figure's **Sources**, and the **Properties** panel on the right shows the **Figure widgets**
palette over the selected item's properties — the figure's own versions of the node
palette and the parameter form. Switch to any graph page and everything comes back at the
size it had; View ▸ Reset layout does the same. (Ctrl+Space, the maximized canvas, is the
graph page's version of the same idea.) The **Figure widgets** are one button per thing the
page can hold — *Images*: Image, Montage, **Zoom-in** (a popout of the selected image's
centre, magnified beside it, with a dashed box on the parent and leader lines that follow
it; Alt-drag a box on an image to choose the region yourself), Twin; *Annotate*: Text,
Letter, Scale bar, Box, Line, Arrow, Measure; *Keys*: Colour bar, Histogram, Legend; *Data*:
Chart, Table, Data block; *Controls* (2026-11-07): **Playback**, **Channels**, **Overlays**,
**View** — the panels of the interactive page, item 9b below. A button is enabled when what
it needs is there — an image selected on the page, an image or a table published upstream
— and its tooltip says why otherwise; Image, Montage, Chart, Table and Data block open a
menu when several sources qualify. A widget placed from the palette is exactly the item a
drag, the Properties form or a template would have made. **Right-click** anything on the
page for its menu (an image: zoom-in, twin, colour bar, histogram, legend, movie, *Link to
a panel*; a chart: its axes, title, legend and plot cards; a panel: what it drives, its
kind; everything: bring to front / send to back, duplicate, delete; the page itself: add,
fit, re-letter, preview). While you drag an item, cyan **guides** show where its edges or
centre line up with another item's or the page's. The toolbar's **▶ Preview** shows the
page as its interactive export in the page's place and **Interactive HTML** writes it —
item 9 below.

1. **Start.** An empty Analysis page asks *What do you want to make?* — Overlay, Montage,
   Plot, Plot + Overlay (Table and Movie arrive later). Each card says what it needs and
   what the upstream pages carry. Pick one, or press one of the image sources listed under
   it. *Plot* places a histogram of the first table's first measured column (`area` when
   the table has it) — something drawn at once, to edit from. Under the goals, **figure
   templates** (V5.00 step 6): *Segment & measure summary*, *Tracking summary*, *Strain /
   speed field panel*, *Standard curve*, *Plate overview with popout* — each a whole page
   whose slots are filled from what the upstream pages carry (a template whose need is not
   upstream is greyed, its tooltip saying what it needs). Your own templates live in
   `~/.nd2studios/figure_recipes/` (`panel.save_as_recipe`) and shadow a built-in of the
   same name.
2. **Sources** — in the **Nodes** panel on the left while the Analysis page is shown —
   lists every Page Output of the pages before this one, grouped by page, with what each
   carries: the image and its channels, the label / point / track
   tables and their columns, the measured fields. **Drag a source onto the page** to place
   it as an image (double-click does the same); **drag a table or a column onto an image**
   to draw it over that image as a layer.
3. **Compute sources** pulls what the figure reads and is not yet in hand — a payload-only
   pull: the Viewer stays where it was. Nothing is computed until you ask.
4. **Items.** Move and resize with the mouse (an image keeps its aspect); arrow keys nudge,
   Delete removes. **Alt-drag a box on an image** to make a **popout** of that region: a
   new image item showing it magnified, with a dashed box on the parent and leader lines
   that follow the popout wherever you put it. **Twin** (Properties) makes a second copy
   sharing the region, frame and channels — give the twin other layers (a speed heat layer
   over the same cells). **Share display range** on a multi-selection gives every image one
   window per channel. The page **cursor** (M / T / Z in the toolbar) drives every image
   whose frame reads *page cursor*.
5. **Properties** — the **Properties** panel on the right, under the Figure widgets —
   edits the page (preset size, dpi, font, type size, palette, dark page, snap grid, letter
   style) or the selection: an image's source, frame, flips, scale
   bar, time stamp, channel labels, its channels (colour, window: auto percentiles / the
   Viewer's window / typed / shared, gamma, label) and its layers (labels outline / fill /
   ids, points, tracks with a tail, a field column as a heat map with series / frame /
   typed / **0–1 of a maximum** limits, vectors, a voxel wash, mesh sections, the
   correlation grid). A colour bar, a histogram of a channel with its window marked, a
   standalone scale bar, text, a letter, an arrow, a line, a shape and a measurement line
   are items of their own.
6. **Charts** (V5.00 step 4) are items like any other, drawn from the tables a source
   carries: XY (scatter / line, grouped, with error bars or a band and a linear / power /
   exponential / Langmuir fit), time series on the frame clock, bars with SEM / SD / CI,
   distributions (histogram, KDE, box, violin, ECDF, strip, SuperPlot) with a test and its
   brackets, heat map, hexbin density, MSD and survival from a track table, a rose of
   angles. **Drag a column onto a chart** to make it the chart's Y (or value); the chart
   form in Properties picks the kind, the source or data entry, the table and the
   columns, the draw mode, error, fit, test, axis labels and ranges, legend and colour
   map. **Double-click a part of the chart** (2026-11-07) to edit that part in place: the
   **x axis** or the **y axis** (the band of tick labels and the axis label) opens a card
   with what the chart *reads* — the Page Output or data entry — the table on it, the
   column the axis stands for, its label, log scale and range (the y card adds the error);
   the **title** opens the title and the chart kind; the **legend** what groups and colours
   the series and where the legend sits; the **plot** the draw mode, error, fit, test,
   bins and colour map. Every control is the Properties form's own, so an edit commits
   with undo and the card follows the document (a kind change shows that kind's fields).
   Charts draw with open spines (left and bottom only) and a faint horizontal grid by
   default; the page form's *Chart axes* and *Chart grid* box them or clear it, and markers
   carry a thin halo in the page colour so overlapping series stay readable. **Hover a
   marker** of an XY chart: the status line reads the point's data and
   its object id, and that object is ringed on every image of the same source on the
   page (or on the targets of a *highlight* link) — the plot and the image read the same
   result. **Filter / summarise** on a chart gives it a **data entry**: its source's table
   kept where up to four `column op value` terms hold, summarised one row per group
   (group by `t` for one row per frame, `condition, t` per condition and frame) with mean,
   median, sum, min, max, count, std or sem of a column. A data entry compiles into the
   page's hidden graph as real nodes (Table Concat for pooled sources → If/Else → Table
   Aggregate) and is fetched by *Compute sources* like a source — nothing is computed
   until you ask, and the memo keeps what was.
7. **Tables and legends** (V5.00 step 5). The *Table* goal — or *Reads* on a new table
   item — places a **summary table** of a source's table or a data entry: the columns you
   name (blank = every measured one) reduced per value of *Group by* with n, mean, SD,
   SEM, median, min, max or sum, formatted for print (*Fit to content* sizes it to its
   rows). **Legend** on an image adds a shared legend of its channels (a swatch in each
   colour) and layers (an outline, a marker, a line, a colour-map ramp with its limits).
   The Viewer's **→ Page** button (*Capture view → page*) places what the Viewer shows —
   its frame, its visible region, its active channels with the windows and colours you
   set there — as an image on the figure page below (one is added when the workspace has
   none). The node must be published as a Page Output; the figure reads only those.
8. **Paper-readiness.** The page form lists the **checks** (a missing scale bar, an inset
   with no box, a red / green merge, twins that do not share a display range, an
   unlabelled colour bar, type under 6 pt, letters out of order) with a button that
   selects the item. **Re-letter panels** letters every panel in reading order (a popout
   is part of its parent's panel); **Style sync** applies the page preset — *paper* (8 pt,
   1 pt lines), *talk* (14 pt), *poster* (18 pt), *dark* — to the page and clears every
   item's own type size and line width back to it. Chart palettes are validated: on a dark
   page black is lifted and a grey ramp re-spaced, so every series stays visible.
9. **Export ▾** writes PNG / TIFF at the page's dpi, SVG (text stays text, outlines stay
   paths) or PDF (fonts embedded). The preview and the export are one set of lines.
   **Interactive HTML** (2026-11-05; the toolbar's own button, also under Export ▾) writes
   the page as one self-contained file with every image item **live** — the reader scrubs
   T / Z / M, re-windows, toggles the layers and reads pixels inside the page's layout, a
   popout with its parent
   ([§11](#exporting-an-interactive-html-view--export-html--html-and-export--interactive-html-2026-11-05)).
   On that page (2026-11-07) every live image and every chart has a **⋯** in its top-right
   corner (also the right-click) that lists what it can do: for an image, **Playback**
   (scrub and play M / T / Z), **Channels & LUTs** (a histogram per channel with its
   window, gamma and colour), **Overlays** (the layers and their looks), **View & export**
   (fit, 1:1, save PNG, scale bar, timestamp), the pixel readout, split channels — each
   panel opens as a floating card beside the image that you drag by its header and close
   with ✕; for a chart, the values as CSV, the chart as SVG, and each series to show or
   hide. Charts are **drawn live** on the page from the same geometry the editor paints:
   hover a marker for its values (and its object id), click a legend entry to hide that
   series. **▶ Preview** beside the button builds that export at a preview budget (512 px
   per image, 150 MB in all — a few seconds) and shows it **in the page's place**, so you
   scrub and re-window exactly what a reader will get; the bar above it says when it was
   built and goes amber when the page is edited under it (**↻ Rebuild**), **Open in
   browser** shows the same file there, **Save as…** writes the export at the page's full
   resolution, ✕ returns to the page. The preview is off while you edit: the links between
   panels and images (item 9b) show on the page and not on the export. The preview is a
   QtWebEngine view; without QtWebEngine (or with `NODELAB_WEBVIEW=0`) the file opens in
   your browser instead and the page stays.
9b. **Panels on the page** (2026-11-07). The *Controls* widgets place the same four panels
   **on the page** as items — **Playback**, **Channels**, **Overlays**, **View** — so the
   export carries them where you put them, driving the images you tie them to. A panel has
   a **port** on its right edge: drag it onto an image to link them (a cyan connector shows
   the link on the page; it is editor furniture and never exported), or tick the images
   under *Drives* in Properties, or right-click an image → *Link to a panel*. One Playback
   panel linked to two page outputs of the same frames — a labels image and a tracking
   image — scrubs and plays **both** on every axis they share (the strips cover the
   frames the images have in common; an image without that axis stays put); a Channels
   panel linked to several images re-windows them together. Placing a Control with an
   image selected links it at once. On the page the panel is drawn as the HTML page will
   draw it (the strips with the page cursor on them, the histograms with their windows);
   the PNG and PDF exports leave its rectangle empty — a control is not a picture.
   Properties: the kind, a title, the axes a Playback panel offers, its frames per second.
   **Bundle** writes the PNG and an SVG plus, beside them, `<stem>.figure.json` (the
   document), `<stem>.legend.txt` (the generated legend paragraph — objective, pixel
   size, z step, interval, channels, scale bars, display ranges, what each panel shows),
   `<stem>.provenance.json` (each source as `<page>:<name>` with its run id, lineage,
   the file it came from with size and mtime, the display windows, the app version, the
   figure digest) and `<stem>.data/` with a CSV of the values every chart, table and heat
   layer drew.
10. **Report, movie, keyboard** (V5.00 step 7). The *Report* goal and **Export ▾ →
    Report** write the bundle plus `<stem>.html` — the picture, a caption per lettered
    panel written from what it shows (source, frame, channels, overlays, scale bar; a
    chart's columns, fit and test; a table's statistics), the legend paragraph and the
    provenance table — and `<stem>.report.pdf` printed from it. **Movie…** on an image
    (or the *Movie* goal) makes an Export Movie of its source on a new Free page — its
    channels with the windows the figure drew them with, its first layer, its position
    and projection, its decor as annotations — and opens the Movie Editor on it; the
    figure page is untouched. Keys on the page: arrows nudge (Shift: 5 mm), Delete
    removes, Ctrl+D duplicates beside, Ctrl+A selects all, Esc deselects, Ctrl+Z / Ctrl+Y
    undo and redo, Home fits the page, 0 shows it at 1:1, Ctrl+plus / Ctrl+minus zoom.
    An export reads every image at the budget its page size and dpi need — a mosaic
    through the pyramid level that resolution can show — and a montage splits its budget
    over its tiles, so a 500-frame montage composites 500 thumbnails; a source without a
    pyramid is strided, never interpolated.
11. **Without a window** (V5.00 step 6): `python -m nodelab_v2.figure_render
    file.nd2graph.json --out fig.png [--page NAME] [--dpi 300] [--svg] [--bundle]` renders
    a figure page under the offscreen platform through the same editor and exports the
    same drawing — a loader with a file path is ingested as the app ingests it, a loader
    with no path draws the synthetic stack. `--write-job job.json` writes the **figure
    job** (the composed graph, the figure, its run ids, a seed per loader) and `--job
    job.json` renders one. A figure page published as a **LabLink** recipe ships its
    figure; the worker renders it with that command in a subprocess and returns the PNG
    as the run's `figure` artifact, the bundle beside it.
12. The figure is saved **in the page** of the `.nd2graph.json` file; the status line lists
   the paper-readiness checks (a missing scale bar, an inset with no box, a red / green
   merge, twins that do not share a display range, an unlabelled colour bar). A V4 file's
   Analysis page that held nodes opens as a Free page named *(graph)*.

---

## 3. Your first graph in five minutes

1. **File → Load ND2/TIFF file…** (`Ctrl+L`), pick a file (or Ctrl/Shift-select several).
   A source card appears per file, titled with the file name, carrying one output socket
   **per channel** plus an *All channels* output. No pixels have been read yet — only
   metadata.
2. Drag **Gaussian Blur** from the palette onto the canvas. Wire the source's `ch0`
   output into its `data` input.
3. Select the Gaussian node. In the Inspector, note that `sigma` is in **µm** and shows an
   **auto** value derived from the file's own calibration. Type over it to pin it.
4. Add **Threshold** → wire it after the blur. Leave `method` at `otsu`.
5. Add **Connected Components** → wire it after the threshold.
6. Add **Measure** → wire it after the labels.
7. **Double-click the Measure card** (or select it and press `F5`). The engine walks
   backwards, computes only what is needed, and the Viewer opens with the result; the
   Spreadsheet fills with one row per label.
8. **Ctrl+E** exports that table to CSV / Parquet / Arrow.
9. **Ctrl+S** saves the graph as `*.nd2graph.json`.

Now change `sigma`. Only the blur and everything downstream of it recompute — the source
ingest is memoized. That incremental behaviour is the whole point of the engine.

---

## 4. Loading data

### File → Load ND2/TIFF file… (`Ctrl+L`)

Reads **metadata only** and drops a pre-configured `io.load` source node — **one per file
you pick**. The dialog is multi-select: Ctrl-click or Shift-click (or `Ctrl+A`) to load a
whole set at once, and the cards stack in a column at the centre of the view, each one
selected and ready to wire. A file the reader refuses doesn't cost the rest of the
selection — the readable ones load and the failures are listed together afterwards.

Per source node:

* **Axes** are normalised to canonical `(M, T, Z, C, Y, X)`, inserting size-1 axes for
  absent dimensions.
* **Calibration** is parsed into the engine's vocabulary: `pixel_size_um`, `z_step_um`,
  `dt_s`, `channel_emission_nm`, `objective_na`, `objective_magnification`, `bit_depth`.
  Every metadata-intelligent parameter in the graph re-seeds from this immediately.
* **Channel display** (names, emission λ, colours) drives the per-channel output sockets,
  their wire tints, and the Viewer's channel buttons.
* ND2 pixels are read through `nd2.ND2File.to_dask()`; TIFF through `tifffile` (first
  series, best-effort calibration from the TIFF tags).

**Pixels ingest lazily on the first pull.** The first pull writes a planar-block `.b2nd`
store next to the file and re-opens it lazily thereafter, so subsequent runs skip the
conversion. Expect the first pull on a large file to be slower than the rest.

### Ingesting: double-click a source card

You don't have to wait for a pull to discover that cost. **Double-click a source card** and
it resolves that one file right away — on its own worker, showing its own progress on the
card, with the rest of the app still usable. When it lands, that card opens in the Viewer.

What "resolves" costs depends on the card's **Access** mode ([§4](#loading-a-file--the-access-mode)):
on the default, **Direct**, this is near-instant (open + a quick pixel check, no copy) no
matter how large the file is. Only **Auto** (when it decides to) or **Ingest** actually
write a `.b2nd` store, which is where the rest of this section's "minutes for a big series"
applies. The mechanism below — its own worker, one job per file, several at once, sharing
across duplicate cards — is the same either way.

**Several ingest at once.** Double-click each of the files you just loaded and they all go
together (up to `NODELAB_INGEST_WORKERS`, by default 4 or fewer on a small machine; the rest
queue and start as slots free). **Run → Ingest all source files** (`Ctrl+I`) does the whole
graph in one command, and a source card's right-click menu has *Ingest this file now*.

This is a separate lane from pulling. A pull is one-at-a-time and latest-wins — the right
model for "show me this node", and the wrong one for putting five ND2s on disk, because the
second file could not start until the first had finished. An ingest is per-file and
order-free: its only result is a store on disk plus a cached provider, both keyed by the
file's path, so it keeps whatever you do to the graph meanwhile.

Notes:

* Only the card you double-clicked **last** opens in the Viewer when its file lands. The
  others just finish — five files landing minutes apart would otherwise each grab the pane.
* A single *click* (click-to-preview, always on while the canvas is maximized) never starts
  an ingest. It says the file isn't ingested yet and leaves it alone.
* Two cards naming the same file share one ingest and finish together — two writers on one
  `.b2nd` store is exactly how a torn store gets made.
* A pull that reaches a file already ingesting in the background waits for it and takes the
  result rather than starting a second copy.
* A failed ingest marks its card red, reports the reason, and stays retryable.

**A pull only ingests the files it actually needs** — the sources in the pulled node's
upstream closure. Files sitting on the canvas that this chain doesn't touch cost nothing.

### Loading a file — the `Access` mode

Every source card has an **Access** mode in the Inspector, and it defaults to reading your
file in place — no copy, nothing written, usable the instant you pick it:

| | |
|---|---|
| **Direct** (default) | Read the `.nd2` in place. No copy, no store, usable immediately. |
| **Auto** | Decide per file, the moment it is actually opened — see below. |
| **Ingest** | Always copy the file into a `.b2nd` store, compressed, with a display pyramid. |

Direct opens in seconds no matter how large the file is, because nothing is written. An
uncompressed ND2 stores its frames as a flat block, so the app memory-maps them and a
plane costs about one disk seek. Measured on the lab's 453 GB 640 series (54 positions ×
74 timepoints × 54 z, 1024², 12-bit):

| | |
|---|---|
| opening the file | **3.2 s** (versus hours, and 340+ GB, to ingest) |
| scrubbing z or t | ~1 ms per plane (~950 fps) |
| jumping between positions | ~5 ms per plane (~200 fps) |
| written to disk | **nothing** |

Everything downstream behaves exactly as it does for an ingested file — the same nodes, the
same Viewer, the same 2D/3D lever, the same spreadsheet.

**When to move off Direct.** Direct has no stored pyramid, so each zoomed-out view is
reduced from full-resolution pixels on the fly. That is free on 1024² planes and not free
on very large ones: a 6247×4506 plane costs ~275 ms direct against ~4 ms from a store. If
your planes are huge, or a file already has a store sitting next to it from an earlier
session, switch Access to **Auto** or **Ingest**. The rule of thumb is the size of one
**plane**, not the size of the file.

**If Direct is refused**, it is ND2-only, and only for uncompressed ND2s: a TIFF, or a
compressed or legacy ND2, has to decode a whole frame per read, which is what a store does
better anyway. The card tells you which case you hit and names the fix — switch that card's
Access to Auto or Ingest.

**What Auto does**, in order: if this file already has a store on disk, use it — full stop,
no space check, because a copy that already exists has nothing left to protect against.
Otherwise, estimate what a fresh ingest would need (pessimistically — no compression
credited, so it only ever *overestimates*) and compare it against the free space on the
destination drive, with a margin (25%, or 5 GB, whichever is larger) so "just barely fits"
still reads as "does not". Room to spare → **Ingest**. Not enough room → **Direct**. Auto
is the mode to reach for on a file you already ingested once, or whenever you would rather
the app weigh the trade-off than do it yourself — it also decides once per file per
session, so freeing up disk space or deleting a store mid-session does not move an
already-resolved card; switch Access away and back to force a re-check, or reopen the file.

**Getting the best of both** on a series too big to ever fully ingest: add a **Crop** node
to keep just the positions and timepoints you are actually working on, and **Dock** that
(§12b). The dock bakes only that subset to disk, so you get a compressed, pyramided, fully
cached store of the part you care about without ever copying the file you don't.

### Several files in one graph

A graph can hold as many source nodes as you like, and they're independent all the way
down: each `io.load` keys its own provider and its own `.b2nd` store by the file's absolute
path (so two files sharing a basename in different folders never fight over one store), and
each is memoized separately — re-pulling a branch fed by file A doesn't touch file B.

Where they come back together:

* **`view.overlay`** composites a second file onto the one you're viewing, placed by stage
  coordinates and focus rather than by pixel index (it needs the placement metadata ND2
  carries and TIFF doesn't — it says so rather than guessing). **Every file of one
  experiment** can be laid together this way (2026-09-30), one Overlay per added file,
  chained primary → primary:
  * **Different frame rates.** `T pairing = rate` pairs a series recorded at n× the
    primary's rate (read from `dt_s` / the frame clock and snapped to a whole ratio, or
    typed as `Rate`), and the Viewer's **▶ Play all** then plays that source n frames per
    primary frame. On a **union canvas** each file instead keeps its own M/T/Z strips in the
    Viewer (see *The Viewer → A union canvas gives every source its own axes*).
  * **Different Z steps.** `Z sampling = linear` blends the two bracketing planes of a
    coarser stack, in the Viewer and in a `resample` bake alike; `nearest` (default) only
    ever shows planes that were acquired.
  * **Frames you know go together.** Step a source with its own ◀ ▶ buttons in the Viewer's
    source strip, then **Pin T** / **Pin Z**: the pairing runs through every pin from then on
    (one pin re-anchors, two or more also fix the rate or axial scale between them). Pins are
    stored on the Overlay (`t_pins` / `z_pins`) and listed in its inspector, one ✕ each.
  * **Files that don't overlap on the stage** (another well, no stage log): `If unplaceable =
    align_centres` lays them centre-on-centre at true pixel size; anchor them with the
    two-click **Nudge** pick (a feature in the primary, then the same feature in the
    source).
  * **Labels and LUTs.** Each source's `Label` names it on the channel strip, and each
    source keeps its own independent LUT wherever the chain is viewed.
  * **Files that share NO field — one view anyway.** Adjacent regions of a well, or several
    wells, overlap nowhere, and a normal Overlay onto any one of them draws the others
    nowhere: the primary defines the canvas. Set the Overlay's **`Canvas = union`**: its output
    becomes one blank field over BOTH files' fields, each drawn exactly where the stage put it
    (the primary too, as a source with its own LUT). Chain more union Overlays and the canvas
    grows — `File A → Overlay(B, union) → Overlay(C, union)` puts all three in one view. The
    **Experiment Canvas** node (`view.canvas`) builds the same canvas from N wired files at
    once, for chaining ordinary Overlays onto.
* **Correlation / DVC reference inputs** take a separate file as the undeformed reference
  frame.
* Otherwise the branches stay independent — the Viewer and Spreadsheet show whichever node
  you last pulled, so you compare files by pulling each branch in turn (or by exporting
  each one and joining the tables outside).

The Viewer's hover readout deliberately withholds its "raw" column when a node has **two**
sources upstream — there is no single raw file to attribute the value to.

### Grouping files into one bundle

Picking more than one file asks whether to load them as **separate cards** (the default
described above) or **grouped into one bundle**. Both are ordinary; they build different
graphs, which is why it asks rather than guesses.

* **Separate** is for files with different *roles* — a reference and a sample, two channels
  to merge. You wire them up yourself.
* **A bundle** is for *replicates*: the same acquisition of several wells or dishes that you
  want treated identically and compared. It is ONE card carrying every file, so you build
  one pipeline instead of N copies, and it draws as a **stack of cards** with `5 FILES` on
  its eyebrow so a bundle never reads like a single source.

A bundle lays its files end to end on the **multipoint (M) axis**: three single-position
files become one three-position series. Everything downstream then works unchanged, because
`m` already means "one acquisition site" everywhere in the app — the Viewer's M strip walks
between the files, and per-position nodes treat each one independently.

**The members must share their channels and their `(t, z, y, x)` geometry.** An axis cannot
be ragged, so this is checked against the file headers *when you group*, and a mismatch is
refused with the file and the axis named, offering separate cards instead. Channel *names*
are compared too, not just the count: two files with `[DAPI, GFP]` and `[GFP, DAPI]` would
otherwise stack quietly and put two different stains in one results column. From **File →
Load file sequence…** the separate-cards fallback still builds the series: the cards are
wired into a **Timeseries Builder** in pick order, which accepts files that differ on the
axis being built. Different frame counts (8, 8, 8, 7, 7) are the usual reason a sequence
cannot share one card.

**Each file keeps its own positions and clock.** The bundle's stage log (`stage_xy_um`,
`stage_z_um`), point names and per-frame clock (`source_frame_time_jd`) are concatenated
across its files, position by position. Stitch by stage, the Viewer's stage readout and a
Timeseries Builder after the card therefore see every file's real coordinates and times,
not the first file's.

**Exports name the file.** Every table a bundle produces gains a **`file`** column, sitting
immediately before `m`, naming the source of each row — so one CSV holds every replicate and
stays sortable by file. (A single-file load is unchanged and gains no column.) Where two
members share a basename, the label keeps enough of the folder to tell them apart.

Two things to know:

* A node that pools statistics over the whole dataset pools **across files** in a bundle —
  `analysis.threshold` with `scope="dataset"` derives one level from every file's pixels.
  That is the same widening `scope` has always meant for positions; the per-plane default is
  unaffected. If you want each file thresholded on its own pixels, leave `scope` alone.
* A node that *collapses* M — `util.stitch` — has no per-position identity left afterwards,
  so the `file` column retires rather than naming an arbitrary member. Stitching a bundle
  treats its files as tiles of one mosaic, which is almost certainly not what you want.

### The time axis after a T change

A series says when its frames were taken in up to three ways: the **per-frame clock**
(`frame_time_jd`, which every ND2 carries), the **frame interval** `dt_s` (one number), and,
only after an uneven cut of a series that has no clock, **per-frame seconds**
(`frame_time_s`). Every node that changes T rebuilds all three by one rule (2026-10-16):

| Node | Clock / per-frame times | `dt_s` |
|---|---|---|
| Crop (frames), Select Frame, Trim, Batch's `trim` alignment, a zone's per-frame slice | follow the kept frames | kept for a contiguous run; multiplied for an even stride the clock bears out; the clock's own step if the source paused; **dropped** when the kept frames are unevenly spaced in time |
| Timeseries Builder, Merge onto T | concatenated (per-frame seconds are not: each file's are on its own timeline) | kept only if every step, **the gaps between files included**, matches it; the clock's step if they are all even (so single-frame files gain one); dropped otherwise |
| Stack (T→1) | dropped | dropped: the fused frame is no single moment |
| Time Shift | unchanged: the grid is the same, only the content moved on it | unchanged |

So `dt_s` is present only where it is true of every step. Where it is absent, readers use
each frame's own time. **Speeds and velocities** (Object Metrics, Object Field, Track Field,
PIV) divide each step by its real gap, and the **Viewer timestamp, the T strip, Plot Time
Series and Export Movie** show real elapsed times. A rate node refuses only a series with
neither an interval nor per-frame times, and its `Frame interval` socket still overrides
both. Two things this does not cover: an ND2 whose own acquisition paused still gets `dt_s` =
the median of its timestamps at load, and a parameter typed in seconds that a node converts
to frames still needs `dt_s`.

### Per-channel output sockets

`io.load` and `channel.split` grow one synthetic output socket per channel (`ch0`, `ch1`, …).
These are a GUI convenience: at run time each `chK` wire is rewritten into a real
`channel.select` tap with `channels=[K]`, so the engine sees an ordinary node. The `out`
socket carries the full multi-channel bundle.

### A stream knows where it came from (V4.00 steps 11g–11h)

Take the `2 · Cy5` socket into a Gaussian and the Gaussian's sockets no longer read `data`
and `out`: they read **`Cy5`**, its dot is tinted Cy5's colour like the wire, and so is every
card after it — the Threshold, the Label, the Measure, the Page Output, and the Page Input on
the next page. A stream carries three things about itself, and every Dataset socket prints
the ones that hold:

* **the channel(s)** it is of the file's — `Cy5`; two read `DAPI · GFP`, three or more
  `DAPI +2`; the dot is tinted like the wire;
* **the position(s)** it is of the file's — past `1 · B03` on a Split Positions card the
  cards read `B03` (and `B03 · Cy5` with a channel tap too), before and after any page
  boundary; a file without point names reads `m1` — the position's index **in the file**,
  which the stream remembers however far it travels (V4.00 step 11i);
* **the name you gave it** at the Page Output it last came through — the variable
  (`control`) or the item (`mask_cy5`) — on every card of the next page, with the position
  and the channel added only where the name does not already say them: `control · B03 · Cy5`,
  but `mask_cy5 · B03`, and just `mask_cy5` on a one-field file.

On a **generic** socket (`data`, `out`) that identity REPLACES the name; on a socket with a
**role** of its own (`raw`, `reference`, `areas`) it is added — `raw · DAPI`: the name says
what the wire is for, the identity what it carries. The **full bundle** is not a channel and
the whole file is not a position: a card fed everything, on the page the data entered on,
still reads `data` / `out`, exactly as its wire is not tinted. A **synthetic** socket keeps
its own label (`0 · DAPI`, `1 · B03`, `mask only`, `item · cells`): the identity is on the
`out` above it. Hover any Dataset socket for the words: `channel: Cy5 — 1 of 3 channels`,
`position: B03 — 1 of 4 positions`, `named: control — by the Page Output it came through`.

**A Page Output names itself from its first wire** while its name is still the placeholder
(`out`, `out2`) or blank: the position (`B03`), the channel (`Cy5`), a part (`mask`), a
node's title (`gaussian_blur`; `gaussian_blur_b03_cy5` on a one-position, one-channel
stream) — the same name an item takes — made unique like any name (`B032` for a second
Output on the same position). A name you typed is never replaced, and a page already reading
the placeholder follows the rename. So an Output per position on Image Input reads `A01`,
`B03`, `C07` without typing a thing; rename any of them in its Name field and the next
page's cards follow. The names travel on the data itself: the file's channel and position
names ride the source envelope and every `channel.select` / position tap narrows them with
the axis, so this holds through any depth of pages — and a graph saved by an older build gets
them back on its first pull.

### One kind of data at a time — part sockets (V4.00 step 11f)

A node's `out` carries everything it has: after a Threshold the image AND its mask, after
Label the image, the mask and the labels (a label raster with its measurement table). **Any
card whose output carries more than one kind of data also offers each one on its own
socket**, below `out`: `image only`, `mask only`, `labels only`, a point or track table by
its name. Wire `out` to pass them **combined**, a part socket to pass that one **separately**:

* `image only` — the image, with no masks, labels or tables.
* a mask, a label set or any other raster layer — that layer alone, **as the wire's image**
  (a mask is a 0/1 image, labels an integer one), so a Viewer shows it and a filter can work
  on it, and still under its name, so a node that reads `mask` or `labels` finds it. A label
  part keeps its table. Its values are not the camera's counts, so `bit_depth` is dropped.
* a table-only part (points, tracks) — the table alone, with no image: the Spreadsheet
  shows it, a plot or table node reads it; a Viewer has no picture to show.

The sockets appear only when there is more than one kind to choose from, and follow the
wire: wire a different branch in and they change. At run time each part wire becomes a
hidden `data.part` tap (shared by every wire leaving that socket, never copying an array).
Anything downstream sees only that part — its menus offer only that layer and its columns.

### No file? You still get a working app

An `io.load` node with an empty `path` falls back to a deterministic synthetic source
(`1×1×5×2×512×512`) with real-looking calibration — so the whole GUI, every node, and the
derive pills work out of the box. The welcome card's *Example graph* button builds an
8-node demo chain on it.

---

## 5. Building graphs

### Placing nodes

* Palette **double-click** → placed at the view centre.
* Palette **drag & drop** → placed where you drop it (a drop that lands on the welcome
  card is forwarded to the canvas beneath).
* **Drop a node onto an existing wire** → it **splices** in (the wire is rerouted through
  it). Refused cleanly on value/field wires.
* Drag from a socket and **release on empty canvas** → the **link-drag search** popup opens,
  filtered to ops with a compatible socket; picking one places it there and connects it.

### Wiring

* Press a socket and drag; the target socket rings **green** (valid) or **red** (invalid —
  wrong type, wrong direction, or it would create a cycle).
* `DATASET` pairs only with `DATASET` (the thick main wire). Value sockets connect on an
  exact type match or an implicit conversion (bool→int→float, scalar→vector broadcast,
  vector→colour). Vector arity **widens only** — 2→3 pads the axial component with 0, and
  3→2 is rejected.
* A second wire into a **non-multi** input **replaces** the existing one (Blender behaviour).
* Pressing a **connected** non-multi input **detaches** the wire and re-drags it from its
  source.
* Field sockets draw as a **diamond**, plain value sockets as a circle, Dataset as a large dot.

### Wire colours and domain chips

Dataset sockets carry a **domain rail** — small chips (`VOX`, `LBL`, `PT`, `TRK`, `MSH`, …)
naming the attribute domains present on that wire. Wires are tinted by domain, and a node
whose required domain is **missing upstream** paints a red validation chip. That is your
at-a-glance answer to "why does Measure complain?" — on `Members = label` it needs `LABEL`,
and nothing upstream produced labels.

The rail follows the node's **current mode**, not its node type. Measure itself is an example:
`Members = label` asks for `LBL`, `Members = point` for `PT`, and only the image domain is
required in both. Voronoi Cells requires a
Label instance under `Bound = per_region`, a bare Voxel raster under `mask`, and nothing but
the seed points under `frame`, so its chips change as you move that dropdown. Same for Track
Objects / Object Metrics / Object Field (Label vs Point per `Target`), Tessellate (per
`Boundary`) and Transfer Structure (the union of its From and To domains).

### Converging two branches

Most nodes take one Dataset wire, and everything a node reads normally rides on it — segment,
then detect, then measure, all in a chain. Two nodes take a second wire for **pixels**
(`Raw` on Measure and Histogram Threshold: find objects on the enhanced image, report the
intensities the camera actually recorded) and DVC/DIC take a `Reference`.

**Voronoi Cells takes a second wire for a second domain.** Its dots are a Point table and its
areas are a label raster, and those usually come from different branches — nuclei detected on
one channel, cell bodies segmented on another — which one wire cannot carry. So:

* **`data`** — the seed dots. This is the primary: calibration and metadata come from here.
* **`areas`** — the branch carrying the layer to clip the cells to. Optional; leave it
  unwired and the area layer is read off the main wire exactly as before.

The `Area layer` picker follows whichever wire is supplying the areas, so it offers the names
that are actually there — click the pill on the card (or the field in the inspector) and pick
from the list rather than typing.

The two branches must address the **same voxels**. A lateral crop, a resample or a drift
correction on one side and not the other is refused rather than silently clipping every cell to
the wrong place. What is *allowed* is anything that collapses an axis both sides have reduced to
one: **a Z-projection on one branch and a single-plane Z-crop on the other is fine** (neither
moves a Y/X address), as is taking the two branches from different channels. Enhancement steps
in between are fine too — that is the point of a second wire.

Wiring `areas` while `Bound` is `frame` is refused, since `frame` reads no area layer at all.

**What you see when you view the node.** A node's payload is built on its **primary** wire, so
Voronoi Cells shows the *seeds'* branch — its image, and any layers that branch carried, which
for a segmented seed chain includes a raster usually called `labels`. That is **not** the area
layer, even though the name matches. To see a territory against the region that bounded it,
overlay **`voronoi_areas`**: the node copies the area raster it actually used onto its output
under that name (`<Output layer>_areas`, absent under `Bound = frame`).

**Both channels are drawn.** The `areas` wire is a viewer *source*: its image composites under the
seeds' one, so viewing Voronoi Cells shows the Red field and the UV field together, placed
field-for-field (the node has already verified the two branches address the same voxels). For
finer control over blend mode, opacity or a wipe, insert a `view.overlay` node — that is still
the explicit way to say how two images combine.

This is opt-in per socket, so the second inputs that are *not* a different channel stay invisible
by design: Measure's `Raw` is the unenhanced version of the same pixels, and DVC/DIC's `Reference`
is another timepoint of the same channel — compositing either would just draw the field twice.

Pick the label raster in **Overlays → Labels → Which layer**. On **Auto** the viewed node's own
output is drawn — you opened it to see what it made — so viewing Voronoi Cells draws the
territories. Switch to `<Output layer>_areas` to see the regions they were clipped to, or to the
seed branch's own labels. Only when a node declares no output of its own does Auto fall back to
whichever raster holds the most regions. That control matters whenever a payload carries
more than one label raster, which here is always: `labels` (the seeds' branch), `voronoi` (the
territories) and `voronoi_areas` (the regions). Left on **Auto** the overlay draws the raster
with the most regions — a guess, not a preference, and on a graph like this it will usually be
the wrong one. Two segmentation nodes both default their output to the name `labels`, so giving
them distinct names (`nuclei`, `actin`) makes every picker in the app unambiguous.

If the cell count looks short, check the progress rail — the node reports every seed that got no
territory and why. The usual cause is that the two branches disagree spatially: centroids taken
from a Z-projection sit wherever their object is in *any* plane, so an area layer cut from a
single Z-plane leaves most of them on background, where they belong to no region and are
dropped. `Bound = mask` is the fix when the area layer marks extent rather than compartments.

### Editing the graph

| Action | How |
|---|---|
| Delete | `Del` / `Backspace`, the ✕ badge that appears when you hover a card, or right-click → Delete |
| **Dissolve** (delete but keep the chain) | `Ctrl+X`, right-click → Dissolve, or Edit menu |
| Mute (bypass, pass-through) | select + `M` |
| Collapse a card to a compact strip | select + `C` |
| Select all nodes | `Ctrl+A` |
| Insert a reroute dot on a wire | **double-click the wire** |

Muted nodes dim and are bypassed at run time — the engine never sees them. **Only a node that
keeps the kind of data can be muted** (V4.00 step 11e): a filter, a crop, a projection, a
resample, a channel pick or a writer. A node that adds a mask, labels, points, tracks, table
columns or a picture cannot — muted, whatever reads that downstream would get nothing — so
right-click → *Muted* is greyed for it (hover for why), `M` leaves it on and says why, and the
Pages panel shows no switch. A node muted in a file from before keeps working and can always
be switched back on.

---

## 6. Running: pull, progress, errors

Nothing computes until you **pull** a node. The engine walks *backwards* from the node you
asked for and computes only what that request needs.

| Action | How |
|---|---|
| Pull the selected node | `F5`, or **Run → Pull selected node** |
| Pull & view a node | **double-click its card** |
| Re-pull the currently viewed node | `Shift+F5` |
| Preview whatever you click | **View → Preview clicked node** (always on while the canvas is maximised) |
| Analyse only the frame(s) you pick | `F9` — see [Troubleshooting mode](#troubleshooting-mode-analyse-the-frames-you-pick--f9) |
| See what is running and waiting; cancel any of it | the **Node queue** button, under the canvas's top-right corner — see [The Node queue](#the-node-queue--see-what-runs-cancel-it-2026-10-12) |

One pull runs at a time on a worker thread, so the UI never blocks. A pull you ask for while
another runs waits in line behind it, in the order you asked; asking again for a node already
waiting keeps its place.
Edits invalidate in-flight results by epoch, so a stale result can never land in the Viewer.
A re-pull with nothing changed is a **full memo hit** — every card reports `cached` and
nothing recomputes.

### Troubleshooting mode: analyse the frames you pick — `F9`

Tuning a threshold on a 200-frame acquisition should not cost 200 frames of segmentation.
Press **`F9`** (**Run → Troubleshoot: picked frames only**, or pick **Troubleshooting** on the
**Normal | Troubleshooting** switch at the right end of the menu bar) and every pull is evaluated over
**just what the Viewer's M/T/Z strips scope to** — the boxes you have *picked*, or the
single frame the cursor is on if you have picked nothing.

**You cannot miss that it is on.** The node canvas takes an **amber frame** all the way
round, a **● TROUBLESHOOTING MODE** badge appears in its top-left corner naming the current
scope (`t7`, `3T[1, 3–4]·2Z`) with a slowly pulsing dot, and an amber **`SOLO t57`** chip
sits in the status bar. That loudness is deliberate: a scoped pull leaves the graph, the
cards and the progress rails looking *identical* to a full run, so the canvas itself is the
only thing that can stop you reading one-frame numbers as series numbers. With the canvas
maximised the badge steps to the right of the mini-map rather than hiding behind it.

* **Move the T cursor to analyse another frame.** With nothing picked the strip is a
  *chooser*, not a scrubber: moving it re-runs the graph on that frame (Z and the channel
  toggles stay instant, as always).
* **Ctrl+click (or ctrl+drag) T boxes to run several frames.** This is what gives a
  temporal node something real to do — a tracker linking three picked timepoints instead
  of nothing. Shift+click extends the pick from the last one; right-click offers
  *pick all / invert / clear*; **Run → Clear picked frames** drops them all.
* **Ctrl+click Z boxes to cut the volume too.** A z pick applies *inside* every scoped
  frame, so checking a 3D pipeline on 4 of 60 planes is another 15× on top of the frame
  saving. The three axes are independent and combine as a cross product: 2 positions ×
  3 timepoints × 5 planes runs 6 frames of 5 planes each. The two defaults differ on
  purpose — an unpicked M or T means *the frame the cursor is on*, an unpicked Z means
  *the whole volume*, because a 3D node needs one.
* **Below a Timeseries Builder you pick from the rebuilt series.** The strips index the
  viewed node's OUTPUT. A Timeseries Builder, a Time Shift, a Select Frame or a Merge onto
  T/M/Z re-addresses frames, so below one of them an index is not the files' own. Cutting
  the sources to it would build the shown frame from the wrong source frames. A builder
  also re-addresses M: a multi-file card's files arrive as positions. So the scope is cut
  right **after** the last such node instead: its sources stay whole, and your picks select
  frames of its output. Under a builder, the T strip spans the whole rebuilt series (every
  file's frames, in the built order). Picking rebuilt frames 12 and 40 computes exactly
  those two, wherever they sit in which file. The builder only re-indexes, so only those
  source frames are read. The cut lives in the run only; your canvas and saved file never
  show it. One case is left whole: a node that reaches the viewed node both through such a
  node and around it. There is no single place where the picks mean the viewed node's
  frames, so that axis runs whole: slower, never the wrong frame.
* **Drag the amber box to run on a region only.** The moment F9 is on, an amber rectangle
  with eight handles frames the whole image in the Viewer. Drag an edge or corner to resize
  it, drag its interior to move it, and on release the viewed node re-runs on **that window
  of the source frame only** — the payload *is* the window, so the Viewer now shows just that
  region with the box around it, and the chip reads e.g. `SOLO t4·256×256px`. Drag the box
  past the image's edge into the margin to grow the window again. The region is applied at
  the source seed exactly like the frame picks, so every node downstream sees a smaller
  frame and the eager computes allocate for it; it combines with M/T/Z picks as one more
  axis of the same scope. Kernels clip their halos at the window's edge (as they would below
  a Crop node), so a result's outermost halo of pixels can differ from a full run's — the
  box is for checking parameters, not for producing results. **Run → Clear troubleshooting
  region** puts the box back to the whole frame; a whole-frame box is the same memo identity
  as no box at all, so arming it never re-keys results you already have. The region is in
  **source** pixels: on a graph whose viewed node changes the frame geometry (a Crop,
  Resample or Stitch upstream) the box still selects a window of the *source* frame.
* **A locator map shows where the window is.** The moment the box is narrower than the
  frame, a small map appears top-left in the Viewer: the whole source field (the picture as
  it looked when you first narrowed the window, with your contrast and channels — or a
  plain panel if it could not be captured) with everything outside the window dimmed and the
  window itself drawn in amber; a dashed outline follows a drag in progress, and the caption
  gives the field's size in pixels. It disappears when the box is back to the whole frame.
* **Selections you have already run come back instantly** — the scoped set is part of every
  node's memo key, so flipping between two frames after the first look costs nothing.
* **Nothing about your graph changes.** Same cards, same run plan, same per-node progress,
  same saved file. It is the *run* that is scoped, not the pipeline — so what you tune here
  is exactly what the full series will use.
* Measured on a 24-frame, 4-plane 512² source through *Gaussian 3D → Segmentation →
  Measure*: **8.97 s → 0.25 s** (36×), a fresh frame 0.23 s, a revisit 0.00 s. The saving
  scales with how little you scope to, and applies to memory as well as time — the eager
  analysis nodes allocate the picked frames' raster instead of the series'.

**Nodes see only the scoped frames and planes**, which is inherent to the mode rather than a
defect. With one frame a tracker has nothing to link across and a time reduction reduces a
single sample; picking several fixes that. The caveat worth holding on to is that skipped
indices are *absent*, not empty — links, per-frame rates and any 3D measurement are computed
across the **picked** neighbours rather than the acquired ones, and `dt_s` / `z_step_um`
keep describing the source (exact for a contiguous pick, an approximation for a strided
one). A 3D filter is the clearest case: a Gaussian 3D over 5 picked planes does not produce
the same pixels as the same filter over all 60, so use z picks to check *shape and speed*,
not to read off numbers. The Spreadsheet likewise shows the scoped rows, numbered from 0.
Turn `F9` off for real results — the full-series pull is a normal pull and reuses everything
the lazy chain already cached.

The one cost it cannot avoid is the **first** pull of a new file, which still pays the
one-time ingest of the whole volume (below) — that is a property of the file, not of the
graph.

### Reading per-node progress on the canvas

Each card wears up to **two** rails under its header plus a status dot:

| Look | Meaning |
|---|---|
| hollow dot | queued |
| **orange rail (upper)** | frames finished out of the total frame count — where the node is in the series |
| **blue rail (lower)** | the work inside the frame being processed right now; it refills once per frame |
| **blue rail sweeping, orange holding** | inside one step this frame that cannot report its own progress — a CellSAM / StarDist inference. It is working; how far along is genuinely unknown |
| pulsing dot, one blue rail **filling** | running, but the node has no frame axis to report (a whole-series fold, a file read) |
| pulsing dot, blue rail **sweeping** | running, cost not fractionally knowable |
| solid glowing dot, no rails | done |
| hollow ring | **memo hit** — nothing was recomputed |
| red | error |

Read them together: the orange one is the slow, coarse answer to *how far through the movie
am I*, and the blue one is the fast answer to *is this frame still moving*. That split is
what tells a stall apart from a slow frame — a blue rail creeping across while orange sits
still is one expensive timepoint, whereas both frozen is something wrong. The blue rail is
the glowing one because it is the one worth watching.

Both bars apply to every node that does its work eagerly. Nodes with a long solve *inside* a
single frame — DVC and DIC correlation especially — drive the blue rail from the solver's own
iteration count, so it keeps moving through a correlation that takes tens of seconds.

**Segmentation is the case where the distinction earns its keep.** A CellSAM or StarDist plane is
a single call into someone else's model, and how far through it is is not observable — so:

- **CellSAM with `tile` on** reports each tile as it finishes, and the blue rail fills for real.
  If you want a moving bar on a big FOV, this is the setting that gives you one (it is also the
  setting upstream recommends above roughly 3000 cells per image).
- **CellSAM with `tile` off, and StarDist**, are one opaque inference per plane, so the blue rail
  **sweeps** for the duration instead of pretending to a percentage. Orange still tells you which
  frame you are on, and the rail refills the moment the plane lands.
- On CPU these run several planes at once, and the blue rail then counts *planes finished within
  the frame* — with four in flight, a sub-fraction for any one of them would be meaningless.

A working card also takes an accent border and its outgoing wires flow. Exact numbers —
`frame 13/40 · 40% of frame · 31% total` — live in the **tooltip** and the status bar (which
stacks the same two bars the same way), so a busy canvas stays readable.

### The first pull of a file shows a determinate bar

This section describes what happens when a card's **Access** is **Auto** (and decides to
ingest) or **Ingest**. On the default, **Direct** ([§4](#loading-a-file--the-access-mode)),
the first pull just opens the file — seconds, not minutes, and nothing below is written.

The **first** pull of an ND2/TIFF under Ingest pays a one-time **ingest**: the volume is read, then
compressed into a planar-block `.b2nd` store (a `<file>.b2nd_store` directory beside it,
with one `level_<l>.b2nd` per pyramid level). For a large series that is minutes, so the
status bar shows a real **progress bar** with the phase and the source card's rail fills in
step. The bar appears only while a genuine fraction is known; indeterminate work keeps the
sweeping rail.

An **ND2** reads and compresses in one streamed pass — the phase reads
`ingesting <file>.nd2` throughout — and never holds more than one slab of the series in
memory, so a file far bigger than your RAM ingests fine. A TIFF still reads whole first
(`reading TIFF`, then `writing <file>.b2nd_store`), because `tifffile` has no lazy read.

**Every later pull re-opens that store lazily and is effectively instant** (milliseconds —
it decompresses only the blocks you look at). So don't delete `.b2nd_store` directories:
they are the difference between a sub-second open and re-paying the whole ingest. They are
also portable — copy one to another machine rather than re-ingesting there.

**An interrupted ingest repairs itself.** The store holds a small pyramid of
mean-downsampled levels (`level_0` is your data; the levels above it are what the Viewer
reads when you are zoomed out). Each level is stamped on disk before its first byte and
again when it is finished, so an ingest killed partway — a crash, a cancel, a full disk —
leaves a record of exactly how far it got instead of a file that *looks* complete and reads
as zeros where nothing was written. On the next pull:

* a store missing levels above `level_0` is **completed in place**, from `level_0` alone.
  The source file is not read, or even needed, and nothing you have already computed is
  invalidated — so this costs one pass over the store and nothing else. The status bar says
  `completing pyramid for <file>`. (On a 12-position × 16-timepoint × 210-plane 1024² series:
  a couple of minutes, once.)
* a store whose `level_0` itself is unfinished is **re-ingested** from the source, because
  no other level can rebuild it. If the source file is gone, so is that store — delete the
  directory and start from the data.

**Stores written before the stamps shipped are checked a second way.** They carry no record
of how far they got, so on open the program asks the store itself which of its chunks were
ever written — a fast header scan, no pixels read. If the unwritten ones form a run at the
*end*, that is a write that stopped partway, and the store is re-ingested from the source.
Scattered blank chunks are left alone: those are real, legitimately empty data.

This is not hypothetical. It is how a 12-position × 16-timepoint × 210-plane 1024² series in
this lab was found to be showing solid black for every position from the third onward: its
`level_0` had only ever received 20% of its chunks, the ND2 was perfect, and nothing on disk
said otherwise. If you see a store re-ingest itself with a message about chunks, that is why —
and the frames you were missing will be there afterwards.

**A lazy node finishing in microseconds is correct, not a bug.** Most enhancement nodes
return a *lazy provider*, not pixels; the real cost appears on whichever node actually reads
planes (often the Viewer's decode). The bars report the truth rather than a comforting
fiction.

### Tuning the run to your machine (V2.14)

Out of the box the engine now **sizes itself from the machine**: cache budgets are a
fraction of installed RAM, and node unit loops (per plane in 2D, per volume in 3D) run
across your cores. Nothing needs configuring — but every knob has an environment override
for a headless run, a smaller box, or a bisect.

| Variable | Default | What it does |
|---|---|---|
| `NODEGRAPH_PARALLEL` | `auto` | `auto` / `thread` / `process` / **`off`** (the old single-threaded engine) |
| `NODEGRAPH_WORKERS` | `min(cpu_count-2, 8)` | Max concurrent units. Capped at 8 because the workers are Python threads in the GUI's own process: on an 80-core box 78 of them made no pull faster and froze the interface for half a minute at a time (they starve the GUI thread of the GIL). Set it higher yourself if a run genuinely scales |
| `NODEGRAPH_PROC_WORKERS` | `min(workers, 8)` | Process-pool size (per-frame CNN inference) |
| `NODEGRAPH_CACHE_BYTES` | 20% of RAM, ≤64 GiB | Tile/unit cache — **also the lazy-vs-eager gate**, see below |
| `NODEGRAPH_MEMO_BYTES` | 12% of RAM, ≤32 GiB | Persistent memo across edits |
| `NODEGRAPH_PLANE_CACHE_BYTES` | 4% of RAM, ≤8 GiB | Decoded display planes (scrub/playback smoothness) |
| `NODEGRAPH_FLOAT32` | off | Stream in float32 — faster and half the memory, **but changes numerics** |
| `NODEGRAPH_GPU` | `off` | `auto` / `on` enable CUDA dispatch for the ndimage filters (needs CuPy) |
| `NODEGRAPH_STORE_DIR` | beside the file | Put every `.b2nd_store` in one directory |
| `NODELAB_INGEST_WORKERS` | `min(4, (cpu_count-2)/4)` | How many source files may ingest at once (§4) |
| `NODELAB_DISPLAY_WORKERS` | `min(8, cpu_count-2)` | How many display jobs (plane decode, prefetch, playback warm-up, viewport detail) run at once. Capped for the same reason as `NODEGRAPH_WORKERS`: a core count's worth of decoders made scrubbing lag on a many-core machine |

Budgets accept a suffix: `NODEGRAPH_CACHE_BYTES=48g`.

**Why the cache budget is the important one.** A 3D node streams *one touched volume at a
time* only while that volume fits `budget / 2`; past that it falls back to realizing the
entire series eagerly. Displaying one plane of an 80-plane, 3-timepoint series measured
**81 s** at the old fixed 1 GiB budget versus **26 s** once the node stayed lazy — and the
gap grows with the number of timepoints, because the eager path computes every one of them.
Rule of thumb: keep the budget above `2 × z × y × x × 8` bytes for your largest volume.

**Results do not depend on any of this.** Parallel and serial runs are byte-identical,
including the nodes whose object ids depend on unit order (Segmentation, Connected
Components, Spot Detection number their objects by a running counter). The expensive part
runs in parallel; the counter-advancing fold stays serial and ordered. `nodegraph.selftest`
asserts that equality directly, and passes under `off` / `thread` / `process` / `float32`
alike. The one exception is `NODEGRAPH_FLOAT32`, which is genuinely a different
computation — ~7 significant digits instead of ~16.

**If the data is on slow media, move the store.** The `.b2nd_store` lives beside the source
file by default. On a USB SSD here it wrote at 27 MB/s against 56 MB/s on the internal
NVMe; point `NODEGRAPH_STORE_DIR` at fast local disk and the store follows (keyed by a
path digest, so same-named files in different folders never collide).

### What a 3D whole-volume node costs while you look at it

A 3D node whose maths spans z — **Deconvolve** above all — cannot answer for one plane
without doing the whole stack. Its work is therefore *deferred to the Viewer*: the pull
itself returns in milliseconds and the wait you actually see is the first displayed plane.
Measured on a 12-position × 16-timepoint × 210-plane × 1024² series (3D Deconvolve, 10
iterations, real optics — NA 0.8, 663 nm, 0.287/0.288 µm sampling):

| What you do | Cost |
|---|---|
| Pull the node | ~0 s (nothing is computed yet) |
| Display the first plane | **~130 s** — one whole 210-plane volume |
| Scrub z inside that volume | **0.00 s** — every plane of it was cached |
| Step T or position by one | **~130 s** — a different volume |
| Come back to a volume you have seen | 0.00 s while it is still in the tile cache |
| **Press ▶ on T** | starts instantly, then one frame per volume — see below |

**Pressing play here is honest, not instant.** On a stored file — and on a per-plane computed
series like a stitch or a Z-projection — play preloads the series and starts when it is warm
(held to completion when the series fits the display budget, ⏸ cancels; capped at ~8 s only
when it is larger than the budget). On a **whole-volume** chain that preload would be a wait of
hours with nothing on screen, so it is not done at all: play starts
immediately, off whatever is already cached, and
the cursor then **advances as each frame lands** rather than on the fps clock — nothing here can
answer at 8 fps, and a wall clock would race the cursor through the series while one stale volume
appeared every couple of minutes. So a 3D-deconvolved series plays at one frame per volume, in
order, with every frame actually shown; the strip reads `computing Ns` while it waits. This is
for walking a result, not for watching it at speed — if you want speed, bake the branch to a
**Dock** node first and play *that*, whose frames are then stored bytes.

So the shape to expect is: one wait per `(position, timepoint)`, then free z-scrubbing
inside it. The window stays responsive throughout — the decode runs on a worker and the
status bar reads *reading planes* — and results are cached across edits, so an unrelated
change to the graph does not re-run a volume you already computed. The cache holds
`NODEGRAPH_CACHE_BYTES / (z·y·x·8)` volumes (≈31 on a 256 GB box for the series above);
past that the oldest are evicted and revisiting them recomputes.

If that is too slow to work with, the levers, cheapest first:

* **Pick your frames — `F9`.** Troubleshooting mode evaluates only the M/T frames you tick,
  so you iterate on one position instead of 192. (A **z** pick also cuts the volume, which
  for a 3D deconvolution *changes the answer* — the PSF then couples only the planes you
  kept. Use it to preview, not to produce numbers.)
* **Fewer iterations.** Runtime is linear in the Deconvolve `iterations` socket. 10 is the
  default; 4–5 is often enough to judge whether the PSF is right.
* **`NODEGRAPH_FLOAT32=1`.** On the volume above: 127 s → **101 s** and 8.5 GB → **4.3 GB**,
  at ~7 significant digits instead of ~16.
* **The 2D lever.** A per-plane deconvolution of the same series is ~1 s per displayed plane
  instead of ~130 s per volume — a different (purely lateral) correction, not an
  approximation of the 3D one, so choose it on the optics, not on the clock.

One number worth knowing before you start: a 3D RL pass on a 210×1024² volume peaks around
**8.5 GB** of working set in float64. It is one volume at a time by design; do not raise
`NODEGRAPH_WORKERS` expecting several at once to be free.

> **Why it is ~130 s and not ~230 s (V2.19).** The PSF this node derives is a Gaussian, and a
> Gaussian is *separable* — a 3D blur is three 1-D passes, not one 3-D convolution — and it is
> its own mirror, so both convolutions inside a Richardson–Lucy step are the same separable
> blur. The old path handed the full 23×5×5 kernel to an FFT convolution twice per iteration
> (226.5 s, 20.9 GB peak); the current one does the axial pass as a BLAS reduction over whole
> planes (127.3 s, 8.5 GB). The two agree to ~1e-15 relative and `nodegraph.selftest` asserts
> that against skimage directly — this is the same deconvolution, computed the way its own
> kernel allows, not a faster approximation of it.

### Using a CUDA card (optional, off by default)

With CuPy installed, `NODEGRAPH_GPU=auto` routes the `scipy.ndimage` kernels to the card.

**Install it with the setup script, not a pip line from a README.** CuPy ships a separate
build per CUDA major, and the correct one depends on two things about *your* machine: the
driver's CUDA version (a wheel's runtime cannot exceed it) and the GPU's compute capability
(each CUDA major drops old architectures — so on, say, a GTX 1080 behind a current driver the
*newest* wheel is the wrong answer even though the driver would load it). The script probes
both from the driver library directly — no `nvidia-smi` needed, which is often missing from
`PATH` on Windows even with a healthy driver:

```bash
python scripts/setup_cupy.py             # detect → install the match → verify each kernel
python scripts/setup_cupy.py --check     # report what it would do, install nothing
python scripts/setup_cupy.py --bench     # also time every kernel against scipy
```

It always installs the `[ctk]` extra. That is load-bearing rather than tidy: CuPy
JIT-compiles these kernels, so **without the CUDA headers every single op is rejected** and
the engine silently runs everything on the CPU — which looks exactly like success. The
script ends by printing each kernel's verdict and its measured difference from scipy, so you
can see what is actually running on the card.

**It is off by default because the honest answer is "it depends on the node."** The raw
kernels are dramatic — verified *bit-exact* against scipy on an RTX 3090, a 4096² median at
79× and a 64×512² gaussian at 94× — but the CPU alternative here is twelve cores, not one.
Measured through whole node pulls:

| node shape | GPU vs 12-core CPU |
|---|---|
| 3D volume filters (gaussian, median) | **9–31×** |
| tiled 2D filters | ~1× — a 512² tile is below the dispatch threshold, so it stays on the CPU |
| `analysis.edt` | ~1× — deliberately never dispatched; cupyx's 3D transform is only ~2× *one* core |

So: turn it on when the graph does heavy **3D volumetric** filtering; leave it off otherwise.
Two safety properties make `auto` safe to try on real data:

* **Every kernel must earn its place.** The first time an op is dispatched it is run on both
  backends over a fixture and the results compared; a mismatch permanently retires that op
  to the CPU for the session. An op that cannot reproduce scipy is never used on your data.
* **One device, one queue.** Device work is serialized. Without that, worker threads each
  push their own transfer + kernel at a single card and it thrashes — measured as a **33×
  regression** before the queue was added.

### The Node queue — see what runs, cancel it (2026-10-12)

Every canvas has a **Node queue** button under its top-right corner. It counts what the
machine is doing for you — `Node queue · 3` is one job running and two waiting — and a click
opens the list:

| Row | What it says |
|---|---|
| `RUNNING` | the node computing now, its page, how long it has run (`running 3:07`), and which node of its chain it is on (`computing Gaussian (3/8)`) |
| `#1`, `#2`, … | a pull waiting its turn, and its place in line |
| a bake | a Dock being baked (**Stop** instead of **Cancel**) |
| a fetch | a source the Movie Editor asked for, behind your own pulls |
| `INGEST` | a source file being copied in — listed, but not cancellable (stopping half-way would leave a torn copy) |

Each row has **Show**, which takes you to the node: its page on this canvas, the card
selected and centred. It also has **Cancel**:

- **Cancel a waiting node** and it leaves the line. Its card stops showing `queued`.
- **Cancel the running node** and it stops at its next node boundary — or at the next tick
  of a node that reports progress. A single opaque call (a CellSAM inference) finishes that
  call first. The next job in line starts at once. Every node the run already finished stays
  in the memo, so pulling it again later resumes from there rather than starting over.
- **Stop a bake** and it stops at its next block; nothing is written.
- **Cancel all** clears the line first and then stops the running job, so nothing waiting
  starts the moment the running one stops.

A cancelled run is not a failed one: no card goes red and nothing lands in the Console.

**While something runs, the nodes that already ran stay yours.** Double-click a card you
have already pulled and its result is shown immediately, without waiting in line. You can
play its timelapse, scrub T/Z/M, change channels and LUTs, and compare it. Its frames are
decoded beside the running job, not behind it. That holds even after you edit the page
while you wait, so long as the edit is not upstream of that node: a result is kept for
what it computed (the nodes and wires upstream of it, their parameters and modes, the
source file), not for the page as a whole. An edit **upstream** of it does make it stale,
and pulling it then waits its turn like any other pull. The app remembers up to 32 finished
results, within a quarter of the memo budget; past that the least recently viewed are
forgotten, and pulling one again is a memo hit rather than a recompute.

### Deleting a node while it runs

Deleting a card **cancels the runs that were computing it**, and only those. That is the
way to abandon a branch you no longer want and let the ones you do want have the machine:
delete the node, and the pull stops instead of holding the slot to the end.

- **The deleted node's own pull stops mid-work.** It stops at the next node boundary or the
  next tick of the running node's progress rail — so a node that reports progress stops
  within one unit, and a single opaque call (a CellSAM or StarDist inference, an upstream
  solver) still finishes that call first. Nothing partial is kept: whatever had already
  finished upstream stays in the memo and is a hit next time, and the abandoned node
  recomputes from scratch when you next ask for it.
- **Anything queued behind it starts immediately.** A request waiting for the slot does not
  wait out the branch you just deleted.
- **Other branches are untouched.** A run that never reads the deleted node keeps going,
  keeps its rails moving, and still delivers — deleting a card on one branch does not
  disturb a half-hour segmentation on another.
- **A queued request for the deleted node is dropped**, rather than left holding a place in
  line for a card that no longer exists.

Deleting a node that is being **baked or held** is the exception: a bake's result is a
directory on disk that is already partly written, so it runs to the end and records itself.
Stop a bake with its own Stop control, not by deleting the dock.

### When something fails

The card turns red, the status LED goes red, and the **Console** gets the full traceback
with *Copy all*. The Viewer's status line names the failing line and points you to the
Console; nothing pops up over the image when you hover it (before 2026-10-13 a failed
pull left its traceback as the image's tooltip, which kept appearing on every later
result). Dependency-gated nodes raise a one-line install hint (e.g. "install
scikit-learn") rather than a mysterious `ImportError` deep in a kernel.

A **cancelled** run is not a failed one: no card goes red, nothing lands in the Console.
The cards simply leave `queued`/`running` and the slot moves on.

---

## 7. The Viewer

The Viewer renders the pulled Dataset as a **multi-channel colour composite**. The image
fills the panel, with the hover readout and the status line (the viewed node's name, its size,
the pull time) under it. Several Viewers can be open at once, each a panel of its own
([§2](#2-the-window)); two results side by side with one shared cursor is
[Compare](#two-results-side-by-side--compare-v228).

**Its controls are two panels of their own** (V4.00 step 11d): **Playback** — the M / T / Z
strips with their play buttons ([Navigation](#navigation)) — under the Viewer, and
**Channels** — *Auto*, *Fit*, *Split*, *Overlays* over one column per channel ([Channels and
contrast](#channels-and-contrast)) — beside Playback. Dock, tab, float or close them like any
panel (**View ▸ Panels** brings one back). There is one of each however many Viewers are open:
they show the **active** Viewer's controls (click a Viewer to make it the active one) and name
it once several are open — a linked Compare viewer shows its leader's strips, which move both.
The channel columns sit side by side while they fit and **wrap onto further rows** when the
Channels panel is narrow, so a panel docked down a side edge stacks them.

### Navigation

* **M / T / Z frame strips**, one row each, with a **▶ play/pause** button and an fps
  spinner per axis. Each strip is **one box per frame** at a fixed size, compressing to fit
  once they would run past the end of the row — so the row is a readable index of the axis,
  not just a groove. Press and drag anywhere on it to scrub; the drag keeps working after
  the pointer leaves the strip, clamping at whichever end you passed. The box you are on is
  filled with the accent colour; the wheel and the arrow keys step one frame. Playback
  advances one axis frame-by-frame, self-throttled to the target fps, and reports the
  achieved rate beside the strip. On a series whose frames are **computed** rather than read
  it advances as each frame lands instead — the fps spinner is then a ceiling nothing reaches,
  and the strip reads `computing Ns` while a frame is being produced. **Hover a T box** to see
  when that frame was acquired: its time after frame 0 (frame 0 is 0), the gap from the frame
  before it, and the mean gap across the series. All three come from the file's own
  per-frame clock, so a Timeseries Builder's interleaved series shows its real, uneven gaps.
  A series without a clock shows none.
* **Every ▶ plays only its own axis** (2026-10-14). T's ▶ steps T and nothing else — an
  overlaid source follows its pairing, at its first sub-tick.
* **▶ Play all** (its own button, shown on an Overlay and on every node downstream of one).
  On a primary it plays T with every overlaid source: when a source was recorded at n× the
  primary's frame rate (`T pairing = rate`, or pins steeper than 1:1) it holds each primary
  frame for **n ticks** and the fast source advances one of its own frames per tick — so it
  plays n times faster, and every one of its frames is shown. Its fps spinner is the
  *primary's* rate; T's readout reads `4/199 ·2/4` for sub-tick 2 of 4. Above 60 ticks/s
  several sub-ticks go by per tick. Stopping parks on the primary frame's first sub-tick. On a
  **union canvas** it steps every source's own T together on one counter (`t 3/9`); a source
  with fewer frames holds its last.
* **The source strip** (under the strips, only when something is overlaid): one row per
  overlaid file — its label, the frame and plane it is showing, its rate, 📌 where a pin
  applies. ◀ ▶ move *that source's* frame on its own (display-only: nothing re-runs, nothing
  is saved, `⟲` resets); **Pin T** / **Pin Z** write "the primary's current frame goes with
  this one" into the Overlay. Pinning is disabled while playing — a pin is a graph edit, and
  an edit cancels the preload that keeps playback smooth.
* **A union canvas gives every source its own axes** (an Overlay chain whose every Overlay is
  `Canvas = union`, 2026-10-14). There is no primary on a union canvas — each file is drawn
  as a source of its own — so the canvas's M/T/Z strips are hidden and each source's row
  carries its **own M, T and Z strips**, each with its own ▶ and fps. Moving one moves that
  source only (display-only, like ◀ ▶). A source starts on field 0, frame 0 and its stack's
  home plane. **M picks the field** whose plane that source's LUT histograms and Auto read,
  and the field is outlined on the canvas in the source's colour, labelled `beads · M 15` —
  never smaller than 10 px, so a 64 µm bead field on a millimetre canvas stays findable.
* **Overlay LUTs read the source, not the composite.** An overlaid channel's histogram is its
  source file's own plane at the field and frame that source shows (on a canvas the
  composite is that field as a speck on blank), its slider spans the source's bit depth, its
  default window is pooled over up to 16 of the source's fields, and **Auto** re-scales
  every overlaid channel along with the primary's, each from its own source plane.
* **Ctrl+click a strip to *pick* boxes** (ctrl+drag paints a run, shift+click extends from
  the last one, right-click offers pick all / invert / clear). Picked boxes are outlined in
  the accent colour and counted in the `4/199 ·3` readout. Picks are the run scope for
  [troubleshooting mode](#troubleshooting-mode-analyse-the-frames-you-pick--f9) (`F9`) and
  do nothing while it is off. All three axes pick, and they compose as a cross product:
  2 positions × 3 timepoints × 5 planes runs 6 frames of 5 planes each.
* **Scroll to zoom, drag to pan.** The view re-fits on resize unless you have zoomed or
  panned yourself.
* Under [troubleshooting mode](#troubleshooting-mode-analyse-the-frames-you-pick--f9) (`F9`)
  the M/T strips keep spanning the whole series, but they select **which frames get
  analysed** rather than scrubbing already-computed ones.

### Hover readout — what is under the pointer

Move the pointer over the image and the line just above the status strip answers, live:

```
x 511, y 511 px  ·  878.9, 878.9 µm  ·  stage x -19702.7, y -28602.2, z 5994.38 µm  ·  GFP 663.1 (raw 1279)
```

* **Position** in the viewed node's own pixel grid, and the same point in **microns** from
  the top-left of the field (using that node's propagated `pixel_size_um`).
* **Absolute stage position** — `x`, `y` and `z` in the microscope's own coordinates, the
  same three numbers **Measure** writes into `stage_x_um`/`stage_y_um`/`stage_z_um` for
  that pixel (both call one function, `placement.stage_position_um`). X/Y come from the
  ND2's per-position log: Nikon records the **field centre**, so the middle of the frame
  reads back the logged position for that M (to Measure's half pixel), and image `+x` runs
  along stage **−x** on this scope (`Flip X` on, the Stitch / Overlay / Measure default;
  until 2026-12-10 the hover alone ran it along `+x`, which put a cell up to half a field
  from its own Measure row).
* **`z` is the focus recorded for the frame you are looking at** (2026-12-10) — the Z drive
  position NIS logged when it took that position, timepoint and slice (`frame_z_um`).
  Perfect Focus re-finds the coverslip at every visit, so this is NOT the position's
  planned focus: on the WellA3 GFP file one position drifts 6-9 µm over 16 timepoints, and
  slice 0 of a CRC Run 3 TFM stack 16 µm over 19. A file that logged no per-frame focus
  shows the planned one instead and says so: `z 5999.74 µm (planned z)`.
* **One value per shown channel** — every channel currently toggled into the composite,
  not just the one whose histogram is selected.
* **The raw file value in brackets** when the viewed node changed it: `663.1 (raw 1279)`
  is the enhancement's number and the untouched microscope count at the same pixel. Viewing
  the load node itself shows one number, because there is nothing in between.

The stage coordinate and the raw value are **withheld, not guessed**, whenever the viewed
node re-addresses the pixel grid — a crop, a resample, a z-project, a channel-select, or a
graph with two source files merged. After those, `(x, y)` no longer indexes the field the
stage log describes, and the source pixel at the same index is a different pixel. Position
and microns stay, because they are still true in the node's own grid.

TIFFs carry no stage log, so the stage part is simply absent there.

### Channels and contrast

* One **toggle button per channel**, tinted by its emission colour (or the file's native
  channel colour when it is unambiguous). Toggle channels in and out of the composite.
* **Right-click a channel button to change its colour** — the additive presets (red, green,
  blue, cyan, magenta, yellow, orange, grey), **Custom colour…** for the full picker, or
  *Reset to emission colour*. The choice is remembered **per channel name**, so it follows
  that channel through every re-pull and every node you view, and it re-tints the button,
  its histogram and the composite at once.
* Per channel: a **histogram with draggable LUT handles**. Drag the handles to set the
  window; drag the middle dot up/down for gamma; or type `lo`/`hi` values directly.
* **Hover a channel button** to see how that channel was acquired, straight from the file:
  excitation and emission, laser line and **laser power %**, detector and **gain**, offset,
  pinhole, emission range, modality, and the per-frame *recorded* gain and laser power (so a
  value that changed during the run shows its range). A channel tap (Split Channels,
  Select Channel) keeps its own channel's settings.
* **Info** opens the acquisition metadata of what you are viewing: the series' own frame
  times (first and last frame in local time, span, interval, time zone — after any Builder
  or crop above it), how a Timeseries Builder assembled it, then everything the source file
  recorded — software and version, objective, NA, zoom, pinhole, pixel size, scanner and
  dwell time, microscope state, the experiment loops, the per-frame recorded data (PFS,
  stage X/Y/Z), one section per channel — and, on a second tab, the file's raw NIS text
  verbatim. *Copy all* puts it on the clipboard as text.
* **Auto** re-applies percentile auto-contrast; **Fit** zooms every histogram to its window.
* **⊞ Split** is the split-channel view (as in NIS Elements): the same frame laid out as
  panes — the composite plus one pane per active channel, each labelled in its own colour.
  All panes share one zoom/pan, so they stay registered while you inspect a feature, and
  the grid picks the arrangement that shows the image largest. It needs 2+ active channels,
  costs no re-pull (a display mode only), and overlays stay on the composite pane.
* **→ HTML** (2026-11-05) writes what this Viewer shows as **one standalone HTML file** —
  these channels with the windows and colours you set, the overlays as you have them, the
  frame — that opens in any browser with no server: the strips with ▶ and fps, a toggle and
  a histogram LUT per channel (handles, gamma dot, typed lo / hi, Auto, Fit, Split, the
  colour menu), the ◈ Overlays popup, the same hover readout, the scale bar and the
  timestamp. The dialog asks what decides the size: the longest side (1024 px is the
  Viewer's own budget), the T frames (all, this one, a range like `0-99:3`), Z (every plane,
  this one, a projection) and whether the overlays travel; above the cap it refuses with
  the numbers instead of writing a page a browser cannot open. [§11](#exporting-an-interactive-html-view--export-html--html-and-export--interactive-html-2026-11-05).

On the GPU path (default), LUT/gamma/colour changes are **uniform updates** — instant, with
zero decode and zero re-upload. Moving T or Z only binds a different texture (uploading a
new plane once). `NODELAB_GL=0` forces the CPU path; a GL failure falls back automatically.

### Overlays

The **◈ Overlays** button (also `Ctrl+Shift+O`, **View → Overlays…**) opens a popup with a
tab per domain: **Points**, **Labels**, **Tracks**, **Voxels**, **Vectors**, **Field**, **Compare**, **Mesh** and **Grid**.
Quick on/off checkboxes for Points / Labels / Tracks sit in the channel strip.

* **Points** — golden-star glyphs, configurable arm spread, and four **Colour by** modes: one colour, **one per Z plane** (what makes a projected 3-D cloud read as depth), one per point (which follows the *track* once a tracker has linked them, so a particle keeps its colour across T), or one per layer.
* **Labels** — outlines and/or fills, per-object palette (fill hue matches outline hue).
* **Tracks** — one hued polyline per track through its members' `(y,x)` ordered by t, with
  the vertex at the **currently viewed T enlarged** — so scrubbing T walks each track's
  current position.
* **Mesh** — the **cross-section at the viewed Z**: closed loops where the surface cuts the
  plane, in three styles.
* **Field** (2026-10-09) — the image **coloured by any column of a measured field**: the
  displacement magnitude of a DIC / PIV / DVC result, or a Field card's strain, rotation,
  Jacobian or stress (§16 D4).
  * **Which table / Colour by** are live pickers. Auto takes the most derived quantity on the
    table: `von_mises`, then `strain_eq`, `jacobian`, `curl`, then `disp_mag_um`.
  * **Style:**
    * `smooth` — a wash interpolated between nodes;
    * `cells` — each node's own value as a flat patch, which is what was actually measured;
    * `contours` — iso-lines in their level's colour, which leave the image visible.
  * **Limits** default to the 1st–99th percentile over the **whole series**, so a colour means
    the same value on every frame. You can also fit each frame, or type the limits.
  * **Colour map** Auto uses the diverging `coolwarm` for a column with both signs (strain,
    curl, a stress component) and `turbo` otherwise.
  * A **colour bar** at the top right names the column and its unit, and the hover readout
    adds the value under the cursor.
  * **Principal axes** (`strain` / `stress`) adds a cross on every Nth node, along the principal
    directions of the Strain or Stress card's in-plane tensor. Bar length shows magnitude: red
    is tension, blue compression. This shows the DIRECTION of stretch, which a scalar map
    cannot. Lengths share one scale across the series.
  * **How each field is drawn:**
    * A grid field (every correlation result) is drawn one cell per node, with holes left
      empty.
    * A 3-D grid is interpolated between the node planes either side of the viewed Z.
    * Tracked particles are resampled near the particles only.
* **Vectors** — arrows of the displacement (or, with only a velocity, the motion over one frame
  interval). Since 2026-10-09 they are drawn in **image pixels**. Before that a µm displacement
  was drawn at pixel positions, so every arrow was 1/pixel-size of its true length.
  * **Which table** picks the field.
  * **Auto length** (on) draws the series' 95th-percentile arrow one node spacing long;
    **Arrow scale** multiplies on top.
  * Magnitude colours use the series' range, not each frame's.
  * A field measured on one channel shows on every channel.
  * On a 3-D field, the node plane nearest the viewed Z is drawn.
* **Voxels** — a scalar Voxel layer as a colour wash; the **contour** style draws iso-lines.
* **Grid** (2026-10-09) — the **correlation grid** a DIC, PIV or DVC field was measured on,
  over the image. The node writes it beside its field as `<field>_mesh`:
  * **DIC:** pyALDIC's own elements. A region refined at an ROI hole, the ROI edge or a
    brush mask shows as smaller boxes, coloured by refinement level.
  * **PIV:** the final pass's window lattice. A deform pass replaces it with its finer grid.
  * **DVC:** the hex grid, cut at the viewed Z.

  **Style:**
  * `elements` outlines the elements.
  * `subsets` draws the subset / interrogation window around every Nth node instead, so you can
    see how much neighbouring measurements overlap.
  * `deformed` joins the field's nodes through their **displaced** positions, × **Exaggerate**,
    so the deformation reads as a distorted lattice. It needs a grid field, not tracks or a
    refined DIC mesh. The
  grid is shared by every frame of a position and comes back with **Load Analysis**. The Points
  overlay leaves its rows (element centres) alone.

Every overlay size is a **screen** size, so an outline keeps its thickness as you zoom into
a label instead of being magnified with the image. Region *fills* scale, because a fill is
the region. A tab's look can be **spread** to the other tabs by role (opacity travels;
"arm spread" does not).

#### Which Z a point belongs to

A detection's `z` means one of two things, and it is worth knowing which you are looking at:

* a **3-D** detection (`detect.particles` / `detect.spots` on the 3D lever, a DVC field)
  carries a *sub-voxel depth*, so its particles sit at the depths they were found at;
* a **2-D, per-plane** detection carries the *plane index* it was made on.

Either way, **Show points from every Z** decides what is drawn: off (the default) only the
detections whose `z` lands on the viewed plane; on, all of them, with the off-plane ones
dimmed to **Off-plane opacity**. That is the control to reach for on a 3-D result — and
pair it with **Colour by → One colour per Z plane**, which is what turns a projected cloud
from a pile of markers into something with legible depth.

The status line always reports the tally — `· 128 points (16856 on other Z)` — whether or
not anything is projected, so a plane that happens to hold none of the detections can never
be mistaken for an empty result. A 3-D run over a deep stack routinely puts nothing on plane
0, which is where the Viewer opens.

Two things that look like bugs and are not:

* **Colour by → per Z plane with projection off gives one colour.** Every marker drawn is on
  the viewed plane, so they share it. Turn projection on for this mode to say anything.
* **Colour by → per layer gives one colour** when there is one Point layer, which is the
  normal case for a single detection node. It differs only *between* layers. Use per point or
  per Z plane to tell markers apart within a layer.

Neither colour mode can rescue a crowded cloud: a few thousand markers overlap into a wash
however they are coloured. Thin the detection first (see
[§15.1](#151-particle-detection-on-a-noisy-stack)).

#### One colour per object, not per id

A segmentation re-issues its label ids from 1 on every frame, so "a colour per label id"
makes the same cell flash a different colour at every T step. Colour therefore follows the
**object**, not the id: once a tracker (`track.link` / `track.objects`) has linked the
regions, every member of a track paints in one colour for the whole series — and the track's
polyline is drawn in that same colour, so a trajectory and the cell it belongs to always
match. Untracked regions keep their own id's colour, exactly as before.

Colours are also **de-conflicted between neighbours**. The golden-angle palette spreads
consecutive indices well and says nothing about distant ones — ids 5 and 39 land 4.7° apart
and are indistinguishable — which is harmless across the field and a misreading when they
are two touching cells. So each object's few nearest neighbours are found per frame, and an
object is nudged to another slot only when a neighbour already sits within ~30° of it. An
object that has no conflict keeps the colour it would have had, so turning a tracker on
does not reshuffle the whole field. Above 200 000 structure rows the neighbour pass is
skipped (noted on stderr); the one-colour-per-object rule still holds.

Settings persist as JSON in three layers, later wins: built-in defaults → the project file
shipped in the package (meant to be committed) → this machine's file. Partial files merge,
so a file written by an older build still loads.

### Two results side by side — Compare (V2.28)

Right-click a card → **Compare beside viewed**, or select it and press `F8`, and its result
opens in a **Compare Viewer** docked beside the active Viewer. The Viewer you were looking
at stays on the left and keeps its result; the compared node goes on the right, its title bar
naming it and saying whether its cursor is linked. `F8` on another node re-targets the same
Compare Viewer. Drag the divider between them to change the split; `Shift+F8`, or the Compare
Viewer's **✕**, closes it. It is a Viewer like any other — pop it out onto a second screen.

**The sliders link themselves from the metadata.** When both results span the same M/T/Z,
there is only ever *one* cursor: the left Viewer's strips move **both** Viewers together, and
the Compare Viewer's own cursor row disappears so there is nothing to get out of step. That is
the case you want for a before/after — a raw channel against its deconvolution, two
thresholds of the same stack — where scrubbing has to compare the same frame.

When the two results do **not** span the same axes, the Compare Viewer keeps its own strips
and each Viewer scrubs independently. A Z-Project beside its input is the obvious example: one
has five planes and the other has one, so a shared Z cursor would be meaningless. The link is
re-derived from the payloads' own axes after every pull, so it follows what the graph
actually produces — change a node so the extents match and the Viewers link on the next pull.

Each Viewer keeps its **own channels, contrast, LUT, zoom and overlays**, which is what makes
the comparison useful: you can hold two different windows on the same intensities, or show
different channels of each. Both scrub on the same fast path as a single Viewer — the runner
holds one display state per Viewer, so moving the linked cursor is a cache read for both, not
a re-run of either.

The left Viewer stays the **active** one: parameter picking, troubleshooting mode (`F9`), the
Spreadsheet and export stay with it, so the node you are tuning is never in doubt. Comparing a
node whose file has not been ingested yet is refused with a note rather than starting a
multi-minute ingest. Maximising the canvas (`Ctrl+Space`) hides the Compare Viewer with the
other docked Viewers; restoring brings it back, still linked. Deleting the compared node
closes its Viewer — a Viewer still showing a node that is gone would be a lie.

### Maximised canvas + mini-map

`Ctrl+Space` (or the `⛶` button, or **View → Maximize node canvas**) hides the docked Viewers,
so the graph gets the whole centre, and re-homes **the active Viewer itself** (not a copy) into
a mini-map HUD pinned to the canvas's top-left corner — channels, LUT, playback and overlays
all carry across: its Playback and Channels controls ride inside the mini-map, compact, and the
docked Playback and Channels panels step aside until the Viewer goes back. A Viewer you popped
out into its own window stays where it is. While
maximised, **clicking any node previews it live** (debounced, so marquee-selecting a chain is
one pull), and the previewed card wears an accent spine. Drag the mini-map header to move it
(it re-anchors to the nearest corner), drag the bottom-right grip to resize, and double-click
the header — or press its dock button, or `Esc` — to put every Viewer back in its dock at its
old size.

---

## 8. The Inspector — parameters, units, auto/pinned

**Ready to run — the first block under the title (2026-10-02).** Before its parameters, the
panel says whether the node *can* run as it is wired. A green `✓ every input this node
needs is present` when it can; otherwise one red block per problem, and the input in
question is painted red below it (the parameter row, or the `in · data` connection line) so
you find it without reading. Four things are checked, all at edit time, none by running
anything: the primary image input has no wire; the node reads a structure nothing upstream
produces (Measure with no Label — the same fact as the card's red domain chip, in words);
a drawn-shape socket the node refuses empty (Subtract Background's `Background sample`);
and the 3D lever on data known to have one plane. Where another node would supply the
gap, the block offers **`+ Add <node>`** buttons — Connected Components first for a missing
Label, Draw Regions for an empty background sample — and pressing one adds the node *and
wires it*: inserted on the primary wire when it feeds `data` (whatever fed this node now
feeds the new one), or fed from the same image and wired into the side input (Draw Regions
→ `Background regions`). The new node lands to the left; a wire the document refuses (a
cycle) leaves it placed but unwired and says so on the status bar. A node that passes this
check can still fail at pull time for reasons only its compute can see.

Selecting a node builds an editable form from its definition: the 2D/3D switch, the resolved
data-access footprint, and one row per **active** parameter, each with its unit label.

### Physical units, not pixels

Spatial and temporal parameters are authored in **physical units** and converted for you:

| Unit | Meaning |
|---|---|
| `um` / `nm` | lateral, divided by `pixel_size_um` |
| `um_axial` | axial, divided by `z_step_um` (anisotropic sampling) |
| `um2`, `um3` | areas / volumes |
| `s` | seconds, divided by `dt_s` |
| `px` | already pixels |

So a `radius = 0.5 µm` becomes the right pixel count for *this* objective, and the same
graph run on differently calibrated data does the right thing without edits.

### auto vs pinned (the sticky override)

A parameter that can be **derived from metadata** shows an **auto / pinned** toggle and an
`ƒmd` pill on the node card:

* **auto** — the value is derived from the incoming edge's metadata right now. Edit an
  upstream node and the pill updates live, before anything is computed.
* **pinned** — typing a value, or clicking the pin, fixes it. It stays fixed across
  calibration changes and file swaps. Unpinning reverts to auto.

Examples: Deconvolve's PSF derives from emission λ, NA, and pixel/z size (**per channel**);
Spot Detection's radii derive from the diffraction limit; DoG's low σ derives the same way
and its high σ auto-fills at 1.6× low.

### Mode-gated parameters

A parameter that the currently selected mode would ignore is **hidden**, not shown and
discarded. Switch `analysis.histogram_threshold`'s method and you see 1–2 live fields
instead of all eight; switch `analysis.threshold` to `otsu` and the manual `threshold` field
disappears (the method self-derives it). If a control is visible, the selected code path
reads it — that is enforced by a build gate, not by convention.

### Path parameters browse (V2.15)

Any parameter whose value is a path on this machine shows a **Browse…** button beside the
field, so you never type one by hand: `io.load`'s **`path`** (an ND2/TIFF file picker),
`analysis.segment`'s **`sd_model_path`** (a *folder* picker — a locally trained StarDist
model is a directory of `config.json` + `weights_best.h5`) and **`model_path`** (a `*.pt`
CellSAM checkpoint). The dialog starts at the last folder you browsed, so weights and the
image they run on are one click apart. The greyed placeholder says what an **empty** field
means (`io.load` → the synthetic demo; a model path → use the pretrained/published name).
Typing still works, and a pasted Windows *Copy as path* value has its quotes stripped on
commit. Which sockets qualify is a declaration on the socket (`path_kind`), checked by a
build gate — a new path parameter cannot ship browse-less.

A control whose relevance depends on a *wire* rather than a mode stays visible on purpose
(DVC/DIC's `reference_frame` is dead under `previous_frame` but live again the moment you
wire an external `reference` Dataset).

### Choices and tick lists (V2.16)

Where a parameter's legal values are a fixed, published set, it is a **dropdown**, not a
text field — the StarDist and CellSAM checkpoint names, for instance. A value loaded from an
older graph that is no longer offered stays selected rather than snapping to the first entry.

Where a parameter is a *menu of several*, it is a **tick list** that writes the
comma-separated string underneath: Measure's `stats` and `shape`, Object Metrics' `metrics`,
Object Field's `fields`. A misspelt token in those lists used to produce no column and no
error; you can no longer misspell one. Select Channel's `channels` ticks the real channel
**names** from the file and writes the 0-based indices for you (the text field stays above
it, because typing `2,0` is also how you *reorder* channels).

**Every option in every dropdown explains itself (V2.21).** Hovering a number tells you what
it does; a dropdown used to tell you only what the control *was*, and then offer six bare
words — `otsu`, `li`, `yen`, … — whose differences are the entire reason you opened it. So
each option now carries its own line, written *relative to its siblings*: what it assumes
about your data, which way the result moves, what it costs, and what it needs that the others
do not (a `track_id` column, a label raster, a model download) — including when it is refused
outright. They appear on four surfaces, all fed from one source so they cannot disagree:

* the **Inspector row** for the dropdown — the whole option list at once, under a line saying
  what the control selects (a Mode row had no hover text at all before this);
* each **item of the open list**, as you arrow down it — which is when you are actually asking;
* each **tick box** of a tick list, since `feret`, `solidity` and `self_fold` are column names,
  not explanations;
* the **popup menu on the node card**, so the card is not the poor relation.

The **2D / 3D switch** is documented the same way, having previously said nothing except that
3D was unavailable — which left the card's most consequential control (it reconfigures the
node's parameters and caches 2D and 3D separately) as its least explained. Three vocabularies
are written once centrally and reused: the 2D/3D lever, the eleven **domains**, and the
**reducers** — so `median` means the same thing on Stack, Z-Project, Reduce → Scalar and both
Transfer nodes. A build gate (`test_option_docs`) fails if any dropdown in the catalog leaves
an option unexplained, and, like the parameter hovers, the prose is presentation-only: writing
it can never invalidate a cached result.

---

## 8b. Picking parameters off the image (V2.16)

Many parameters answer a question you can *see* — how big is that nucleus, how far does a
cell move between frames, where is the region worth correlating. Sixty of them across thirty
nodes therefore carry a **Pick** button, under the value in the Inspector, and a small
**ring (○) on the node card** beside the same parameter. Both arm the same gesture on the
Viewer.

| Gesture | What you do | Parameters |
|---|---|---|
| **Drag the radius** | press at the centre of a feature, drag to its edge | every µm radius/σ — Gaussian, Median, Morphology, Top-Hat, Unsharp, DoG, Bilateral, Local Threshold's block, Boundary Band, Tessellate's alpha, Flatten Illumination, … |
| **Two rings** | drag the inner, then the outer, over one real spot | Spot Detection & Remove Blobs `min_radius`/`max_radius`, DoG's two σ |
| **Click or draw the size** | click a segmented object to take its measured area, **or** drag to draw a blob and use that | Segmentation & Histogram Threshold `min_area`/`max_area`, `min_volume`/`max_volume`, `min_hole_size` |
| **Eyedropper** | click a pixel; its intensity becomes the level | Threshold, Segmentation's fixed level, Histogram Threshold's low/high, Spot/Particle Detection, Remove Blobs, Normalize's `low_value`/`high_value` under bounds `absolute` |
| **Measure on the image** | click two points; the value is the distance between them | Track Linking / Track Objects `max_distance`, Particle Detection & watershed seed `min_distance`, Voronoi Cells' max reach |
| **Drag the crop rectangle** | drag one box; **all four bounds** are set at once and everything outside it dims | Crop `y0`/`y1`/`x0`/`x1` |
| **Use the picked Z planes** | tick planes on the Z strip; their span becomes the Z window | Crop `z0`/`z1` (3D only, `What to crop: spatial`) |
| **Use the selected frames** | tick boxes on the M / T / Z strips — or just sit on a frame; the whole selection lands in **one** socket as `m0-2,t3,z1-4`, sparse picks and all, and an axis with nothing ticked takes **the frame you are looking at** | Crop `frames` (`What to crop: frames`) |
| **Drag the grid** | drag one subset box; the lattice previews at that spacing | DVC/DIC subset size + stride, Segmentation's tiling, Object Field's grid, Temporal Gain's tile |
| **Draw the region** | rect / ellipse / circle / polygon / freehand, with Add and Cut — **configured in the node's panel, not on the image** (2026-10-02): the *Draw* section's **Draw** button arms the gesture, the node's **Tool** / **Operation** / **Brush size** settings drive it live, Undo / Clear / Close polygon and **Apply** sit beside them, and the viewer shows no bar at all. A node that *wants* a region rather than being one (Subtract Background's `Background sample`) gets a `Draw … on a Draw Regions node…` button instead: it drops a Draw Regions node in line on the region input, switches to it, and Apply there brings you back | Draw Regions' and ROI Mask's `shapes` (which DIC then consumes as its ROI) |
| **Take the histogram** | put the LUT handles where you want them, then Apply | Normalize's percentiles, Histogram Threshold's percentiles, Gamma |
| **Use what's on screen** | commits immediately, no aiming | the viewed channel (Registration, DVC, DIC), the current timepoint (Select Frame, DVC's reference frame), the viewed Z plane (Select Plane), the viewer's channel set |

**While a pick is armed** a bar appears above the image with the instruction, a live readout
of the value as you aim, and Apply / Cancel. **Esc** backs out — first the stroke in
progress, then the pick. **Enter** applies. Single-value gestures commit on release, so a
radius costs one drag; the ROI region does not, because its value is a *list* you keep
building. Zooming still works mid-pick.

**Crop is the clearest case.** Six pixel spin boxes become one drag: the kept rectangle stays
bright, the discard dims, corner ticks mark the extent, and the readout reads
`y 60–260 · x 100–340  (240 × 200 px kept)`. The bounds are a slice with an exclusive end, and
the pick rounds so `[start:end]` keeps **exactly** the pixels the rectangle covered — verified
against real pulls, not just the numbers in the pills. Because one gesture writes four
params, the Pick button appears once (on the first bound) rather than four identical times;
every bound's hover text still names the gesture. Z is separate and 3D-only: a rectangle
drawn on a plane says nothing about depth, so the Z window comes from the planes you tick on
the **Z strip** (their span; all planes if none are ticked).

Everything the pick produces is an **ordinary parameter value**: it is written pinned,
exactly as if you had typed it, it can be unpinned back to auto, and it saves and caches
identically. Values are converted using **this node's** propagated calibration, so a Crop or
Resample upstream is accounted for. On an uncalibrated file the readout says so out loud
rather than quietly reporting pixels labelled µm.

> Picking aims at the image, so pull a node first. If nothing is displayed the status bar
> says so instead of arming a gesture with nothing under it.

### Editing on the canvas

The value pills on a node card are live controls, so you can work without the Inspector open:

| On a card | Does |
|---|---|
| **Drag a number sideways** | scrubs it; **Shift** = fine (÷10), **Ctrl** = coarse (×10) |
| **Click a number** | opens a box to type it (**Esc** abandons, **Enter** commits) |
| **Click a checkbox pill** | toggles it |
| **Click a mode pill** (`▾`) | opens its menu |
| **Click the `ƒmd` badge** | pins the derived value, or unpins back to auto |
| **Click the ring (○)** | arms that parameter's pick |

The pointer tells you which: a horizontal-resize cursor over a scrubbable number, a hand over
everything else, and the pill lights up under the cursor. A scrub re-propagates metadata once
on release, not on every mouse move, so dragging a value on a large graph stays smooth.

---

## 8c. Zooming into a big image — detail on demand

**Full resolution when it fits (V2.23; extended to live mosaics 2026-08-10).** The Viewer asks
one question per frame, the same one NIS-Elements asks against `MaxMemoryImageSize`: can this
be shown *whole*? A frame is drawn at full resolution when it clears three ceilings —

* the surface's real `GL_MAX_TEXTURE_SIZE` (this machine reports 32768, so a 7168² mosaic is
  comfortable; the CPU fallback declines, because its QImage is the size of the frame);
* the **texture byte budget** (512 MiB by default; `NODELAB_TEXTURE_BYTES` overrides): the
  uploader is a 16-bit single-channel texture (R16) at 2 bytes/px per shown channel, so a
  7168² frame is 103 MiB of VRAM and a 13106² whole-well canvas is 343 MiB — under the
  default, so even the whole-well stitch shows native with one channel on. Two shown
  channels of a canvas that size (687 MiB) are past the default and stay progressive
  unless you raise the budget on a GPU with room for it;
* the **display memory budget**, 25% of RAM by default and counted over every channel you have
  switched on. `NODELAB_DISPLAY_RAM_PCT` changes the share, `NODELAB_DISPLAY_RAM_BYTES` sets it
  outright — the right answer is a property of the machine, and this runs on both a 256 GiB
  workstation (a quarter of which holds 160 full-resolution 7168² frames) and a laptop.

**Whether the frame is stored bytes or computed live no longer matters.** A live **Stitch** or
**Z-Project** used to be pinned to the pyramid outright because its full-resolution frame is a
compute (~1 s against 0.21 s on the WellA3 mosaic); now that ▶ materializes the whole series
into RAM behind the held prepare, that cost is paid once, and an affordable computed frame is
shown whole — native resolution at all times, playing included. The price is honest: preparing
takes longer at full resolution than it did at the old 4096 cap, and *scrubbing a cold frame*
pays its full read on the worker (the card shows *reading planes*).

Frames that clear the ceilings are shown whole; the rest fall back to the behaviour below: the
pyramid, plus a detail patch where you are looking. A frame the surface could not upload is
*declined* rather than attempted — being wrong that way costs sharpness, the other way shows
black.

The stitched mosaic is the case all of this changed for. It was originally pinned to whatever
pyramid level fitted a fixed 4096 px — half resolution for a 7168² canvas, everywhere outside a
zoom patch — for no reason other than the constant.

Two things make that affordable rather than merely possible: the display copy is narrowed to the
payload's own bit depth (a mosaic frame is 98 MiB of uint16, not the 392 MiB of float64 a feather
blend has to be *computed* in), and pressing **play** preloads the whole T range into the plane
cache, so playback after that is a texture upload per frame — 0.1 ms. Playback **waits for the
preload** — the difference between smooth and reloading every lap. A series that fits the
display budget is held until it is fully resident, minutes if that is what its frames cost,
with the progress bar counting and **⏸ as the cancellable way out**; playback then starts
smooth and stays smooth. This covers *stored bytes* (warm in a second or two) **and per-plane
computed series alike** — a live **Stitch**, a **Z-Project**, or the projection of a stitch.
Only a series *larger than the budget* is treated differently: it can never be fully resident,
so it is held at most ~8 s and then plays off whatever is warm while the preload keeps working
behind it — the status line says so, and the tail re-reads.

A series whose frames are **whole-volume computes** (3D Deconvolve and kin) is never preloaded
and never waits — see
[What a 3D whole-volume node costs](#what-a-3d-whole-volume-node-costs-while-you-look-at-it).

For a fixed cap regardless of any of this, set `NODELAB_MAX_DISPLAY_DIM`. For a camera frame
none of it applies — the cap was never reached and you were always seeing every pixel.

**Zoom in and it re-reads.** About 0.1 s after the wheel or the drag settles, the visible
rectangle is read again at the finest pyramid level that fits the same 4096 px budget and
drawn over the overview. On a 49-tile mosaic that means **true 1:1 — every source pixel —
in 0.2–0.45 s**, because a stitched provider serves a window by stitching only the tiles
that window touches rather than rebuilding the whole 172 Mpx canvas.

**An Overlay zooms with it (V2.23).** The patch carries the secondary's channels too, and
composes them from the **window of the secondary the picture needs**, at the finest pyramid
level that window fits — so zooming into an overlay resolves more of the second file rather
than magnifying the first read. On the WellA3 pair with a stitched whole-well secondary that
is 1085 distinct source values across the primary's field where a whole-plane read gave 681,
in a fifteenth of the time; zoomed to 10 % of the field it is 120 against 47. Before this the
patch carried the primary alone — and it draws *over* the overview, so zooming in did not fade
the overlay, it erased it.

Four things worth knowing:

* the overview stays underneath, so there is always a complete picture: a patch that is
  late or superseded can only ever make a sub-rect sharper, never blank it;
* `checkerboard` and `wipe` are computed in **image** coordinates inside a patch, so the
  divider and the squares stay on the specimen you were judging instead of restarting
  across the zoom;
* the read happens **off the GUI thread**, and a patch for a rect (or a frame) you have
  already left is discarded rather than painted somewhere wrong;
* **it is a display artefact and nothing else.** A node always reads its input at full
  extent and full resolution — zoom state cannot reach a measurement, an export or a
  memo. The GUI gate asserts exactly that (probe §V3: after a detail patch, the node's
  payload still has its full extent and byte-identical pixels).

### Flatten to a Large Image — when a mosaic should stop being live

Full resolution is one thing; **cheap** is another. A stitched canvas is *recomputed for every
frame you display*, and no display trick changes that. Measured on the 49-position WellA3
montage (7168², 16 T):

| | live `util.stitch` | flattened to a store |
|---|---|---|
| full-resolution frame | 0.78 s — 1.3 fps | **0.06 s — 16 fps** |
| overview frame | 0.21 s — 4.8 fps | 0.02 s — 55 fps |
| read-ahead while scrubbing | 2 frames | 8 frames |
| after one pass (cached) | 0.1 ms | 0.1 ms |

**Run → Flatten to Large Image…** (`Shift+F6`) does what a microscope's own software does with a
mosaic: it adds a **Dock** below the viewed node, bakes the result to a chunked pyramidal store,
and serves it from there. The chain that produced it stays on the canvas (greyed, editable) and
**Un-dock** puts it back — this is the existing Dock workflow with the setup done for you, not a
new kind of object. Precision is chosen from the payload: `uint16` while the values are still
camera counts, `float32` once a node has made them continuous.

One-time cost on that series: **29 s and 0.97 GiB before V2.26, and the writer rework cut the
write itself by ~3.5× on exactly this shape** (a mosaic is `z == 1`, which is the case the old
chunk geometry handled worst — see [§12b](#12b-docking-bake-a-chain-to-disk-and-free-the-memory-v218)).
What is left is mostly the stitch itself, which is real work. That is the trade — disk and a
wait, once, for a mosaic that browses and plays like an ordinary file.

If you only want to *look* downstream rather than keep the result, **Hold** the dock instead:
no write at all, and the mosaic stops being recomputed per frame the same way. It costs no disk
and does not survive a reload.

**An overlay has to be flattened INTO the image first.** `view.overlay`'s default `display` mode
stores nothing by design — that is why dragging its opacity is a repaint rather than a re-run —
so baking a chain that contains one would write the primary alone and the overlay would simply be
gone. Flatten (and any bake) therefore offers to switch it to `output = resample`, which writes
the placed secondary as a real extra channel; declining cancels, because a silent loss is worse
than no bake. Verified on the real pair: stitch + resampled overlay bakes to a 2-channel 7168²
store whose overlay channel covers 0.69 % of the mosaic — exactly the coverage the placement plan
reported.

Two limits worth knowing before you reach for it on a long series:

* `output = resample` builds its result **eagerly** — the whole `(M,T,Z,C,Y,X)` array at once.
  For the 16-frame mosaic that is 6.1 GiB (12.4 GiB peak); a 200-frame series would want ~77 GiB.
  Flatten a scoped range, or stay in `display` mode and look rather than bake.
* a resampled overlay has no single integer scale, so it reports no `bit_depth` and its frames
  stay `float32` — 411 MB per two-channel frame instead of 205. Still inside the default budget
  here, but it halves how many frames stay resident.
* `Z sampling = linear` under `resample` **measures interpolated planes**: each baked value is
  a distance-weighted mix of the two secondary planes around the primary's focus, which blurs
  axially thin structure. Keep `nearest` when the number must come from one acquired plane.
* **Play all** at n sub-ticks composes the overlay n times per primary frame, so a preload holds
  n× the overlay planes (counted in the fit check). It is capped at 16 sub-ticks per primary
  frame; a source faster than that skips frames and the node card says so. A linked Compare
  Viewer mirrors the left Viewer's frame but not its sub-tick.
* A pin made on a file with **no frame clock** (T) or **no focus log** (Z) is stored by index
  alone, and re-points at different frames if an upstream crop re-numbers them; the Viewer says
  "by index" when it writes one.

---

## 8d. The footprint band: choosing the statistics population (V2.27)

Every card carries a **footprint band** under its title. The chip on the left is a *fact* — how
much data this node has to read per step, coloured by cost (green tileable → purple whole
series). On nodes that derive a number from the data, a **pill** sits beside it, and that pill is
a control: **click the footprint to change the statistics population.**

The population is which values get pooled into the statistic — the thing that decides what a
result is reproducible *from*. Six choices, shared by every node that has one:

| Population | The statistic comes from |
|---|---|
| `plane` | that (Y,X) plane's own values — the most adaptive, and what ImageJ means by "Otsu" |
| `volume` | the (Z,Y,X) stack, per position/timepoint/channel |
| `series` | one position's whole timelapse, so a bleaching series cannot drift |
| `dataset` | everything but the channel, positions included |
| `per_label` | **one population per label region** — each cell judged on its own pixels |
| `per_roi` | one per connected region of a mask, including a drawn ROI |

No population ever pools across channels: two stains have different dynamic ranges, and one
shared level thresholds the dim one into nothing.

**Why `per_label` is not just a convenience.** Take a bright cell (body 400, punctum 900) beside
a dim one (body 80, punctum 180). The dim cell's punctum is *darker than the bright cell's
background*, so **no single level anywhere can select both** — raise it and you lose the dim
punctum, lower it and you take the whole bright cell. Per label, each cell is cut against its own
histogram and both puncta come out. That is why the control exists.

The menu states the cost as you choose: a disabled header names the footprint being read now, and
each option is annotated with the one it would imply. A population folds into the memo key, so
each choice caches separately and flipping back is free.

**Where the band is a readout instead.** Most nodes have no population to choose, and the band
says what decides their footprint rather than going quiet: a filter's footprint comes from the
[2D/3D lever](#9-the-2d3d-lever), Z Project's from its reducer, Overlay's from its output mode.
Hover the card for the line. Threshold's pill also disappears under `method = fixed` — an
absolute cut reads no histogram, so there is no population to pick.

## 8e. What does this node do? — the demo window

Every node can show itself. Press the **?** beside the node's title at the top of the
Properties panel, or **What does this node do?** under the palette's Overview, and a window
opens that runs that node *type* on a small synthetic image — a **phantom** — with the result
beside the input and one control per parameter. Move a slider and the result recomputes.

**What you see.** The header names the node's stage and role, what it does, which phantom it
runs on (nuclei on an uneven background, a Z-stack, a drifting or moving time series, two
channels, a speckle pair, a stage mosaic) and what runs upstream of it for the demo — a
Measure demo is fed by a threshold and Connected Components, a tracker by a segmentation of a
moving field. **Before** is the phantom; **After** is the node's output. Both zoom and pan
like the Viewer. The status line names the values in play and how long the run took, and
**How it works** unfolds the node's key features, its sockets with the gesture each one
offers off the image, its modes and the compute's own description.

**Controls.** A number gets a slider and a spin box; the slider's span comes from the
parameter's unit and its default (a µm radius spans a few microns, a level the phantom's own
intensities, an iteration count 1–50), the box types any value at all. A choice is a
dropdown, an on/off a tick, a mode a dropdown that hides and shows the parameters it governs,
exactly as the Inspector does. A parameter marked *auto* starts at the value the phantom's
calibration derives, as its Inspector box would. A value the demo fixes — a layer name, a
table column, a drawn shape list — is a grey chip. Settings that only affect display (a
drawing tool, a brush size) are not shown: the compute never reads them.

**Live, latest wins.** Every change is computed off the GUI thread; the After view dims while
a run is in flight and is never blanked, and a result for a superseded value is dropped. The
upstream chain is cached, so only the node you are moving recomputes. A node whose method
loads a network (Segmentation with StarDist or CellSAM, ZS-DeconvNet), the DIC / DVC solvers
and mesh rasterization show a **Run** button instead; a node that measures slow twice in a
row switches itself to Run and says so.

**What After shows** depends on the node: an image (with a **Compare** dropdown — Wipe, with
a divider slider; Checkerboard; Difference — for an image-to-image node), a mask or a
distance / flow field as a heat map, label outlines, detected points, tracks (with a
**Frame t** slider on a time series, **Plane z** on a stack), displacement arrows, mesh
vertices, the table a measurement wrote, or the figure a plot drew. Nodes that change the
axes — a crop, a projection, a stitch, a channel merge — say so in the status line.

**Guides.** A node that does not transform pixels — a loader, a writer, a dock, a page
boundary, a zone, a group boundary, a reroute, the sweep and simulation controls, the Viewer
tap — opens the same window without a run: its key features and how to use it, then its
sockets, modes and how it works. Draw Regions is not one of them: its demo rasterizes a
rectangle with a cut-out, a circle and a polygon from a built-in shape list, so you see what
Apply produces, while its guide walks the Draw → Tool → Operation → Apply flow.

**Synthetic data.** A node whose behaviour depends on what it is given can offer several worlds: a **Synthetic data** dropdown above the modes switches the phantom, the caption under the title states that world's true motion or layout, and your settings carry over (the 2D/3D lever re-derives from the new stack's depth). Registration offers eight — drifting beads, sparse faint beads, a turning bead field, a turning body, a shearing body, a deforming body with and without a drawn estimate region, and a bead stack drifting in z — the worlds `scripts/registration_synthetic_bench.py` measured the kernel on; each one's note says what to try. When a node writes per-frame values (Registration's `drift_y` / `drift_x` / `drift_z` / `drift_confidence`), the status line shows them for the viewed frame, so the correction the node applied can be read against the caption's true motion: with beads drifting (+1.5, −2.0) px per frame, frame 5 should read `drift_y −7.50, drift_x +10.00`.

The window is a sandbox: nothing in it reads or changes the node on the canvas. One window
opens per node type and stays open while you select other nodes, so two types can be compared
side by side. A node whose compute needs an optional package that is not installed (PIV needs
`openpiv`) says so instead of running. The phantoms live in `nodegraph/phantom.py`, each
node's recipe in `codemap/node_demos.json`, and the self-test runs every node's demo once so a
node that cannot demonstrate itself cannot ship.

## 9. The 2D/3D lever

Nodes whose kernel has a spatial extent carry a **2D / 3D switch in the card header**. It is
a genuine dimensionality choice, not a hint:

* **2D** — the op runs per `(Y, X)` plane.
* **3D** — the op runs on the whole `(Z, Y, X)` volume, with **anisotropic** axial
  parameters (`sigma_z`, `radius_z`, … appear only in 3D mode, defaulting to the lateral
  value).
* The default is **metadata-adaptive**: `z > 1 ⇒ 3D`.
* The switch is **greyed out when the incoming z is known to be 1** (unknown ≠ 1, so an
  unresolved source never greys it). A saved graph locked to 3D on `z == 1` paints a red
  validation badge.
* 2D and 3D memoize **distinctly**, so flipping the lever recomputes rather than serving the
  other dimensionality's cached result.

Some nodes deliberately have **no** lever:

* Pointwise ops (Gamma, Threshold) are dimension-agnostic.
* A **scope** choice is not a lever: Normalize's `plane / volume / series` is a plain mode.
* A node whose dimensionality is **inherited from its input geometry** has no lever by
  design — `transform.rasterize_field` and `analysis.accumulate_field` read it from the
  field's own provenance, `transform.label_to_points` from the Label instance's own `z_kind`
  (per-plane labels must give per-plane dots), and `analysis.boundary_band` /
  `analysis.tessellate` are 3D-only. A lever there could disagree with the data and silently
  corrupt it.
* A node declaring `stack_of_2d` honesty (Wavelet Denoise, Bilateral) still shows a 3D mode
  but tells you it stacks 2D results — it never pretends to be volumetric.

---

## 10. Domains, layers and the layer picker

A Dataset on the wire is not just pixels: it carries **attribute layers** on **domains**.

**Acquisition-lattice domains** (coarsenings of the image hypercube):
`Voxel (m,t,z,c,y,x)` → `Plane (m,t,z)` → `Frame (m,t)` → `Timepoint (t)` / `Multipoint (m)`
→ `Global ()`, plus the orthogonal `Channel (c)`.

**Detected-structure domains** (produced by analysis): `Label`, `Point`, `Track`, `Mesh`.

That is what the domain chips on Dataset sockets mean. Practical consequences:

* A mask, a distance field, a band raster are **Voxel** layers.
* Segmentation results are a Voxel raster **and** a `Label` table (one row per region).
* Detections are a `Point` table; tracking adds a `Track` table **and** a `track_id` column
  written back onto the member layer.
* `analysis.tessellate` produces a `Mesh` — the one domain carrying topology (which vertices
  form which face) — which `transform.rasterize_mesh` turns back into a filled Label volume.
  `analysis.voronoi` writes one too (in 3D), alongside its territory raster.
* `transform.label_to_points` goes the other way across the structure spine: it **creates**
  Point rows from `Label` regions, which is what the attribute-moving bridges cannot do.
  `transform.grow_points` (**Grow**) is its inverse under `grow=points` — it creates `Label`
  regions (and their raster) from `Point` rows by growing each dot to a physical radius, which
  is how a detection-only graph gets objects it can measure, track and export. Its other three
  branches stay inside the `Label` domain: they grow an existing segmentation from its **own**
  shape (outward from each region's border by a µm distance, by resampling that outline about
  its centroid, or by replacing it with an ellipsoid), which is the Label→Label constructive
  hop — not a bridge, since no rows cross domains.
* `transform.transfer_domain` moves a **lattice** attribute between lattice domains
  (coarsening reduces over the dropped axes; refining broadcasts). Structure hops use the
  built-in bridges inside the relevant nodes.

### The layer picker

Nodes that consume a named layer (`mask`, `labels`, `points`, `source`, `mesh`, …) present an
**editable combo offering exactly the layer names actually present upstream** — you pick
instead of retyping. Free text is still accepted for hand-authored graphs. A node is never
offered its own output.

Three behaviours worth knowing:

* **A layer socket resolves itself.** If the name it holds is not on the wire and there is
  exactly **one** candidate of the right kind, that one is used, and the run says which on the
  progress line (`using Label instance 'CELLS' — …`). So renaming a segmentation does not
  break the nodes below it, and two nodes whose defaults happen to disagree still connect. It
  never picks *between* candidates: two label rasters on one wire is a real question, and the
  node stops and lists them for you to choose from the dropdown. A name that **is** present is
  always taken literally.
  Optional layer sockets are excluded on purpose — Correlate DIC's `roi` and Segmentation's
  seed `mask` mean "no ROI / no seed mask" when they name nothing, and inferring one would
  quietly restrict the run.
* The catalog is **not monotone**. An axis-changing node (crop, resample, z-project, stack,
  channel select) **drops** lattice layers whose shape no longer matches. If a mask
  disappears after a crop, that is the rule working — re-derive it after the crop.
* Some producers write layers no socket names (drift's `drift_y`/`drift_x`, extract-boundary's
  `<labels>_boundary`, measure's columns on the label table). Those appear in the picker too.


## 10b. Math with units, and cropping by a region (V4.00 step 12)

Three **Math** cards and one crop, offered on **every page** — math is done wherever the
numbers are. Every one of them knows what its numbers measure.

**Units.** A number on the wire — a Global scalar from *Reduce → Scalar*, a column of a
Label/Point/Track table, a per-plane layer — now carries a **unit**: the one its producer
recorded (the Math cards and Reduce → Scalar record what they write), or failing that the one
the catalog's naming convention says (`area` is px² on a 2D table and voxels on a 3D one,
`x`/`y` are px, `t` is a frame, `*_um` is µm, `*_intensity` is counts, Object Metrics'
velocities are µm/s). A name the convention does not know is **unknown**, and stays unknown
through arithmetic rather than being silently called dimensionless; set *Unit of A* on the
Math card to say what it is. Units compose (µm × µm = µm², counts ÷ px² is a density), a sum
of different *dimensions* is refused (px² + µm), and a sum of different *units* of one
dimension converts the second operand into the first's by the calibration first (px² + 1 µm²
adds 4 px² at 0.5 µm/px). `to_physical` converts pixels to microns, voxels to µm³ (pixel size²
× Z step) and frames to seconds; `to_pixels` goes back. A conversion that needs a calibration
the data does not carry is **refused, naming the key** — never guessed at 1:1.

* **Mask Math** (`math.mask`) — set algebra on masks: `subtract` (A − B), `union`,
  `intersect`, `xor`, `invert`. **Leave A empty and it is the whole frame**, so `subtract`
  with B = your mask is the **background mask** in one card ("the area of the image minus
  the masks"). B may come from a second wire (`Other`) — a mask made on another channel or
  another page — and may be narrower on m/t/z/c (a one-channel mask applies to every
  channel); y/x must match. Any raster counts as a mask (a label raster, a distance field:
  nonzero is inside). Writes one new Voxel mask; the image is untouched.
* **Image Math** (`math.image`) — pixel arithmetic between this image and another branch's
  (`Other`) or a constant: add, subtract, multiply, divide, min, max, absolute difference,
  mean. Lazy per plane, float output. The second image may be a projection, one timepoint or
  one channel of the **same field** (it broadcasts), never a different field. The value scale
  follows: `add` widens the declared bit depth by a bit, `multiply`/`divide` drop it (the
  result is not counts), the rest keep it; division by zero is NaN.
* **Math** (`math.values`) — arithmetic on the numbers a Dataset carries, on the domain the
  **On** lever names: a column (Label/Point/Track), a per-plane/per-frame layer, a Voxel
  raster or a Global scalar; against another such number on this wire or on `Other`, a Global
  scalar (applied to every row), or a constant with a unit. `add`, `subtract`, `multiply`,
  `divide`, `power`, `min`, `max`, `abs`, `sqrt`, `log10`, `to_physical`, `to_pixels`. The
  result is a new column beside A (or a new layer/scalar), named from the operands
  (`total_intensity_per_area`, `area_physical`, `sqrt_area`) unless you type one, with its unit
  recorded; the next card's column picker offers it. Recipes: `area` → `to_physical` = µm²;
  `total_intensity` ÷ `area` = counts/px²; `n_cells` (Reduce → Scalar, count) ÷ `field_area`
  (another scalar) = cells per µm²; `speed` × 60 s = µm per minute.
* **Crop by Region** (`util.crop_region`) — crop to a **mask, drawn regions or a label
  raster** instead of a rectangle. The region is any Voxel raster on the wire or on the
  `Regions` wire (a Threshold mask, an ROI Mask, Draw Regions' patches, a segmentation), and it
  need not be rectangular or connected. **Extent**: `frame` keeps the image's extent and
  fills everything outside (masking — nothing moves); `fit` shrinks to the box around
  everything inside (+ `Margin`), and the field's corner moves with it (`origin_um`), so
  Stitch, Overlay and Canvas place it back; `each` cuts **every object out into a position of
  its own** — the output's M axis is the objects, each in a window of the common size at its
  own corner, with its `origin_um` and a `position_name` (`obj1`, `obj2`, …; `B03_obj1` on a
  multipoint) — so *Split Positions* fans them out and every card downstream reads which
  object it is on. **Objects** are the connected regions of the region's footprint over every
  frame (a cell that moves is one object; two that touch are one) or, under `labels`, one per
  distinct raster value. **Keep** `inside`/`outside`; the card's second socket, **`outside`**,
  carries the inverse of `out` at the frame's extent whatever `Extent` says, so one card gives
  both. **Fill** `zero` (the image's own dtype) or `nan` (float32; a NaN-aware mean ignores the
  blanked pixels). Masks are windowed and blanked with the image, Label/Point rows outside are
  dropped and the rest shifted into their window (and, under `each`, moved onto their object's
  position), per-position metadata follows each window's source position. In 3D the Z range
  shrinks too and objects are 3D components; in 2D an object is a column of the stack.

What will bite: a wire carrying **two rasters** (a `mask` and a `labels`) makes the region
and mask pickers refuse until you pick one — name it in the dropdown. `each` with `labels` on a
**series** gives one object per id per frame (most producers number per frame); use
`components` for a series. `fit`/`each` make Y/X (and M) **unknown** at edit time — the card
cannot know the box before it has the mask — so a µm-derived default downstream re-derives on
the first pull. Image Math on a branch that was cropped or drift-corrected differently from the
data is refused rather than combining pixels from different places.

---

## 11. Spreadsheet & export

The Spreadsheet groups the pulled Dataset's structure layers into **one table per
`(domain, layer)`** — rows are elements ordered by id, columns are attributes with the
coordinate columns (`id,m,t,c,z,y,x`) first. A mesh shows as **three** tables (elements /
vertices / faces), which is exactly how it is stored.

Voxel/lattice attributes are per-voxel rasters — those belong in the Viewer, not here.

**A pixel table shows as its pixels** (2026-11-02). Measure with Members = pixel
([§15](#15-node-reference)) writes one row per voxel, and the Spreadsheet draws that table
as a **strip**: one grey square per pixel, laid left to right and wrapping line by line to
the panel's width.

- **Sort by** any column, ↑ or ↓ (NaN always last). Sorting by `intensity` turns the strip
  into the region's histogram drawn as a ramp, by `edge_dist_um` it reads rim to core, and
  by `label_id` each region is a run of its own pixels.
- **Colour** is one numeric column in grey, from its 0.5th percentile (black) to its 99.5th
  (white). A NaN cell is tinted so it never reads as black.
- **Size** sets the side of each square.
- **Hover** a pixel for a rounded card with every column of its row.
- **Pixels | Table** beside the Domain picker switches to the rows of numbers.

The per-file tabs filter the strip like the grid. Only the visible lines are painted, so a
million pixels scroll like a hundred.

**File → Export table…** (`Ctrl+E`):

| Format | Notes |
|---|---|
| `.csv` | one file; several tables are written in long form with leading `domain` / `layer` columns |
| `.parquet` / `.arrow` | one table, same long form, via pyarrow |

A **pixel table**, or any table longer than a spreadsheet opens (1,048,576 rows), goes to a
**file of its own** beside the one you name, `<name>_<table>.<ext>`. It is written
column-wise, so it is never built up row by row in memory, and it does not fill the shared
sheet with blank cells. The dialog offers Parquet first when a pixel table is on the
output. The status bar lists every file written. To write tables from inside a graph, on
every run, use the **Export Table** node (`io.write_table`, [§15](#15-node-reference)).

### Exporting IMAGES — the Export TIFF node (V3.00)

Tables come out through the menu; **pixels come out through a node**. Drop an **Export
TIFF** (`io.write_tiff`) anywhere in the graph, point `File` at a destination, and the
Dataset on that wire is written when the node runs. It is a **tap, not a terminal** — the
Dataset passes through byte-identical, so you can keep wiring downstream and a Viewer after
it still shows exactly what went to disk.

Being a node rather than a menu item is the point: the export is part of the saved graph, it
diffs, it re-runs on another machine, and it runs headlessly and under LabLink
([§17](#17-headless--scripted-use)) without anyone clicking anything.

**It streams.** One `(Y,X)` plane is read and handed to the encoder at a time, so peak memory
is a single plane no matter how long the series — a 49-position timelapse exports on a laptop.
Encoding runs across all cores behind the read. Measured write throughput on this machine:
**~1.4 GB/s uncompressed**, **~230 MB/s zlib** at Level 1, **~33 MB/s lzma**. How much the
compressed options *shrink* the file depends entirely on the data — watch the first export
rather than trusting a rule of thumb.

**`zstd` would be the right default and is not available here.** It needs the `imagecodecs`
package (not installed) or Python 3.14's built-in zstd; this is Python 3.12, so selecting it
is **refused up front** with that explanation rather than failing partway through a large
export. `pip install imagecodecs` makes it — and LZW — work.

**The metadata is the envelope on that wire, transcribed verbatim.** Physical XY and Z
sizes, frame interval, significant bits (a 12-bit ND2 says **12**, so no reader auto-contrasts
against 65535), per-channel names and emission wavelengths, and a per-plane stage position and
time offset. Because it is read from the wire and not from the file, **an export after a crop
describes the cropped data** — the corner moved by the cut, the sampling unchanged. A value
the envelope does not hold is left **out** rather than defaulted: a single-plane file gets no
Z spacing, and a file whose timestamps the SDK never filled in gets no frame interval. Absent
reads as "unknown" to every OME consumer; a fabricated `1.0` reads as a measurement.

Pick `Model` by **which program has to open it**: `ome` for anything that will be measured
(and the only one that can hold several positions in one file), `imagej` when the destination
is Fiji and you want it to open instantly and calibrated, `plain` only for code that just
wants planes.

**What `Existing = skip` actually checks.** Every file this node writes carries a private
stamp — a digest of the pixel source, the positions and the whole metadata block. `skip`
rewrites *unless that stamp proves the file on disk is already this exact export*. So an
identical re-run costs no I/O, deleting the file brings it back, and **changing anything
upstream still produces a fresh file** — a stale export under the name of a new one is not
reachable. (An unchanged graph re-pulled in one session never reaches the node at all: the
memo answers first, which is cheaper still.) Use `overwrite` when something outside the graph
may have touched the file, and `refuse` for a destination that must be written exactly once.

Writes go to `<path>.part` and are renamed on success, so an interrupted export cannot leave
a truncated file wearing the real name.

### Exporting an interactive HTML view — Export HTML, → HTML and Export ▾ → Interactive HTML (2026-11-05)

A TIFF holds the pixels and a movie holds a picture of them; an **interactive HTML view**
holds the pixels *and the Viewer*. It is one `.html` file — no server, no network, no
install — that any browser opens to the result as the Viewer showed it, with the Viewer's
own controls rebuilt in JavaScript: the **M / T / Z strips** with a ▶ and an fps spinner
each (hover a T box for its acquisition time), a **toggle and a histogram LUT per channel**
(drag the handles for the window, the middle dot for gamma, type lo / hi, right-click for
the colour presets or a custom colour, **Auto**, **Fit**, **⊞ Split**), the **◈ Overlays**
popup with a tab per layer the result carries (points, labels, tracks, a scalar wash, a
measured field with its colour bar, vectors — in the Viewer's looks, each switchable), the
**hover readout** in the node's own pixel grid (`x 511, y 511 px · 878.9, 878.9 µm · GFP 663 ·
cells 12`), the **scale bar** and the **timestamp**, wheel zoom, drag pan, the keyboard
(← → T, ↑ ↓ Z, PgUp PgDn M, space play, Home fit, 0 one-to-one, S split) and *Save PNG* of
what is on screen. The compositing is the Viewer's CPU path line for line — window, gamma,
emission colour, additive — so a page looks like the Viewer did and a reader can re-window
it honestly.

Three ways in, one implementation (`nodegraph.htmlview`):

* **The Export HTML node** (`io.write_html`, [§15](#15-node-reference)) — a tap like Export
  TIFF: the Dataset on the wire is written when the node runs and passes through
  byte-identical, so the page is part of the saved graph, re-runs per file of a batch and
  runs headlessly. `Frames`, `Positions` and `Channels` narrow what is embedded (`0-99:3`,
  `5,9,12`, `last`); `Z` can collapse a stack to one projection; `Max px` is the longest side
  of every embedded plane (1024, the Viewer's display budget, by default — read through the
  pyramid or strided, never interpolated, so a label raster keeps its ids); `Max file MB`
  is the cap past which the node refuses with the count of planes it had read rather than
  writing a page no browser opens.
* **The Viewer's → HTML button** ([§7](#channels-and-contrast)) — what you are looking at,
  with the windows, colours and overlay settings you set, after a dialog for the file, the
  budget, the frames and the planes.
* **Interactive HTML on a figure page** (the figure toolbar's button, also Export ▾ →
  Interactive HTML; [§2c](#2c-figures--the-analysis-page-is-a-figure-v500))
  — the page as drawn (the editor's own SVG export) with **every image item live**: each
  scrubs its own T / Z / M, re-windows, toggles its layers and reads pixels inside the page's
  layout; a popout scrubs with its parent, twins and cursor followers scrub together; a
  chart answers a hover with its data; ⚙ on a panel opens its full controls. Montages,
  pictures, tables and the decor stay as drawn. The headless renderer writes the same page
  from `--out figure.html`. **Preview** beside the button shows the same export in the
  page's place inside the app, at a preview budget, with ↻ Rebuild, Open in browser and
  Save as… ([§2c](#2c-figures--the-analysis-page-is-a-figure-v500) item 9).

**How big.** A plane costs about its 16-bit size after PNG compression — typically a third
to a half of it for a fluorescence frame. Two 1024 px channels over 200 frames come to
roughly 150 MB; a browser opens that, but not by e-mail. Embed a projection, a frame range
or one channel, or lower the longest side, before raising the cap. Every number the page
shows is read from the source's own grid (the readout and the µm are the node's, whatever
the embedded resolution). What the page does **not** draw: mesh cross-sections and
correlation grids (the Overlays popup says so), and the labels of a 3-D raster on a Z
projection.

---

## 12. Organising a big graph: frames, reroutes, groups, zones

### Reroute dots

**Double-click a wire** to insert a reroute — a real identity pass-through node rendered as
a compact 22 px dot. Use them to keep long wires tidy. Refused on value/field wires (without
dropping the wire).

### Labelled frames — `Ctrl+J`

**Graph → Frame selection…** draws a titled, tinted rectangle *behind* the selected nodes.
It auto-sizes to enclose them, reflows when a member moves, and dragging the frame moves all
members. Frames are **GUI-only** — they never enter the run graph. A frame always has ≥1
member (emptying it removes it); deleting a frame keeps its nodes.

### Regions — draw a box, get ports, duplicate as a tab (2026-10-07)

A frame is also a **region**. **Graph → Draw a region…** (or press **`R`** on the canvas,
or hold **Alt** and drag) arms a box: drag it around a set of nodes and they become a frame
titled *Region*, *Region 2*, … — the cards whose centre lies in the box, so a box that merely
clips a neighbour never grabs it. Every wire crossing the frame's border gets a **port** on
the edge: an input port on the left for each signal entering (one per source socket, however
many cards it feeds inside), an output port on the right for each socket a wire leaves from.
The title bar counts them (*2 in · 1 out*), each port is labelled outside the frame with the
socket it carries, and `Ctrl+J` frames are regions too.

**Duplicate region as a linked tab** (the frame's right-click menu, or Graph → *Duplicate
region as a linked tab* with the frame selected) makes a new **Free page** of the region
alone — a tab beside this page — that is **linked to the region**: the nodes inside follow
this page card for card (grow the frame here and the tab grows), and their values are
overrides there like any linked page (§2 *Linked pages*). What the tab owns are its
**ports**: at each input port the tab gets a **Page Input** of its own, bound to a **Page
Output** this page gains at that socket (named *Region in 1*, …; a second tab reuses it), and
at each output port a **Page Output** of its own (*Region out 1*, …). Those are the tab's own
nodes — re-point a Page Input at another page's output, rename a Page Output, add or delete
one — so every tab of one region can take different inputs, publish different outputs and
hold different values while the graph inside stays one. The frame's title bar counts its
tabs; the Pages panel lists a tab as *region tab*; a tab's edits never go to the master
(edit the region on this page, inside the frame). *Duplicate as linked page* on a tab makes
another tab of the same region; *Make unique* turns a tab into a plain page holding what it
shows. Deleting the frame here leaves its tabs on the nodes they last showed.

Refused, with the reason: a box that encloses no card, a **value wire** across the border (a
port carries a Dataset — put both ends inside the region, or both outside) and a **zone**
the border cuts through (enclose all of it or none of it).

### The action pill and *Reorganize graph* (2026-10-07)

A pill sits at the **top centre of every canvas**. Its text says what it would act on —
*Graph*, *3 nodes*, *Region “Cells”*, *2 regions*, *Region tab · “Cells”* — and lights up
while the region box is armed (*Drag a box around the nodes · Esc*). Click it for the
actions that make sense right now:

| Selected | The pill offers |
|---|---|
| nothing | *Draw a region…*, *Reorganize graph*, *Fit graph* |
| loose nodes | *Group N nodes into a region* |
| nodes in a region | *Remove N nodes from region “…”* (an emptied region goes) |
| loose nodes and one region | *Add N nodes to region “…”* |
| one region | *Duplicate region as a linked tab*, *Rename region…*, *Ungroup region* |
| several regions | *Group N regions into one* (the oldest keeps its name), *Ungroup N regions* |
| a node-group card | *Ungroup node group* |
| a region tab | *Go to the region on “master”* |

**Ungroup region** removes the frame and leaves the cards where they are; a tab of the region
keeps the cards it showed. An action that cannot run here is still listed, greyed out, with
the reason when you hover it — on a linked page the region edits are its master's.

**Reorganize graph** (also Graph → *Reorganize graph*) lays the page's cards out **left to
right by data flow**: a card's column is the longest chain of wires in front of it, a source
sits one column before the card it feeds, a chain of single wires comes out straight, and no
two cards overlap. **Every region stays whole** — laid out inside, then placed as one block
with room for its title and port labels, so no other card ends up inside it. A region whose
wires leave it and come back into it through outside cards cannot be one block; it is laid
out card by card, and the status bar names it. On a linked page the layout is the master's,
so the master moves too; on a **region tab** only the tab's own Page Inputs and Outputs move,
round the region. **Undo reorganize** in the pill puts every card back, for as long as no card
has moved since.

### Mirror and merge — one wire, many nodes (2026-10-12)

The button **beside the action pill** steps the page through three modes: **off** (the
default: every wire is an ordinary wire, and no card shows a checkbox), **Mirror** and
**Merge**. While a mode is on, every card has a **checkbox at the right of its header**, and
every region has one at the right of its title bar. **The ticked cards are the selected
cards.** Selecting cards, by clicking, dragging or drag-selecting, ticks them, and selecting a
region ticks every card in it. A box adds its card or region to the selection or takes it
out, without clearing the rest. A plain click on empty canvas deselects, and so unticks,
everything. Turning a mode on ticks whatever is already selected. A wire you then draw **out
of a ticked card** applies to all of them:

* **Mirror** — every other ticked card gets **its own copy** of the node the wire reaches. The
  copy has the same type and values and the same wire from its own card, sits at the same offset
  from it, and takes the original's other incoming wires too, so a shared reference stays
  shared. This works for a wire dropped on an existing node and for a node made from the
  link-drag search. **The new nodes then become the selection** — the one placed and every
  copy — and the cards they came from drop out of it. **While in mirror mode, editing any of
  the copies edits all of them**, on the card or in Properties. A Page Output's name and a card's
  title stay each copy's own.
  **The mirror continues down the chain.** Each ticked card starts a *lane*. A wire drawn on
  from any mirrored copy is drawn in every lane. To a new node, each lane gets its own copy,
  and those copies continue the same way, however long the chain. To a node that is itself
  that lane's copy (say Z's Overlay, when drawing from Z's Gamma), the same wire is drawn
  between each lane's two copies and no node is made. A copied node's other inputs follow
  their lane too. A wire from one lane into another lane's copy stays a single wire, and the
  status bar says so.
* **Merge** — **every ticked card is wired into the one node** the wire reaches. The card you
  drag from goes into its **primary (first) input**, and the others follow **in alphabetical
  order** of their titles. They fill a node's several inputs in turn (Overlay's two), its
  growing slots (a Timeseries Builder's files, a Viewer's sources), or a multi-input socket
  (Merge) all at once. If the node cannot take them all, **the merge is refused and nothing
  changes**. A node with only one input always refuses, and the status bar says why. A node
  made from the link-drag search for a refused merge is removed again.

Switching between Mirror and Merge keeps the ticks. So **mirror a step, switch to Merge, and
draw a wire from one of the new copies** to bring every lane back into one node.

While a mode is on, the canvas is **outlined at its very edge**: **white** for mirror,
**yellow** for merge. It is a square band with a dark hairline inside, so it reads on both
themes. It stays clear of the troubleshooting frame, which is amber, rounded and further in,
with plain canvas between the two. Ticked cards wear a ring in the same colour. **Clear
selected**, beside the mode button, unticks and deselects every card; the mode stays on.
Stepping the button to **off** unticks everything and ends the mode, so the copies become
ordinary nodes, edited one at a time again.

A wire drawn while off, from an unticked card that is not a mirrored copy, from a card that is
the only one ticked, or from an input socket, is an ordinary wire. So is a wire from a mirrored
copy in merge mode: merge acts on the ticked cards. The mode, the ticks and which nodes are
copies of each other belong to the page and the session; they are not saved with the file.

### Node groups — `Ctrl+G` / `Ctrl+Shift+G`

**Graph → Group selection…** collapses a selected **linear** sub-chain (exactly one external
Dataset input and one output) into a reusable group **definition** plus a single purple
`group:<name>` **instance** card wired to the same frontier. **Ungroup** reverses it.

* A source node cannot be grouped — its seed would be buried.
* At run time the instance is **expanded inline**, so the engine, memo and metadata pass need
  no group awareness; downstream domain rails read correctly **through** the opaque instance.
* Groups are nestable, and a group that contains itself is rejected with a clear error.
* Both the instance and its definition are saved, and round-trip.

### Repeat / Simulation zones

**Graph → Wrap selection in Repeat zone…** bounds a body between paired `In`/`Out` markers
with a feedback back-edge, then **unrolls** it into a flat per-iteration chain. Because the
result is an ordinary acyclic graph, memoization works per iteration: re-pulling an unchanged
graph is fully cached, editing the seed or a body param invalidates from that point on, and a
downstream edit leaves the zone cached.

* Iteration 0 is fed by the external Dataset wired into `In`; later iterations get the
  feedback instead. A loop-invariant input wired straight into a *body* node feeds every
  iteration.
* **Simulation** zones are the same mechanism with temporal intent. Put a **`zone.frame`**
  node in the body and iteration *t* processes frame *t* while the `In`/`Out` feedback carries
  cross-frame **state** — a scan over frames.
* A genuinely stateful/random body can be flagged impure, which makes it non-cacheable across
  pulls rather than silently wrong.

---

## 12b. Docking: bake a chain to disk and free the memory (V2.18)

On a large series, a long chain gets expensive in two ways at once. Every realized
intermediate is **held** — a mask or a label raster is a full `(M,T,Z,C,Y,X)` array in RAM,
not a lazy provider — and every time one is evicted, getting a plane back means **re-running
the whole chain above it**. Past a certain point, adding one more node means waiting for
twenty again.

A **Dock Data** node (Nodes palette → `io`) cuts that. Drop it mid-chain, freeze it, and the
nodes above it **grey out** and are dropped from the run graph entirely. You keep building
downstream at the cost of a fresh load, not the cost of the whole pipeline.

### Hold or Bake — two ways to freeze (V2.26)

The node has **three** states, and the middle one is new. Both frozen states cut the upstream
edge and grey out the chain; what differs is where the frozen bytes live.

| | **Hold** | **Bake** (dock) |
|---|---|---|
| Cost to enter | **effectively instant** — nothing is written, nothing is copied | one pass over the series |
| Disk | none | the checkpoint |
| Frees memory | **no** — the payload is still held, it just stops being recomputed | **yes** — full-size rasters come back memory-mapped |
| Survives reopening the file | **no** | yes |
| Counted against a cache budget | no | it is a file; the size is shown |
| Precision choice | n/a (nothing is stored) | required |

**Hold is the troubleshooting action.** Freeze a stitch, a merge or a projection once, then
tune everything downstream against it without paying for it again. It is the same idea as
Cell-Tracker's *Set as raw data*, and cheaper: the payload is pinned exactly as it is, with no
copy at all.

**Bake is the durable one.** It is what you want when the chain is settled, when you need the
memory back, or when the result has to still be there tomorrow.

Press **Hold** and the card reads **HELD**. Press **Release** to run the chain live again.
Reopen the graph and a held dock reads **RELEASED** in red and says so — a hold lives in
memory, and memory does not survive a reload. It is never quietly re-run for you and never
quietly downgraded to live: either would put a multi-minute chain back into every pull while
looking like it had worked. One click on **Hold** freezes it again, or **Bake** it so next time
it survives.

### How fast a bake is (V2.26)

Measured on a 1.25 GiB uint16 fixture, 160 planes, three pyramid levels:

| | before | after |
|---|---|---|
| **2D data** — a timelapse, a Z-projection, a **stitched** mosaic, a **merge** | 23.0 s (55 MB/s) | **6.6 s (193 MB/s)** |
| a real Z-stack | 9.4 s (136 MB/s) | **5.7 s (226 MB/s)** |

The 2D case was the slow one and it is the common one, because everything the Dock exists to
freeze — projected, stitched, merged — has `z == 1`. Three things were wrong, all now fixed:
the on-disk chunk was computed from the Z axis alone, so a 2D series wrote one small chunk per
plane; the pyramid was mean-pooled on a single core through a `float64` intermediate instead of
using the pooled, chunk-aligned builder the ingest already had; and the compression level was
inheriting blosc2's default of 5 rather than the 1 it reads as. The pyramid a bake writes is
**bit-identical** to the one an ingest writes, and every level is now marked complete on disk,
so a re-bake can no longer leave a stale higher level to be trusted.

A bake can also be **stopped**. Nothing is recorded, so the folder reads as un-baked rather
than as a shorter valid series.

### Freezing the source costs a file copy, not a re-encode (V2.26)

The cheapest thing you can ask a dock to do is *"freeze the load so I stop re-ingesting"* — a
Dock right after **Load**, or after nodes that only pass pixels through. That used to be the
one case that paid full price: the bake decompressed the store off disk and compressed it
straight back, to produce bytes that were already sitting there.

It now **copies the store's files** instead, which moves the compressed bytes and skips both
codec passes. On a 1.25 GiB store: **12.4 s → 2.6 s.**

The copy is taken only when the result would be byte-for-byte what a full write produced, so
it is silently skipped — with no loss but the time — whenever anything could differ:

* the input is not a store on disk (any computed chain, a stitch, a merge, a filter);
* the **Precision** you chose is a real conversion. Integer data passes through untouched at
  every precision, so a raw uint16 file copies; a float chain baked to `float32` does not;
* a node between the store and the dock changed the geometry;
* the source store is not sound — a half-written one is the case this matters for, and a copy
  is the one path that would carry it over verbatim. Both the completeness marker and the
  chunk census are checked, and a refusal leaves nothing behind.

`NODEGRAPH_DOCK_COPY=0` forces every bake through the full re-encode, for when you want to
compare the two.

### What gets baked

The whole Dataset, not just the picture: the image pyramid, every **Voxel** layer (masks,
label rasters), the coarse lattice attributes (Frame/Plane/Channel/Global), every structure
table (Label / Point / Track / Mesh) with its `z_kind` provenance, and the calibration. So a
dock placed *after* Segmentation or Track Objects keeps its masks and tables — the
spreadsheet and export read exactly what they read before.

Full-size Voxel layers come back **memory-mapped**, so a docked segmentation costs no RAM;
the pages you touch are paged in by the OS and are not counted against the memo budget.

### Precision — you have to choose

There is no default, on purpose. Filter nodes compute in **float64**, so baking "what was
computed" is 4× the bytes of the original uint16 file.

| Choice | When |
|---|---|
| `float32` | The usual answer after a filter chain. Half the size of float64, ~7 significant digits — beyond what a 12-bit sensor recorded. |
| `float64` | Bit-identical to running live. Pick it when you need exactness more than disk. |
| `uint16` | Smallest, but only correct while the values are still camera counts. Normalized `[0,1]` or negative data is **refused**, not quantized. |

Integer and boolean data — label rasters, masks, a raw camera frame — is always stored as
itself, whatever you choose.

### Baking

**Run → Bake selected dock… (`F6`)**, the **Bake** button in the Inspector, or the node's
right-click menu. You are told the range, the precision and the folder before it starts.

* **Range** is the whole series by default. *Bake selection only* bakes just the frames the
  Viewer's M/T/Z strips have picked — a shortcut for checking a chain, since the checkpoint
  then holds a **truncated** series that every downstream node will run on.
* **Where** is `<your-graph>.docks/<node-id>/`, beside the saved file. `NODEGRAPH_STORE_DIR`
  relocates it exactly as it relocates an ingest store. Set the *Dock folder* parameter to
  point at an existing bake instead — to share one between graphs, or to put a big dock on
  another drive.

### After it is baked

The dock's card reads **DOCKED** and the chain behind it dims to **DORMANT**. A node feeding
both a docked dock *and* a live branch is **not** greyed — it still runs for that branch.
Dormant nodes stay fully visible and editable, and you can still select one and pull it; it
just recomputes on demand, since nothing else is asking for it.

**Edit something upstream and nothing happens behind your back.** The dock turns amber and
says *stale*; it keeps serving the old bake until you press **Re-bake**. Changing the
precision marks it stale the same way. **Un-dock** runs the chain live again and leaves the
checkpoint on disk, so re-docking is instant.

Docks chain: bake one, add ten nodes, bake a second. Editing above the first dock does not
stale the second — the first one's frozen bake stands between them. A **held** dock stands
between them the same way, for the same reason.

### It survives save/load

(A **hold** does not — see the table above. Everything in this section is about a bake.)

The folder is stored **relative** to the graph whenever it sits beside it, so a project
directory can be moved or handed to someone else and the docks stay attached. A loaded graph
comes back already docked, and the axes, calibration and layer catalog every downstream node
reads are seeded from the checkpoint's manifest. Batch runs of a saved graph
(`headless_engine`) skip the docked chains too, rather than silently recomputing hours of
work.

If a bake is interrupted, the folder reads as *absent* rather than half-valid — the dock says
so and offers to bake again.

---

## 12c. Iterating a parameter: sweeps and searches (V2.19, segment rewrite V2.22)

A **Repeat zone** iterates *data*. The **Iterate** node (`flow.iterate`, the `flow` category)
iterates *parameters*: it re-runs a stretch of your graph once per value and keeps one result.

**Nothing flows through the card.** Iterate is a control — like Blender's *Random Value* — not
a stage in the pipeline. You never re-route your chain into it and out again; you point it at
a stretch of graph and at the parameters you want varied, and the result comes out of that
stretch's own last node, where it always did.

### Wiring one up

1. Drop an **Iterate** card anywhere near the chain you want to tune.
2. Wire the **segment**: the output of the LAST node of the series into the card's **To**, and
   — optionally — the FIRST node's output into **From**. That pair is the stretch that
   re-runs.
3. In the Iterate panel, pick what to iterate from the **V0** dropdown. It lists every
   parameter and every mode dropdown of every node inside the segment — read down the series,
   node by node — and choosing one wires it. Use the **+** row below it to add a second
   parameter; that raises **Variables** for you.

That is all. **The result leaves through the series' end node**, so anything already reading
that node — a Viewer, an Export, a branch you drew last month — keeps working and now gets
the kept iteration, and the sweep simply *runs* whenever you view any of it. The card's own
output serves the same payload if you prefer an explicit wire, but nothing requires it.

**From is optional.** Leave it empty and the series starts wherever the driven parameters
are. Wire it to pin the start: everything above it becomes **loop-invariant** — computed once
and shared by every iteration — and the stretch cannot quietly grow the day you point a
variable at a node further up.

The V0 list is *scraped from your graph*, not a fixed menu: a param that this card could not
legally drive is never in it (see [what it refuses](#what-it-refuses-and-why)), and a param
another slot already drives is dropped from the others' lists. Picking a mode dropdown or a
text field also sets that variable's **Type** to `text` for you, because a number and a name
leave the card on different outputs.

You can still point a variable by hand: drag from the card's **V0** output onto the parameter
itself. The dropdown builds exactly that wire, so the two are the same edit — the menu is
just the way that does not require hunting for the control. (Mode dropdowns grow a port as
soon as an Iterate node exists in the graph; the 2D/3D lever deliberately does not, because
sweeping it would produce errors rather than comparisons.)

The driver wire and the To wire close a loop on the canvas, which is intended — the driver
wire is not a data route, so it never makes the graph cyclic.

> **Viewing a node inside the segment.** Double-click it as usual. It has one result per
> iteration and no card of its own, so you are shown the one the **ITER** strip is on —
> which is what you want while tuning: move the strip and the node you are tuning follows.

> **Opening a V2.19 graph.** The old **Collect** input became **To** — same wire, same
> meaning (the end of the series) — and files saved against it are migrated on load.

### Choosing the values

Each variable picks a **source**:

| Source | Fields | Use it for |
|---|---|---|
| `list` | comma text | explicit values, and the only source that can sweep **text** (`otsu, li, yen`) |
| `linear` / `log` | from · to · steps | an even range; `log` for anything spanning decades |
| `around` | centre · ±% · steps | **leave the centre empty** and it anchors on the target parameter's own value — its override if you pinned one, otherwise the value its metadata rule derives from *this* file's optics. That is what keeps a saved sweep meaningful on the next file. |

Raise **Variables** to sweep up to four at once. **Combine** is `grid` (every combination) or
`zip` (the i-th value of each). The panel shows the resolved iteration count before you run
anything, and refuses past 64.

### Keeping one

**Preserve** decides what flows downstream:

* **picked** — the iteration you chose. This is the *cheap* one: only that iteration is
  computed, so a finished graph costs one run, not N.
* **first** / **last** — the ends of the sweep.
* **best** — the one with the highest (or lowest) **metric**. A metric is a `Global` scalar,
  which is what the **Reduce → Scalar** node (`analysis.reduce_scalar`) exists to produce:
  put one inside the segment, point it at a domain + column + reducer (`count` on any
  Label column gives the object count), name it, and name that same name in the Iterate
  node's Metric field.

The output also carries `sweep_<param>` and `sweep_metric` as Global scalars, so a later node
can read which value won.

### Comparing them

Press **Run sweep** in the Iterate panel. Every iteration is computed, the results table
fills in, and the Viewer grows an **ITER** strip below M/T/Z — drag it to flip between the
results (instantly; they are all cached), and stop on the one you want. **Stop sweeping**
returns to computing only the kept one; nothing is thrown away.

> **Scope it first.** Every iteration is a full run of the chain. Turn on **F9
> troubleshooting** and pick the frame you are tuning against, or a six-point sweep on a
> 49-position series is six full analyses. The panel says so in amber when the scope is off.

### Searching instead of sweeping

Set **Mode** to `feedback` and the card stops enumerating and starts *searching* one numeric
variable inside its range:

* **golden** — golden-section search for the value that maximizes (or minimizes) the metric.
* **secant** — drive the metric *to* a **target**: "which threshold gives 500 objects".
  **Tolerance** decides the `sweep_converged` flag it stamps; it does not stop the search
  early (every probe always runs).

Feedback is one variable only, needs a range rather than a list, and cannot drive a dropdown
or a parameter that changes the image's axes — those values have to be known before the run.

### What it refuses, and why

Each of these would otherwise produce a plausible, wrong answer rather than an error:

* a driven node outside the segment (the sweep would change nothing) — the message says
  whether to move **To** down or **From** up;
* a segment with **nothing driven inside it** (N identical iterations);
* two wires into **To** — a series has one end;
* a **frozen** Dock inside the segment — held or docked (every iteration would read the same
  frozen pixels);
* another Iterate node inside, or overlapping, this one's segment;
* one parameter driven by two Iterate cards;
* a branch leaving the **middle** of the segment for somewhere outside it (which iteration
  would it read?) — a branch off the segment's **end** is the normal exit and is fine;
* a parameter that is already fed by a **wire** (a wired value beats a swept one, so every
  row would come out identical);
* a field that only **names** the layer a node writes (same pixels, N different names);
* the 2D/3D lever, and more than 64 iterations.

Those refusals are also what the V0 dropdown is filtered by, so the menu cannot offer you a
target the run would then reject.

---

## 12d. Editing a node while NodeLab is running (V2.20)

You do not have to restart to change a node. Edit the node's own file under
`nodegraph/catalog/`, or the kernel behind it under `nodegraph/kernels/`, save, and the open
window runs the new code on the next pull — same graph, same window, same already-ingested
file.

**Each node is its own module.** `enhance.gamma` is `nodegraph/catalog/enhance/gamma.py`; the
op key *is* the module path. Shared helpers live in `nodegraph/catalog/_shared/`, grouped by
concern, and `nodegraph/nodes.py` is now a 70-line facade that just re-exports the public
names. This is what makes the reload worth using: a node's memo key carries a fingerprint of
its own dependencies, so **editing one node re-keys one node**. Measured on the real catalog:
69 nodes, 65 distinct fingerprints — one edit recomputes one node and leaves the other 68
sitting on their cached results. Before the split there was one module and one fingerprint,
so any edit threw away everything.

**The ⟳ button in the Nodes palette** — beside the search box — re-reads the whole node list
from disk. Use it when the *set* of nodes changed: it picks up a node whose `.py` you created
while NodeLab was open (which nothing else can — an un-imported file is in no list and simply
never appears), retires one whose file you deleted, and reloads any that changed. A new node
arrives as a full citizen: registered, in the palette, placeable, and code-fingerprinted, so
editing it afterwards re-keys only itself. A new file that does not compile is reported rather
than half-registered.

**The ⟳ button in the Properties panel** — beside the node's title — re-reads *that node's*
`.py` from disk, re-registers it, and rebuilds both the panel and the card. Use it whenever
the panel disagrees with your editor: it is unconditional, so unlike the menu action it never
answers "nothing changed". Only that node recomputes on the next pull; anything sharing its
code reloads with it. It is disabled, with the reason in its tooltip, for a group instance or
a GUI-layer op (`io.load`, `view.viewer`, `io.dock`), which are not reloadable.

Note that **re-selecting a node does not re-read anything** — selection just points the panel
at the card you clicked. That is what the ⟳ button is for.

**Auto-reload is also on by default.** Saving is usually enough: the status bar reports
*"Reloaded 1 module, 12 re-keyed"* a moment later. Turn it off under
**Run → Auto-reload on file change** if you would rather choose the moment, reload everything
that changed with **`Ctrl+R`**, or reload one node with ⟳.

What a reload does, in order:

* **Only the modules whose contents changed** are re-executed, plus anything that depends on
  them. A touched-but-unchanged file is skipped, so an editor that writes on a timer costs
  nothing. Edit a shared helper and its users are re-executed too — their parameter sockets
  are *built* from that helper, so nothing less would refresh them.
* **Nodes whose code changed recompute; everything else keeps its cached results.** This is
  the part that makes it worth using: a source's decoded pixels, its store, and every
  untouched upstream node stay warm, so you pay only for the node you edited. Ingesting a
  large ND2 is *not* repeated.
* **The canvas catches up.** Placed cards re-read their definition in place, so a socket you
  added appears on the card you already wired, at the same position, with its wires intact.
  The palette and the Inspector rebuild too — new params, new units, new hover text.
* **A node type you deleted leaves the palette.** A card already placed for it stays on the
  canvas with its wires and cannot be pulled, so putting the definition back restores it
  rather than costing you the graph.

Its limits, which are worth knowing before you rely on it:

* **A syntax error is reported and ignored.** Files are compiled before anything is swapped,
  so a half-typed save leaves the session on the code it already had. `Ctrl+R` shows the file
  and line; an auto-reload only writes to the status bar.
* **A reload is held back while a pull is running** and applied when it finishes — swapping a
  compute out from under a working thread is not safe. The status bar says
  *"Node reload deferred"*.
* **A kernel or shared-helper edit re-keys exactly its users** — the nodes that import it.
  `_shared/map_image.py` (the tiling/halo policy) is the widest at 14 of 69 nodes; most are
  far narrower.
* **Editing the engine re-keys everything, and does not reload.** `nodegraph/streaming.py`,
  `field.py` and friends are genuine dependencies of every compute, so an edit correctly
  invalidates the whole memo — but making it *live* still needs a restart. Only node modules,
  the shared prelude, and kernels reload.
* **A baked dock is not invalidated.** A dock is a frozen artefact you asked for by name;
  re-bake it (`F6`) if the code behind it changed.
* If a file fails *while executing* (not a syntax error — an exception in its module body),
  Python cannot fully undo that. The catalog is put back, but the message says to restart,
  and you should.

### Adding or moving a node

* One node, one file: `nodegraph/catalog/<category>/<name>.py`, where the path matches the op
  key. A module may register a *family* (the four `zone.*` boundary markers share one file
  because they share one compute).
* **Dropping the file in is enough** — the catalog is resolved against the filesystem, so the
  node appears at the next launch, or immediately via the palette's ⟳. Nothing else to edit,
  and nothing to forget.
* Optionally add it to `MODULES` in `nodegraph/catalog/__init__.py` to **place** it. That list
  is the curated registration order — which the link-drag search menu enumerates and
  `scripts/_catalog_snapshot.py` gates. A node that is not listed still loads; it just
  registers last, because its position is genuinely unknown and inventing one would be a
  guess presented as a fact.
* Four import rules, enforced by `test_catalog_import_hygiene`: no importing
  `nodegraph.nodes`; no bare `from nodegraph import X` (use the leaf module); import
  `_shared` **submodules**, never the `_shared` package; and keep `__init__.py` files
  logic-free. Each one, if broken, silently collapses per-node granularity back to
  catalog-wide — the nodes keep working and the memo quietly throws everything away.

Headless equivalent:

```python
from nodegraph import hotreload
hotreload.prime()                     # baseline, right after importing nodegraph.nodes
...
report = hotreload.reload_nodes()     # never raises for a bad node file
print(report.summary(), report.removed, report.added)
```

---

## 13. Saving & loading

`*.nd2graph.json` (`Ctrl+S` / `Ctrl+Shift+S` / `Ctrl+O`, **File → New** re-welcomes).

* The **structure** — nodes (op_key, params, modes), every edge including zone back-edges,
  zones, and group definitions (recursively) — is written by the engine's serializer.
  Output is deterministic and key-sorted, so saved files diff cleanly.
* **GUI-only state** rides in a top-level `ui` object the headless loader ignores: canvas
  positions, mute/collapse, frames, the source node's display title, its captured channel
  descriptors, and the sticky `__locked__` pin list.
* A **Dock**'s state, its checkpoint folder and its bake record are ordinary node
  params/modes, so they are part of the structure, not the `ui` extras — a batch run of the
  saved file skips the docked chains exactly as the GUI does. The folder is written
  **relative** to the graph whenever it sits beside it, so the project folder can be moved.
* Loading validates: an unknown or absent `format_version`, or malformed structure, is a
  clear error rather than a half-loaded graph.
* Files from the retired first-generation editor (`.nd2s_pipeline.json`) **cannot** be
  opened, and no importer will be built.
* **V4.00 — the file is a workspace.** Save writes `format_version` **`3.0`**:
  `{format_version, app_version, workspace: {active, next_page_seq, pages: [...]}}`, one
  record per node-graph page (`id`, `name`, `kind`, `is_master` when set, then the
  single-graph body `graph`/`zones`/`groups`/`ui`; a linked page carries `master` and
  `overrides` instead). A pre-V4 single-graph file (`2.0`) still opens — as one
  **Free** page named after the file — and a tool that only knows single graphs
  (`nodegraph.serialize.from_dict`, an older recipe tool) reads a 3.0 file as its **active
  page**. Page ids (`pg1`, `pg2`, …) come from a counter stored in the file and are never
  re-used, so a Page Input's `<page>:<name>` reference can never silently rebind to a new
  page. Each page's docks bake under `<graph>.docks/<page id>/<node>`. A LabLink recipe
  names its page with `"page"` (id or name; absent = the active page) and the worker runs
  that page **composed** with every page it reads from — its knob and target ids are the run
  ids `<page>/<node>`. The window shows every page through the page switcher (§2, **Pages**).
* **V5.00 — an Analysis page is a figure page** (step 2, 2026-11-03). Its page record
  carries a `figure` object beside its `graph`: the figure document (sources, items,
  links) that the Figure Editor edits, while the graph holds one hidden Page Input per
  figure source — what a run composes. The format stays `3.0`, so an older build opens
  the file and simply ignores the figure. A **V4 file's Analysis page that holds nodes**
  opens as a **Free** page named `<name> (graph)` (its linked pages with it): page ids
  never rebind, so every page that read its Outputs still does. An empty one opens as
  an empty figure page.

### 13b. Saved analysis trials, and running analyses across every core (2026-10-09)

DIC, DVC and PIV can run for hours. Their results are now **written beside the image as they
are produced**, and **read back** instead of being recomputed.

**What is saved, and where.** The analyses below save into one folder beside the source
file:
- the single DIC (pyALDIC), DVC (pyALDVC) and PIV (OpenPIV) nodes;
- every staged card that reads frames: Initial Guess, Local Match and Global Step for DIC and
  DVC, and First Pass and Deform Pass for PIV;
- **Track Objects** with the SerialTrack method, saved per (position, channel, plane) group.

A staged card's trial holds the complete table as it stood after that card, so it loads back
on its own. A SerialTrack trial also holds the finished Track table and the members' `track_id`.


```
Channel640_Seq0001.nd2
Channel640_Seq0001.analysis/
  index.json                     every trial: analysis, label, settings, status, units saved
  dvc_field-3f9a2c1b/            one TRIAL = one combination of settings
    trial.json                   what made it: settings, the upstream chain, the source file
    data/m0003.field.parquet     one file per finished position (and plane, for 2D methods)
```

- **A unit is saved the moment it finishes.** A unit is a position for DVC, and a position ×
  plane for DIC and PIV. Each unit always covers the whole time series, because these methods
  compare frames.
- **A crashed or cancelled run loses only the units still in flight.** The next pull starts
  at the first missing unit.
- **The folder is readable outside the app.** The Parquet files open directly in pandas
  (`pd.read_parquet(folder)`), MATLAB and R.
- **Moving the store.** `NODEGRAPH_STORE_DIR` moves the folder to a fast disk, exactly as it
  does for ingest stores and docks.
- **When the data's folder will not take a file**, the unit is saved in a **spare folder**
  on your own disk instead: `~/.nd2studios/analysis/<file>.analysis.<code>/`. This covers a
  read-only share, a full disk and a failing drive.
  - Every run looks in both places, so a restart still reuses it.
  - The card's progress line says `saved in the spare folder` for such a unit, and
    `NOT saved` only when the spare refused it too.
  - Each half's `trial.json` names the other (`also_saved_in`). Load Analysis lists and
    reads the whole trial from either.

**Each settings combination is its own trial.** A trial is keyed on four things:
- the node's settings;
- the chain of nodes that fed it;
- the source file's identity: path, size and modification time;
- nothing that changes between sessions.

So:
- **Re-opening the graph tomorrow and pulling** loads the saved result in seconds.
- **Changing a setting** starts a new trial, and **changing it back** reloads the earlier one.
  This is how you flip between trials.
- **Trial label** names a combination ("subset 32, tol 1e-3") without changing which trial it
  is.

**Saved results** on each node:
- `reuse` (default): load what is saved, compute the rest.
- `recompute`: redo everything and overwrite the files. Use it after a fix to upstream *code*,
  which the trial key cannot see.
- `off`: memory only.

A pull under **F9 troubleshooting** never saves: quick looks stay out of the folder.

**Load Analysis** (`io.load_analysis`) brings any saved trial back:
- Pick it from the list of trials beside the wired image's source file (and in its spare
  folder). Hovering an entry shows its settings.
- Its tables land on their original layers, with the original provenance. The Viewer's
  overlays and downstream nodes (strain, Accumulate DVC Field, Rasterize Field) work as if the
  analysis had just run.
- It refuses an image whose positions, frames or planes differ from the trial's.
- `Onto = tables_only` needs no image.

**Quick analysis: choose the settings before the full run.** Every DIC, PIV, DVC and
SerialTrack card has a **Quick analysis** section in the inspector, on the staged cards too.
**Quick analysis** turns F9 on with the frames that analysis needs, then runs it.

| Picks | What it chooses |
|---|---|
| Position | the one on screen |
| Plane | the one on screen for DIC, PIV and 2-D tracking; the whole volume for DVC |
| Frames | the **reference and the current frame** for a fixed reference; the previous and current frame for frame-to-frame; five frames for tracking |
| Region | a box about 16 subsets wide in the middle of the image, unless you drew one |

A change of setting then answers in seconds. Every setting you try stays cached, so going back
to one is instant.

- **The reference frame keeps its meaning under the scope.** Plain F9 renumbers the frames it
  keeps, so a fixed reference frame would otherwise point at the wrong image. The node maps it
  back, and refuses with a message if the reference was left out of the picks.
- **Quick runs are never saved**, so they never clutter the `.analysis` folder.
- **Full run** turns F9 off.

**Quality metrics, and letting the app pick.** Each analysis also writes a few quality numbers
as Global scalars:

| Node | Metrics |
|---|---|
| DIC | `dic_solved_frac` (share of grid points solved) |
| PIV | `piv_valid_frac` (vectors that passed validation), `piv_median_s2n` (median signal-to-noise) |
| DVC | `dvc_valid_frac`, `dvc_median_q` (median correlation quality) |
| Staged cards | each scores its own section: DIC Initial Guess `dic_median_cc`; Local Match `dic_solved_frac`, `dic_hole_frac`, `dic_median_iter`; Global Step `dic_solved_frac`; PIV First / Deform Pass `piv_valid_frac`, `piv_median_s2n`; DVC Initial Guess `dvc_seed_ok_frac`; Local Match and Global Step `dvc_valid_frac`, `dvc_median_q` |

To let the app choose a setting, put an **Iterate** card around the node
([§12c](#12c-iterating-a-parameter-sweeps-and-searches-v219-segment-rewrite-v222)). Sweep a
setting (subset or window size, tolerance) with **Preserve = best**, and name one of these
metrics in **Metric**. With Quick analysis on, every iteration is a quick one.

A quick run also writes **`analysis_est_full_s`**, an estimate of the full run's time on this
machine. It scales the measured run up to the full series, the full area and every position,
using the parallel plan the governor would choose. It appears in the node's provenance as, for
example, "full run ≈ 11 min on this machine (from this quick run)". It is an estimate, given
so you know whether to start now or overnight.

**Using every core without freezing the machine.** Units run in parallel worker processes,
and the width is decided by a **resource governor** that reads the machine:
- Physical cores, free RAM and current load set the width.
- It keeps `max(2, cores/10)` cores and `max(4 GB, 10 %)` of RAM free for the desktop.
- It starts with two units and measures how much memory one really needs, then widens.
- It stops starting new units while memory is short.
- It gives a lane back while another program is busy.
- Workers run at **below-normal priority**, so the GUI and your input always come first.

The node's progress note shows the plan as it runs, for example
`6 lanes × 6 threads · 410 GB free`, or `holding at 2 lanes: 3.1 GB free`. Each finished
position is reported as it lands. Run with a single lane (one position, or a machine with
little free memory), the node reports the solver's own percentage as before. Results are
identical either way, in the same row order with the same ids.

The overrides are `NODEGRAPH_PROC_WORKERS` (a lane cap), `NODEGRAPH_RESERVE_CORES` and
`NODEGRAPH_MIN_FREE_RAM` (`6G`).

---

## 14. Keyboard & mouse reference

### Menus

| Shortcut | Action |
|---|---|
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` | New / Open / Save / Save As |
| `Ctrl+L` | Load ND2/TIFF file(s)… — multi-select drops one source card per file |
| `Ctrl+I` | **Ingest all source files** — every loaded ND2/TIFF to disk, several at a time |
| `Ctrl+E` | Export table… |
| `Del` / `Backspace` | Delete selected nodes / wires / frames |
| `Ctrl+X` | **Dissolve** — delete and reconnect the chain |
| `Ctrl+A` | Select all nodes |
| `F5` | Pull selected node |
| `Shift+F5` | Pull viewed node again |
| `F8` | **Compare selected beside viewed** — a Compare Viewer docked beside the active one; one cursor when the M/T/Z match |
| `Shift+F8` | Close the Compare Viewer |
| `F6` | **Bake selected dock** — freeze everything above a Dock Data node to disk |
| `F9` | **Troubleshoot: picked frames only** (the menu bar's *Normal \| Troubleshooting* switch shows and sets it) — scope every pull to the picked M/T/Z boxes (or the viewed frame); drag the amber box on the Viewer to scope it to a region of the frame too |
| `Ctrl+R` | **Reload node code** — run the node/kernel files as they are on disk now, without restarting |
| `Ctrl+J` | Frame selection |
| `Ctrl+G` / `Ctrl+Shift+G` | Group / Ungroup selection |
| `Home` | Fit graph (the button beside the canvas's `⛶` does the same) |
| `Ctrl+Space` | Maximize node canvas (`Esc` to leave) |
| `Ctrl+Shift+O` | Overlays… |

### Canvas

| Input | Action |
|---|---|
| Double-click a **node** | pull it and show it in the Viewer |
| Double-click a **not-yet-ingested source** | ingest that file (concurrently with any others), then show it |
| Double-click a **wire** | insert a reroute dot |
| Drag a socket → socket | connect (green ring = valid, red = invalid) |
| Drag a **connected** non-multi input | detach and re-drag from its source |
| Drag a socket → empty canvas | link-drag search popup |
| Drop a palette node **onto a wire** | splice it in |
| Hover a card → `✕` | delete that node |
| Drag a value pill sideways | scrub it (`Shift` fine ÷10, `Ctrl` coarse ×10) |
| Click a value pill | type the value (`Esc` abandons, `Enter` commits) |
| Click a mode pill (`▾`) / checkbox pill | open its menu / toggle it |
| Click the `ƒmd` badge | pin the derived value, or unpin back to auto |
| Click the ring (`○`) | pick that parameter off the image |
| Right-click a node / wire / frame | context menu (Delete, Dissolve, Compare beside viewed, …) |
| `M` | mute / unmute selected |
| `C` | collapse / expand selected |
| `Esc` | cancel a wire drag; leave maximised canvas |
| Drag empty space / wheel | pan / zoom |

### Viewer

| Input | Action |
|---|---|
| Wheel / drag | zoom / pan the image |
| Hover a pixel | read its position, microns, absolute stage coordinate and every shown channel's value (plus the raw file value when the node changed it) |
| M/T/Z strip drag, wheel, `←`/`→`, `▶` | scrub / play that axis (fps spinner per axis) |
| `Ctrl`+click / drag a box | pick frames (M/T) or planes (Z) for the `F9` run scope (`Shift`+click extends, right-click for all / invert / clear) |
| Channel button | toggle that channel in the composite |
| Right-click a channel button | set that channel's colour (presets / picker / back to emission) |
| `⊞ Split` | split-channel view: composite + one pane per channel, shared zoom/pan |
| Drag LUT handles | set the window; drag the middle dot for gamma; or type `lo`/`hi` |
| `Auto` / `Fit` | re-apply percentile auto-contrast / zoom histograms |
| While a **pick** is armed | click / drag as the bar instructs; `Esc` cancels (stroke first, then the pick), `Enter` applies |
| `◈ Overlays` | overlay settings popup |

---

## 15. Node reference

Notation: **lever** = has the 2D/3D header switch · **modes** = in-body dropdowns ·
`µm`/`µm²`/`µm³` = the parameter's unit · *(dep)* = needs an optional package.

> The **machine** facts about each node — every socket with its unit, default and hover prose,
> the footprint per mode, the domains, the owning file — are generated into
> [codemap/gen/nodes.jsonl](codemap/gen/nodes.jsonl) and `sockets.jsonl`. What follows is
> deliberately *not* derived from them: it is the measured, curated judgement about when to use
> each node and what will bite you, which no generator can produce. A gate
> (`selftest::test_codemap`) checks that this section lists every registered node exactly once,
> so a new node cannot ship undocumented here.

### Source & channel

| Node | `op_key` | What it does |
|---|---|---|
| Load (GUI source) | `io.load` | The pipeline source. Resolves `path` to a lazy provider (ND2/TIFF → planar-block `.b2nd`), or a synthetic fallback when empty. Grows per-channel output sockets. **`Pixel size` / `Z step` (µm) state the file's calibration** — filled in from its own header on load, so the card shows what the pipeline is using, and editable when the header is wrong or silent. `0` means "whatever the file says", so a graph saved before these existed is unchanged. This is the only way to give a **plain TIFF a Z spacing**, which it almost never records (no ImageJ `spacing` tag ⇒ no `z_step_um`), and nothing downstream can invent one: a 3D detection derives its **axial** radius from it, and **SerialTrack 3D tracking refuses outright without it** (it rescales z by `z_step ÷ pixel size` before building its topology descriptor, so anisotropic voxels would distort every neighbour distance). For a volume already in isotropic voxel units — FranckLab's `SerialTrack3D_data` are, at 1.0 µm/px — set `Z step` equal to `Pixel size`. Both feed the **edit-time** envelope too, so every µm-denominated default downstream re-derives as you type, and the payload the runner resolves carries the same numbers. |
| Select Channel | `channel.select` | Subset/reorder the channel axis; the per-channel emission list follows in lockstep. |
| Split Channels | `channel.split` | Fan a multi-channel Dataset into per-channel outputs; `out` still carries the full bundle. **Grouping** (2026-10-07): every channel output on the card has a **checkbox**; tick several and press **Group selected** and they become ONE output carrying that subset (a Select Channel with that list at run time), sitting where the first of them was beside the channels left ungrouped; tick a group and press **Ungroup** to dissolve it. The Properties panel lists the same outputs with checkboxes (every member, even past the 24-socket cap), the two buttons, **Group every N** for a long axis, and the `groups` text the gesture writes — `0-3; 4-7`, a name as `top: 0-3` — for whoever would rather type. A group reaching past the end is labelled so; what lies past the end is dropped at the pull and a group entirely past it is refused. |
| Dock Data | `io.dock` | Bake everything upstream to a disk checkpoint, then serve it as a new source — the chain behind it greys out and is released from memory. See [§12b](#12b-docking-bake-a-chain-to-disk-and-free-the-memory-v218). |
| **Export TIFF** | `io.write_tiff` | Write the Dataset on this wire to a TIFF, and **hand it through unchanged** — so it is a tap, not a terminal: drop it mid-chain, keep wiring downstream, and a Viewer after it still shows what was written. **Streams one plane at a time** (`get_region` per `(m,t,z,c)`, never a volume), so peak memory is a single plane and a 49-position series exports without ever being materialized. `File` is a **save-file browse**; empty is refused rather than guessed. `Layer` (empty = the image) exports a Voxel raster instead — a mask or label image at its own dtype, which is how a segmentation reaches Fiji or QuPath as real ids. Model `ome` (default: OME-XML with physical XY/Z, frame interval, significant bits, channel names + emission/excitation wavelengths, a per-plane stage position, **each plane's time since frame 0 from the real acquisition clock** — the same uneven gaps a Timeseries Builder or a frame crop leaves — the acquisition date with its UTC offset, **every frame's local date and time**, and the source file's acquisition settings (laser power, gain, detector…) as key/value annotations; the only model that holds several positions in one file, BigTIFF when needed) / `imagej` (Fiji's own `spacing`/`unit`/`finterval` — opens natively with no import dialog; **each slice's label is its frame's acquisition time**, and Image ▸ Show Info lists every frame's time and the acquisition settings; one position, no stage log, 4 GB ceiling) / `plain` (pixels + XY resolution only; **loses** Z spacing, interval, channel identity and position). Compression `none` (~1.4 GB/s here)/`zlib` (default; lossless, ~230 MB/s at Level 1 — how much smaller depends entirely on the data)/`lzma` (smallest, ~33 MB/s)/`zstd`, with `Level` for the two that take one — **`zstd` is refused up front on this installation**, which needs `imagecodecs` or Python 3.14. `One file per position` writes `<name>_m00.<ext>` per multipoint (required by `imagej`/`plain` for a multi-position export). **The calibration written is the envelope on THIS wire, not the source file's** — export after a crop and the file says where the *cropped* field is, at the sampling it actually has; a key the envelope does not hold is **omitted**, never defaulted to 1.0. `Existing` = `skip` (default) / `overwrite` / `refuse`. Full description, including what `skip` actually checks: [§11](#11-spreadsheet--export). |
| **Export Movie** | `io.write_movie` | Render the Dataset on this wire to an **H.264 MP4**, an **animated GIF** or a **numbered PNG/JPEG sequence** — the presentation counterpart to Export TIFF, and like it a **tap, not a terminal** (the Dataset passes through byte-identical). Where Export TIFF writes the pixels for measuring, this writes a picture of them for showing: 8-bit RGB, channels composited by their **emission tints** (the Viewer's own colour map), single-channel rendered greyscale. **The display window is ONE decision for the whole movie** — measured up front from ~24 frames spread across the series and then held — because a per-frame auto-contrast normalizes away the very change a timelapse exists to show and makes the background pulse. **The burn-ins are the calibration envelope, not typed captions**: the frame counter (`12/240`), the **elapsed experiment time** interpolated from the file's own `dt_s` (auto-filled, overridable on `Frame interval`; the unit is picked once from the run's duration, so a 6-hour run reads `01:15:00` and a 90-second one `12.5 s`, and it is **omitted rather than fabricated** when the file carries no interval), a **scale bar** snapped to a round 1-2-5 micron value from `pixel_size_um` (dropped entirely when there is no pixel size), the **channel names** in their own tints, and optionally the **position name**. **`Brightness`** is a straight LINEAR gain in percent on the finished picture (100 = unchanged, 300 = three times), applied after the window and after gamma; unlike `Gamma` it preserves the ratio between a dim and a bright object, so the movie stays honest about which structure is brighter, and 300 is the practical ceiling because by then the brightest structure has clipped flat. **The Movie Editor** — a bottom dock that opens when the node is selected (or from *Open Movie Editor* in its inspector panel) — plays the movie before anything is written: the same frames, contrast and burn-ins, rendered through the export's own code path so what you watch is what lands. Its *Compute sources* computes the nodes feeding the movie in the background without moving the Viewer, and nothing is written until *Export*. `Corner` places the counter/clock block; the other three fill the remaining corners in a fixed order, so no two burn-ins can collide. Format `mp4` (default — H.264, the one that plays in a browser, PowerPoint and Slack; streams, no size ceiling; encoded through the platform backend that actually has an H.264 encoder — on Windows that is Media Foundation, since this OpenCV's FFmpeg has no usable one) / `gif` (loops and autoplays inline, 256 colours so a smooth ramp bands, every frame held in RAM — hence the `Max px` cap) / `png` / `jpeg` (numbered sequences, for a figure panel or your own ffmpeg; a **single timepoint is a still**, written under the File name itself with its scale bar and burn-ins — no counter, nothing refused, and an MP4/GIF of one timepoint is a one-frame clip). `Sweep` picks **which axis plays**: `time` (the timelapse; a Z-stack is flattened first by `Z projection` = `max`/`mid`/`mean`) or `z` (a flythrough of one stack — needs a single timepoint, and the clock switches off because a Z position is not a time). `Contrast` `auto` (percentiles; **not comparable between exports**) / `full` (the sensor's real range from `bit_depth` — 4095 on a 12-bit camera, not 65535) / `absolute` (typed black/white — **the option for a figure**, since two conditions exported with the same window are genuinely comparable). `Max px` defaults to **1200**, not full size: a 6554² movie is one nobody can send. `Split` = `position` writes `<name>_m03.<ext>` per multipoint, **each with its own auto window** (switch to `absolute` when they must match). **The extension follows Format, not the path**: choose GIF with a stale `.mp4` in the File box and a real `.gif` is written, because a GIF wearing an `.mp4` name is refused by every player while nothing reports an error. `Existing` = `overwrite` (default) / `refuse` — there is deliberately **no `skip`**, because neither MP4 nor GIF has anywhere to hold the export stamp that makes Export TIFF's `skip` safe. **`Sweep` = `timeline`** plays the **Movie Editor**'s layout instead (the dock that opens when the node is selected): **clips in sequence**, each showing one or more **panels** from `data` (**A**), **`source_b`** (**B**) or **`source_c`** (**C**); a panel **tiled** into an n×n **grid** by position (M, all playing in sync), channel, z slice or timepoint (a **contact sheet**); **loops** over t whose body clips bind to the loop's t — e.g. *A's max-Z at t, then B's labelled z sweep at t* (`up`/`down`/`pingpong`/`alternate`, where alternate reverses on every other step so the sweep never jumps back to the bottom); **label rasters** drawn over the image in the Viewer's own per-id colours with the **ids burned in** (a cell too small to carry its number gets none, and past 400 only the largest keep theirs); and **per-channel colour, black/white and gamma**, which the editor can capture from the Viewer's LUTs for that source. One display window per channel is shared by every tile, so a dim well in a grid stays dim. The per-clip controls on the card (Channels, Contrast, Gamma, Brightness, Layer, the burn-in toggles, Split) hide in this mode; frame rate, `Max px`, text and the file stay. B and C are only **read** — the node still hands `data` through, so their layers are not offered downstream — and a timeline naming an unwired source is refused by name. The spec is canonical JSON in the `timeline` socket; a bad entry is refused with its path (`segments[0].panels[1].layer`). The **scale bar** of a downscaled frame is measured in output pixels (before 2026-09-30 it was drawn in source pixels, i.e. too long by the downscale factor on any export larger than `Max px`). |
| **Export Figure** | `io.write_figure` | Write the figure a **plot node** drew as **PNG**, **SVG**, **PDF** or **TIFF** — a **tap**: the picture passes through unchanged. The figure is **drawn again** from the spec the plot stored with it, so `Resolution` (PNG and TIFF; 300 dpi by default) changes only the pixel count, never the layout — sizes are millimetres and points — and SVG / PDF are true vector files whose **text stays editable** (SVG text is text; PDF fonts embed as TrueType). An empty path is refused; a missing extension is added and one naming another figure format is refused. `Existing` = `overwrite` (default) / `refuse`. Wired to anything but a plot's figure it refuses, pointing to Export TIFF. `Resolution` is clamped to 50–1200 dpi, and a path naming a folder is refused. Of a **per-frame** figure it writes the frame `frame` names (0 is the first; past the last, the last); of a Plot Field figure, which has a view per position, frame and plane, `position`, `frame` and `plane` name the view, since a writer cannot follow the Viewer's playback strip. |
| **Export Table** | `io.write_table` | Write the **tables** on this wire — every Label, Point and Track table and the coarse per-frame / per-position attributes, exactly what the Spreadsheet shows and **File → Export table…** writes (one implementation, `nodegraph.table_export`) — to **CSV**, **Parquet** or **Arrow**, and hand the Dataset on unchanged (a tap, like Export TIFF). So a graph writes its tables on every run, per file of a batch, without anyone clicking. **Layout** `auto`: the ordinary tables share one long file tagged `domain` / `layer`; a **pixel table** (Measure, Members = pixel) or any table past a spreadsheet's 1,048,576 rows gets a file of its own, `<name>_<table>`; `per_table` gives every table its own plain file. **Format** `auto`: the extension typed decides; with none, the shared file is CSV and a pixel table's file Parquet (a million-row CSV is ~1 GB and past what Excel opens); `csv` / `parquet` / `arrow` force every file, adding the extension and refusing one naming another format. An empty path is refused; `Existing` = `overwrite` (default) / `refuse`, which checks every file before writing any. Files are written to `<stem>.part<ext>` and moved into place when complete. |
| **Export HTML** | `io.write_html` | Write a **standalone interactive HTML view** of the Dataset on this wire — its frames embedded as packed PNGs and the Viewer rebuilt in the browser: M / T / Z strips with ▶ and fps, a toggle and a histogram LUT per channel (handles, gamma dot, typed lo / hi, Auto, Fit, Split, the colour menu), the ◈ Overlays popup (points, labels, tracks, a scalar wash, a field with its colour bar, vectors, in the Viewer's looks), the hover readout in the node's own pixel grid, the scale bar and the timestamp — and hand the Dataset on unchanged (a tap, like Export Movie). One file, no server, any browser ([§11](#exporting-an-interactive-html-view--export-html--html-and-export--interactive-html-2026-11-05)). What bites is **size**: every embedded plane costs its compressed 16-bit bytes, so `Frames` / `Positions` / `Channels` (`0-99:3`, `5,9,12`, `last`; blank = all), `Z` (`all`, or one `max` / `mean` projection per frame) and `Max px` (the longest side, 1024 = the Viewer's budget, read through the pyramid or strided, never interpolated) decide the file, and `Max file MB` (250) is the cap past which the node **refuses with the numbers** rather than writing a page a browser cannot open. `Overlays = none` ships the picture alone. Not drawn: mesh cross-sections, correlation grids, the labels of a 3-D raster on a projection. An empty path is refused; `Existing` = `overwrite` / `refuse`; written to `<stem>.part.html` and moved into place. |
| **Load Analysis** | `io.load_analysis` | Read a **saved DIC / DVC / PIV trial** (the `<file>.analysis` folder beside the image, [§13b](#13b-saved-analysis-trials-and-running-analyses-across-every-core-2026-10-09)) back onto the graph without recomputing: `trial` lists the trials beside the wired image's source (hover for settings) or takes a trial folder's path; the tables land on their original layers with their provenance, so overlays and downstream nodes behave as if the analysis had just run. `Onto` = `image` (refuses an image whose M/T/Z differ from the trial's) / `tables_only` (no wire; the trial's axes and calibration, no pixels). A partial trial loads what it holds and says `k/n saved`. |
| Reroute | `rr.reroute` | Identity pass-through for wire tidiness (created by double-clicking a wire; hidden from the palette). |
| **Viewer** | `view.viewer` | The **display sink**: `Image` (the primary, the payload the panel describes) plus `Source 2…6`, slots that appear **one at a time as you fill them**, each a display-only stream composited onto the primary's frame field-for-field as extra channels named after the socket (for stage/pixel-size/focus placement put an **Overlay** upstream). **No output** — what it shows goes nowhere downstream. **Layout** `merged` (one composite, every stream toggleable on the channel strip) / `tiles` (one pane per stream, side by side, shared cursor and contrast) / `both` (the merged pane first, then the per-stream panes). **Scale bar** (off by default): `Bar length` µm (0 = auto, a round 1-2-5 value near a fifth of the frame), `Bar corner`, `Bar colour`; drawn from the payload's `pixel_size_um` and dropped when there is none; it follows the visible corner as you zoom. The bar and the layout are presentation — changing them repaints, nothing re-runs. **Timestamp** (2026-10-02): `Timestamp` on/off, `Timestamp shows` `elapsed` (default — time since the first frame from the payload's own per-frame clock `frame_time_jd`, so a Timeseries Builder's series shows real gaps; falls back to `dt_s × frame`, then to the frame number) / `clock` (the acquisition wall-clock `YYYY-MM-DD HH:MM:SS.mmm` from `frame_datetime`; blank when the payload has no absolute clock) / `frame` (`t 7/120`) / `elapsed_clock` (both), `Timestamp corner` (top-left by default; shares the bottom-right corner with the scale bar by moving up a line) and `Timestamp colour`. Presentation like the bar: a repaint, never a re-run, and not part of any export |
| **Overlay** | `view.overlay` | Draw a **second Dataset inside this one's field**, placed by absolute stage position, pixel size and focus — so two files that ran through different graphs line up on the microscope's own coordinates. Controls: blend `add/over/difference/checkerboard/wipe/flicker`, `opacity`, `label` (the source's name on the channel strip and its LUTs — presentation, like opacity), a µm `offset_y`/`offset_x`/`offset_z` nudge (Y/X also by a two-click **Nudge** pick), `t_shift`, `T pairing` `index`/`rate` + `rate`, `t_pins`/`z_pins` (written by the Viewer's Pin T / Pin Z; they override `t_shift` / `offset_z`), `Z sampling` `nearest`/`linear`, `flip_x`/`flip_y` handedness, `min_coverage`, `secondary_channel`. `If unplaceable = align_centres` places files the stage cannot relate — or whose fields never overlap — centre-on-centre at true pixel size. **`Canvas = union`** is the other answer to files whose fields never overlap, and the one to reach for when the stage IS right: the output becomes one blank canvas over both files' fields at their true positions, with the primary drawn onto it as a source; a chain of union Overlays grows one canvas to hold every file. The output is then the canvas, not the primary (measure on a branch before the Overlay), and it is display-only — refused under `resample`. On the Overlay that starts a union canvas, `flip_x`/`flip_y` also set the canvas's **orientation**: at the default flips stage +X runs to the right and +Y down, each tile sampled in this lab's camera handedness so tiles join at their seams, and toggling a flip mirrors the whole picture — every file, tile position and tile's pixels together, so the seams stay intact (mirroring only the tiles, or only the positions, breaks every seam). A chain keeps its first Overlay's orientation; later Overlays' flips are their own file's handedness. **Off a canvas the flips are the primary's handedness too**: the primary's pixel grid is walked the camera's way, so a feature lands where the primary shows it. A stage-Stitched mosaic, primary or secondary, takes the flips exactly like a raw field, because it keeps its tiles' pixels as taken. Before 2026-10-16 this was not so: a non-canvas primary was walked toward stage +x, the mirror of this scope's camera, and a stitched secondary's flips were forced off. Overlays off a canvas, and stitched secondaries on one, landed mirrored about the primary's (or the mosaic's) centre, the `resample` channel included. Output `display` (default) records **where** the secondary goes and changes nothing a downstream node reads — the payload passes straight through, and `opacity`/`wipe_pos`/`flicker_hz` are outside the recipe hash, so dragging one repaints rather than re-runs; `resample` bakes the secondary onto the primary's grid as real pixels. Overlays **chain**: wiring one into another's primary appends a third source, so N-way needs no N-ary socket. `If unplaceable` = `refuse` (default) declines when the files cannot prove they line up; `align_by_index` overrides and stays loud about it — every refusal reappears as a warning. The pairing, the nudge and the time shift are decisions about the experiment, not the window, which is why this is a node and not a Viewer setting. See [§7](#7-the-viewer). |
| **Experiment Canvas** | `view.canvas` | One **blank field spanning every wired file's fields at their true stage positions** — the primary to chain Overlays onto when the files share no field (adjacent regions of a well, several wells of a plate). Wire every file into its multi-input `data`, then `Canvas → Overlay(file 1) → Overlay(file 2) → …`: each Overlay stage-places its file onto the canvas, so all of them appear in ONE view exactly where the stage put them, with every Overlay feature (labels, independent LUTs, Play all, pins, linear Z, zoom detail). `Pixel size` 0 = the finest input's (nothing minified); `Margin` µm pads every side; `Flip X`/`Flip Y` are the canvas's orientation (at the defaults stage +X runs right and +Y down, tiles joining at their seams; toggling one mirrors the whole picture, positions and pixels together). The canvas spans every input's focus at the finest Z step and keeps **input 0's clock** (T and `dt_s`), so wire first the file the others should be paired against. Reads no pixels and holds none — the backdrop is generated on demand at any pyramid level, so a 15 × 23 mm canvas at 1.7 µm/px costs nothing. **What will bite.** The edit-time card predicts the canvas from every input, so it shows `?` until each file's envelope has resolved; a file with no stage log (a TIFF) is refused by name; a canvas past 100 000 px a side is refused with the pixel size that fits. Each source shows at most 3 channels and the shader holds 8 in all (the canvas takes 1). Measured on the Spheroid_TF-ELISA well: three files — two 4×8 grids 8.84 mm apart and a 7-tile column between them — land as three adjacent strips whose well wall runs continuously across all of them. |

### Enhancement (20)

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| Gaussian Blur | `enhance.gaussian` | `sigma` µm, `sigma_z` µm_axial (3D) | lever; tiled in 2D |
| Median | `enhance.median` | `radius` µm, `radius_z` | lever; edge-preserving |
| Morphology | `enhance.morphology` | `radius` µm, mode `erode/dilate/open/close` | lever |
| Top-Hat | `enhance.tophat` | `radius` µm, `variant white/black` | lever; background flattening |
| Difference of Gaussians | `enhance.dog` | `low_sigma` µm (diffraction-derived), `high_sigma` (0 ⇒ 1.6× low), `rescale` | lever; blob band-pass. Raw output is a **difference** image with negatives; `rescale` clips at 0 and stretches to the declared full range (Cell-Tracker's DoG) |
| Unsharp Mask | `enhance.unsharp` | `radius` µm, `amount` | lever |
| Morphological Gradient | `enhance.morphological_gradient` | `radius` µm, `blend`, `rescale` | lever; edge map. `blend` mixes the original back over the edges (Cell-Tracker's plugin = `rescale` on, `blend` 0.5) |
| TV Denoise | `enhance.tv_denoise` | `weight` | lever; **true 3D** |
| Wavelet Denoise | `enhance.wavelet_denoise` | — | lever; **stack-of-2D** (declared) |
| Non-Local Means | `enhance.nlm` | `h`, `patch_size` px, `patch_distance` px | lever; **true 3D** |
| Bilateral Denoise | `enhance.bilateral` | `sigma_spatial` µm, `sigma_color` | lever; **stack-of-2D** (declared) |
| CLAHE | `enhance.clahe` | `clip_limit`, `tile_grid` | lever; rescales back into the input range. `tile_grid` = contextual regions per axis (8 = Cell-Tracker's OpenCV default; was pinned to 4 before V2.13) |
| Gamma | `enhance.gamma` | `gamma`, scale `full_range/plane_max` | no lever (pointwise). `full_range` (default) takes the power law over `2**bit_depth-1` — one fixed transfer curve for the series, Cell-Tracker's behaviour; `plane_max` is the adaptive pre-V2.13 per-plane normalisation |
| Normalize | `enhance.normalize` | bounds `percentile/absolute`; then either `low_pct`, `high_pct` + scope `plane/volume/series`, or `low_value`, `high_value` | **drops `bit_depth`** either way — output is no longer integer counts. `percentile` (default) measures the two endpoints from the data over the chosen scope; `absolute` (V2.23) takes them verbatim in the image's own units, so one setting is one fixed transfer curve for the whole series. Scope and the percentile pair show only under `percentile`, the value pair only under `absolute`; the footprint follows (`absolute` is TILEABLE, `percentile` WHOLE_SERIES) |
| Deconvolve | `enhance.deconvolve` | `na`, `emission_nm` nm, `z_step_um`, `iterations` | lever; Richardson–Lucy with a PSF derived **per channel** from optics |
| **ZS-DeconvNet** | `enhance.zs_deconvnet` | model **zero_shot** (`iterations`, `train_units`, `seed`, `batch_size`, `patch`/`patch_3d` px, `patch_z`, `learning_rate`(`_3d`), `hess_weight`(`_3d`), `denoise_weight` 2D, `alpha`/`beta1`/`beta2` 2D, `psf_path`+`psf_pixel_um`/`psf_z_um`, `na`, `emission_nm`, `cache_path`) · **pretrained** (`weights_path`); shared: output `deconvolved`/`denoised`, `upsample`, `tile`/`tile_z` px, `overlap`/`overlap_z`, `insert_xy`(`_3d`), `norm_low`, `background`, 3D `damping_length`/`damping_width`; 3D backbone `rcan3d`/`unet3d` | lever, **true 3D**. Zero-shot deconvolution network (Qiao et al., *Nat Commun* 15:4180, 2024): a dual-stage CNN trained **self-supervised on the incoming data itself** — no ground truth, no reference dataset — by manufacturing training pairs from the measurement (2D re-corruption, paper Eq. 9-12; 3D axial-parity splitting, parameter-free). Denoises *and* sharpens ~1.5× past the diffraction limit; `upsample` doubles Y/X and halves `pixel_size_um`, and **drops `bit_depth`** either way (output is percentile-normalized). The PSF is a **training-time term only** — inference needs none — and defaults to the same optics-derived Gaussian `Deconvolve` uses (validated within 1 % of the authors' measured PSF). `pretrained` runs a published `.h5` in seconds; `zero_shot` trains one model **per channel** (~1.4 s/iteration on this CPU-only build, so set `cache_path` and pay it once). Golden-output parity against the authors' own published results: 2D **max 1 count in 10 000**, 3D **r = 0.99997** — see `scripts/_bench_zsdeconvnet.py` |
| **Flatten Illumination** | `enhance.flatten_field` | method `subtract/subtract_mean/divide_mean/ratio`, reference `per_plane/time_averaged`, `sigma` µm, `bg_floor` | no lever (lateral background). Ports Cell-Tracker's Background Subtract + Spatial Flatness + Local Contrast; `ratio` **drops `bit_depth`** |
| **Temporal Gain** | `enhance.temporal_gain` | reference `series_mean/rolling_mean/exponential_fit`, extent `global/tile/gaussian`, `window`, `threshold`, `tile_size` µm, `local_sigma` µm | no lever; per (m,z,c) T-series. Ports Bleach Correction + Temporal Fold Correction (+ the exponential decay model CT's UI promised but never ran). Refuses T=1 |
| **Remove Blobs** | `enhance.remove_blobs` | detector `log/dog`, action `zero/interpolate/median`, `min_radius`/`max_radius` µm (per channel), `threshold`, `expand`, `fill_radius` µm | per-plane, no lever (sensor/glass artifacts are per-plane). Ports Blob Subtract |
| **Subtract Background** | `enhance.subtract_background` | **Estimator** `rolling_ball` (default) / `ellipsoid` / `opening` / `minimum` / `median` / `percentile` / `gaussian` / `polynomial` / `global_percentile`; **Polarity** `dark_background`/`light_background`; **Output** `corrected`/`background`; **Arithmetic** `subtract`/`subtract_signed`/`divide`; per-estimator: `radius`(+`_z`) µm, `sigma`(+`_z`) µm, `percentile`, `degree`, `height`, `shrink`, plus `presmooth` and `bg_floor` | lever, **true 3D** (the ball becomes an anisotropic ellipsoid; the box, Gaussian and polynomial all take a third axis). ImageJ's `Process > Subtract Background` under the name you'd search for, with its three checkboxes as Modes — "Light background" = `polarity`, "Create background" = `output`, "Disable smoothing" = `presmooth` off — generalized to the eight other popular estimators. **`shrink` is what makes it usable:** the rolling ball is polynomial in the radius with degree = dimensionality (measured here: 8.7 s per 2048² plane at r = 29 px, 105 s at 120 px), so `auto` follows ImageJ's own factor table (1/2/4/8) for 10–86× at under 3 % error, and stays off for the two estimators scipy already runs radius-independently. `subtract_signed` is the one to use before measuring intensities — the default clip at 0 folds the negative half of the background noise back and biases every mean upward. `divide` **drops `bit_depth`**. Distinct from its two neighbours: `enhance.tophat` *is* the `opening` estimator with the arithmetic fixed, and `enhance.flatten_field` is the Cell-Tracker port, which keeps the two things this node leaves out — a mean-restoring arithmetic, and a background **averaged over T**. **Second approach — `Approach` = `zero_regions`:** instead of moving every pixel by a smooth amount, DECIDE which pixels are background and set exactly those to nothing (0 on a dark background, the white level on a light one); objects keep their recorded intensities bit-for-bit. **Detector** `sampled_region`: draw one or more patches of pure background with the Pick tool (`Background sample`, the ROI Mask draw tool), and every pixel no brighter than that sample's mean + `Tolerance` noise widths is zeroed — one global cut per plane/volume, so flatten first under strong shading; nothing drawn is refused. **Or wire a Draw Regions node into `Background regions`** (fed from the same image): its patches are the sample, **frame by frame** — a frame with no patch of its own uses the union of everything drawn — and the wire wins over the socket drawing. This is the route the GUI takes: the panel's `Draw Background sample on a Draw Regions node…` button (and the card's ◎) drops a Draw Regions node in line on `Background regions`, switches to it, you draw there, and **Apply brings you back here**; the *Ready to run* block offers the same node when the sample is empty. `adaptive`: each pixel's local mean under a Gaussian of `Block size` (+`_z` in 3D) plus `Tolerance` robust noise widths, **clamped to `[Lower limit, Upper limit]`** — the upper limit is what protects the interior of an object wider than the block, set it just under the dimmest object you want to keep. `Output` = `background` shows the complement (only what will be zeroed). `Arithmetic` and the estimator sockets are hidden on this approach, and `bit_depth` always survives it |

### Segmentation & analysis (29)

| Node | `op_key` | Key controls | Produces |
|---|---|---|---|
| Threshold | `analysis.threshold` | method `fixed/otsu/li/yen/triangle/mean`, **Scope** `plane/volume/series/dataset/per_label/per_roi`, `regions` (structure scopes), `threshold` (fixed only), `name` | Voxel mask. **Scope is the statistics population** — click the footprint band on the card to change it ([§8d](#8d-the-footprint-band-choosing-the-statistics-population-v227)). `per_label` derives a level inside EACH region from that region's own pixels, so a bright cell and a dim one are cut at different absolute levels — unreachable with any single global cut; `per_roi` does the same per connected region of a mask (a drawn ROI, or a single-blob mask = "ignore the background"). 2D vs 3D under `per_label` is inherited from the Label instance's own provenance, never levered |
| Multi-Otsu | `analysis.multiotsu` | **Output** `merged` (default) / `per_class` / `selected`; `classes`, `keep` (selected only), `name` | Voxel class raster (0..K-1) under `name`; **`per_class`** adds one 0/1 mask per tier, `<name>_0`…`<name>_K-1` (disjoint, union = everything), so each tier can feed its own chain and the layer picker downstream offers all of them; **`selected`** writes one 0/1 mask of the classes `keep` names — `1+` (everything above the dimmest) by default, also `0,2` or `1-2` — the usual way Multi-Otsu beats a single Otsu cut on a two-population foreground. A `keep` outside 0..K-1 or selecting nothing is refused, never an empty mask |
| Local Threshold | `analysis.threshold_local` | `block_size` µm, `offset`, `name` | Voxel mask (uneven illumination) |
| Connected Components | `analysis.label` | `mask`, `connectivity` (8 / 26 default), `name` · `regions` components (default) / whole | Voxel raster **+ Label table**. **Regions = whole** (2026-10-13) makes ALL of a frame's mask one region however it is cut up — a background (the frame minus the objects) that two touching objects split into pockets still measures as ONE background row per frame, which a per-frame Table Join needs (it refuses a frame with two); Connectivity is hidden there |
| **Segmentation** | `analysis.segment` | method **threshold** (`level` otsu/li/yen/triangle/mean/fixed, `connectivity`) · **watershed** (optional `mask` layer, `min_distance` µm) · **stardist** (`prob_thresh`, `nms_thresh`, `scale`, `model_name`) · **cellsam** (`bbox_threshold`, `cellsam_model`, `model_path`, `normalize`, `postprocess`, `remove_boundaries`, `tile`+`tile_size`/`tile_overlap` px, `fast`); shared: `name`, `fill_holes`, min/max **area µm²** (2D) or **volume µm³** (3D) | Voxel label raster **+ Label table**; lever: 2D = per-plane instances, 3D = z-connected *(the two learned methods refuse 3D)*. CellSAM `fast` = **~5× on a GPU** (batched mask decoder); not bit-identical, so it is off by default — see below |
| Distance Transform | `analysis.edt` | `mask`, `name` | µm distance field (anisotropic in 3D) |
| Measure | `analysis.measure` | **Members** `label` (`labels`, `stats`, `shape`) · `point` (`points`) · `pixel` (`labels`, **Pixels of** regions / volume, `ids`, `geometry`, `max_rows`, `pixels`); optional **`raw`** Dataset in all three | `label`: per-region stats on the Label table, and `shape` adds µm-aware regionprops geometry (`eccentricity`, `perimeter`, `solidity`, `extent`, `axis_major`, `axis_minor`, `orientation`) — the 2-D-only three are refused on a 3D Label table. `label` also writes its own `x_um`/`y_um`/`z_um` centroid (recovered from the region the label/segment node already computed, not re-measured). `point`: each detection's physical position `x_um`/`y_um`/`z_um` **and** `mean_intensity`, the value of the voxel it sits on. `stats`/`shape` are hidden there — a point has no region to reduce over. **Both branches** also write `stage_x_um`/`stage_y_um`/`stage_z_um` — the ABSOLUTE microscope position, i.e. the row's own field placement (stage log or the maintained `origin_um`) plus its local `x_um`/`y_um`/`z_um` — so objects from different multipoints of the same acquisition land in one comparable physical frame in the spreadsheet; NaN when the file carries no placement metadata at all. **`stage_z_um` is the focus the microscope RECORDED for the row's own frame** — its position, timepoint and slice, from the ND2's per-frame log (`frame_z_um`, 2026-12-10) — so Perfect Focus drift over a time course is in it; the planned per-position focus is used only where the file logged no frame (and is the same number the Viewer's hover shows as `(planned z)`). After a **Stitch** the per-position focus log is gone, so `stage_z_um` comes from the mosaic's `origin_um` Z corner instead (2026-10-14; it used to be NaN) — a stitched spheroid's 3-D centroid gets an absolute Z. **Flip X / Flip Y** (default on / off, 2026-10-13) set the handedness — whether image +x runs along stage −x — and default to Stitch's and Overlay's, this scope's; before, every stage x was mirrored inside its field, so one object seen from two overlapping fields got two stage positions. They apply to a **stage-Stitched mosaic** too (verified 2026-10-16): Stitch keeps the camera's handedness (the highest-x tile on the left), and a whole-well bead mosaic's beads land on the bead runs' positions (median 5 µm) only when flipped. **`std`** (2026-10-13) adds `std_intensity`, the sample SD (n − 1) of each region's voxels — the spread WITHIN an object; with `count` (`area`) it lets Plot XY pool every voxel of every object. The pixel `x`/`y`/`z` columns are left alone, so everything reading them as indices keeps working; leave `points` **empty** and the only Point table on the wire is used. **`pixel`** (2026-11-02) writes every **voxel** of chosen regions as a row of a NEW Point table (`pixels`, `z_kind` plane_index — a voxel has no sub-pixel part): its `m t c z y x` address, `label_id` (the region; `id` is a row number, since every Point consumer reads an id as one object), `x_um`/`y_um`/`z_um`, `stage_*_um`, `intensity` (its own channel) plus `<channel>_intensity` per channel on a multi-channel image, `time_s` when the file has a clock, and opt-in `edge_dist_um` (to the nearest pixel outside its region — touching regions and the image edge count as outside) / `centroid_dist_um`. `ids` (`12, 40, 100-120`) narrows the regions — hover a region in the Viewer to read its id; **Pixels of** `volume` writes every voxel, background `label_id` 0. `labels` may name a plain **mask** or a drawn region here (the `label` branch refuses one, because it would report one row for the whole foreground). The row count is checked before a pixel is read and refused past `max_rows` (default 5 000 000; 0 = no limit). Verified: `intensity` averaged per `label_id` is exactly the `label` branch's `mean_intensity`, and the row count its `area`. The Spreadsheet shows the table as a **strip of pixels** ([§11](#11-spreadsheet--export)); the Viewer never draws it as point markers unless the Points picker names it; Export writes it to a file of its own. Join it to its regions with Table Join **On** `label` |
| Histogram Threshold | `analysis.histogram_threshold` | method `single/hysteresis/percentile/relative` × direction `below/above/between/outside`, **Scope** `plane/per_label/per_roi` + `regions`/`min_pixels`, `full_scale`, morphology cleanup, area filters µm², optional `raw` | mask + Label raster + region table (2D). **Scope = per_label runs this whole engine — morphology, area filters and all — once per REGION**, on that region's own bounding box, so each cell is cut at its own level and two touching cells can never merge their sub-objects. The children carry `parent_id` + `level` (so "puncta per cell" is a groupby) and the parents gain `level`/`n_above`/`frac_above`/`n_sub`, NaN where a region was skipped for want of `min_pixels` samples or of any spread. `single`/`hysteresis` are absolute raw counts and have no population, so pairing them with a per-object Scope is refused; a VOLUMETRIC Label instance is refused too (this engine is 2D — use Threshold's `per_label` for that). This replaced the separate Threshold Per Label node in V2.27. **Absolute cuts are FLOAT and read in the image's own units** (V2.28): raw counts while the file declares a bit depth, and the data's own scale once it does not — so on normalized [0,1] data a hysteresis of `strict` 0.7 / `permissive` 0.3 is exactly what you type, where the node used to refuse fractional input outright. `full_scale` pins the one case the Dataset cannot answer: a float image whose range is neither counts nor [0,1] |
| **Filter Labels** | `analysis.filter_labels` | method `otsu/li/yen/triangle/mean/fixed/percentile` × keep `above/below` × **Scope** `plane/volume/series/dataset` (the shared vocabulary, editable from the card's footprint band), `labels`, `column`, `level`/`percentile`, `name` | **Keeps or drops whole labels** by cutting one per-label *column* — `mean_intensity`, `area`, `eccentricity`, `n_sub`, anything the table carries — with the cut derived from the population of label values (or given as a fixed level / percentile). Reads the table, never the pixels, so it filters whatever was measured upstream. Surviving **ids are preserved** with gaps, so a measurement or track made upstream still joins; the input layer stays on the wire. Every original column reaches the output plus `cut`. A non-finite value can neither set the cut nor survive it |
| **If / Else** | `analysis.if_else` | **Members** `label/point` × **Match** `all/any` × **Conditions** `1..4`, `labels`/`points`, `column1..4`, `op1..4`, `value1..4`, `pass_name`, `fail_name` | **Splits objects into a pass set and a fail set** by up to four conditions on the table's own columns. The column control is a **closed dropdown**, not a text box: every node that writes columns declares them, so it offers exactly what THIS graph has measured, and it grows as you wire nodes — `area` and the centroid from segmentation, Measure's intensity stats and `eccentricity`/`solidity`, Object Metrics' `speed`, and Track Objects' `track_length` (joined onto the member rows by `member_id`, since it lives on the Track table). Both sides are written as new instances with **ids preserved**, so the "else" branch is wired onward by pointing a downstream layer picker at `fail_name`. **An object whose column was never measured fails** — NaN satisfies no comparison — and the count is reported on the progress rail; `is_finite`/`is_nan` select that split deliberately. Reads the table, never the pixels A Label table with no raster behind it (Table Concat's rows from several files) is split as a table only (2026-10-16), as a Point split always is. |
| Spot Detection | `detect.spots` | `min/max_radius` µm (+ `_z`), method `log/dog`, polarity `bright/dark` | Point table; lever |
| Particle Detection | `detect.particles` | `min_distance` µm, `threshold`, `min_intensity`, `min_size`, `subpixel`, mode `log/components` | Point table; lever. `min_size` (voxels — area in 2D, volume in 3D) defaults to 4 and is the main defence against single-voxel shot noise; lower it toward 1 if small spots are being missed. See [§15.1](#151-particle-detection-on-a-noisy-stack). |
| **Bead Finder** | `detect.beads` | `diameter` µm, `axial_fwhm` µm (derived from λ, NA), `min_snr`, `size_tolerance`, `max_aspect`, **Slabs** `auto/manual` (+ `slab_thickness`/`slab_overlap` µm along Z), **Projection** `max/mean/min`, `name` | Point table with `amplitude`, `snr`, `sigma_xy_um`, `sigma_z_um`, `skew_z`, `slab`; **3D only** (z < 3 is refused). For **beads of a known size** — tracers for DVC, calibration beads — where the other two detectors report every bright thing: it cuts the stack into overlapping Z slabs, flattens each, detects in 2-D per slab, then fits each hit on the raw stack (a split Gaussian in z, because a confocal axial profile is skewed; a 2-D Gaussian in x,y) and **refuses everything that is not bead-shaped** — hot voxels, aggregates, fibres, scan lines, haze, and beads whose brightest plane lies outside the stack. `auto` slabs get thinner as the field gets denser (never thicker than half the stack; the density is read from a raw peak count on bead-thin projections, so a packed field lands on the thinnest slab). Every axial tolerance scales with the expected axial sigma, so a low-NA air objective whose beads span twenty planes works as well as a 1.4 NA one. In a packed field lower `min_snr` to about 3: the noise it measures against is the projection's own clutter of out-of-focus beads, and 5 keeps only the brightest few percent. Dense fields: a column whose z profile holds several peaks yields one bead per peak (beads stacked in z), and a blob too wide for one bead is split by a two-bead model when both halves are bead-sized, at least ¾ diameter apart and fit markedly better than one object (a fibre segment included) — the `stacked` and `deblended` columns mark those model-dependent positions so a strict analysis can drop them with If / Else. What bites: `diameter` is the lever for everything — if the fitted `sigma_xy_um` column disagrees with `0.27 × diameter`, your pixel size or diameter is off and beads are being refused as `size_xy`; it is also the rigid-sphere floor (two beads are never reported closer than ¾ of it, two fits closer than ½ of it are one bead), so a wrong diameter also merges or splits wrongly; a bead directly under an aggregate, a fibre or a scan line in every slab that holds it is lost; the per-bead z carries the PSF's own skew bias (constant across a stack, ~0.06 µm on the phantom), so compare z between frames, not to a ruler. Validated on `scripts/_bead_finder_validate.py` (hard-sphere phantom): precision 1.0 in every case tested but one fibre point at 800 beads (0.999), recall 1.0 at 20 beads and 0.96–0.97 from 150 to 800 beads in a 42×42×10 µm field, where a fifth of the beads touch another. |
| Extract Boundary | `analysis.extract_boundary` | `labels`, `name` | boundary Points (2D contours / 3D surface verts) |
| Boundary Band | `analysis.boundary_band` | method `dilation/edt`, `band_voxels`, `band_um` µm, `include_neighbors` | outward band Label raster; **3D only** |
| Cluster Points | `analysis.cluster_points` | method `gmm/kmeans`, `n_clusters`, `relax_pct`, `n_init` | per-point cluster-id column *(dep: scikit-learn)* |
| **Object Metrics** | `analysis.object_metrics` | members `label/point`, `metrics` (velocity, speed, neighbors, divergence, curl, frame_fold, self_fold), `n_neighbors`, `intensity` | per-object columns onto the member layer: µm/s velocity+speed, µm neighbour distances, 1/s local divergence+curl, frame- and self-normalised intensity fold. Ports Cell-Tracker's `compute_spatial_metrics` + self-fold + `mean_velocity`; **2D** |
| **Object Field** | `analysis.object_field` | members `label/point`, `fields` (density, mean_area, intensity, fold_change, velocity, speed, divergence, curl), `grid_step` µm, `smooth` µm, `intensity`, `name` | a **Point layer on a grid** (objects/µm², µm², µm/s, 1/s) → feed `transform.rasterize_field`. Ports `compute_spatial_fields`; **2D** |
| **Gradient Map** | `analysis.gradient_map` | `data` (the image drawn on: ONE field, ONE plane, placed — an Experiment Canvas, a stitched mosaic) · `points` (the objects; unwired = `data`'s table) · `source` (the source's table; required by the trend methods) · `domain` / `source_domain` label / point · `table`, `source_table` · `value` (required) · `x` / `y` / `z` (default the stage columns; z blank = XY only) · `per_by` · `spacing` µm (25) · `fit_floor` (0) · `power` (2) · `reach` µm (0 = never) · `height` µm (0) · `exclude` (µm or a column's median) · `flip_x` / `flip_y` · `method` trend_idw / trend / idw · `weight` relative / absolute · `name` (gradient) | A value measured at scattered objects — capture beads' MFI round a secreting spheroid — drawn as a map over an image (2026-10-15). **trend_idw** (default): the exponential A·e^(−d/λ) fitted against each object's distance from the source (Plot XY's own exponential, so `weight` and `fit_floor` mean the same there), times the inverse-distance-weighted log deviations ln(value / trend) — exact at an object in the mapped plane, the decay's shape between objects, the trend again past `reach`; **trend** the exponential alone; **idw** plain IDW of ln value, no source needed. With a Z column the map is the horizontal plane `height` above the source and EVERY distance is 3-D — the trend's and the interpolation's — so a dim bead 665 µm above a spheroid does not punch a hole beside it at the spheroid's height. The source is the mean of the Source table's rows (a spheroid's whole-mass Measure). Output: a lattice Point table `name` (nodes `spacing` apart in this image's pixels, continuous convention — pixel i over [i, i+1] — with `stage_x_um`, `stage_y_um`, `distance_um`, the value, `trend`, `nearest_um`) that Plot Field and the Viewer's Field tab colour, and `<name>_objects`: each used object placed on this image with `distance_um`, `trend`, `log_residual` and its frame's `trend_a` / `trend_lambda_um` / `trend_r2` — Plot Field's Marks. **`per_by`** makes one map per value (timepoints from different files) as the frames of the output: T becomes their count (unknown at edit time), the image repeats, the clock is dropped and `frame_names` titles each figure; blank = one map per frame of `data` from that frame's rows. `exclude` blanks the source's body. Objects must be in the SAME stage frame as `data` (Register Positions first). Refuses M or Z > 1, an unplaced image, a blank Value, a trend method without Source **point_source_idw** / **point_source** (2026-10-16): the trend is the Crank profile a Point-Source Fit upstream fitted (its D, this timepoint's time, its well background), only its amplitude refitted to the mapped objects — so a subset (the IL-8 beads within 400 µm of the floor) sets the level and the fit the shape; drawn through the fit's standard curve when Value is the signal. |
| Tessellate | `analysis.tessellate` | boundary `convex_hull/alpha_shape/voronoi/label_surface`, `alpha_um` µm, `min_points`, `labels`, `iso_level`, `decimate` | **Mesh** (one closed surface per label + analytic volume/area/density); 3D |
| **Voronoi Cells** | `analysis.voronoi` | `points` (the dots), `region` (the areas), bound `per_region/mask/frame`, `max_distance_um` µm, `name`; 3D-only `mesh` `build/skip` + `mesh_name`, `decimate` | **One territory per dot, clipped to the areas** → Voxel Label raster + table (`area`, `density` = 1/µm² or 1/µm³, `point_id`, `region`), plus a **Mesh** of the cell surfaces in 3D. Nearest-seed in **µm** space, so anisotropic z cannot stretch a cell; lever |
| ROI Mask | `analysis.roi_mask` | `shapes` (**drawn** on the image — see [§8b](#8b-picking-parameters-off-the-image-v216)), `name` | boolean Voxel ROI mask; empty ⇒ whole frame |
| **Draw Regions** | `analysis.draw_regions` | `shapes` (**drawn**, in the panel's *Draw regions* section, top to bottom: press **Draw regions**, pick the **shape** (rect / ellipse / circle / polygon / brush) and **Add** or **Cut**, set the **brush size**, drag on the image, then **Apply** — which writes the regions into the node's data and re-runs it so they appear; nothing is configured on the image), `name`; **Scope** `drawn_frame` (default) / `all_frames` | Hand-drawn **labelled** regions, each **pinned to the frame (m, t, z) it was drawn on**: the viewer stamps every finished shape with the frame you are looking at, so step through T or Z and draw each frame's regions where they belong; a frame you drew nothing on gets none (`all_frames` puts every shape everywhere instead). Output is a Label raster (one id per region, in draw order; a Cut carves out of the regions before it) plus the Label table — area, centroid, frame — so the regions overlay draws them with ids, Measure reports on them, and **Subtract Background's `Background regions` input samples them**. Shapes drawn inside a troubleshooting window are shifted back into full-frame coordinates, and when the node itself runs under a window the runner tells it where the window sits (`window_origin_px`) so the shape rasterizes exactly where it was drawn — the same shift ROI Mask and Subtract Background's sample apply. Empty draws nothing (an empty layer), unlike ROI Mask's whole-frame default |
| **DVC (pyALDVC)** | `analysis.dvc_field` | reference `fixed_frame/previous_frame` + optional external `reference` Dataset; `subset_size`/`subset_spacing` (+ `_z` companions) voxels, `search_radius`, `init_guess` `pyramid/ncc/zero/previous`, `global_shift`, `prefilter_sigma`, `interp_method`, `subset_stride`, `use_global_step`, `admm_iterations`, `mu`, `beta` (0 = auto L-curve), `disp_smoothing`/`strain_smooth`, `strain_method` `plane_fit/fem/fd/direct`, strain `infinitesimal/green_lagrange/euler_almansi/hencky`, `backend` `auto/numba/numpy/cuda`, `n_threads`, `tile_local` | **3D ONLY** — the official pyALDVC solver (`pip install al-dvc`), which cannot correlate a single plane; use **DIC (pyALDIC)** for 2D. Emits a Point displacement+strain field (disp µm, dimensionless strain, per-subset ZNCC) on the solver's own subset grid, one `run_aldvc` call per m-position over the whole T stack. What bites: **three geometry rules reject a volume outright** — every axis ≥ 16 voxels, `subset + 11 ≤ axis extent`, and ≥ 2 nodes per axis — which a shallow confocal stack hits first, so set `subset_size_z`/`subset_spacing_z` rather than shrinking the lateral subset; the subset wants ≥ 4–5× your speckle diameter; `beta` is auto-tuned per reference frame and rarely worth pinning; the first solve in a session pays a one-off numba JIT (~2 s, then disk-cached). Params of the old in-repo port (`cc_thresh`, `repair_zncc`, `seed_levels`, `newFFTSearch`, the `zncc/phase` and 2D/3D levers) are **refused by name** if a saved graph set them |
| **DVC Grid** | `dvc.grid` | `channel`, `reference_frame`, `subset_size`/`subset_size_z`, `subset_spacing`/`subset_spacing_z` (px), `prefilter_sigma`, **Reference** `fixed_frame/previous_frame`, `name` | Point table `dvc`: one row per correlation node per frame, positions only; stamps `dvc_*` provenance (grid, channel, reference policy). pyALDVC §2 as its own card, the first of the **staged DVC** bundle (`bundle:dvc` in the palette places all five, wired, in one region). Instant — nothing is correlated — so this is where the grid density is judged on the Viewer. What bites: the solver's geometry rules (every axis ≥ 16 voxels, subset + 11 ≤ extent, ≥ 2 nodes per axis) are checked HERE and refuse by name; on a shallow stack set the Z subset/spacing. No external reference input: chain a separate undeformed stack in front with Timeseries Builder and keep Reference frame at 0. |
| **DVC Initial Guess** | `dvc.initial_guess` | `source` (the grid layer), `search_radius` (px, 0 = solver default 8), `global_shift`, `init_coarse_factor`, **Seed** `pyramid/ncc/zero/previous` | Adds `disp_*` (µm), `disp_mag_um`, `seed_cc`, `seed_ok` on the grid rows (+ `grad_*` when the coarse seed ran). pyALDVC §3. **Pull this before the match**: arrows that point the wrong way here mean the radius does not bracket the motion or the frames are not registered, and no refinement recovers a wrong seed. Inherits grid, channel and reference policy from DVC Grid's provenance. |
| **DVC Local Match** | `dvc.local_match` | `source`, `icgn_max_iter`, `subset_stride`, `tile_local`, `n_threads`, **Interpolation** `cubic/bspline/linear`, **Backend** `auto/numba/numpy/cuda` | Overwrites `disp_*`; adds `grad_*` (9), `qfactor` (ZNCC), `status` (0 converged … 7 stalled), `n_iter`, `bad`, `valid`, `disp_std_*`. pyALDVC §4, the cost centre. Stamps its interpolation/backend/stride so the Global Step rebuilds the identical local context. What bites: the reference's gradients and Hessians are rebuilt here (seconds per reference) — nothing opaque travels between cards. |
| **DVC Global Step** | `dvc.global_step` | `source`, `mu`, `beta` (0 = auto L-curve, once per reference), `admm_iterations` | Overwrites `disp_*`/`grad_*`; refreshes `qfactor`/`status`; adds `outlier`, `disp_std_*`. pyALDVC §5-6: the compatibility solve + ADMM loop (the driver's loop line for line). No interpolation/backend controls of its own — inherited. `admm_iterations` 1 runs the global solve once with no local re-solve. |
| **DVC Strain** | `dvc.strain` | `source`, `strain_halfwidth`, `strain_smooth`, `disp_smoothing`, **Method** `plane_fit/fem/fd/direct`, **Measure** `infinitesimal/green_lagrange/euler_almansi/hencky` | Adds the nine `strain_*` + `strain_valid`; stamps `dvc_strain_type`/`dvc_strain_smooth` (what Accumulate DVC Field inherits). pyALDVC §8, reads **no voxel** — the grid is rebuilt from provenance — so a new measure re-runs in a second with the correlation untouched. `direct` uses the solver's own `grad_*` and is only meaningful against a fixed reference (falls back to the plane fit otherwise). |
| Accumulate DVC Field | `analysis.accumulate_field` | `source`, `name` | cumulative Lagrangian disp+strain; **inherits** its config from the upstream DVC (refuses `fixed_frame`/no provenance) |
| DIC (pyALDIC) | `analysis.dic_correlate` | reference lever + optional `reference` Dataset, solver `aldic/local`, `winsize/winstepsize/search_range` px, ICGN/ADMM iterations, smoothness, `compute_strain`, optional `roi` mask, adaptive refinement `refine_holes` / `refine_roi_edge` / `refine_brush` (mask) down to `winsize_min` | 2D Point displacement (+ optional strain) field *(dep: al-dic)*. Solves the whole T stack in **one** solver call per (m, z) — 2.3–3.2× faster than the per-frame pairing it replaced, for bit-identical displacements. Validated against pyALDIC's own synthetic suite (`scripts/dic_synthetic_bench.py`) |
| **DIC Grid** | `dic.grid` | `channel`, `reference_frame`, `winsize`/`winstepsize`/`winsize_min` (px), `roi`, `name`, **Reference** `fixed_frame/previous_frame` | Point table `dic`: one row per lattice node (pyALDIC's node order) per correlated frame, positions only; stamps `dic_*` provenance (lattice, channel, ROI, reference policy). pyALDIC §2b as its own card, the first of the **staged DIC** bundle (`bundle:dic` places Grid → Initial Guess → Local Match → Global Step → Strain in one region). Instant. Covered paths: the FFT seed, fixed and previous-frame references, a static ROI per plane; not covered (the single node keeps them): pre-solve mesh refinement, seed propagation, an external reference Dataset. |
| **DIC Refine Mesh** | `dic.refine_mesh` | `source`, `refine_holes` (default on), `refine_roi_edge`, `refine_brush` (Voxel mask), `min_element_size` px (0 = DIC Grid's) | pyALDIC's **pre-solve adaptive refinement** as its own card, between Initial Guess and Local Match (pyALDIC refines after the seed). Elements straddling a hole in DIC Grid's ROI, reaching past its outer edge, or inside a brush mask are quadtree-split down to the minimum element; the Q8 connectivity is rebuilt with hanging nodes and every frame's seed is interpolated onto the new nodes. The lattice table is **replaced** by the refined one and the `dic_mesh` grid with the refined elements (the Viewer's **Grid** tab colours them by level). Later cards re-derive the identical mesh from the stamped `dic_refine`. Measured against the single node with `refine_holes`: the same refined elements, displacements equal to 1e-14 at most nodes and within 0.002 µm at a few by the hole edge (where the seed is interpolated). With nothing on, or no ROI, it passes through. |
| **DIC Initial Guess** | `dic.initial_guess` | `source`, `search_range` (px) | Adds `disp_*` (µm) and `seed_cc` on the lattice rows: the FFT integer seed per node with pyALDIC's auto-expanding search (the radius that worked is remembered per reference) and `init_disp`'s outlier cleaning. pyALDIC §3. Pull it before the match. |
| **DIC Local Match** | `dic.local_match` | `source`, `icgn_max_iter`, `tol` | Overwrites `disp_*`; adds `grad_*` (4, image axes), `n_iter`, `hole`. pyALDIC §4, the 6-DOF IC-GN — the cost centre; bad points filled inside the solver. Stamps its tolerance / cap so the Global Step rebuilds the identical context. |
| **DIC Global Step** | `dic.global_step` | `source`, `mu`, `beta` (0 = auto), `admm_max_iter`, `disp_smoothness`, `strain_smoothness` | Overwrites `disp_*`/`grad_*`: pyALDIC §5-6 — the global FEM compatibility solve with its post-solve corrections and the ADMM alternation, β by the L-curve once per reference. |
| **DIC Strain** | `dic.strain` | `source`, `strain_plane_fit_rad` (px), `smoothness`, **Method** `plane_fit/fem`, **Measure** `infinitesimal/green_lagrange/euler_almansi` | Adds the four `strain_*` (the nodal displacement gradient in image axes, cross terms sign-corrected from pyALDIC's y-up frame exactly as the single node does) + `strain_valid`. pyALDIC §8; reads no frame, so a new measure or radius re-runs in a second. |
| PIV (OpenPIV) | `analysis.piv` | reference `previous_frame/fixed_frame/ensemble` + optional external `reference` Dataset, correlation `circular/linear`, `window_size` px + `passes` + `overlap`, subpixel fit, validation (`max_disp`, S/N, median test `universal/classic/off`, std), `replace`, `smooth`, `velocity` (+ `frame_interval` s), `uncertainty`, optional `roi` mask | 2D Point displacement field per frame **pair** (µm; +y down) with per-vector correlation S/N (`qfactor`) and a `replaced` flag; `velocity` adds `vy`/`vx`/`speed` µm/s from the file's `dt_s` (refused, never /1.0, when no interval exists; refused for cumulative pairings); `uncertainty` adds per-vector `unc_y`/`unc_x` µm error bars by image-matching disparity (Sciacchitano 2013; NaN where <2 particles matched; refused for `ensemble`; *dep: pivuq*) *(dep: openpiv, GPLv3)*. The FLOW sibling of DIC: independent windows, orders of magnitude faster; `previous_frame` measures per-step motion, `fixed_frame`/external reference deformation vs a rest state (TFM beads), `ensemble` averages every pair's CORRELATION PLANES into one t=0 field — the micro-PIV move for sparse seeding (bench: 2.8 → 0.65 px at ~3 particles/window over 12 pairs; assumes steady flow). What bites: the window ladder trims itself on small crops (may quietly run single-pass — check `piv_invalid_points` and the effective ladder); window averaging attenuates structure finer than ~4 windows/wavelength (`sinc(π·w/λ)`: a window the size of the wavelength sees NOTHING); the default universal median test flags genuinely sharp gradients — set the median test `off` for discontinuous fields. Validated against openpiv's own suite + analytic fields (`scripts/piv_synthetic_bench.py`); driver bit-identical to upstream `windef.simple_multipass`. See §16-D2 for the fluorescence preprocessing chain |
| **PIV First Pass** | `piv.first_pass` | `channel`, `reference_frame`, `window_size` (px), `overlap`, `roi`, `name`, **Reference** `previous_frame/fixed_frame`, **Correlation** `circular/linear`, **Sub-pixel** `gaussian/centroid/parabolic` | Point table `piv`: one row per window centre with raw `disp_*` (µm), `qfactor` (signal-to-noise), `excluded`; stamps `piv_*` provenance (window, overlap, grid, correlation settings, reference policy, channel, ROI). OpenPIV's coarsest pass as its own card, the first of the **staged PIV** bundle (`bundle:piv` places First Pass → Validate → Deform Pass → Validate → Deform Pass → Validate as the 64 / 32 / 16 px ladder in one region). Nothing is validated here — pull it to see the raw correlation field. No ensemble, velocity, uncertainty or external reference: the single node keeps those. |
| **PIV Validate** | `piv.validate` | `source`, `s2n_threshold`, `max_disp` (px, 0 = half the window), `std_threshold`, `median_threshold`, `replace`, **Median test** `universal/local/off` | Adds `flags` (refused by a test) and `replaced` (filled from neighbours) on the pass's rows and overwrites `disp_*` with the filled values (NaN at refused vectors when `replace` is off). OpenPIV's `typical_validation` + `replace_outliers`. What bites: the universal median test flags real sharp gradients — raise the threshold or turn it off on fields with genuine structure. |
| **PIV Deform Pass** | `piv.deform_pass` | `source`, `window_size` (px, 0 = half the previous pass), `overlap` (0 = inherit), **Deformation** `symmetric/second image` | Replaces the table with a NEW finer grid: the previous field predicts, the frames are deformed and re-correlated at this window, the predictor added back (`multipass_img_deform`, pass by pass). Needs the previous pass to have left ≥ 4 × 4 vectors (the predictor is a cubic spline over the grid) and fills any NaN hole in it first. Chain one per rung of the ladder. |
| **PIV Smooth** | `piv.smooth` | `source`, `smooth_strength` | Garcia-2010 `smoothn` on the pass's field, overwriting `disp_*` — the between-pass smoothing of the multipass driver, placeable wherever you want it; on the final pass it is a filter on the measurement. |
| Optical Flow | `analysis.optical_flow` | method `tvl1/ilk` (+ per-method params: attachment/tightness/iterations/tol vs window radius/gaussian), reference `previous_frame/fixed_frame`, `num_warp` (0 = method default), `prefilter`, `name` | DENSE per-pixel motion → Voxel layers `<name>_y`/`<name>_x`/`<name>_mag` in µm (+y down), on scikit-image's estimators — **no extra dependency**. The per-pixel sibling of PIV: use it on CONTINUOUS texture (confluent monolayers, cytoplasmic streaming) where windows would average boundaries away; use PIV on sparse tracers, where flow's brightness-constancy assumption starves. Timepoints without a pair (t=0) and un-analysed channels are NaN, not zero — feed the layers to Measure/Reduce or view directly. Assumes brightness constancy: correct bleaching upstream (`enhance.temporal_gain`); large per-pair motion wants PIV's window ladder instead |
| Track Linking | `track.link` | target `label/point`, `max_distance` µm, `iou_threshold` | Track membership (IoU overlap / nearest neighbour) |
| **Reduce → Scalar** | `analysis.reduce_scalar` | `domain` (voxel…track), `source` column/layer, `table` (only when a name is ambiguous), `reducer` `count/mean/sum/max/min/median`, `name` | ONE number on the **Global** domain — the score an Iterate node's `best` mode compares ([§12c](#12c-iterating-a-parameter-sweeps-and-searches-v219-segment-rewrite-v222)), and the only node in the catalog that writes Global. An empty domain is a result (`count` → 0), not an error; a wrong column name still is |
| Track Objects | `track.objects` | target `label/point`, method `centroid/serialtrack/topology/fingerprint/overlap` + per-method params | Track table **+ `track_id` write-back**; *(dep: numba/pandas)*. `serialtrack` is 1–2 orders of magnitude slower than the rest. All five linkers now run on **either** target — `serialtrack`'s old Point-only refusal was lifted 2026-09-17, since it reads centroids and a Label table's centroid is a centroid; only `overlap` is still exclusive (Label-only, it intersects rasters) |
| **Track Field** | `analysis.track_field` | target `label/point`, reference `first_frame/previous_frame`, strain `infinitesimal/green-lagrange/almansi/hencky`, `strain_radius` µm + `strain_neighbors`, `min_track_length`, `velocity` (+ `frame_interval` s), stress `none/linear_elastic` (+ `youngs_modulus` Pa, `poisson_ratio`, 2D `plane` `strain/stress`) | **SerialTrack's post-processing half** — the node that turns tracks into the maps. Reads any tracker's `track_id` column and emits a Point field with displacement (µm), the MLS deformation gradient and strain, optional velocity (µm/s) and optional isotropic linear-elastic stress + `von_mises`/`pressure`/`max_shear` (Pa). Same Point schema as `analysis.dvc_field`, so **`transform.rasterize_field` turns every column into a full-resolution Voxel map** — that is the whole point of the pair. 2D-per-plane vs full 3D is **inherited from the members' `z_kind`**, never a lever. What bites: the gradient is fitted in the **reference** configuration (`x−u`) while the row sits at its current position — get that backwards and only the three finite strain measures notice; `strain_radius` is the gauge length, so too large flattens exactly the concentrations you are looking for and too small leaves sparse particles NaN (not zero); stress needs a material model you state, and ν = 0.5 is refused, not clamped. Cheap to re-run — changing the strain measure or the modulus does not re-run the tracking |

### Registration (4)

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| Drift Correction | `align.drift` | — | phase cross-correlation across T (phase-whitened, no band-pass, frame 0 as anchor); stores per-frame shift as Frame attrs (`drift_y`/`drift_x`). The light option; for anything sparse, noisy, rotating, drifting in z or deforming use Registration, whose estimate is 3–15× more precise on the synthetic bench |
| Registration | `registration.stabilize` | 2D/3D lever; model `translation/euclidean/affine/feature/auto`, reference `first/previous/mean/template`, `ref_channel`, `upsample`, `lowpass_sigma` px, `highpass_sigma` px, `min_confidence`, `region` (drawn), `landmarks` (typed or picked point pairs), `click_precision` px | **register once on a reference channel, apply to all** — preserves colocalisation. Stores `drift_y`/`drift_x` (+ `drift_z` in 3D) and `drift_confidence` per frame. **3D** correlates the whole volume and corrects axial (focus) drift; 2D estimates on the mid plane and leaves z alone. The correlation is a plain cross-correlation of the band-passed images (2026-10-07; phase whitening was 3–15× less precise on microscopy data and silently cancelled the high-pass), so `lowpass_sigma` ≈ spot radius is what makes a sparse, faint field registrable and `highpass_sigma` is what survives vignetting / bleaching. **What will bite:** `euclidean`/`affine` from `first` converged to a wrong answer past ~10° of cumulative rotation — now seeded from the feature match, so up to ~75° works; `feature` alone is 0.3–0.5 px, not sub-pixel; a specimen that DEFORMS is registered only to its model family's floor (the residual deformation is signal, not error) and its bulge biases the drift estimate — draw `region` around something rigid; below a peak SNR of ~3 on sparse spots, or past ~50 % of the frame of cumulative shift with `first`, nothing registers and `drift_confidence` says so. `landmarks` with `auto` picks the simplest family that fits your clicks and flags a non-rigid field. Validated by `scripts/registration_synthetic_bench.py`; its *What does this node do?* demo runs on eight of that bench's worlds (§8e) · To estimate on **one plane you choose** and apply to the whole stack, put **Select Plane** in front and **Shift** after (the next row). |
| **Shift** | `align.shift` | `Shifts` Dataset (a Registration / Drift Correction output; unwired ⇒ the data's own layers), `shift_y`/`shift_x` Frame-layer names (+ `shift_z` in 3D, blank ⇒ no axial shift), `Invert`, interp `linear/nearest/cubic`, lever | **The apply half of registration as its own node** (2026-10-07): moves every plane, channel and position of the data by its frame's (z, y, x) shift, read **as a function of time** from the drift layers. The intended wiring is **Select Plane → Registration (2D) → Shift on the full stack**: estimate the drift on the one plane you choose, apply it to all of them identically. Registration's layers reproduce its own alignment bit for bit (the selftest asserts it); a shift source must have the data's timepoints and its positions (or exactly one); masks and label rasters move with the image; structure tables are refused (shift before you segment); `origin_um` is dropped as Registration drops it. |
| **Align To** | `registration.align_to` | `reference` Dataset, `max_shift_um` µm, `min_ncc`, `highpass_um` µm, `ref_t`, `ref_c` | Measures how far this input's **stage log** sits from a reference's, per field, by phase-correlating their physical overlap in µm space — and **records** the correction rather than applying it to pixels. Pixels, axes, pixel size and `origin_um` pass through untouched and no sampling provenance is stamped, so an **Overlay** downstream still places (the engine's registration rule: registration stores its transform). No lever — one reference plane per field, lateral correction, exactly as `align.drift` and `util.stitch` do it. **Declines rather than guessing**, in all four ways that matter: a field that does not sit ≥50 % inside one reference field, a shift beyond `max_shift_um`, a correlation under `min_ncc`, or no `reference` wired each leave the stage log standing — an uncorrected log beats a confident wrong shift. Measured: a planted 6/−4 µm log error recovered to 0.3 µm, and an already-correct log measures zero at ncc 1.0 |

### Transform & utility (18)

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| **Transform** | `transform.rigid` | `channels` (tick by name), `shift_x`/`shift_y` µm (+ `shift_z` µm-axial in 3D), `angle` degrees, interp `linear/nearest/cubic`, lever | Move **selected channels** inside a **fixed frame** — translate and rotate in-plane about the centre; what leaves the frame is cropped and what it vacates is zero. Channels not named pass through at their raw position **on the same wire**, so a corrected and an untouched channel arrive downstream addressable voxel-for-voxel — the reason this is one node rather than a split/transform/merge chain. Axes, pixel size and `origin_um` are unchanged (only content moves), but the move IS stamped as sampling provenance, so `analysis.measure`'s `raw` guard sees it. Positive: X right, Y down, angle clockwise as displayed (ImageJ's sign). Voxel layers ride along (integer rasters always nearest, so ids survive); a Label/Point/Track table on the wire is **refused** — put Transform before segmentation |
| Z-Project | `util.zproject` | method `max/mean/sum/min/median/none` | Z→1; drops `z_step_um`, marks `z_collapsed`; `sum` widens `bit_depth`. **`none` is the reset** — the node becomes a pass-through and the full Z stack comes back with `z_step_um` intact, `z_collapsed` unstamped and the pixels untouched, so a downstream lever can go back to 3D without rewiring the graph (it also stamps no sampling provenance and costs nothing — the footprint drops to `tileable`). Streams as a tree-reduce (no plane is ever realized) and forwards the source's display pyramid, so it scrubs on a stitched mosaic; on screen a coarse level of `max`/`min`/`median` is very slightly smoothed (~1% of the display range, measured), while level 0 — everything a node reads, measures or exports — is exact |
| **Crop** | `util.crop` | **What to crop `spatial/frames`**. `spatial`: `y0/y1/x0/x1` px — **drag one rectangle** ([§8b](#8b-picking-parameters-off-the-image-v216)) (+ `z0/z1` from the Z strip in 3D). `frames`: one `frames` selector — **use the selected frames** | Two questions, two modes. **`spatial`** cuts a window out of every image: fewer pixels per image, the same number of images, pixel size preserved and `origin_um` moved to the cut corner; lever (Z is cut only in 3D). **`frames`** keeps only the M / T / Z indices you name — full extent, fewer images — as **one** selection: `"m0-2,t3,z1-4"`. An axis you do not name is kept whole, so `"t3"` is timepoint 3 of every position and **`"m0,t3"` is a single frame**; each axis may be **sparse** (`"t0,3,7"`), which a start/end pair could not say; ranges are inclusive at both ends; a bare list with no letter is read as timepoints. Empty = keep everything; naming an axis and keeping nothing on it is refused rather than shipped as an empty axis. Lazy either way (a pure index view — no pixels are copied). Everything indexed by a cut axis follows the selection: per-position stage/origin/alignment records, per-frame acquisition times, lattice layers (a mask **survives** a frames crop instead of being dropped), and structure rows — a Point/Label/Track row on a dropped frame is removed and the rest renumbered, so the row COUNT downstream changes. The axis spacings answer honestly: keeping every Nth frame or plane multiplies `dt_s` / `z_step_um` by the stride, and an unevenly spaced selection **drops** the key rather than reporting an interval true of no pair; cutting planes off the bottom moves `origin_um` and re-addresses `z_home_index`. A **Mesh** is dropped rather than half-filtered (its element/vertex/face buckets are joined by CSR ranges) unless nothing about it moves |
| **Crop To File** | `util.crop_to` | second Dataset on `region`; `What defines the region` `union/position` (+ `ref_position`); `margin` µm (+ `margin_z` µm-axial in 3D); µm `Nudge Y/X` (+ `Nudge Z` in 3D); `Flip X`/`Flip Y`; lever | **Crop an overview to where another acquisition was taken**, using the absolute stage coordinates the two files share — its recorded position plus its field-of-view size. This is the question a pixel window cannot answer: two files at 0.287 and 1.718 µm/px are *both* 1024² and describe a 294 µm and a 1760 µm field, so `y0:y1` means nothing across them. Wire the overview (or the stitched mosaic) into `data` and the high-mag file into `region`, and you get exactly its footprint back, lazily — no pixels are copied. `margin` adds context in microns; a **negative** margin trims the reference's own vignetted border instead. **`region` supplies placement only — no pixels are ever read from it**, so it can be the raw acquisition rather than any processed branch, and it is deliberately not drawn in the viewer. It needs `pixel_size_um` and a stage position (`origin_um`, or `stage_xy_um`); a TIFF usually has neither and is refused, naming which key is missing. **What will bite, in order.** (1) **`Flip X` is on by default** — it is the camera's mounting handedness, which no file records. Wrong, it does not shrink the crop, it *mirrors where the crop is taken from*: you get plausible data from the wrong place. The tell is a crop that misses by about one field width, or a "does not touch the data at all" refusal on two files you know overlap. It applies to a stage-Stitched mosaic exactly as to a raw field: a mosaic keeps its tiles' pixels as taken, so it runs the camera's way. (Until 2026-10-16 it was ignored for a stitched `data`, which cropped the mirror of the window about the mosaic's centre.) (2) **M collapses to 1.** A crop is one window, so it can only come from one position; the node takes the one with the largest overlap and stamps a `__crop_to__` note naming the coverage and the positions it therefore left out — put **Stitch** upstream if the region straddles tiles and you want all of it. Structure rows on a dropped position go, and the survivors are renumbered. (3) A box hanging off the edge is **clamped**, not refused, and the note records requested-vs-delivered; only a complete miss raises. (4) Like **Crop**, a Y/X window **drops** any lattice layer that no longer fits (a Voxel mask), while layers with no Y/X (a Plane statistic) survive; structure rows keep their original Y/X. (5) `origin_um` is restamped to the cut corner so the result can still be placed, stitched or merged — but the *edit-time* envelope marks Y/X (and Z in 3D) **UNKNOWN** and drops the origin, because this pass is handed only the first input's metadata and cannot see the reference at all. The consequence: a **Crop** placed directly downstream leaves the origin unshifted. The per-position stage logs retire, as after a Stitch. (6) In **3D** the lever also trims planes to the reference's focus span, with half a Z step of slack; it keeps every plane, and says so in the note, when either file has no focus log — which is the normal widefield-montage state, and is also why a reference whose `origin_um` carries the ingest's filler `z = 0.0` is treated as axially unplaced rather than as "in focus at zero" |
| **Crop by Region** | `util.crop_region` | `region` (any Voxel raster; from `Regions` wire if wired, else `data`) · extent `frame/fit/each` · objects `components/labels` (each) · keep `inside/outside` · fill `zero/nan` · `margin` px · lever | V4.00 step 12: crop to a **mask / drawn regions / label raster**, not a rectangle. `frame` blanks outside and moves nothing; `fit` boxes everything inside (+ margin), corner restated in `origin_um`; `each` → one **position per object** (`obj1…`, `B03_obj1`), windows of a common size at their own corners, so Split Positions fans them out and Stitch/Canvas put them back. The card's second socket **`outside`** is the inverse at the frame's extent (a `keep=outside` sibling at graph build). Masks, Label/Point rows and per-M metadata follow the pixels. Edit-time: `fit` → Y/X unknown, `each` → M too. See [§10b](#10b-math-with-units-and-cropping-by-a-region-v400-step-12) |
| **Select Group** | `util.select_group` | `Group` (which specimen — `G2`, `2`, `G1,G3`, or a name from the sidecar), `Group gap` (field widths) | Keeps only the multipoints of ONE specimen. A multipoint file is frequently not one flat list of fields: the lab's `Channel640_Seq0001.nd2` holds 54 positions that are really **six separate 3×3 mosaics** a millimetre apart, and every node that reads M as flat gets that wrong in the same quiet way — **Stitch** fuses all 54 into one canvas with four enormous holes in it, a `scope="dataset"` threshold pools six unrelated samples into one histogram, and a per-position table reports 54 rows for a six-sample experiment. This is the missing “which specimen?” selector, and the usual chain is **Select Group → Stitch**: nine tiles at 50 % overlap become one mosaic of one sample. The groups come from the acquisition if it stored them, otherwise they are **recovered from the stage coordinates** — single-linkage clustering that starts a new group wherever two fields are more than one field width apart, which is a statement about what a mosaic IS (tiles must overlap to be stitchable) rather than a tuned number. It infers each group's grid too, so the card says `G2 — 9 positions, 3×3 serpentine`. **Nothing is assumed about group SIZE**: six groups of nine and a run with one position skipped (8 + 9) both come out right, which a fixed “16 per group” could not. Lazy — a pure index view, no pixels copied, no re-spacing, and a kept position is bit-for-bit what it was — but the M axis really shrinks and everything indexed by it follows, exactly as **Crop**'s `frames` mode does: per-position stage/origin/alignment records, lattice layers, and structure rows (a row on a dropped position is removed and the survivors renumbered, so the row COUNT downstream changes). Empty = keep everything, so an unconfigured node is a true no-op. **Refuses rather than guessing** in both directions: a group name that does not exist is refused with the ones that do listed, and a Dataset with no usable stage geometry is refused outright — the plausible guess (“they are all one specimen”) produces a result indistinguishable from a correct one. To override the detection, write a `.groups.json` sidecar beside the file — see [§15.2](#152-position-groups-and-the-groupsjson-sidecar) |
| **Split Positions** | `util.split_positions` | one `Image` in; `out` (the whole set) plus one synthetic output **per stage position** (`pos0…`, labelled `K · <point name>` — the acquisition's point names when the file carries them, else `mK` — with the specimen group key appended when known), shown once the wire carries two or more positions | The **M-axis twin of Split Channels**: drop it after a multipoint Load (or after a Timeseries Builder that laid files onto M) to run a different branch per well, dish or field, or to put each position on its own Viewer. A pure pass-through: each wired `posK` is materialized at run time into a **Select Position** tap carrying that index, shared by every branch leaving the socket, so four consumers of one position cost one tap and one memo entry. The socket means "the (K+1)-th position of whatever is wired", exactly as `chK` means the channel — rewire onto a smaller file and the tap refuses with the positions listed **Grouping** (2026-10-07): every position output on the card has a **checkbox**; tick several and press **Group selected** and they become ONE output carrying that subset (a Crop in frames mode, `m0-1`, at run time), sitting where the first of them was beside the positions left ungrouped; tick a group and press **Ungroup** to dissolve it. The Properties panel lists the same outputs with checkboxes (every member, even past the 24-socket cap), the two buttons, **Group every N** for a long axis, and the `groups` text the gesture writes — `0-3; 4-7`, a name as `top: 0-3` — for whoever would rather type. A group reaching past the end is labelled so; what lies past the end is dropped at the pull and a group entirely past it is refused. |
| **Select Position** | `util.select_position` | `Position` (0-based index or the acquisition's point name); empty ⇒ pass everything | Keep **one** stage position: M narrows to 1 and everything indexed by it follows — stage coordinates and `origin_um`, per-position masks, labels and measurement rows (filtered and renumbered). The tap Split Positions' outputs become, and usable on its own. A value that names no position is refused with the real positions listed, never silently replaced by another; a single-position input passes through unchanged. Lazy (no pixels copied), `TILEABLE`; the stamp `m:select_position[K]` records which position so two selections compare |
| **Split Z** | `util.split_z` | one `Image` in; `out` (the whole stack) plus one synthetic output **per z plane** (`z0…`, labelled `K` or `K · <height> µm` when the stack has a z step), shown once the wire carries two or more planes | The Z-axis twin of Split Positions / Split Channels (2026-10-07): a pass-through whose per-plane taps materialize into `util.select_plane` at run time, one shared tap per plane however many branches read it. Hand `z6` to Registration and `out` to Shift to register a stack on one plane. **Grouping** (2026-10-07): every plane output on the card has a **checkbox**; tick several and press **Group selected** and they become ONE output carrying that subset (a Crop in frames mode, `z4-7`, at run time — a sub-stack with its z step and origin following), sitting where the first of them was beside the planes left ungrouped; tick a group and press **Ungroup** to dissolve it. The Properties panel lists the same outputs with checkboxes (every member, even past the 24-socket cap), the two buttons, **Group every N** for a long axis, and the `groups` text the gesture writes — `0-3; 4-7`, a name as `top: 0-3` — for whoever would rather type. A group reaching past the end is labelled so; what lies past the end is dropped at the pull and a group entirely past it is refused. |
| **Select Plane** | `util.select_plane` | `Plane` (0-based; **auto = the middle plane**; **Use the viewed plane** picks it off the Viewer) | Keep **one** z plane: Z narrows to 1 and everything indexed by z follows — `origin_um` moves to the plane's height, `z_step_um` survives, per-plane masks and the detections on that plane survive, rows on other planes go. A value past the end is refused with the stack's depth rather than falling back to another plane; a single-plane input is the identity. The tap Split Z's outputs materialize into, and the front half of Select Plane → Registration → Shift. |
| **Split T** | `util.split_t` | one `Image` in; `out` (the whole series) plus one synthetic output **per timepoint** (`t0…`, labelled `K · <time> s` when the series has a frame interval) while the series has at most 24 frames; past that only `out`, and grouping is the way to split | The T-axis twin of Split Z (2026-10-07): a pass-through whose per-frame taps materialize into `util.select_frame` at run time. A time series is usually hundreds of frames, so the Properties panel's **Group every N** (ten frames a window, say — the last window holds what remains) or ticking frames there and pressing **Group selected** is the normal way to use it — each group a Crop in frames mode at run time, the per-frame lists following. |
| **Select Frame** | `util.select_frame` | `Frame` (0-based; default 0, the first frame; **Use the current frame** picks it off the Viewer) | Keep **one** timepoint: T narrows to 1 and everything indexed by t follows — the per-frame clock (`frame_time_jd`), per-frame masks and the detections on that frame survive, rows on other frames go; `dt_s` is kept the way Crop's frames mode keeps it. A value past the end is refused with the series length; a single-frame input is the identity. The tap Split T's outputs materialize into. |
| **Time Shift** | `util.time_shift` | `Delta` (whole frames, ≥ 0), **Direction** `later` / `earlier`, **Edges** `hold` / `blank` | Move a stream along its own time axis (2026-10-07): frame k of the output is frame k − Δ of the input — `later` delays the content by Δ frames, `earlier` advances it. T, `dt_s` and the per-frame clock stay (the grid is the same, the content moved on it), so two streams of one acquisition line up for a Merge or a comparison when one lags the other. Frames shifted off the end are gone; frames with no source repeat the nearest edge frame (`hold`) or are empty (`blank`). Per-frame masks move with the image; Point / Label / Track rows move their t and rows shifted off either end are dropped (a mesh that would lose rows is dropped whole). Δ = 0 and a single frame are the identity. The T twin of Shift. |
| **Trim** | `util.trim` | **Axis** `T` / `Z` / `M`; **Size by** `fraction` (`Fraction`, default 0.5) / `count` (`Frames to keep`); **Spacing** `span` / `stride` | Scale an axis **down** to evenly spaced frames (2026-10-16): Crop's frames mode by a rule instead of a typed list, so one card thins a 12-frame test file and the 1,200-frame run alike. `span` covers first to last frame — 12 trimmed to a third keeps **0, 3, 7, 11** — but its steps differ by one frame unless (n−1)/(k−1) is whole, so `dt_s` is **dropped** and every kept frame keeps its own time instead (the clock, or `frame_time_s` on a series without one) — speeds, velocities and time axes downstream then use each step's real gap (see [the time axis](#the-time-axis-after-a-t-change)); on Z, `z_step_um` has no per-plane twin and is simply dropped; `stride` takes one fixed step from frame 0 (0, 3, 6, 9), keeps the spacing exactly (multiplied — what a Z stack you will measure wants), and loses the tail. **Either side of a Timeseries Builder**: before it, each file's own frames are trimmed and a multi-file card's per-file clocks follow, so the builder still interleaves the survivors by real time; after it, the built series is trimmed evenly in acquisition order — the two give different frames when files interleave, so pick the one you mean. Masks follow; detections and tracks on dropped frames go. A fraction outside (0, 1] or a count below 1 is refused; keeping every frame is the identity. |
| **Page Output** | `page.output` | `Data` in, and up to seven more ITEMS (`Item 2` … — a slot appears under the last one wired; V4.00 step 11f); `Name` (the variable a later page picks this by); `Items` (the items' names, comma-separated in wiring order; blank = from the wire); `Condition` (blank = the page's own name, unless a condition was TYPED on an Output further upstream, which a blank one keeps); `out` | V4.00: names the Dataset wired in as a **variable of its page**, for a Page Input on a later page. A pass-through — the only thing it adds is a `condition` label in the metadata, which Table Concat writes as a column; pulling it previews exactly what the next page receives. The name is presentation: renaming re-runs nothing. Names are unique across the workspace (V4.00 step 11e): a name another Output has becomes `name2` as it arrives, said on the status bar (linked copies of one master share its names); two alike from an older file are flagged in the Ready-to-run block |
| **Page Input** | `page.input` | `Source` (`<page> · <name>` from the menu — on the card's pill or in Properties, each entry with a dot in its page kind's colour; pages of an earlier kind, or Free pages; stored as `<page id>:<name>`); `out`, one output **per channel** (`0 · GFP`, `1 · R-B`, …) as on the Load card, and — reading a several-item Output — one output **per item** (`item · smooth`, `item · mask`, …; `out` is the first) | V4.00: start a page from a named output of an earlier page. `out` carries every channel — every node on the page works on all of them; a channel output (step 11d) carries that one channel, named as on the Load card the data came from, through any number of pages. At edit time it carries the upstream output's envelope (axes, calibration, layers), so every derived default on the page is right before a pull; at run time the upstream page is spliced in and the node disappears, so a result the upstream page already computed is a memo hit rather than a recomputation. The panel marks it **unbound** (red) when its source names nothing an earlier page offers; pulled unbound, it refuses with "Page Input is not bound to an upstream Output" |
| Part (hidden) | `data.part` | `Data` in; `Part` (`image`, or the name of one layer); `out` | V4.00 step 11f: never placed by hand — the graph build makes one for every wire that leaves a card's **part socket** (`image only`, `mask only`, `labels only`, …), shared by every wire leaving that socket. Keeps ONE piece of the Dataset: `image` — the image with no layers or tables; a layer — that layer alone (a label raster together with its table), its raster becoming the wire's image (a mask a 0/1 image) with `bit_depth` dropped; a table-only part (points, tracks) carries no image. Nothing is copied. What bites: the part must still be on the wire — rewire the branch so the layer is gone and the tap refuses, naming what the wire does carry |
| Resample | `util.resample` | `scale_xy`, `scale_z` | pixel size scales inversely; lever |
| Stack (T→1) | `util.stack` | method `mean/median/sigma_clip/trimmed_mean/max/sum` | SNR stacking; drops `dt_s` and the per-frame clock (the fused frame is no single moment); `sum` widens `bit_depth` |
| Stitch (M→1) | `util.stitch` | layout `stage/stage+refine/grid`, blend `feather/max/mean/overwrite`, `flip_x`/`flip_y`, `refine_*`, `grid_cols` | M→1 mosaic from the file's stage log; Y/X **grow to an extent the header reports UNKNOWN** (it depends on the position log, which rides the payload); one canvas plane streamed at a time; refuses a missing/short stage log, an M axis of repeat visits, and a Dataset carrying a Label or Track table. **Point tables move with their tiles** (a PIV / DIC field and every Field card's columns): `m` → 0, `y`/`x`, the grid-cell box and `y_um`/`x_um` shift by the tile's offset, other columns stay; where tiles overlap, a row is kept only from the tile whose centre is nearest. So Stitch can sit between the Field cards and **Plot Field** to draw the field over the whole mosaic |
| **Merge** | `util.merge` | `Axis` `C/T/M/Z`; C-only: `Z grid` `union/primary`, `If unplaceable` `refuse/align_by_index`, µm `Nudge Y/X/Z`, `Time shift`, `Coverage floor`, `Flip X/Y` | Merge **two or more** Datasets (one multi-input socket — wire as many as you like) by growing ONE axis. Replaces the retired **Merge Channels**: `Axis = C` is that node's exact behaviour, generalised to chain any number of inputs — each later one is placed against the running result by absolute stage position/focus (nearest-neighbour resampled, Z-reconciled), so files that disagree on pixel size or focus range still merge. `Flip X/Y` is the camera's handedness for every input, the first one's grid included unless it is an Experiment Canvas, and it applies to a stitched mosaic as to a raw field (before 2026-10-16 a later input landed mirrored about the first's centre). `Axis = T/M/Z` is a different operation with no counterpart before this node: **literal concatenation**, no resampling at all — input 0's frames/positions/planes, then input 1's, and so on, refusing outright (naming the exact axis and values) unless every OTHER axis and physical scale (`pixel_size_um`, `z_step_um`, `bit_depth`) already match. `Axis = T` is the shape a **before/after pair** needs to become one 2-frame series for a frame-to-frame tracker (`Track Objects`' `serialtrack` method, or any node whose footprint is `WHOLE_SERIES` over `t`) — ingest each volume separately, process them however you like, then Merge them onto T immediately before tracking. **Order matters and is not otherwise visible**: input 0 is whichever Dataset you wired first, and for T/M that IS the result (frame 0 vs frame 1). The node stamps a resolved-order note on its card (`input 0: t 0 · input 1: t 1`, …) so a wrong order is something you see, not something you discover downstream. `Axis = Z` still requires a **shared `z_step_um`** — it stacks planes in wire order, it does **not** reconcile two different focus ranges the way `Axis = C` does. C is the slow, tolerant axis (a channel-plane read may touch several of a later input's tiles); T/M/Z are as cheap as a pass-through (a pure index remap — a read costs exactly what the un-merged read would) |
| **Batch** | `util.batch` | `Files` (one multi-input socket — wire as many as you like), `Align` `refuse/trim` | Stack **two or more files on the batch axis** so one drawn pipeline runs over all of them at once. This is the node behind running a folder of files through the same analysis: wire each source in, build the pipeline once, and **Unbatch** hands the results back one per file. It draws as a **gold point** rather than a card, because it is not a processing step — it is where several files start sharing one wire. You can **drag .nd2/.tif files straight from the desktop onto the point**: each becomes a source card already wired in. (Dropping files on empty canvas just makes the cards, unwired — building a batch you did not ask for would be inventing a pipeline.) Drag the circle itself to move it. **It is deliberately not `Merge` with `Axis = M`.** Merging on M makes the files *positions of one acquisition*, and from that moment nothing can tell “position 3 of file 1” from “position 3 of the run” — so a `scope = dataset` threshold computes ONE level pooled across every file, and each file is thresholded partly by the others. That is the exact trap this node exists to avoid: on the batch axis every data-derived level stops at the file boundary, so a per-file threshold really is per-file, a Z-projection folds inside one file, and **Stitch** on a batch of K mosaics gives K canvases rather than one composite of two specimens. Nothing is resampled or copied — a batched pull reads exactly the bytes K separate graphs would — so the batch costs no memory of its own. Every file must share `(m,t,z,c,y,x)`, because the batch axis is rectangular. Real files often do not — two scans of one plate came back with 748 and 754 positions — so **`Align`** decides what happens. `refuse` (the default) stops and names the axis and both counts. `trim` crops every file to the smallest common **position and time** extent and states on the card exactly how many were dropped from which file. Trimming is opt-in because it is a real loss: a per-file object count over 748 fields is not comparable with one over 754, and nothing downstream would mention it. Only position and time can be trimmed — a different stack depth, channel count or frame size is a different acquisition rather than a longer run of the same one, and is refused either way. Order is the order you wired them, and it is the order Unbatch returns them in. Segmentation, measurement and tracking now run **inside** the batch: every producer runs once per file and its table carries a `b` column plus a `file` column, so the measurement table tabs by file |
| **Unbatch** | `util.unbatch` | — (the per-file outputs appear on the card once a batch reaches it) | Split a batch back into **one output per file**, each a single-file Dataset named after its source. The card grows one output socket per member — drawn as a gold RING, the Batch point opening again — and the whole batch also passes through `out` for anything that genuinely wants all K at once (an export writing one file per member). Right-click it and choose **Fan out to N cards** to give every file its own Viewer card in one go; it skips members already wired somewhere, so it is safe to run again after adding files, and a card you deleted on purpose stays deleted. The point GROWS with its member count so the wires stay far enough apart to tell one file's from another's. Splitting is **free**: each member's chain was addressed by the batch axis all along, so a tap is a lazy pin — no copy, no recompute. The member names come from the files themselves, so rewiring the **Batch** node changes them and a tap left naming a file that is no longer there refuses rather than quietly selecting whichever file now sits at that index. **The one real restriction:** segmentation, measurement and tracking must go AFTER this node. Structure rows are addressed by `(m,t,z)` and carry no batch column, so inside a batch two files' cells would land in one table as indistinguishable rows — a measurement silently averaging two specimens, with a plausible row count and no error anywhere. Putting a structure table on a batch is refused outright and says so |
| **Select Batch Member** | `util.select_batch` | `Member` (a file name from the batch, or a 0-based index; EMPTY = keep the batch whole) | Keep **one file** of a batch. This is the tap **Unbatch**'s per-file outputs turn into behind the scenes, and it is also usable on its own — to pull a single file out of a batch for a look without splitting the rest. Lazy: no pixels are copied, but the batch axis really narrows to one and everything indexed by it follows. Empty keeps everything, so an unconfigured node is a true no-op. Naming a member that is not in the batch is **refused with the real members listed** rather than falling back to an index — a batch exists to keep files apart, so handing back the wrong file would defeat the whole point |
| **Timeseries Builder** | `util.timeseries` | `File 1`, then `File 2…` — slots that appear **one at a time as you fill them** (the Viewer's grow rule), each taking one loader or one multi-file card; `Onto axis` `T/M/C/Z`; `File order` **`time`** (default) / `sequence` / `loaded` | Build ONE series from many source **files**, laid onto one axis — Time by default — **in the order their acquisition clocks say**: every ND2 frame carries an absolute wall clock (`frame_time_jd`, with its readable twin `frame_datetime`, `YYYY-MM-DD HH:MM:SS.mmm`), so the order holds whatever order you dropped the files in and whatever their names say. Onto Time it reads **every frame's timestamp in every file**: a run the microscope wrote as a sequence of files, with neighbouring timepoints in neighbouring files, plays in true time order — the files **interleave**, each keeping its own frames in the order it holds them, and the note says `interleaved` and which file each frame came from; files that do not overlap in time simply follow one another, sorted by their first frame (as onto C, Z and M). A multi-file card carries each of its files' own clocks (`source_frame_time_jd`), so this works whether the files arrive as one card or many. **The clock is each file's own, read correctly (2026-10-13):** an ND2 stores one absolute
time (its first frame's) plus each frame's time since the start of the NIS *run* — and for a
JOBS run that writes several files, that start is shared by all of them. The `nd2` reader
library added each file's first-frame offset twice, which on the CRC_1_T1..T5 series put
some frames of a later file before frames of an earlier one, so the monolayer appeared to
grow and then **jump back**; the app now rebuilds every frame's time from the one stored
stamp, and the series plays T1 t0, T2 t0 … T5 t0, T1 t1 … in true order. All times are
shown in the microscope's **local** time, read off the file's own date. A run stopped
partway through its last timepoint leaves that frame mostly black (its unacquired positions
are zeros) — drop it with **Crop**, `What to crop` = frames, `t0-36` for 38 frames, either
after the builder or on that one file before it; the times follow either way.
**An interleaved series can still jitter in SPACE frame to frame** even though the order is
right — that is a few pixels of shift, not growth going backwards.
Each file's visit to a position lands a few micrometres from the others' (stage
repeatability between the files of a run), so neighbouring frames, which come from different
files, sit a few tens of pixels apart. Put **Registration → Stabilize** after the builder
(reference *previous*, on a structural channel). On the CRC_1 series it took the
frame-to-frame shift from a median of 22.7 px to 0.5 px. The built series carries the
per-frame clock in its new order, so a Viewer's timestamp downstream reads each frame's real acquisition time. Interleaved frames are no longer one in-file interval apart, so `dt_s` becomes the merged step when the frames are evenly spaced and is **dropped** otherwise, and the note says so; read each frame's own time from the clock. Where any file has no clock the node falls back to the counting number in the filenames (`t9` before `t10`), then to wiring order — and the card's note **says which rule was used**, lists the resolved order and each file's first timestamp. A pure index remap (nothing resampled or copied; `TILEABLE`); files may differ freely on the axis being built (5 frames then 3 → `t=8`) and must agree on every other axis and on `pixel_size_um`/`z_step_um`/`bit_depth`. Refuses an input that already carries masks, labels or measurements — put it directly after the loaders. Replaces **Chain Files** (util.chain, one multi-input socket, name order); saved graphs naming util.chain load as this node. **File → Load file sequence…** drops one pre-wired for you |
| Transfer Domain | `transform.transfer_domain` | `from_domain`, `to_domain`, `reducer`, `attr` | lattice ↔ lattice only |
| **Transfer Structure** | `transform.transfer_structure` | From `voxel/label/point/track` → To `voxel/label/point/track/frame`, `attr`, `source_layer`, `target_layer`, `via_label` (voxel↔track only), reducer `mean/sum/count/max/min/median`, `name` | The structure counterpart to Transfer Domain: moves an attribute across the **detected-structure spine** — the four-domain spine fully connected (12 ordered pairs) plus the three structure→Frame reductions, **15 pairs**. This is the surface for transfers the engine's bridges could always run but no node exposed, so a graph that segmented, detected or tracked could not move a value between those domains at all. Only what can actually run is offered, so no menu entry raises: `voxel→frame` is redirected to Transfer Domain (it is a lattice reduce, and it carries the fusion reducers this node's group vocabulary lacks) and From == To is refused. A pair whose route reads the Label **raster** needs one; the pure table joins (label↔track, label→frame) do not, so a Label table that outlived its raster still transfers |
| **Label → Points** | `transform.label_to_points` | `labels`, position `centroid/inside/weighted`, `name` (empty ⇒ `<labels>_points`), optional **`raw`** Dataset | every region → **one dot** at its centre, keeping a `label` column back to the region. `inside` snaps to the nearest region voxel so a C-shaped or annular object still gets a point *inside* it; `weighted` is the intensity-weighted centre of mass. **No lever** — 2D vs 3D is inherited from the Label instance's own provenance |
| **Grow** | `transform.grow_points` | Grow `points/surface/scale/stamp`; Overlap `union/nearest/merge`; lever. Per branch: `points`, `radius` µm (+ `radius_z`), `radius_column` — or `labels`, `distance` µm (+ `distance_z`) / `scale`, `protect`; `name` | Grows seeds into measurable objects — a Voxel label raster **and** its Label table. **`points`** (the default, and the **inverse** of Label → Points) turns every dot into a disc (2D) or ellipsoid (3D) of a physical radius, so a point cloud becomes objects. The other three grow an **existing Label segmentation from its own shape**: **`surface`** dilates outward from each region's border by a µm distance, conserving the outline (concavities, holes and elongation all survive — every object grows the *same* distance); **`scale`** resamples that outline about its centroid by a factor, so growth is *proportional* to size and the population's size ordering is preserved exactly; **`stamp`** replaces the region with an ellipsoid at its centroid, discarding the outline. Overlap decides contested voxels: `union` (fixed-size stamps, lower source id keeps the overlap), `nearest` (a tessellation capped at the growth — nearest centre under `points`/`stamp`, nearest region *surface* under `surface`/`scale`) or `merge` (touching regions fuse into ONE, so the object count drops). `protect` (label branches) keeps growth out of a neighbour's interior, so every source region survives; off, a nearer or lower-id region can consume a smaller neighbour outright. Under `points` raster ids are **`point_id + 1`** — point tables are 0-based and 0 is the raster background — and the table joins back through `point_id`; the label branches mint ids globally unique and join through **`source_id`** (necessary, not cosmetic: under the 2D lever a z-connected region spans several planes, and passing its id through would put several rows under one `id`). Under `merge` there is no such column and `n_points`/`n_regions` is reported instead. `radius_column` gives each detection its own µm size (Measure can write one); a missing value falls back to the socket and is reported. A `radius`/`distance` the pixel size rounds below one voxel is refused, as is a non-positive `scale`, a raster carrying no Label table, and an all-background raster. **Why not Voronoi Cells:** `nearest` on points is voxel-for-voxel identical to `Bound = frame` + `Max reach`, but bounded by the stamps rather than the whole frame — measured **139×** faster (2071 ms → 15 ms, 2000 points at r=5 px on 2048²), and the gap widens as detections get sparser. Growth confined to a mask or one region per arena is *not* duplicated here: that is Voronoi Cells. **Why not Morphology or Boundary Band:** grey `dilate` moves every boundary in an *image* and knows nothing about objects (neighbours merge into one blob, no table comes out); Boundary Band grows a band and then *excludes* the interior, i.e. a shell around each object — the opposite output |
| Rasterize Mesh | `transform.rasterize_mesh` | `mesh`, `smooth_um` µm, `min_voxels`, `fill_holes`, `name` | Mesh → filled Voxel Label + per-element table (concavity survives) |
| Rasterize Field | `transform.rasterize_field` | method `linear/nearest`, `source`, `prefix` | Point field → full-res Voxel layers; **no lever** (dim inherited from the field) |

### Flow (1)

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| Iterate | `flow.iterate` | segment `from`/`to`, mode `sweep/feedback`, `variables` 1–4, combine `grid/zip`, preserve `picked/first/last/best`, per-variable source `list/linear/log/around`, `metric`, `index`, search `golden/secant`, `target`, `tol` | Re-runs a stretch of the graph once per parameter value and keeps one result. Wire the series' end into `To`, point a variable at any param or dropdown inside it; the result leaves through that end node, so the sweep runs whenever you view it. See [§12c](#12c-iterating-a-parameter-sweeps-and-searches-v219-segment-rewrite-v222). |

### Abstraction (7)

`zone.repeat_in` / `zone.repeat_out` / `zone.sim_in` / `zone.sim_out` — zone boundary markers
(pass-through). `zone.frame` — inside a zone body, iteration *t* yields frame *t*.
`group.input` / `group.output` — the group interface markers. `flow.advance` — one step of an
Iterate node's feedback search, minted by the rewrite between two iterations (never placed by
hand, hidden from the palette).

### Plotting (5)

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| Plot XY | `plot.xy` | `domain` label / point / track · `table` · `x`, `y`, `group_by` columns · `kind` scatter (default) / line / line_markers · `error` none / sd / sem / ci95 with `error_style` bars / band · `per` all / frame · `style` paper / talk / poster / dark · `detail` preset / custom (width and height in mm, dpi, text, line and marker sizes, font, grid, legend) · `palette` · title, axis labels, ranges (`low, high`, either side blank) and log axes | Draws one column of a structure table against another, **one series per `group_by` value** — a `condition` stamped by Page Outputs, a dose column, a track id; `(none)` in its menu puts it back to one series. Rows with no group value form ONE series named `(missing)`, drawn last; past 12 series the legend is left off. `error` other than none averages the rows that share an x and draws the mean ± sd, sem or the 95 % confidence interval. The output is a **Picture**: ONE RGB image (channels R, G, B; 8-bit) with **no calibration** and its own Voxel domain, which the Viewer, Export Movie and LabLink quicklooks show in true colour on a fixed 0–255 window (no auto-contrast, no scale bar); the input's tables do not pass on, so nothing downstream offers them. Its pixel size is the style's (paper: 85 × 65 mm at 300 dpi). **Per frame** draws one figure per frame of the input instead — that frame's rows on axes every frame shares (the whole data's range unless a range is fixed), its time in the title, every group in the same colour in every frame — each drawn when the frame is shown: scrub it in the Viewer, animate it with Export Movie (no channel legend is stamped on a chart). **Trendline** (`fit` linear, 2026-10-13) fits each series a least-squares straight line **in the plotted axes** — log10 of an axis that is logarithmic — so with Log X and Log Y on it fits a power law y = A·x^b, the line is straight on the figure, and its equation and R² join that series' legend entry; it fits the points the series draws (the means when `error` summarises). **Pooled SD** (`error` pooled_sd, 2026-10-13) reads each row as a summary of raw measurements — a bead's pixels: Y their mean, **Pool count** (default `area`) how many, **Pool SD** (blank = `std_intensity` when the table has it) their SD — and plots, per x, the mean of every pooled measurement ± their SD: exactly what listing every pixel would give (Σnᵢmᵢ/N and [Σ(nᵢ−1)sᵢ² + Σnᵢ(mᵢ−M)²]/(N−1)), within-object spread included, where `sd` is the SD of the row means; the blank reference line is pixel-weighted too. Needs Measure's `count` and `std` stats. **Langmuir** (`fit` langmuir) fits each series the one-site binding curve y = Bmax·x / (Kd + x) by least squares **in data units** whatever the axes, on its x > 0 points, with Bmax, Kd (in x's units) and R² in the legend — for a saturating standard curve on linear axes. **Exponential** (`fit` exponential, 2026-10-15) fits each series the decay y = A·e^(−x/λ) — a gradient falling away from a source, x its distance — as a straight line to **ln y** whatever the axes, so every point weighs by its relative miss and three decades of MFI are not fitted to the brightest beads alone; A, the e-fold length λ (in x's units; negative means rising) and R² of ln y join the legend, and the curve is straight on Log Y. Only y > 0 can enter; **Fit floor** keeps rows below it out of the fit while still drawing them — set it to the measurement's noise floor (≈1 count for a background-subtracted bead MFI), because on ln y a 0.01 weighs like a real hundred-fold drop (the IL-8 T1 beads: λ 700 µm with every y > 0, 862 µm above 1). **Trendline weighting** (`fit_weight`, exponential only, 2026-10-15): `relative` (default) fits ln y as above; `absolute` fits A·e^(kx) by least squares in DATA units, started from the ln-y fit — the brightest few points decide the curve, as the eye does on a LINEAR y axis, but λ swings with them (the IL-8 beads: about 0.5–2 mm between timepoints, against 0.87–1.10 mm relative), and readings ≤ 0 enter unless Fit floor keeps them out; R² is then in data units. **Trendline span** (`fit_span`, any trendline, 2026-10-15): where each curve is DRAWN, 'low, high' in X's unit — a number, or a column whose median is the value — blank on a side for the series' own extent: `spheroid_edge_um,` carries a decay in to the spheroid's edge past the nearest bead. It extrapolates the picture and moves no fitted parameter; an end a log x axis cannot place is ignored. **x ≤ 0 rows** (`zero_x` reference_line) turns rows at x ≤ 0 — a blank, a zero dose — into each series' mean drawn as a dashed horizontal line, never fitted, on a log **or a linear** x axis (on a linear one they leave the points too; `drop` keeps them as ordinary points there); a mean at or below 0 on a log y axis cannot be drawn and the legend says so. A short log axis (under 2.5 decades, e.g. 500–5000) is labelled in plain numbers. **Colour by** (2026-10-14, `error` none only) colours every point by a numeric column on a continuous scale — `colormap` viridis / inferno / magma / plasma / cividis / turbo / coolwarm, `color_scale` linear / log — with a colour bar (title: **Colour bar label**, blank = the column and its unit); the range is **Colour range** where fixed, else **every row's** — so the frames of a per-frame figure share ONE scale and a colour is the same number in each. Values past the range, and zero or below on a log scale, take the end colour and the bar shows an arrow; a missing value is grey; series are then told apart by marker shape. **Label by** prints a column beside every point — a number rounded to **Label decimals** with its unit, or text as it is — placed after the layout clear of the other labels and points, out on a thin leader line when crowded. Both change no measurement. The colour bar's top is a tick of its own, labelled with its value — on a shared scale, the brightest point of every figure. **Per = column** (2026-10-14) draws one figure per value of **Per column** — a Table Concat's `condition`, so timepoints from different files (which no single frame axis holds) become small multiples — in the order the values first appear, titled by the value, on shared axes and ONE colour scale over every row; Export Figure's `frame` picks one. Its figure count is in the data, so the card's T is unknown until it runs. **Reference lines (x)** draws dotted vertical lines at numbers or at a column's median (a column holding one value beside every row, like a spheroid's radius, lands on it), each labelled with **Reference line labels**, its value and unit; the X axis widens to show them. Export Figure writes it. Needs matplotlib (in `requirements.txt`); without it the node refuses with the install line. Offered on Analysis pages. **Trendline = point_source** (2026-10-16) draws the model a Point-Source Fit upstream fitted, per timepoint (or the panel's own under Per = column), in the fitted concentration or back through its standard curve when Y is the signal; refused unless X is the fitted distance; the rate and R² join each legend entry, D a note. **Error = column** draws each row ± a column's half-width (a fitted rate's bootstrap interval). **Legend position** inside / right / below (custom detail) moves a long legend off the data. |
| Plot Time Series | `plot.timeseries` | `domain` label / point / track · `table` · `value`, `group_by` columns · `time` elapsed / clock / frame · `kind` line / scatter / line_markers · `error` none / sd / sem (default) / ci95 with `error_style` bars / band (default) · `per` all / frame · the style controls of Plot XY | Draws a column against the experiment's own **time axis**, one curve per `group_by` value, each frame's rows as their mean ± the chosen spread. `elapsed` reads the file's per-frame clock (`frame_time_jd`), else frame × interval (`dt_s`), else the frame number, and then the axis says *frame (no frame times in the file)*; the unit (s, min or h) is picked once from the span. `clock` puts each frame's wall-clock time on the axis (elapsed when the file has no clock); `frame` the frame index. **Per frame** draws the course up to each frame with a dashed cursor at it. A Picture like Plot XY. |
| Plot Distribution | `plot.distribution` | `domain` · `table` · `value`, `group_by` columns · `kind` histogram / kde / box / violin / ecdf · `bins` and `normalize` count / density / percent (histogram only) · the style controls | The spread of one column, one distribution per group. Histogram groups share bins over the range of every group and overlay translucently; kde is a Gaussian density (Scott's bandwidth); box and violin stand the groups side by side; ecdf is the cumulative fraction, with no bins to choose. Non-finite values are left out, and a log axis leaves out the values it cannot place. The histogram's `bins` span the X range when one is fixed (else the data's), geometrically on a log x axis. A Picture like Plot XY. |
| Plot Heatmap | `plot.heatmap` | `source` label / point / track / voxel · `table` · `row`, `column`, `value` columns and `reducer` mean / median / sum / min / max / count / std (table sources) · `frame`, `position` (voxel) · `colormap` viridis / magma / cividis / gray / coolwarm · `color_range` · the style controls | From a table: one cell per (row value, column value), the reducer of the `value` rows in it — rows `t`, columns `m`, mean `area` is the mean area per frame and position; an empty cell is blank, not zero. From a **Voxel layer** (a mask, a distance field, labels): its plane at `frame` and `position`, Z max-projected, mean-pooled to at most 512 px a side. A colour bar names the value (Legend turns it off; Grid outlines a table heatmap's cells; there is no Palette — the colour map colours it); `color_range` (`low, high`) fixes the scale so two heatmaps compare by colour. Past 40 rows or columns every k-th tick is labelled, always with the real value. A Picture like Plot XY. |
| **Plot Field** | `plot.field` | `table` (field; blank = the only one) · `value` column (blank = the most derived: von_mises → strain_eq → jacobian → curl → disp_mag_um) · `channel` (the grey background's) · `color_range` · `opacity` · `arrows` + `arrow_every` · `contours` · `scale_bar_um` (0 = a round fifth of the field) · `colormap` auto / turbo / viridis / magma / inferno / cividis / coolwarm · `color_scale` linear / log · `color_label` · `marks` + `mark_label` + `mark_decimals` · the style controls | A measured field drawn on its image as a figure (2026-10-09): the image plane in grey, the column as a colour map with a colour bar naming it and its unit, arrows (auto length — the 95th-percentile vector one node spacing), iso-contours, a µm scale bar. Rasterised by `nodegraph.fieldmap`, the Viewer's own Field-overlay code, so the figure and the screen agree. **The Viewer's playback strip picks the position, frame and plane**: the picture has the input's M, T and Z, one view each, drawn the first time it is shown. The node has no Frame, Position or Plane control of its own. Blank `color_range` = the column's 1st–99th percentile over the WHOLE table, so every view shares one scale. Arrows are thinned on a spatial grid (`arrows every` N = one per N × N nodes), at most 2500 a view, each as long as the gap between drawn arrows, so a stitched mosaic (Stitch before Plot Field) stays readable. Export Figure writes one view as PNG / SVG / PDF (its own Position / Frame / Plane pick which); Export Movie sweeps time or planes (Z projection `mid` only, since a figure's planes are separate pictures). The scale bar reads the input's pixel size (a picture itself carries no calibration). **Marks, log scale, colour-bar label** (2026-10-15): `marks` names a Point table on the same wire whose rows of the viewed frame are drawn as white rings — the measured objects a Gradient Map was made from (`<name>_objects`) — each labelled with `mark_label` rounded to `mark_decimals`, placed clear of each other as Plot XY's Label by; `color_scale = log` spaces colours and contour levels by ratio (a blank low limit is then the 1st percentile of the POSITIVE values); `color_label` titles the bar (blank: the column and its unit), and the bar grows an arrow at an end the table's values pass — an extrapolated core brighter than the scale says so. Frame titles take an input's `frame_names` (Gradient Map's timepoint labels) over its clock |

### Tables (3)

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| Table Concat | `table.concat` | `data` (several inputs, in wiring order) · `domain` label / point · `table` · `names` · `name` (default `combined`) | Stacks the same-kind tables of every input into ONE table under `name`: the union of their columns (a column an input lacks is blank — NaN for numbers, empty text), ids kept unique (input 0's unchanged, each later input's shifted past every id before it — 0-based Point ids too), and provenance columns: **`condition`** — the input's own `condition` (a Page Output stamps it), else its entry in `names`, else `input_K`; **`input`** — its wiring position; **`group`**, **`position_name`**, **`file`** — from that input's OWN per-position metadata, when any input carries it (a batch is named per member by the spreadsheet instead); a row that already carries them — a table concatenated before — keeps its own. When every input has a per-frame clock, **`time_s`** (seconds since that input's first frame) and **`time_jd`** (its wall-clock time) give each row its own time, which Plot Time Series reads. When **every** condition is a number (`names` = `5000,2500,1000,500,0`) the table also gets **`condition_value`**, the same labels as numbers, so Plot XY can put the condition on an axis — a standard curve (2026-10-13); one text label anywhere and it is not written. Input 0's Dataset is passed on with the table added and its scalar `condition` cleared (the table holds several); the Viewer does not draw the combined table over input 0's image unless the Points picker names it. Refuses 2D beside 3D tables, a batch beside other inputs, and a name that is a Voxel layer on the wire. Offered on Processing and Analysis pages |
| Table Join | `table.join` | `data` · `other` (unwired = the `data` wire) · `domain` / `other_domain` label / point / track · `table` / `other_table` · `on` id_m_t / id / m_t / track / label · `how` left / inner · `prefix` (default `other_`) · `name` (default `joined`) | Adds the other table's columns to the left table row by row: `id_m_t` matches the same object in the same position and frame (two measurements of one segmentation), `id` globally unique ids, `m_t` a per-frame table onto every object of its frame, `track` `track_id` and `t` (an untracked 0 never matches), `label` the left's `label_id` against the other's `id` in the same position and frame — a **pixel table** (Measure, Members = pixel) onto its regions' Label table, so each pixel carries its object's area, shape and mean (2026-11-02); `b` joins the key on a batch. The other table may hold each key once — a repeated key is refused as ambiguous. `left` keeps every row (blank where unmatched), `inner` only the matched. The other's columns arrive as `prefix` + name, never its key or coordinates; a clash with the left's names is refused, and so is a Name that is the other table on the same wire. The joined columns are offered by every column menu downstream |
| Table Aggregate | `table.aggregate` | `domain` label / point / track · `table` · `group_by` (comma list, default `t`) · `value` (default `area`) · `reducers` mean / median / sum / min / max / count / std / sem (default mean, sem, count) · `name` (default `summary`) | One row per distinct `group_by` combination — `t` per frame, `condition,t` per condition and frame, blank one row — with `n` (its rows) and `<value>_<reducer>` per reducer: std is the sample standard deviation (n − 1) and sem std/√n, both NaN under two rows; count counts finite values. The result is a **Label** table, which every plot and export reads, keeping `id, m, t, c, z, y, x`: a coordinate in Group by carries the key, any other is 0; a text key (a concat's `condition`) stays text; a missing key value is a group of its own, last. A row not grouped by `m` carries the `file` / `group` all its rows share, else blank — never position 0's. Values are reduced over their finite entries (an inf is left out). Its Name may not be the table it reads |
| Unique Objects | `table.unique_objects` | `domain` label / point · `table` · `x`, `y` (default `stage_x_um`, `stage_y_um` — Measure writes them) · `tolerance` µm (default 3) · `order_by` (default `t,m`) · `keep_first` (default 0 = all) · `name` (default `unique`) | One physical object seen from **overlapping positions**, or again in later frames: rows whose X/Y agree within the tolerance (single linkage — a chain of near rows is one object; rows of different batch members never link) get one `object_uid` (1…K by first sighting) and a 0-based `sighting` in Order-by order — frame, then position, the order a multipoint time-lapse images them; rows of one object in ONE frame (a split detection) share a sighting. `sightings` is each object's total, counted before **Keep first N** drops the later sightings. The result is a NEW table of the same kind — the input table keeps every row, so its raster and overlays still match. A row with no finite position is an object of its own. Choose the tolerance from the data: above how far one object's centroid moves between fields (an edge-clipped object moves most), below the closest two distinct objects come (the IL-8 beads: 5 µm — two distinct beads in one frame are ≥ 9 µm apart, and 6 µm already chains two beads into one). Refuses a missing X/Y column, and a Name equal to the table it reads |
| Curate Objects | `table.curate_objects` | `domain` label / point · `table` · `id_column` (blank = `object_uid`) · `drop` (comma ids, `a-b` ranges) · `merge` (`from>to` pairs) · `name` (blank = rewrite the table it reads) | Applies a review to a table of objects **by id**: Drop removes every row of the listed ids, Merge gives the rows of `from` the id `to` (chains resolve; a cycle, an id sent two ways, or a merge into a dropped id is refused), and each kept row keeps its old id in `<id column>_before`. Drop is matched against the ids BEFORE any merge, because a review names the ids it saw. Listed ids the table lacks are skipped and counted in the progress line (a subset of passes need not hold every reviewed object). What bites: the lists are only as good as the numbering they were written against — change anything upstream that renumbers `object_uid` (Unique Objects' tolerance, its inputs, the pass set) and the same ids name different objects, silently; review again. Blank Name writes back over the table it reads, allowed only for a table a table node wrote (Table Concat's, Unique Objects'), never a measured table whose raster still indexes the dropped rows. The IL-8 Run 4 graph uses one after each Table Concat for its bead QC (2026-10-30): the dropped beads, and tracks Unique Objects split when a field jumped more than its 10 µm tolerance between passes |
| Register Positions | `table.register_positions` | `data` · `reference` (required) · `domain` label / point · `table` / `ref_table` · `x`, `y`, `z` (default `stage_x_um`, `stage_y_um`, `stage_z_um`; blank Z = XY only) · `model` rigid (default) / shift · `search` µm (default 500) · `tolerance` µm (default 25) · `name` (blank = in place) | A later run of the **same plate**, put back on the stage between runs, brought into the reference run's stage frame by the objects both contain (2026-10-15: the IL-8 beads' fourth and fifth passes, re-imaged after the plate was turned ~0.1–0.3° and moved ~80 µm). The coarse shift is **voted**: every row-to-reference vector no longer than Search votes, and the shift most vectors agree on within Tolerance wins — so a move larger than the objects' spacing still pairs them, and objects only one table holds cannot outvote the shared ones. Pairs are mutual nearest neighbours within Tolerance; **rigid** fits a turn + shift to them (least squares, never a mirror; 2+ pairs), **shift** the median shift (1+ pair); Z moves by the pairs' median Z difference. **Every** row moves — an object the reference never saw lands where the transform puts it. X / Y / Z are replaced (so downstream distance maths reads the reference frame) and `reg_dx_um` / `reg_dy_um` / `reg_dz_um` (what was added), `reg_residual_um` (distance to its twin after the fit; blank unpaired) and `reg_rotation_deg` are added. One transform for the whole table. Expect a residual of the stage's re-mount repeatability (≈15 µm here, ≈5 µm within one session); Tolerance must exceed it and stay under the objects' spacing. **Landmarks** (2026-10-16): when this run imaged NEW objects (a session that re-picked its beads), wire a table of objects seen in BOTH sessions into `landmarks` — the beads in the gel of each session's whole-well scan (max over Z → Stitch → smooth 2 µm → threshold → Measure) — and the transform is fitted on them against the Reference table, then applied to this table; Z is then best left blank (that scan's focus log may not be absolute) and `reg_residual_um` is NaN (no row was a fitted twin). Validated on the IL-8 well: session 2's landmark move came out (−57, +43) µm against (−57, +46) from shared beads; session 3, 1.9 mm away, (−1,392, +1,297) µm from 9 landmark pairs. Refuses an unwired Reference, a Search shorter than the move, too few pairs, and missing position columns |
| Standard Curve | `table.standard_curve` | `data` · `standards` (Curve = fit) · `domain` label / point / track · `table` · `signal` (required) · `name` (default `concentration`) · `curve` fit / typed · `model` langmuir / linear · fit: `std_domain`, `std_table`, `std_x` (blank = Table Concat's `condition_value`), `std_y` (blank = the signal's name), `std_weight`, `std_where` (`column=value`, comma-separated) · typed: `bmax` + `kd` or `slope` + `intercept`, `lod_signal` · `uncertainty` none / monte_carlo (fit only: `mc_runs` default 2000, `x_rel_sd`) | A measured signal turned into a concentration (2026-10-15): two columns added to the table IN PLACE — `name` and `<name>_flag` (`in range`, `below range` / `above range` = extrapolated past the lowest / highest standard, `below LOD`, `above Bmax` with NaN, `no signal`). **fit** reads the standards' table — one row per standard bead, its known concentration and signal — keeps the rows matching every `std_where` clause (`sighting=0`: first imagings, before photobleaching lowers them), and makes one point per concentration > 0, the mean weighted by `std_weight` (a pixel count makes it the mean of every pooled pixel, which is what the IL-8 report fitted: wired to the Config 1 page of `graphs/IL8_standard_curves`, it gives Bmax 5,187, Kd 5,158 pg/mL, R² 0.995 — the report's numbers — from the raw ND2s). **langmuir** Bmax·c/(Kd + c) through those points (Plot XY's Langmuir); **linear** a + b·c through them and the blank. The blank rows (concentration ≤ 0) set the detection limit, mean + 3 SD of their signal (the IL-8 blank: 14.9 counts). The curve, its points, range and LOD are recorded under `standard_curve` in the metadata. Most capture beads read far below the lowest standard and are extrapolated toward the origin — the flag says which. **monte_carlo** (2026-10-29) also writes `<name>_sd`: each row's concentration SD from `mc_runs` refits with every standard's mean perturbed by its beads' (weighted) SD and its concentration by `x_rel_sd` — McGhee et al. 2022's Appendix B.1 calibration uncertainty, per row. It is half the refits' 16–84 % range (the SD for a normal spread; a plain SD is ruled by the near-infinite inversions a refit with Bmax just above a signal gives — 10⁴–10⁶ pg/mL on Run 4's Config 2), grows toward the curve's top, and is NaN where under half the refits can invert the signal (Run 4: Config 1 10–17 %, Config 2 38–61 % mid-curve); Point-Source Fit's Monte Carlo reads it as Value SD. A Name the table already has is refused |
| Point-Source Fit (Crank) | `table.point_source_fit` | `data` · `domain` label / point / track · `table` · `distance` (µm, default `distance_um`) · `value` (pg/mL, required) · `group` (blank = `t`) · `time` (blank = Table Concat's `time_jd`) + `time_kind` clock / hours / seconds + `start_h` · `rate` constant / piecewise · `diffusivity` fixed (`D`, default 20 µm²/s) / fit · `boundary` infinite / half_space · `background` none / uniform · `weight` relative / sqrt / absolute · `fit_floor` · `fit_span` · `uncertainty` bootstrap (`bootstrap`, default 200) / monte_carlo (`mc_runs` 10⁵, `D_sd` 10 µm²/s, `t_sd` 600 s, `r_sd` 50 µm, `value_sd` column or `value_rel_sd` 0.117) · `name` (default `crank`) | Crank's continuous point source fitted to concentrations measured round a secreting source (2026-10-16): **C = q/(4πDr)·erfc(r/2√(Dt))**, McGhee et al. 2022's Eq. 2. A time is each row's own clock less the earliest row's, plus `start_h` (the IL-8 beads: T1 15 h after seeding). **constant** fits one rate per timepoint, that timepoint alone (the average release rate since the start, as the paper reports it); **piecewise** fits one rate per interval between timepoints, every timepoint together by superposition of the same kernel. With few beads per time, or the same beads re-imaged, the intervals trade off and swing. **fit** profiles one D shared by every timepoint (0.5–500 µm²/s); **half_space** puts the source on an impermeable floor, doubling every concentration and halving the rates. **uniform** background adds one level per timepoint: the far field of a FINITE well, whose walls return what Eq. 2's unbounded medium lets escape, so the profile levels off instead of falling to 0 (the IL-8 beads' late timepoints read evenly far out; `background_pg_ml` in the rates table). **relative** fits ln C (rows ≤ 0 out), **sqrt** fits √C (between the two: dim beads count, but a few near-zero readings cannot pin the tail), **absolute** pg/mL. Profiling D on a few beads per timepoint can land far from any physical value (the IL-8 near-floor beads with a background: 5.9 µm²/s); fix it at a measured one then. Adds `name` (the model at every row) to the table and a Label table `<name>_rates`: `t_h`, `q_fg_s` with its bootstrap 95 % interval (`q_lo_fg_s` / `q_hi_fg_s`, half-width `q_ci_fg_s`; rows resampled within each timepoint at the fitted D), `q_pg_h`, `released_pg` (with `released_ci_pg`), `cumulative_pg`, `D_um2_s`, `r2`, `n`. The fit is recorded under `point_source_fit`, with the standard curve that made `value`, for **Plot XY**'s `point_source` trendline (drawn in MFI too when Y is the curve's signal) and **Gradient Map**'s point-source trend. **fit_span** (2026-10-29) `low, high` — numbers or a column's median, read like Plot XY's Trendline span — leaves rows outside unfitted (they still get the model): the paper's Eq. 2 holds beyond one spheroid diameter, `spheroid_diameter_um,`. **monte_carlo** is the paper's Appendix B.3: `mc_runs` least-squares refits per timepoint with every value, distance and time perturbed (by `value_sd` or `value_rel_sd`·value, `r_sd`, `t_sd`) and one D per run of mean D and SD `D_sd` — lognormal, where the paper writes normal: a normal 20 ± 10 µm²/s puts 2 % of runs at D ≤ 0 and some just above, where no rate can reach the beads in time and one run sets the mean (10¹²⁰ fg/s on Run 4). Each timepoint runs on its own stream, seeded by its label. The reported rate and level are the runs' MEAN ± 1 SD (`q_lo`/`q_hi` = mean ∓ SD, `q_ci_fg_s` = SD, plus `q_sd_fg_s` and `background_sd_pg_ml`; the plain fit stays in the record as `q_nominal_fg_s`). It needs Weighting = absolute and Rate = constant, the paper's fit. Far from the source q scales almost directly with D, so D's ± 10 is most of the SD. Prefer the paper's one `value_rel_sd` (the median of Standard Curve's `<name>_sd` / value, say) to the per-row `value_sd` column on a Langmuir curve: near its top a few rows' SDs run to 10⁴–10⁵ pg/mL and take over the least squares in some runs (Run 4's C6 T46: 1.7 ± 4.3 fg/s per-row, 0.03 ± 0.11 with one 43 %) |

Text columns (a `condition`) are text in every table: a plot refuses one as X, Y or Value and
takes it as Group by; CSV export writes it as it is.

### Math & units (3) — V4.00 step 12

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| **Mask Math** | `math.mask` | `a` (Voxel layer; **empty = the whole frame**) · `b` (Voxel layer on `Other` if wired, else `data`; empty = the only other raster) · op `subtract/union/intersect/xor/invert` · `name` (default `mask_math`) | Set algebra on masks; `subtract` with A empty is the **background**. B broadcasts over m/t/z/c where it is size 1; y/x must match. Any raster is a mask (nonzero = inside). Writes a uint8 mask recorded dimensionless; image untouched |
| **Image Math** | `math.image` | `Other` (optional second image) · `value` (the constant when `Other` is unwired) · op `add/subtract/multiply/divide/min/max/difference/mean` | Pixel arithmetic, lazy per plane, float. `Other` may be a projection / one timepoint / one channel of the same field (broadcasts), never a different field or a differently cropped branch (refused). `add` widens `bit_depth` by one bit, `multiply`/`divide` drop it, the rest keep it; ÷0 is NaN |
| **Math** | `math.values` | `On` lever (global / label / point / track / voxel / plane / frame / timepoint / multipoint / channel) · `a` · `table` (structure domains, when ambiguous) · `b` (same domain on `Other` or `data`, or a Global scalar) · `value` + `value_unit` (the constant) · `a_unit` (override / unknown) · op `add/subtract/multiply/divide/power/min/max/abs/sqrt/log10/to_physical/to_pixels` · `name` | Arithmetic **with units** (`nodegraph.units`): like units for sums and extremes (B converted into A's unit by the calibration; different dimensions refused), composed for products and ratios, `to_physical`/`to_pixels` by pixel size / Z step / frame interval (refused by name without them). Result is a column beside A, or a layer/scalar, auto-named (`total_intensity_per_area`, `area_physical`) and **recorded with its unit**; the next card's picker offers it. Reduce → Scalar records its scalar's unit too |

### Field mechanics (5) — 2026-10-09

All five read a **field layer** — the Point table a DIC / PIV / DVC node, a staged card, Track
Field or Load Analysis wrote — and **add columns to that same table**, so one table carries
displacement → gradient → strain → stress and the Viewer can colour the image by any of them.
2-D vs 3-D is **inherited** from the table's `z_kind` (per plane, or per volume), never a lever.
Columns record their units (dimensionless, 1/s, deg, Pa). `bundle:mechanics` drops Field
Gradient → Strain → Stress already wired.

| Node | `op_key` | Key controls | Notes |
|---|---|---|---|
| **Field Gradient** | `field.gradient` | `source` (field layer; blank = the only one) · method `auto/lattice/local_fit` · `radius` µm (0 = auto, local fit) · `neighbors` (0 = auto) · `smooth` (node spacings, lattice) · field `auto/displacement/velocity` · positions `auto/reference/current` | Writes `grad_<i><j> = ∂u_i/∂X_j` (4 columns in 2-D, 9 in 3-D) and `grad_valid`. **The hinge:** every later Field card reads these columns, so the differentiation is chosen once, here. `lattice` takes central differences on a regular grid (one-sided beside holes and at edges — a node whose two neighbours along an axis are both missing gets no gradient); `local_fit` fits a plane over `radius` for any layout (refined DIC meshes, tracks), smoothing over that radius. On tracks (`track_id` present) the fit runs where each particle WAS (`x − u`); getting that backwards turns Green-Lagrange into Almansi. A velocity gives the velocity gradient (1/s) |
| **Strain** | `field.strain` | measure `infinitesimal/green_lagrange/euler_almansi/hencky` | `strain_<i><j>` (symmetric, tensor shear), `strain_p1..` (largest first), `strain_angle_deg` (2-D, counter-clockwise on screen from +x), `strain_eq` (von Mises; 2-D takes e_zz from incompressibility, the commercial-DIC convention), `strain_max_shear`, `strain_vol` (trace). `infinitesimal` reads a rigid rotation as strain (10° → 1.5 %); the three finite measures do not. On a velocity field these are strain RATES (1/s) and the finite measures are refused |
| **Rotation & Curl** | `field.rotation` | — | 2-D `curl` (= 2 × the small rotation, positive counter-clockwise on screen) and `rotation_deg` (the exact finite rotation of F = RU). 3-D `curl_z/y/x`, `curl_mag`, `curl_view` (the on-screen in-plane part, 2-D sign) and the unsigned `rotation_deg`. On a velocity field the curl is the vorticity (1/s) |
| **Volume Change** | `field.volume_change` | — | `jacobian` = det F — an AREA ratio in 2-D (the out-of-plane stretch is not measured), a VOLUME ratio in 3-D; `dilatation` = J − 1; `divergence` = tr(grad). A velocity field gets only `divergence` (1/s) |
| **Stress** | `field.stress` | law `linear_elastic/saint_venant_kirchhoff/neo_hookean/newtonian_fluid` · `youngs_modulus` Pa · `poisson_ratio` · 2-D `plane` `strain/stress` · `viscosity` Pa·s (fluid) | Cauchy `stress_<i><j>` (2-D: zz, yy, yx, xy, xx), `stress_p1..p3`, `pressure` (compression positive), `von_mises`, `max_shear` (Tresca), `strain_energy` — in the unit of E. The three elastic laws agree below ~1 % strain; neo-Hookean is the large-strain law for soft gels. **2-D needs an out-of-plane assumption**: plane strain for a slice through a thick gel, plane stress for a thin sheet — it changes every value. ν = 0.5 is refused. A Newtonian fluid needs a velocity field and reports the deviatoric stress only (its pressure is not set by the flow). The default E is a placeholder |

### 15.1 Particle detection on a noisy stack

If Particle Detection returns thousands of hits, it is finding **shot noise**, not particles.
On a real 51-plane 10x/0.45 bead stack (0.86 µm pixels, a 15 µm z-step) whose **11**
particles are verifiable by eye, the node's automatic settings return **73 403** detections —
which the overlay then draws as a solid wash. Two controls, and you generally need both:

1. **`threshold`** — set it explicitly rather than leaving it at 0. `0` means auto-Otsu, and
   Otsu assumes foreground and background are comparable fractions of the image, which a
   sparse particle field is not: on that stack it put the cut at the 98.9th percentile and
   admitted **1.2 % of every voxel** as foreground. Scattered over the volume that is 2.3
   million voxels in 296 195 blobs, and 4 306 of them reach 50 voxels *by coincidence alone*
   — chance clusters that no later size or intensity filter can tell from real particles.
2. **`min_size`** (voxels — area in 2D, volume in 3D) — a noise spike is one voxel and a
   particle is many. Default 4. Lower it toward 1 only if genuinely small spots are missed.

Measured on that file, so you can calibrate: `min_size` 1 → 4 gives 41 212; 20 gives 14 960;
**`threshold` 0.25 with `min_size` 20 gives 136**. Neither control alone is enough — the
threshold is the one that matters most.

Two structural limits worth knowing, because no setting works around them:

* **`min_distance` sets two things at once** — the size of feature the filter looks for *and*
  the suppression radius — so you cannot widen the filter without also merging neighbours.
  Its automatic value is the diffraction limit, which on a low-magnification stack is
  *smaller than one pixel*; the filter is then tuned to roughly single-pixel features, which
  is precisely why it responds to shot noise.
* **On the 3D lever the filter is isotropic in array indices, not in microns.** With a 15 µm
  z-step against 0.86 µm pixels, the axial filter is ~17x wider physically than the lateral
  one, and the suppression radius likewise treats one plane apart as "adjacent" when it is
  15 µm. On a strongly anisotropic stack, prefer the **2D** lever and treat the planes
  independently.

Finally, a **3-D** run reports particles at the depth they sit at, so the Points overlay
draws them on every plane (dimmed off-plane) and the status line always names the tally —
see [§7 Which Z a point belongs to](#which-z-a-point-belongs-to). A 2-D run reports each
particle once per plane it appears on, which is why the same stack gives more rows in 2-D
than in 3-D.

### 15.2 Position groups and the `.groups.json` sidecar

A multipoint acquisition often holds several **specimens**, not one flat list of fields.
NIS writes the point list flat, so nothing in the file says where one sample ends and the
next begins — it has to be recovered from where the stage went.

**Grouping is opt-in.** A source card loads with **Grouping = off** and one `image`
output, exactly as it always did — nothing about the card's shape depends on what the
stage log happens to contain. Set **Grouping = auto** in the Inspector when you want to
work one specimen at a time.

**With it on**, the app clusters the field centres: any two fields more than one field
width apart start different groups. That threshold is not tuned, it is what a mosaic means
— tiles have to overlap (or at worst touch) to be stitchable, so neighbouring tiles are
always closer than one field.

**The card then grows one output per specimen**, beside its full-file `image` output — the
same thing it already does per channel. A 54-position file of six mosaics gains six extra
sockets reading `G1 · 9 pos, 3x3` … `G6 · 9 pos, 3x3`, so six pipelines come off one card
with nothing else to configure:

```
Channel640_Seq0001.nd2
  ● All positions ────► (the whole 54)
  ● G1 · 9 pos, 3x3 ──► Stitch ──► Segment ──► Measure
  ● G2 · 9 pos, 3x3 ──► Stitch ──► …
  ● …
```

Wiring from a group socket **is** a Select Group node — one is inserted for you when the
graph runs, carrying that group's key. So there is nothing extra to learn, nothing to keep
in sync, and several branches off the same group share one tap (and therefore one cached
result) rather than each recomputing the subset. Switching the lever back to `off` with
group outputs already wired breaks those wires, so the card asks first. On a file that
turns out to hold one group, `auto` adds no sockets at all.

Turning the lever on buys two more things, both annotations rather than changes to the
graph: the **M strip** in the Viewer bands itself by specimen, so scrubbing tells you which
one you are in and hovering a box names it; and measurement tables carry a **`group`**
column beside `m`, so a table taken over all 54 positions still says which sample each row
came from — the join you need to compare specimens in a spreadsheet.

**Nothing group-shaped happens while the lever is off** — no sidecar is read, no clustering
is done, and no per-position group list is put on the data. That is deliberate: opening a
file should cost the same whatever its stage log contains. A `util.select_group` you place
by hand still works on an ungrouped card, because the node falls back to detecting from the
geometry itself when the source did not stamp a list.

**To see what the detector found without turning the lever on,** put a **Select Group**
node on the source and type `?` into its `Group` field — any name that does not exist —
and the refusal lists every group with its size and grid shape:

> `util.select_group: `group` = '?' matches no position group. This Dataset has 6:`
> `G1 — 9 positions, 3×3 serpentine; G2 — 9 positions, 3×3 serpentine; …`

**When it is wrong.** Detection infers intent from geometry and there are real layouts it
cannot get right: two specimens mounted a field apart, one mosaic acquired in two passes, a
control site that belongs with the treatment it pairs with. Write a sidecar next to the
file — `Channel640_Seq0001.nd2.groups.json` — and it **wins over detection** from the next
open onwards:

```json
{
  "version": 1,
  "groups": [
    { "key": "treated", "members": [0, 1, 2, 3, 4, 5, 6, 7, 8] },
    { "key": "control", "members": [9, 10, 11, 12, 13, 14, 15, 16, 17] }
  ]
}
```

`key` is what you then type into **Select Group**, and it is what **Export TIFF** names the
file after (`out_treated.ome.tif`), so renaming a group here renames it everywhere.

Two rules worth knowing:

* the members must be an exact **partition** of the positions — every position in one
  group, none in two. A sidecar that is not is rejected **whole**, with the reason, and
  detection runs instead. Half-applying it would put some positions in the wrong specimen
  and leave others unassigned, which reads downstream as a result rather than a fault;
* **nothing writes the sidecar for you.** Detection is re-run on every open instead, so a
  file with no sidecar is one nobody has had an opinion about yet — and an improvement to
  the detector reaches it, rather than being frozen out by a guess written the first time
  the file was opened.

If the file's own point names are informative they are carried too (`position_name`), and
they act as a second witness: NIS restarts its `#1`, `#2`, … counter at each point group,
so on a correctly grouped file the names restart exactly where the geometry says they
should. When the two **disagree**, the card says so rather than picking a winner.

---

## 16. Worked workflows

### A. Segment and measure (the bread and butter)

```
io.load ─ch0→ enhance.tophat ─→ enhance.gaussian
        ─→ analysis.segment(method=watershed) ─→ analysis.measure
                                                  ↑ raw (optional)
```

* Top-hat flattens the background; Gaussian smooths at a µm scale.
* **One Segmentation node does the whole job**: it cuts its own foreground (Otsu by
  default) and splits touching objects, emitting the label raster *and* the region table.
  Swap `method` to `stardist` or `cellsam` and nothing downstream changes — that is the
  point of the single node. Point its `mask` socket at an existing mask layer instead
  (from Threshold / ROI Mask / Histogram Threshold) when you have already made one.
* **Wire the raw source into Measure's optional `raw` input.** Then segmentation happens on
  the enhanced chain you tuned, but the reported intensities come from the pixels the camera
  actually recorded. The mask, labels and thresholds always stay on the main input.
* Geometry must match: a cropped/resampled/z-projected `raw` is refused with both shapes
  named, because reading them voxel-for-voxel would report a neighbour's intensity.
* Pull Measure → Spreadsheet → `Ctrl+E`.

### B. Detect and track puncta

```
io.load ─ch0→ enhance.dog ─→ detect.spots ─→ track.link (point, max_distance µm)
```

Turn on the **Tracks** overlay and play T: each track draws its whole trail with the current
timepoint's vertex enlarged. For heavy-duty tracking swap in `track.objects` and choose a
linker; it also writes `track_id` back onto the member layer, which is what makes the result
usable downstream (nothing consumes the Track domain directly).

### C. Drift, then analyse

```
io.load ─→ registration.stabilize (ref_channel=0, model=translation) ─→ …
```

Register **once** on one reference channel and apply the same transform to every channel and
z — that is what preserves colocalisation. `align.drift` is the lighter phase-correlation
variant; both store the per-frame shift as Frame attributes you can inspect.

**A z-stack, registered on one plane of your choosing** (2026-10-07) — the estimate and the
apply as separate nodes:

```
io.load ─┬→ util.select_plane (Plane: pick it on the Viewer) ─→ registration.stabilize (2D) ─┐
         │                                                                drift_y / drift_x   │
         └────────────────────────────────────────────────────────→ align.shift ◄─ Shifts ────┘
```

Select Plane hands Registration the one plane with the clearest, most stable structure (auto is
the middle plane), Registration estimates the per-frame shift on it, and Shift applies that shift
— the same for every plane, channel and position — to the full stack on its main input, reading
the `drift_*` layers off its `Shifts` input. The `?` window of Shift runs exactly this chain on a
synthetic bead stack and shows the applied shift against the true drift. A **Split Z** card does
the same fan-out on the canvas: wire `z6` to Registration and `out` to Shift — or
tick the planes' checkboxes on the card and press **Group selected** (or **Group every N** in
the Properties panel) and the card offers one output per group beside the planes left alone.
The same checkboxes are on Split Positions, Split Channels and **Split T**, whose Group every
10 is how a long time series is split into windows.

### D. Strain fields (DVC / DIC)

```
io.load ─→ analysis.dvc_field (previous_frame) ─→ analysis.accumulate_field
                                              └─→ transform.rasterize_field
```

* `dvc_field` returns a **Point** field at subset centres with displacement in µm plus
  strain. It is **3D only** — it runs the official pyALDVC solver, which needs a real
  volume (≥ 16 voxels on every axis). For a 2D series use `analysis.dic_correlate`
  (pyALDIC), which emits the same Point schema and feeds the same two downstream nodes.
* `accumulate_field` composes `previous_frame` increments into a **cumulative Lagrangian**
  series. It does not ask you to restate the reference mode — it **inherits** it from the
  upstream node's stamped provenance, and refuses a `fixed_frame` field (already cumulative)
  or a non-DVC input.
* `rasterize_field` interpolates the point field up to full-resolution Voxel layers for
  display. It has no 2D/3D lever: it reads the field's own dimensionality, so a 2D per-plane
  field on a `z > 1` image is never misread as a 3D grid.
* For 2D image pairs use `analysis.dic_correlate` instead (it can also take an ROI mask from
  `analysis.roi_mask`). Note the first al-dic call JIT-compiles numba (~5–6 s, once per
  process); every later solve in the session is fast.

  Four things worth knowing before you tune it:
  * **Subset size is the consequential knob, and it is nearly free.** Bigger subsets average
    deformation over more area — measured on synthetic fields, going 16 → 48 px cuts noise
    error 3.4× (0.100 → 0.029 px) and costs 5.3× in spatial resolution (0.097 → 0.516 px on a
    64 px-wavelength field). Wall-clock barely moves. **Grid step** is what costs time: it
    alone sets how many points you get.
  * **Solver `local` is ~2–4× faster and, on smooth fields, just as accurate** — the global
    ADMM step earns its cost when you need kinematic compatibility across a noisy or
    discontinuous field, not on gentle motion. The ADMM-only controls (μ, ADMM iterations,
    displacement smoothing) hide themselves in this mode.
  * **Displacement smoothing is inert below ~1e-3.** The default 5e-4 is indistinguishable
    from 0; 5e-3 cuts noise error 3× but flattens a real 2% strain field 50× worse. Move it
    in decades, and only for visibly speckled fields.
  * **An ROI mask now also shrinks the work**, tightening the correlation grid to the mask's
    bounding box. Points the solver cannot resolve are dropped rather than written as NaN
    rows — the count lands in the `dic_unsolved_points` metadata key.

  `python scripts/dic_synthetic_bench.py` re-runs the ground-truth accuracy suite (pyALDIC's
  own synthetic cases plus sub-pixel/noise/resolution probes) against the live code.

### D2. Flow fields on fluorescence time-lapse (PIV)

The flow sibling of D: `analysis.piv` cross-correlates independent windows per frame pair —
microfluidics, cytoplasmic streaming, collective migration, TFM bead fields. On fluorescence
the preprocessing chain matters as much as the correlation, because fluorescence signal is
~1000× weaker than scattering-mode PIV imagery and everything static (autofluorescence,
debris, uneven illumination) correlates *against* you at zero displacement:

```
io.load ─ch0→ enhance.subtract_background ─→ enhance.clahe ─→ analysis.piv (previous_frame,
              (temporal estimator)                             velocity on) ─→ transform.rasterize_field
```

* **Subtract the static background first.** Anything that does not move pulls every vector
  toward zero. A temporal estimator in `enhance.subtract_background` removes exactly the
  static part while the moving tracers survive; `enhance.temporal_gain` handles bleaching
  decay if intensities fade over the series (a slow global fade otherwise weakens
  correlation between the two frames of a pair — or just use `correlation = linear`, whose
  per-window normalization is insensitive to it).
* **CLAHE evens out local contrast** so dim tracers in dark corners contribute windows as
  usable as the bright centre's. PIVlab ships it default-on for the same reason.
* **`velocity` on** emits `vy`/`vx`/`speed` in µm/s from the file's own `dt_s` (ND2
  timestamps carry it); the node refuses rather than divide by a placeholder if the file
  has no timing — set `frame_interval` manually then.
* **Sparse tracers? Switch `reference_mode` to `ensemble`.** It averages the correlation
  planes of every pair before peak-finding and emits ONE time-averaged field at t=0 —
  measured on the bench: at ~3 particles per window, single pairs are broken (2.8 px RMSE)
  where the 12-pair ensemble reads 0.65 px. The trade: the flow must be statistically
  steady over the series (or use a fixed external reference for a static deformation
  measured many times, e.g. TFM).
* **What bites:** the window ladder trims itself on small crops (check the
  `piv_invalid_points` metadata and effective ladder); structure finer than ~4 windows per
  wavelength is attenuated (sinc law — a window the size of the feature sees nothing); the
  default universal median test flags genuinely sharp gradients, so set `median_test = off`
  across real discontinuities (channel walls, tissue interfaces); and `qfactor` (per-vector
  correlation S/N) stays deceptively high on sparse noisy data — filter on `replaced` and
  raise `s2n_threshold` rather than trusting raw S/N there.
* **`uncertainty` gives every vector an error bar** (`unc_y`/`unc_x`, µm): both frames are
  warped by the measured field and the residual particle misalignments pooled per window
  (Sciacchitano 2013, via `pivuq`). On the bench a correct field reads ~0.03 px-equivalent
  — the true error scale — and a deliberately corrupted one reads its own error. NaN =
  fewer than 2 particles matched there: an honest gap, common on sparse data (where the
  ensemble mode is the better tool anyway — the two are mutually exclusive).
* **Confluent texture instead of discrete tracers?** Swap in `analysis.optical_flow`
  (dense per-pixel µm layers, no windows to average a cell boundary away). The
  cell-biology comparisons cut both ways — dense texture favours optical flow, sparse
  tracers favour PIV — which is why both nodes exist and share conventions.
* `analysis.piv` and `analysis.dic_correlate` answer the same question with different
  physics (independent windows vs a globally regularized FE solve). On a pair where both
  apply, running both is the cheapest ground truth there is.

`python scripts/piv_synthetic_bench.py` re-runs the PIV accuracy suite (openpiv's own
fixtures, analytic fields, the windef parity pin, and the low-seeding ensemble comparison).

### D3. Strain fields from TRACKED particles (SerialTrack / TFM)

```
io.load ─→ registration.stabilize ─→ enhance.deconvolve(3D)
        ─→ detect.particles(3D) ─→ track.objects(method=serialtrack, st_dim=3D)
        ─→ analysis.track_field ─→ transform.rasterize_field ─→ view.overlay
```

The third way to a strain field, and the one for **discrete fiducials** — beads embedded in
a gel — where DVC's subsets have no texture to correlate and PIV's windows have too few
particles each. Here the correspondence is solved per PARTICLE, and everything downstream
comes from the trajectories.

* **`track.objects` only produces track ids.** That is the whole of its job, and it is why a
  graph that stops there has no displacement in it. `analysis.track_field` is the other half:
  it reads any tracker's `track_id` column and emits displacement (µm), the deformation
  gradient, strain, optional velocity (µm/s) and optional stress (Pa).
* **It emits the same Point schema as `analysis.dvc_field`**, so `transform.rasterize_field`
  interpolates every column — `disp_mag_um`, each `strain_ij`, `von_mises` — into
  full-resolution Voxel layers with no adapter. That pair is how you get maps.
* **Dimensionality is inherited, not chosen.** Run `detect.particles` with the 3D lever and
  its points carry a measured depth (`z_kind='subpixel'`); `track.objects` then needs
  `st_dim=3D` to link through depth, and `track_field` fits a full 3×3 gradient
  automatically. A 2D (plane-index) detection gives a per-plane 2×2 instead. Nothing asks
  you twice, and nothing can disagree with the data.
* **Either member kind works.** Points are the usual input, but `serialtrack` reads
  centroids, so a segmented field (`analysis.label` / `analysis.segment` → `track.objects`)
  reaches the same kinematics — use that when the things that move ARE the cells.
* **`strain_radius` is the gauge length.** It is the one knob that decides what the strain
  map can resolve: too small and sparse particles come out NaN (not zero), too large and it
  averages away exactly the concentrations you are measuring. Start at a few times the mean
  bead spacing.
* **`reference=first_frame` is what strain means.** Strain is deformation against an
  undeformed state, so the cumulative reference is the one to use for a traction or stiffness
  measurement; `previous_frame` gives per-interval increments. Velocity is instantaneous
  either way.
* **Stress asks you to state the material.** `constitutive=linear_elastic` adds Young's
  modulus and Poisson's ratio and writes the stress tensor plus `von_mises`, `pressure` and
  `max_shear`. It is off by default because SerialTrack itself computes no stress — stress is
  a claim about your gel, not about your images. ν = 0.5 is refused (infinite bulk modulus);
  use 0.49. In 2D you also pick plane strain (a thick specimen — the default, and what a TFM
  gel is) or plane stress (a thin film). Surface **traction** is a different problem — a
  half-space inversion, not a local law — and is not in this node.
* Re-running `track_field` with another strain measure or another modulus **does not re-run
  the tracking**, which is the expensive half by one to two orders of magnitude.

### D4. Strain, rotation, volume change and stress from any field

```
io.load ─→ analysis.piv / analysis.dic_correlate / analysis.dvc_field / track.objects → analysis.track_field
        ─→ field.gradient ─→ field.strain ─→ field.stress
                          ├─→ field.rotation
                          └─→ field.volume_change
```

* **One table, one chain.** Each Field card writes its columns onto the field's own table, so
  after the chain the `piv` (or `dic`, `dvc`) table carries `disp_*`, `grad_*`, `strain_*`,
  `curl`, `jacobian`, `stress_*`, `von_mises` … row for row. Drop `bundle:mechanics` (Field
  Gradient → Strain → Stress) after the correlation card and add Rotation & Curl or Volume
  Change off the same gradient.
* **Make a figure or a movie.** **Plot Field** draws the same thing as a picture: the image,
  the column as a colour map with its colour bar, arrows, contours and a scale bar. The
  Viewer's playback strip picks the position, frame and plane it shows, as it does for the
  image, all on one colour scale. Export Figure writes the view its Position / Frame / Plane
  name; Export Movie animates it over time or planes. A
  signed column (a strain component, curl, pressure) is drawn on coolwarm with its limits
  centred on zero, so white means 0. A peak beyond the 1st–99th percentile range saturates:
  type a wider **Colour range** to see it.
* **A graph to try it on.** `graphs/field_mechanics_playground.nd2graph.json` has three
  pages:
  * a synthetic 2-D bead gel run through DIC: a cell contracting 12 %, a vortex turning 10°,
    and a 1 % stretch in x;
  * the chip-flow beads run through PIV, giving strain rate, vorticity, divergence and
    viscous stress;
  * a synthetic 3-D gel run through DVC: a cell contracting 10 % and twisting 6°.

  Its gels are git-ignored. On a new machine, write them with
  `.venv\Scripts\python.exe scripts/make_field_playground.py`; it also writes their
  analytic `truth.json` and re-points the graph at your copy.
* **See it on the image.** The Viewer's **Field** overlay (§2 Overlays) colours the image by
  any of these columns. With nothing picked it shows the most derived one: von Mises after
  Stress, `strain_eq` after Strain, the Jacobian after Volume Change, otherwise the
  displacement magnitude. It has a colour bar and series-wide limits, so frames compare;
  switch **Style** to contours to keep the image readable underneath.
* **Choose the differentiation once.** Field Gradient's method and radius are the gauge length
  every later number inherits. `auto` differences a regular grid (DIC/PIV/DVC) and fits a plane
  through anything else (a refined DIC mesh, tracked beads). A larger radius steadies strain
  and lowers its peaks.
* **Pick the measure by the size of the deformation.** Below ~2 % strain with little rotation
  every measure agrees; beyond that, or under any visible rotation, use Green-Lagrange
  (reference shape), Almansi (deformed shape) or Hencky (true strain, the soft-gel choice).
* **Stress is a claim about the material, not the images.** Enter the gel's measured E and ν;
  in 2-D decide plane strain (a slice through a thick gel) or plane stress (a thin sheet).
  For flows, run PIV with velocity on and use `newtonian_fluid` with the viscosity.
* **Increments.** On a `previous_frame` field every card reports frame-to-frame increments
  (the progress note says so); compose them with Accumulate Field first for cumulative strain.
* **DIC's own `strain_*` (compute_strain, DIC Strain) are now the symmetric tensor** (tensor
  shear in `strain_yx` = `strain_xy`), the same tensor DVC and Track Field write. Until
  2026-10-09 the two cross columns held the raw gradient `dv/dx` and `du/dy`; that lives in
  `grad_*` now.

### E. Point cloud → mesh → label volume

```
detect.particles ─→ analysis.cluster_points ─→ analysis.tessellate (alpha_shape)
                                            ─→ transform.rasterize_mesh ─→ analysis.boundary_band
```

`tessellate` builds one closed surface per label with analytic volume/area/density;
`rasterize_mesh` fills it into a Label volume — and because the interior test is derived from
the mesh's own provenance, a concave alpha-shape fills **less** than its convex hull (which is
a real bug this split fixed). `label_surface` boundary mode meshes an existing label raster
via marching cubes instead of a point cloud.

### E2. Voronoi territories — dots inside areas

The other tessellation: instead of one surface per *cluster*, **one cell per dot**, bounded by
an area layer. The classic use is cell territories from nuclei.

```
analysis.segment (nuclei)  ─→ transform.label_to_points (inside) ─┐
analysis.threshold (tissue) ─→ analysis.label ────────────────────┴─→ analysis.voronoi
                                                                       (bound = per_region)
                                                                    ─→ analysis.measure
```

The two inputs are what the node links. `points` are the seeds; `region` is the area the cells
are cut out of, and `bound` decides how strongly:

| bound | each cell may claim… | a region with no dot | use it for |
|---|---|---|---|
| `per_region` | only voxels of the region **its own dot sits in** | stays background | nuclei splitting a cell body / compartment — territories can never cross a boundary |
| `mask` | any non-zero voxel of the layer; every dot competes | is claimed by the nearest dot elsewhere | a field-of-view or tissue mask, where the boundary is the edge of valid data |
| `frame` | the whole plane/volume (no area input) | — | a plain Voronoi of the image |

Three things worth knowing:

* **Distances are microns, not pixels.** On an anisotropic stack a pixel-space partition would
  count one z step as one unit of distance and stretch every cell along z. Cells are cut at the
  true physical midplane instead.
* **`max_distance_um` caps a cell's reach.** At 0 every voxel of the area belongs to someone,
  so one isolated dot in a large empty region reports an enormous territory. Set it near the
  biological cell radius and the surplus stays background.
* **The table records the link.** `point_id` is the seed that owns the cell and `region` is the
  area it came from, so the territory joins back to both. `density` is `1 / area` in µm² (2D) or
  µm³ (3D) — the Voronoi local number density.

`transform.label_to_points` is the usual way to get the dots when the seeds are segmented
objects rather than detected puncta. Prefer its **`inside`** position for Voronoi seeding: a
concave or annular nucleus has its centre of mass in background, and a seed that does not lie
in any region is dropped by `per_region`.

In 3D the node also writes a **Mesh** of the cell surfaces (one closed marching-cubes surface
per cell), so the cells render in the viewer and feed `transform.rasterize_mesh`. Set the
3D-only **Surfaces** mode to `skip` while tuning — meshing every cell is the expensive half,
and the raster plus its table are complete without it.

### F. Rebuilding a Cell-Tracker recipe

Cell-Tracker's `.ctrecipe.json` pipelines map one-for-one onto nodes. Its two shipped
recipes become:

```
First_pass:   enhance.temporal_gain (series_mean, global)      ← Bleach Correction
            ─→ enhance.normalize (plane, low 1 / high 90)      ← Normalize
            ─→ enhance.flatten_field (divide_mean, per_plane)   ← Spatial Flatness
            ─→ enhance.temporal_gain (rolling_mean, global)     ← Temporal Fold Correction

Second_pass: enhance.clahe ─→ enhance.unsharp ─→ enhance.flatten_field (subtract)
            ─→ enhance.median ─→ enhance.unsharp
```

| Cell-Tracker plugin | node | mode |
|---|---|---|
| Normalize | `enhance.normalize` | scope `plane` |
| CLAHE | `enhance.clahe` | — (`tile_grid` 8; **`clip_limit` is on scikit-image's 0–1 scale**, not OpenCV's) |
| Gaussian Blur / Median / Top-Hat / DoG / Unsharp Mask / Bilateral / NLM / Wavelet / TV | the same-named `enhance.*` node | — |
| Gamma Correction | `enhance.gamma` | scale `full_range` |
| Morphological Gradient | `enhance.morphological_gradient` | `rescale` on, `blend` 0.5 |
| Background Subtract | `enhance.flatten_field` | method `subtract` |
| Spatial Flatness | `enhance.flatten_field` | method `divide_mean` / `subtract_mean`, reference `per_plane` / `time_averaged` |
| Local Contrast | `enhance.flatten_field` | method `ratio` — then, for that plugin's fixed display window `clip((f/bg − 0.5)/1.5, 0, 1)`, follow it with `enhance.normalize` bounds `absolute`, `low_value` 0.5, `high_value` 2.0. It has to be `absolute`: 0.5 and 2.0 are positions on the ratio scale, and a percentile names a position in the distribution |
| Bleach Correction | `enhance.temporal_gain` | reference `series_mean`, extent `global` |
| Temporal Fold Correction | `enhance.temporal_gain` | reference `rolling_mean`, extent `global` / `tile` / `gaussian` |
| Blob Subtract | `enhance.remove_blobs` | — |
| StarDist detection | `analysis.segment` | method `stardist` |
| Topology / Fingerprint / Mask-Overlap tracking | `track.objects` | method `topology` / `fingerprint` / `overlap` |

**Recipe numbers do not transfer verbatim.** Every spatial control here is in **µm**, not
pixels, so multiply Cell-Tracker's value by that dataset's pixel size (a σ of 100 px at
0.65 µm/px is 65 µm). CLAHE's clip limit is on a different scale entirely.

### G. Per-cell and per-region dynamics

```
… ─→ analysis.segment ─→ analysis.measure (stats + shape) ─→ track.objects
   ─→ analysis.object_metrics (velocity, speed, neighbors, divergence, curl, self_fold)
   ─→ analysis.object_field (density, speed, divergence) ─→ transform.rasterize_field
```

`object_metrics` writes per-cell columns back onto the Label layer, so they appear in the
spreadsheet next to area and intensity — velocities in **µm/s**, neighbour distances in
**µm**, divergence and curl in **1/s**. `object_field` answers the Eulerian question
instead ("what is happening *here*"), emitting a coarse Point grid that
`transform.rasterize_field` renders as an image layer for overlay.

Both need what they read: anything motion-derived needs a `track_id` column (so
`track.objects` or `track.link` first), and the fold changes need a measured intensity
column. Both are **2D** and refuse a 3D structure table, exactly as `track.objects` does.

### H. Per-frame simulation with carried state

Wrap the body in a **Sim zone**, put a `zone.frame` node inside it, and set iterations = T.
Iteration *t* processes frame *t* while the `In`/`Out` feedback carries state across frames.
Each iteration memoizes independently, so editing frame 40's parameters does not recompute
frames 1–39.

### I. One movie made of several — the Movie Editor

**Goal: a max projection that shows the state of the sample, and between every two
timepoints a labelled z sweep, bottom→top then top→bottom.**

1. Wire the raw (or enhanced) image into an **Export Movie**'s `data` — that is source **A**.
   Wire the segmentation into its **`source_b`** — source **B**. (A Reroute or a muted node
   in between is fine; the editor follows the wire to the node that really feeds it.)
2. Select the Export Movie. The **Movie Editor** opens under the canvas. Press
   **Convert to timeline**: the node switches to `Sweep = timeline` and clip 1 is exactly the
   movie it was already making.
3. Press **Compute sources** (A and B are computed in the background — usually a memo hit —
   and the Viewer stays where it was). Then **+Loop**: it adds a loop over A's t whose body
   is *A's max-Z still* followed by *B's z sweep, labels over the image, direction
   `alternate`* — the example itself. Delete clip 1 if the loop is all you want.
4. In the Viewer, tune the look of the nodes feeding A and B. Every channel with **Viewer**
   ticked follows: the values are stamped into the node a moment after you stop dragging, and
   again before Export and before Save, so the saved graph (and a headless or LabLink run)
   reproduces the movie you watched.
5. **Export** (it asks for a file if the node has none).

**Real acquisition time.** The Editor's readout under the timeline gives, for the frame
on screen, its time after the first frame, the gap from the timepoint before, and the mean
gap. Hovering the timeline shows the same for the frame under the pointer, and the burned-in
time uses those real per-frame times. All of it comes from the source's own per-frame clock;
*Frame interval* is only the fallback for a source that has none. So a Timeseries Builder's
interleaved series, whose gaps are uneven, is labelled with when each frame was really taken.

**A 7×7 plate in one movie, one or two channels:** **+Grid** tiles source A by position
(`Tile by = position`), all 49 playing in sync; tick the one or two **Channels** you want and
give each a colour. One display window per channel is shared by every tile, so a dim well
stays dim — which is the comparison a plate movie exists for. `Tile by = timepoint` on a
clip that plays nothing is a **contact sheet**; `channel` puts the channels side by side;
`z slice` is a montage of the stack.

What bites: a panel's `t = auto` inside a loop means *the loop's t*, so a source with fewer
timepoints than the loop is refused by name; label ids are only burned into cells large
enough to carry the number (`Id size px`); an MP4 needs one frame size, so every clip is
fitted into one canvas (the largest), and `canvas.fit = center` keeps small clips at their
true size instead of enlarging them.

---

### J. A figure, from a segmentation to the bundle — the Figure Editor

**Goal: one journal column with the labelled field, a popout, the area distribution, a
per-frame summary table and the legend text — then the same page from a script.**

1. On the Processing page, wire `analysis.segment ─→ analysis.measure ─→ page.output`
   and name the Output `cells`. The Analysis page below is the figure page.
2. Open it. On the start card pick the **Segment & measure summary** template: the field
   with its outlines, a histogram of `area`, a table of n / mean / SEM per frame and a
   legend land, each slot bound to `cells`. *Compute sources* pulls what the page reads.
3. **Alt-drag** a box on the field: a popout appears with its box on the parent and
   leaders following it. *Twin* the popout and give the twin a `speed` field layer with
   limits *0–1 of a maximum* and a colour bar.
4. Hover a marker of the histogram turned into an XY chart (Kind = XY, X = `x`, Y =
   `area`): the object it stands for is ringed on the field. *Filter / summarise* on the
   chart keeps `area > 50` and summarises per frame — the data entry compiles into the
   page's hidden graph and *Compute sources* fetches it like a source.
5. Page form: *Re-letter panels*, *Style sync* with the preset `paper`; the Checks group
   names anything a reviewer would flag.
6. **Export ▾ → Bundle**: the PNG and SVG, `.figure.json`, `.legend.txt` (paste it under
   the figure), `.provenance.json` (every source's file, run id and lineage) and
   `.data/*.csv`.
7. Later, without opening the app:
   `python -m nodelab_v2.figure_render study.nd2graph.json --page Analysis --out fig.png
   --bundle` draws the same page from the file; a LabLink hub running the published page
   returns it as the run's `figure` artifact.

## 17. Headless / scripted use

The engine is Qt-free, and a graph saved by the GUI can be run without PySide6:

```python
import nodegraph.nodes                       # importing registers the 59-node catalog
from nodegraph.serialize import from_json
from nodegraph.groups import expand
from nodelab_v2.ops import headless_engine   # Qt-free by design

graph, zones, groups = from_json(open("my.nd2graph.json").read())
if groups:
    graph = expand(graph, groups)            # inline group instances
if zones:
    from nodegraph.zones import unroll
    graph = unroll(graph, zones)             # flatten Repeat/Sim zones (iterations ride the Zone)

engine = headless_engine(graph, seeds={"load1": my_dataset},
                         meta_seeds={"load1": my_envelope})
result = engine.pull("node_id")              # → a Dataset
```

Notes:

* You supply the source: a headless consumer provides its own seed `Dataset` for each
  `io.load` node (`nodelab_v2.ingest.ingest_nd2(path, store_path)` gives you a provider +
  a metadata envelope). `headless_engine` calls `ensure_ops()` and materializes the
  per-channel taps for you; group expansion and zone unrolling are yours to do (the GUI's
  `document.to_graph` does both).
* `Engine(strict_reads=True)` turns any un-fenced calibration read into a hard error — use it
  when developing nodes.
* `Engine(memo_bytes=…)` caps the memo with a byte-budget LRU (the GUI uses 1 GiB);
  `cache_bytes=…` sizes the streaming tile cache.
* `Engine(observer=fn)` gives you `start` / `progress` / `done` / `cached` / `error` events
  per node.

---

## 17b. LabLink mode — serve the lab, or send work out

[LabLink](https://github.com/McGheeLab/lablink) moves files between lab machines and runs
workflows on them. Its **hub** holds heavy analysis software *warm*: a microscope PC opens a
session, streams a file and a few knobs, and the second run after a knob change costs
milliseconds instead of the whole pipeline. NodeLab plugs into both ends of that.

Everything lives in `nodelab_v2/lablink/`. The **LabLink** dock (tabbed beside Properties
and Spreadsheet) is the front end for both halves, and **Graph → Publish as a LabLink
recipe…** is how a pipeline built here becomes one a hub can run.

| module | half | what it is |
|---|---|---|
| `worker.py` | serving | the headless process a hub spawns, one per session |
| `artifacts.py` | serving | what comes back: CSV + preview, PNG quicklook, metrics, TIFF stack |
| `client.py` | sending | the stdlib-only session client |
| `protocol.py` | both | the wire contract, mirrored from LabLink rather than imported |
| `sidecar.py` | both | the `*.job.json` that overrides what an image file claims |
| `recipe.py` | authoring | generates a manifest from a graph + the node catalogue |
| `presets.py` | sending | named knob sets, and the record of what actually ran |
| `panel.py`, `tuning.py`, `authoring.py` | GUI | the three modules that import PySide6 |

> **There are two `nd2studios_worker.py` files, and only one of them runs.** This repo's is a
> 50-line launcher into `nodelab_v2/lablink/worker.py`; the LabLink repo also carries a
> 1,269-line standalone implementation of the same worker. The live `hub.json` points at
> **ours**, so ours is canonical — do not "fix" this one to match a file that is not running.

### What a remote machine is allowed to ask for

This is the whole security model, and it is worth reading before the setup:

* A node names a **recipe** — a hub-owned pair of files, curated by the operator who owns
  the machine — and sets only the **knobs** that recipe whitelists, inside the ranges it
  declares. It can never supply a command, a path, an argument or a graph.
* **The token is anti-misdirection, not security.** LabLink traffic is plain HTTP. The token
  stops you sending into the wrong machine on a shared subnet and does nothing else. Do not
  put sensitive data through the link; if it must be private, put it on Tailscale or a
  private hotspot — a transport decision, not something this mode can make for you.

### Half 1: serving — this machine as the lab's analysis engine

The worker is a headless, Qt-free process the hub spawns, one per session, speaking LWP/1
(newline-delimited JSON on stdin/stdout). Check this machine can serve at all:

```powershell
python nd2studios_worker.py --print-hello
```

You should get one JSON line naming the worker, the software version, the graph format it
reads, and a census of the optional dependencies (`stardist`, `cellsam`, `numba`, …) that a
recipe may require. The **Serving** tab's *Run readiness check* button does exactly this and
formats the answer.

Then, on the machine that will be the hub (LabLink's own checkout, standard library only):

```powershell
python -m lablink hub --make-config hub.json
```

The starter config already contains an `nd2studios` workflow stub. Point its `command` at
this checkout and enable it:

```json
{
  "name": "nd2studios",
  "title": "ND2 Studios V2",
  "command": ["C:/path/to/python.exe",
              "C:/path/to/ND2StudiosBlender/nd2studios_worker.py",
              "--session", "{session}"],
  "recipes_dir": "C:/path/to/ND2StudiosBlender/lablink_recipes/nd2studios",
  "workdir": "C:/path/to/ND2StudiosBlender",
  "max_sessions": 1,
  "limits": {"memo_bytes": "2GiB", "cache_bytes": "2GiB", "silence_timeout_s": 300}
}
```

Name an **absolute interpreter path**: the hub runs the command with no shell and will not
find a virtualenv for you. Then prove it end to end — this spawns the worker, reads its
handshake, and runs one real session with artifacts and teardown:

```powershell
python -m lablink hub doctor --config hub.json --root lablink_data
python -m lablink hub serve  --config hub.json --root lablink_data
```

If `doctor` is green, a node's first call will work. With a hub running on this machine, the
**Serving** tab shows its uptime, session count, free disk and every live and recent
session, read from LabLink's own read-only console API. It cannot see *inside* a
hub-spawned worker — those are the hub's processes, not the editor's — so it reads the one
authoritative source instead of guessing.

**Two memory limits are required per workflow, on purpose**: `memo_bytes` and
`cache_bytes`. A warm instance with no ceiling is a leak. They map straight onto
`Engine(memo_bytes=…, cache_bytes=…)`, and both survive across commands in a session —
which is the entire point of a hub. Measured on the shipped self-test recipe: 0.31 s cold,
**0.03 s** for an identical re-run (every node a memo hit), and 0.25 s after one knob
change (three of five nodes recomputed, the loader and channel select still cached).

### Recipes

A recipe is two hub-owned files in one directory:

```
<recipes_dir>/<name>/recipe.json          the manifest — knobs, inputs, outputs
<recipes_dir>/<name>/graph.nd2graph.json  the pipeline — exactly what NodeLab saves
```

The graph is a plain `*.nd2graph.json`, read by the same `nodegraph.serialize` the editor
writes, so there is no second format to learn. `lablink_recipes/nd2studios/` holds two
worked examples: `selftest-synthetic` (five nodes, an empty `io.load` path so it runs
against the synthetic demo source with no data files at all) and `cell-segmentation`
(twelve knobs, four of them conditional on its 2D/3D lever).

#### Generating a manifest — Graph → Publish as a LabLink recipe…

**Do not hand-write one.** This editor is the only party holding both things every check
runs against — the graph, and the node catalogue that says what each socket is called and
what unit it is in — so it generates a manifest that is *unable* to fail validation. The
dialog derives everything except the bounds:

| knob field | taken from |
|---|---|
| `node`, `param` | the graph node and the socket or mode you tick |
| `kind` | `param` for a socket, `mode` for a mode |
| `unit` | the socket's own declared unit, verbatim |
| `type`, `enum` | the socket's `SocketType`, the mode's own `choices` |
| `label`, `help` | the node's own UI strings |
| `default` | the value the graph pins |
| `unset_means: "derive"` | offered when the socket has a derive expression and the graph does not pin it |
| `applies_when` | the socket's own `available_in` mode gate |
| `requires.metadata` | measured: a µm-denominated param needs `pixel_size_um` to become pixels, pinned or not |

**`min`/`max` are the one thing it asks you for**, because `SocketSpec` carries no numeric
bounds by design — the editor's spin boxes go to 1e12 and the compute validates instead. A
recipe's bounds say what a *remote caller* may ask for, which is a different question from
what the maths accepts, and a numeric knob with no bounds is refused rather than published
unbounded.

Two things the generator does that are easy to miss:

* **Node ids are made readable.** The editor names nodes `n1`, `n2`, … and an operator
  reading `"node": "n7"` before deciding whether to run your code learns nothing, so the
  published graph gets slugs (`load`, `segment`, `tophat`) remapped atomically across nodes,
  edges, zones and groups.
* **It offers knobs that are only reachable under another mode.** A param gated on `dim ==
  "3D"` is inactive while the graph sits at 2D, but the recipe is about to expose `dim` — so
  it is offered, with the condition declared.

Validation happens in two tiers, and the split matters when you are debugging a refusal:

* **Tier 1, on the hub** (`--check-config`) — everything checkable from the manifest and
  the graph JSON alone. No third-party imports, so it runs on an instrument PC. The dialog
  and `--check-recipe` run the subset a generator can get wrong, so you see it first.
* **Tier 2, here** — the four things that need the node catalogue, and therefore numpy: each
  knob's socket exists on its node and its **unit matches the socket's own**; each mode
  knob's values are real choices of that node; **every node with a 2D/3D lever sets it
  explicitly** (a graph that does not would run 2D on a z-stack, silently); and each output
  kind is one the worker can produce. The dialog's *Validate* runs both, and so does:

```powershell
python nd2studios_worker.py --check-recipe lablink_recipes/nd2studios/cell-segmentation
```

Run that until clean before submitting. The hub **cannot** make these checks — it has no
catalogue — so otherwise they surface at a stranger's session start, after they have
transferred a file.

#### Getting it installed

Submission is an ordinary file upload and installation is a local command an operator runs.
There is no recipe endpoint and there is not going to be one: a person with write access to
`recipes_dir` decides which pipelines exist, and that is the boundary the whole design holds.

*Submit to hub…* writes the pair into `~/.nd2studios/lablink-outbox/<name>/` (so there is
always a local copy of exactly what was sent) and uploads both files to a channel —
`recipe-inbox` by default. It then prints the operator's command and the two sha256s:

```powershell
python -m lablink hub recipe install --config hub.json --root <store> --from-channel recipe-inbox
```

That stages the candidate under a byte cap, runs tier 1, prints the knob table, who
submitted it and what the bytes hashed to, says out loud that tier 2 was *not* run there,
and asks for confirmation.

Writing a knob by hand, if you must — the rules that are easy to get wrong:

| In `recipe.json` | Means |
|---|---|
| `"kind": "param"` | writes the node's **params** (a socket) |
| `"kind": "mode"` | writes the node's **modes** (a dropdown) — the wrong one is a silent no-op |
| `"unit": "um"` | must equal the socket's declared unit, or the number silently means something else |
| `"unset_means": "derive"` | leave it out and the value is derived from **the file's own calibration**. Do not also pin it in the graph — the hub refuses that combination, because as written the recipe would ignore the microscope and nothing would report it |
| `"applies_when"` | this knob is only read when another holds a given value. Pinning one whose condition is unmet is **refused, not ignored** |

`path`, `model_path`, `store_path`, `urlpath`, `__locked__`, `__title__` and `__channels__`
may never be knobs. The paths would let a remote machine choose which file the hub opens;
the dunders are editor bookkeeping that would change the cache key without changing the
result. The generator **filters them out of the offer list** rather than letting you pick one
and meet a refusal.

**Pages in a recipe (V4.00).** *Graph ▸ Publish as a LabLink recipe…* on a page that reads
other pages (it holds a Page Input) publishes the page TOGETHER with every page it reads,
flattened into one ordinary graph: groups expanded, muted nodes left out, every Dock live (the
remote machine has none of this one's checkpoints), node ids made readable. That is the format
a hub installs, and the worker runs exactly what the editor composes for the page. A page that
reads no other page is published as before. (A workspace file with `"page"` naming the page
runs on the worker directly, its ids `<page>/<node>` — but a hub accepts only single graphs.)

### Half 2: sending work out — this machine as a node

The **Send work** tab: enter a hub URL and token, press *Connect*, and it lists the recipes
that hub's operator offers (plus, deliberately, any that **failed** validation on the hub —
"the recipe I was told to use is not in the list" is otherwise unanswerable from this side).
Pick one and its knobs appear as real bounded controls: a spin box carrying the recipe's own
`min`/`max` and unit, a closed dropdown for an enum, a length- and pattern-checked box for a
string. *Enrol this machine…* mints a node identity so an operator can revoke exactly this
one — **do it once**; enrolling on every launch fills their node list with entries they
cannot tell apart. The URL, node id and results folder are remembered in
`~/.nd2studios/lablink.json`; the token deliberately is not.

#### The warm loop, which is the entire point

The session **stays open** between runs. Press *Run on the hub* once and it becomes *Run
again (warm)*: the hub keeps the worker and its cache alive, so changing one knob and running
again recomputes only what that knob invalidated. Measured on the shipped self-test recipe:
0.31 s cold, **0.03 s** for an identical re-run, 0.25 s after one knob change. The panel
reports how many steps came from the cache after every run, because that number is the
feature. *End session* frees the hub's slot and throws the cache away.

Three knob states, and they are three different things on the wire:

| the control says | what is sent | means |
|---|---|---|
| `auto` | the knob is **omitted** | use the recipe's declared default, or derive it from the file |
| `derive` | an explicit `null` | derive it from the file — and this is how you *undo* a value you set earlier in the same session |
| `set` | the value | including a pinned `0`, which is a real zero and silently overrides the file's own optics |

The dock sends the **full set on every command**, because each command resolves its knobs
independently against the recipe's defaults — a knob left out reverts for that command, and
the hub's `knobs` echo (the only record of what actually ran) comes back empty for a command
that carried none.

A knob whose `applies_when` is unmet **greys out** with its reason attached, and is sent as
`null` rather than as a value: the engine filters by area in 2D and by *volume* in 3D, so a
minimum-area value on a 3D run is read by nothing, and the hub refuses it rather than
ignoring it — a value that silently does nothing looks exactly like one that worked.

#### Metadata travels with the image

Every image is uploaded with a `*.job.json` sidecar written from the file's own calibration,
because a TIFF does not merely omit optical metadata — it **invents** it, reporting the
container's 16-bit depth for a 12-bit sensor and `Ch0` for a channel called `GFP`. Missing
values can be detected; invented ones cannot. The sidecar **overrides** what the file claims,
and the panel says up front which fields a recipe needs and whether this file answers them —
before the upload, not after. What the reader could not answer is left **absent** rather than
guessed: a single-plane TIFF's fabricated `z_step_um` is dropped, and `Ch0`/`Ch1` are treated
as the placeholders they are. A recipe declaring `requires.metadata` that the job does not
supply is refused `missing_metadata` with `error.fields` naming them — refused, never
defaulted, because a pipeline that derives from the objective's NA does not *fail* without it,
it silently produces different numbers.

#### Judging the result, and reusing it

Returned quicklooks, table previews and metrics render **in the dock**, right after each run,
so a knob change can be judged without leaving it. *Load into graph* drops a returned stack
onto the canvas as an `io.load` source node — which is what makes a processed result a
starting point rather than a file on disk. (The readers cover ND2 and TIFF; a returned PNG
previews in the dock and stops there.) Artifacts the recipe held back are pulled on request
rather than all at once, which is the point of `policy: "pull"` on a multi-gigabyte label
volume.

Every fetch writes `lablink-run.json` **into the results folder**, so the folder describes
itself: the recipe, the hub's full knob echo, the input and artifact hashes, and the timings.
The hub carries the recipe name in its channel *listing* only, so it is gone the moment a
file is downloaded — without this, a folder of results a week later is an image nobody can
reproduce.

#### Presets, and promoting one to a recipe

*Save as…* stores the current knob values as a named **preset** in
`~/.nd2studios/lablink-presets.json`. It stores the full effective set, explicit nulls
included, so applying it is deterministic rather than inheriting whatever the last attempt
left in force. Applying a preset **validates it against the recipe as it is now** and reports
what no longer fits — a recipe has no version, so an operator can rename a knob or narrow a
bound under you, and a preset that quietly did something else would be worse than one that
complains.

*Promote to recipe…* turns a preset into a **derived recipe**: the parent's pipeline unchanged,
your tuned values as its published defaults, validated and submitted like any other. It needs
the parent recipe's graph on this machine — `GET /workflows` publishes a recipe's knobs but
never its graph, and the manifest format has no inheritance — so it looks in
`~/.nd2studios/lablink-outbox/` and then `lablink_recipes/nd2studios/`, and says so plainly
when neither has it.

The same thing in a script:

```python
from nodelab_v2.lablink.client import HubClient

hub = HubClient("http://10.0.0.5:8765", token="…")     # node_id="scope-a" once enrolled
with hub.open_session("nd2studios", "selftest-synthetic",
                      knobs={"background_um": 6.0}) as s:
    ref = s.send_data(r"D:\scans\2026-08-03 A1 (well 3) 60x.nd2")
    for level in ("otsu", "li", "yen"):
        r = s.run(inputs=[ref], knobs={"level": level}, cmd_id=f"a1-{level}",
                  on_progress=lambda p: print(p.text), check=False)
        print(r.state, r.duration_s, r.cached_steps, "step(s) cached")
    s.pull()                                  # anything the recipe held back
    for path in s.fetch_all("inbox"):
        print("got", path)
# the session is closed here, including if the block raised
```

Notes on the client, each of which is a rule the protocol enforces:

* **Closing is not optional**, hence the context manager. A session holds a running program
  and often one of very few slots; to the next machine that asks, a hub with no free slots
  is indistinguishable from a broken one.
* Uploads **stream** from the file handle and downloads **resume** with `Range` into a
  `.partial`, checksum-verified before being moved into place — this link carries
  multi-gigabyte stacks.
* Filenames are repaired for the exchange's name rules (`A1 (well 3).nd2` →
  `A1 _well 3_.nd2`) with the original recorded, and results are fetched by `returned_as`.
* Knob bounds are checked **locally first**, so a bad value is instant instead of a wasted
  run.
* **A failed command does not end the session.** "The threshold found no objects" is a
  scientific result; the warm software is still there, so change a knob and run again. Only
  `SessionLost` means the instance — and its cache — is gone.
* `503` (hub full) is retried with backoff; `409 busy` is not; a `410` id is never retried.

### Cancelling, and what it actually guarantees

Cancellation is **cooperative at node boundaries**, and the worker advertises exactly that
rather than claiming more. One CNN inference or one upstream solver runs to completion
whatever anyone asks, so a cancel takes effect at the next node that has not started. A
single long node will therefore be terminated by the hub's escalation ladder (cancel →
grace → SIGTERM → SIGKILL), and losing the warm cache is the correct outcome there.

The desktop app cancels *sooner* than this — it also stops inside any node that reports
progress (see [Deleting a node while it runs](#deleting-a-node-while-it-runs)) — but the
LabLink worker deliberately keeps the single path it advertises, so what the hub's ladder
is applied against stays exactly what the worker claimed in `hello`.

Long runs stay alive through the hub's **silence timeout** because the worker emits a `beat`
every few seconds and a `progress` line during the one-time ingest. That timeout is what
kills a wedged worker without killing a legitimately 40-minute segmentation, which is why
per-node progress is load-bearing rather than cosmetic.

### Verifying the whole thing

```powershell
python -B -m nodegraph.selftest           # includes test_lablink (offline, no hub needed)
python nd2studios_worker.py --check-recipe lablink_recipes/nd2studios/cell-segmentation
python -m lablink hub doctor --config hub.json --root lablink_data
python tools_stress.py --url http://<hub>:8765 --token <token>    # LabLink's own suite
```

`test_lablink` is the one that catches drift over time. Twelve sections, and the ones that
earn their keep are the ones guarding a *silent* failure: the shipped recipes re-validated
against the live node catalog (so a rename or a unit change in a node breaks the test rather
than a session six weeks later); every knob bound the manifests declare actually enforced,
including `pattern` matched the way the hub matches it (`fullmatch` — an unanchored pattern
makes `re.match` approve what the hub then refuses); the sidecar's nested-to-flat mapping
keeping its per-channel holes; the run record naming every knob rather than only the pinned
ones; and a generated manifest passing the same tier-1 + tier-2 gate `--check-recipe` runs.

---

## 18. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "install scikit-learn / al-dic / stardist / numba" | that node is dependency-gated; install the extra from [§1](#1-install--launch) |
| **SerialTrack 3D: "needs a depth to track in … z_kind='plane_index'"** | the detection upstream is in **2D**, so its z is a plane NUMBER and every object on a plane shares one — a flat sheet to the topology descriptor. Set the detector's 2D/3D lever to **3D** (it then emits `z_kind='subpixel'`). For SerialTrack specifically prefer **Particle Detection** over Spot Detection: it wraps `kernels/bead_detect.py`, the validated port of SerialTrack's own TPT/radial-symmetry detector, where Spot Detection is a generic LoG/DoG blob finder |
| **SerialTrack 3D: "needs both 'pixel_size_um' and 'z_step_um' … z_step_um=None"** | the file records no Z spacing — a plain OME-TIFF almost never does, including every volume in FranckLab's own `SerialTrack3D_data`. Type it into the source card's **`Z step`** box ([§15](#15-node-reference)). Nothing downstream can invent it, and the refusal is deliberate: SerialTrack rescales z by `z_step ÷ pixel size` before building its descriptor, so a guessed spacing distorts every neighbour distance it matches on. If the volume is already in isotropic voxel units, set `Z step` = `Pixel size`. **Note the asymmetry**: the 3D *detectors* do not refuse — they fall back to an assumed `0.5 µm` axial spacing — so a blank `Z step` gives you detections scaled against a number nobody chose |
| **A node failed and I cannot copy the error** | the status bar truncates and a tooltip cannot be selected. The **Console** (View ▸ Console, `Ctrl+``) carries the full traceback as selectable text with *Copy all*; it opens itself on the first failure of a session |
| A node shows a **red domain chip** | it requires a domain nothing upstream produced (e.g. Measure on `Members = label` needs `LABEL` — add Connected Components; on `Members = point` it needs `PT`, from Spot / Particle Detection or Label to Points) |
| The **3D switch is greyed out** | the incoming `z` is known to be 1. Z-project or a `z==1` file will do that. If a Z-Project upstream is the cause, set its method to **`none`** — the stack (and the 3D switch) come back without deleting the node or rewiring |
| Red validation badge on a card | the graph is locked to 3D but `z == 1` |
| **Math / Crop by Region refuses: "carries 2 candidates for Voxel layer"** | the wire holds two rasters (a `mask` and a `labels`), and the node will not guess which one you mean — pick it in the `A`/`B`/`Region layer` dropdown |
| **Math refuses: "A is in px² and B in µm — cannot convert"** | the two operands measure different things; convert one first (`to_physical` on the px² column, or state the constant in `px2`). A px² + µm² sum is fine: B is converted by the pixel size |
| **Math refuses: "needs the calibration pixel_size_um"** | the file carries no pixel size, so pixels cannot become microns; type it into the Load card's `Pixel size` box (or `Z step` for a voxel volume, or the frame interval for `dt_s`) — nothing downstream will guess it |
| **Math: the unit of A is not known** | the column's name is not one the convention knows and its producer recorded none; set `Unit of A` on the card to what it is in |
| **Crop by Region `each` gave one object per frame** | with `objects = labels` on a series every frame numbers its regions afresh, so each id is its own object; use `components` (one object = one connected footprint over all frames) |
| **After Crop by Region the card shows `?` for Y/X (or M)** | by design under `fit`/`each`: the box depends on the mask, which the edit-time pass cannot see; the sizes resolve on the first pull. Under `frame` or on the `outside` socket nothing is unknown |
| A **mask vanished** after Crop/Resample/Z-Project | the layer catalog is not monotone: an axis change drops lattice layers whose shape no longer matches. Re-derive the mask after the geometry change |
| `analysis.histogram_threshold` refuses the input | it needs raw integer counts; something upstream (Normalize, CLAHE) produced `[0,1]` floats and honestly dropped `bit_depth` |
| Raw-input geometry error on Measure | the optional `raw` Dataset must match voxel-for-voxel; both shapes are named in the message |
| A node finishes instantly with a full bar | it returned a lazy provider; the real cost lands on whichever node reads planes |
| **CellSAM is very slow** (tens of minutes on a big/stitched image) | upstream calls the SAM mask decoder **once per detected cell**, so a 24 GB GPU sits idle on launch overhead. Turn on the CellSAM **`fast`** socket: batched decoder + GPU mask upsample, measured **5.2×** (a 1024² block of 441 cells goes 11.6 s → 2.25 s; a 26-minute stitched mosaic → ~5 min). It is **not bit-identical** — 11 of 441 cells shifted by exactly 1 px, none gained or lost — so leave it off to reproduce a published number. Also check `analysis.segment` is on CUDA (`NODELAB_CELLSAM_DEVICE`), and put a **Dock** after it so tuning downstream nodes does not re-run it |
| **A computed node's contrast slider spans a different range from the raw source** | fixed 2026-08-04. Every streaming provider computes in float64, so a Stitch or a Gaussian reaches the Viewer as floats although its values are still the same integer counts; the LUT extent used to key on that dtype and gave the node its DATA range (e.g. 135-1564) where the raw source got the SENSOR range (0-4095). It now follows the payload's `bit_depth` declaration, which this project already drops when a node genuinely leaves the count scale — so Normalize/CLAHE still get their own `[0,1]` range. The rendered image was never affected, only the slider/histogram extent |
| **A stitched mosaic looks lower-resolution than the tiles when zoomed OUT** | expected, and only on screen — the pulled data, every measurement and every export are full-resolution. The whole-image overview is decimated once to `MAX_DISPLAY_DIM` (4096 px, `NODELAB_MAX_DISPLAY_DIM`), so a 13106² mosaic previews at 3276². **Zoom in and it sharpens**: the visible rect is re-read at full detail ~0.1 s after the wheel/drag settles (§8c). If it stays soft after zooming, the detail read is failing — check the status line |
| **Stitch scrubs slowly**, as if each frame loads on the spot | a stitched canvas is far bigger than a source plane, so the Viewer serves it from the source's pyramid. Put **Stitch early** — directly after the load, before any enhancement. Most computed intermediates have no pyramid, so a stitch downstream of one must build the full-resolution canvas for every frame (measured 0.9 s/frame `overwrite`, 2.9 s `feather` at 49×2048², versus 0.09/0.22 s straight off the load). `overwrite` is also ~2.5× cheaper than `feather` if you are only previewing. **Z-Project and Stack are the exceptions** (V2.20): an axis reduce forwards the pyramid, so `load → Z-Project → Stitch` keeps its coarse levels and scrubs |
| **Which order — Stitch→Z-Project, or Z-Project→Stitch?** | Both stream at the ideal cost (every source voxel read once) and both keep the pyramid, so this is a question about the *numbers*, not speed. With blend `overwrite` or `max` the two are **bit-identical**, always. With `feather`/`mean` they agree exactly as long as overlapping tiles differ only by a **z-independent** factor — vignetting, exposure, gain all cancel — and diverge when they disagree *as a function of z*: measured on a ±0.45-z-step per-tile focus offset, 8% of overlap pixels differ (peak 3% of range); on 5% independent per-tile noise, 41% differ (peak 1.6%). The direction is fixed by convexity — `Z-Project(Stitch) ≤ Stitch(Z-Project)` — so projecting **last** averages the tiles before taking the max and suppresses independent noise in the seams, while projecting **first** takes each tile's best focus and then averages, which is brighter there. Outside the overlaps they are identical either way. Prefer **Stitch → Z-Project** unless you specifically want per-tile best-focus |
| **Z-Project on a Stitch hangs** (fixed in V2.20) | it did, and badly. The projection tiled the mosaic, and each of its tiles re-stitched the whole canvas from the source planes without caching — `n_output_tiles × Z × n_positions` full plane reads where `Z × n_positions` was needed, a **~350× multiplier** on a 26×26-tile mosaic. Two smaller faults rode along: a windowed stitch also read every tile lying *before* the window (only the far edge was checked), and the projection had no pyramid, so the Viewer could only read level 0. All three are fixed and the numbers are unchanged — level 0 is bit-identical. If you are on an older build, project **before** stitching (Z→1 per tile, then one mosaic) as the workaround |
| Viewer went black after docking/undocking | the GL context was recreated; it rebuilds and replays automatically. `NODELAB_GL=0` forces the CPU path |
| **Text drawn over the image — region ids, track ids, pane names, the scale-bar label, the `SOLO` chip — shows as white blocks with black stripes**, while some other labels are fine | fixed 2026-10-02. The GL image surface uploaded planes with a 1-byte unpack alignment and never put the default back; Qt's text engine shares that context and uploads each new glyph into its glyph cache assuming the default, so every glyph first drawn *after* the first frame landed sheared and stayed that way for the session (glyphs cached before the first frame were fine, hence the mix). The alignment is now restored after every upload. On an older build, `NODELAB_GL=0` (CPU path) renders text correctly |
| **An Overlay draws on the first frame and vanishes on every other one** | fixed 2026-09-14. The secondary has a **single timepoint** — a reference snapshot, a mask, a brightfield context shot — and T was paired strictly by index, so primary `t=0` matched it and `t=1…N-1` matched nothing; an unpaired frame draws nothing, by design. A still is now **held** across every primary frame, which is what the Z axis has always done with a single-plane secondary. The node card says so (`… HELD across all N primary timepoints`) so a still that legitimately does not move is not mistaken for a broken overlay, and `Time shift` goes inert — there is no second frame to shift to. **Merge Channels** had the same shape of bug (the merged channel read as zeros after frame 0) and is fixed with it. A secondary with *several* timepoints but fewer than the primary is still genuinely unpaired past its end, and still says so: that is a mismatch, not a still |
| **Clicked a node fed from a per-channel output and the viewer went black** saying `no image on this output` — then showed fine on the second click | fixed 2026-08-15. The click pulled with the channel indices active on the *previously* viewed node; a per-channel `ChN` tap output has one channel, so with only a high channel toggled on every requested index was stale and the display request came back empty (the data itself was always fine). A request whose every channel is stale now falls back to the cursor channel, so the first click shows the image |
| **Loading a file or clicking from node to node switched one or more channels off** (or left a channel button lit over a picture without it, or a channel at the wrong contrast) | fixed 2026-09-30. The strip switched a channel on only the *first* time its name was seen in the session, so 3-channel node → 1-channel tap → 3-channel node came back with two channels off, and a new file whose channels shared names with an earlier one arrived the same way. Now **every channel is shown unless you switched it off yourself** (that choice is remembered by channel name, across nodes); channels switched on by a node change have their planes fetched at once; and a node whose data changed under the same card (rewired onto another file, another Split branch) drops its cached LUT and auto-contrasts afresh. *File → New* / *Open* starts the Viewer clean. Export Movie's *link to Viewer* now captures only windows you **set** (drag or typed value); a channel you never tuned uses the movie's own auto contrast |
| First pull on a big ND2 is slow | Access on that card is set to **Auto** or **Ingest**, either of which copies the file to a `.b2nd` store before serving it (later pulls reopen the store lazily). The default, **Direct**, skips this entirely — it opens in seconds regardless of file size ([§4](#loading-a-file--the-access-mode)). Switch the card's Access back to Direct if you would rather not pay for the copy |
| **"The following file is too large to open"**, or an ingest that runs for hours and then fails | Access set to **Ingest** (or **Auto**, which decided to ingest) on a file that does not fit the drive. Auto checks free space before starting, so this means either the card was forced to Ingest by hand, or free space dropped after Auto already committed. Either way: an ingest writes a second copy — roughly 0.6–0.8× the source — and it has to fit. A 453 GB series needs ~340 GB of free space; on a 931 GB drive already holding the file, it cannot. The symptom of running out is a **torn store**: the next open refuses it ("was never finished writing") and starts the whole copy again. Set the card's **Access** to **Direct** — the default, and what a fresh card would already be using ([§4](#loading-a-file--the-access-mode)) — it reads the ND2 in place, needs no free space, and opens a 453 GB file in ~3 s. Delete the abandoned `<file>.b2nd_store` folder to get the space back |
| Tuning a parameter on a long series is painfully slow | press `F9` — pulls then analyse only the frames you picked, or the one you are on ([§6](#troubleshooting-mode-analyse-the-frames-you-pick--f9)), typically T× faster |
| Under `F9` every cursor move still takes seconds, and the Viewer is what freezes | the frame itself computes in a fraction of a second; the time went into colouring the result. A noisy threshold labels tens of thousands of specks, and the Viewer's palette (one colour per object, neighbours kept apart) was built on the GUI thread per delivery. Since 2026-10-08 that pass is ~4× faster and is skipped above 10 000 objects, so the stall is bounded at about a quarter of a second — and a threshold that produces that many objects wants a higher level or a size filter anyway |
| The whole interface lags or freezes while a pull runs, worst on a big workstation | the engine's workers are Python threads inside the GUI process and every one of them competes with the interface for the GIL. On an 80-core machine the old default (`cpu_count-2` = 78 workers) froze the window for half a minute at a time without making the pull any faster; the default is now capped at 8 (`NODEGRAPH_WORKERS`), and the display decoders likewise (`NODELAB_DISPLAY_WORKERS`). If you had set `NODEGRAPH_WORKERS` high yourself, lower it |
| Tracks/time reductions look empty or trivial, and the canvas has an amber frame / `TROUBLESHOOTING MODE` badge | troubleshooting mode is on and only one frame is scoped. Ctrl+click a few T boxes so the tracker has a series, or `F9` to leave the mode |
| A tracker under `F9` links across the wrong gaps | the picked frames are the whole series as far as the graph is concerned — unpicked ones are absent, not empty. Pick a contiguous run (ctrl+drag), or leave the mode for real numbers |
| A table's `t` column reads 0 for a frame you know is 57 | same — under `F9` the payload holds that one frame and numbers it from 0. The status bar names the real frame |
| Console shows a `mojibake`/`UnicodeEncodeError` running the gates | prefix `PYTHONUTF8=1` (Windows cp1252 vs the `µ`/`σ`/`↔` glyphs) |
| Re-pulling recomputes a chain you expected cached | an ancestor was evicted by the memo's byte budget; eviction only costs a recompute, never correctness. Raise `NODEGRAPH_MEMO_BYTES` if you have RAM |
| A 3D node is far slower than expected, and slows further as you add timepoints | its volume exceeded `NODEGRAPH_CACHE_BYTES / 2`, so it fell back to realizing the whole series instead of the one volume you are looking at. Raise the budget above `2 × z × y × x × 8` bytes (§6) |
| The machine is pegged / you want the old single-threaded behaviour | `NODEGRAPH_PARALLEL=off`, or cap it with `NODEGRAPH_WORKERS=4`. Results are identical either way |
| Suspect a parallelism bug in a result | re-run with `NODEGRAPH_PARALLEL=off` and compare — they are asserted byte-identical, so any difference is a real bug worth reporting |
| Numbers shifted in the last ~7 digits after a config change | `NODEGRAPH_FLOAT32=1` is set; it is a genuinely different (single-precision) computation, not just a faster one |
| `serialtrack` seems hung | it is 1–2 orders of magnitude slower than the other linkers (≈8–18 s on 1k–15k detections) |
| An old `.nd2s_pipeline.json` will not open | that is the retired first-generation format; it is not supported and no importer exists |
| **LabLink**: a session fails to open with `open_timeout` / `worker_exited` | the hub could not start the worker. Its `detail` carries our stderr — usually a missing dependency or the wrong interpreter. Check the workflow's `command` names an **absolute** python path (the hub runs it with no shell and will not find a virtualenv), then `python nd2studios_worker.py --print-hello` on that machine |
| **LabLink**: `bad_recipe` naming a node and a socket | tier-2 validation refused it. The message says which of the four it is: a knob's socket does not exist, its `unit` disagrees with the socket's, a mode value is not a real choice, or an output kind we cannot produce. Fix the manifest — the hub's `--check-config` cannot catch these, which is why it says so |
| **LabLink**: `bad_recipe` about a 2D/3D lever | a node with a `dim` lever does not set it. Left unset it runs the default on whatever arrives, so a z-stack would be processed plane by plane and look plausible. Set `modes.dim` in the graph |
| **LabLink**: a knob appears to do nothing | almost always `kind` — `"param"` writes the node's params and `"mode"` writes its modes, they are read from different places, and the wrong one is a silent no-op |
| **LabLink**: a session dies mid-run with `silence_timeout` | the worker emitted nothing for the recipe's `silence_timeout_s`. Ours beats every few seconds, so this means a single node genuinely blocked longer than the limit — raise `limits.silence_timeout_s` for that workflow rather than lowering it, and consider a Dock before the expensive node |
| **LabLink**: a cancel did not stop anything | the worker's cancellation is cooperative **at node boundaries** only. A long single node runs to completion or is killed by the hub's ladder; there is no third option, and the worker advertises exactly that. The desktop app stops sooner (also at progress ticks), deliberately — the worker keeps the one path it claimed in `hello` |
| **LabLink**: every long poll looks like a dead hub | a client socket timeout at or below the hub's `longpoll_max_s` (25 s) trips on its own successful waits. `HubClient` clamps above it; a hand-rolled client must too |
| **LabLink**: a result never arrives although the run said `done` | it was declared `policy: "pull"` and is held on the hub on purpose (a 3 GB label volume should not cross the network by default). Call `pull()`, then fetch by `returned_as` |
| **LabLink**: `missing_metadata` naming a field | the file is fine; it omits something the recipe's graph derives from. `error.fields` names them. A µm-denominated knob needs `pixel_size_um` to become pixels at all, so this is refused rather than run with an invented value — supply the fields in the sidecar (the dock prompts) or pick a file that carries them |
| **LabLink**: a knob is greyed out in the dock | its `applies_when` is unmet — the area knobs are read in 2D and the volume knobs in 3D. Change the controlling knob and it enables. Pinning it anyway would be refused by the hub, not ignored |
| **LabLink**: the second run is as slow as the first | the session was not reused. The button should read *Run again (warm)* and the log should report steps served from the cache; if it says *Run on the hub*, the previous session ended (look for `session_gone`/`worst_exited` above) and the cache went with it |
| **LabLink**: a preset applies but some knobs are missing | the recipe changed under it — a recipe has no version, so an operator can rename a knob or narrow a bound. The log names every knob that no longer fits rather than dropping it silently |
| **LabLink**: *Promote to recipe…* says it cannot find the parent | promoting needs the parent recipe's **graph**, and a hub publishes a recipe's knobs but never its graph. Put the recipe directory in `~/.nd2studios/lablink-outbox/` and it will work |
| **LabLink**: a generated recipe is refused for a knob name declared twice | two nodes with a 2D/3D lever both want to be called `dim`. The dialog disambiguates as a set (`dim`, `tophat_dim`); a hand-edited name can still collide |
| **"Page Input is not bound to an upstream Output"** | its Source names no Output a page before it offers — the Output was renamed or deleted, its page was deleted, or the source page comes later in the order. Pick the source again in Properties, or click *Bind to …* in the Ready-to-run block, which lists every unbound Input; the card itself reads `Input · (unbound)` in red |
| **I loaded an image and the canvas jumped to another page** | By design (V4.00): a loaded image always lands on the **Image Input** page — the canvas switches there — and is published as a Page Output named after the file. Go back to the page you were on: a new downstream page starts with a Page Input reading it, and an existing empty page gets one the first time you open it |
| **A Refinement page is empty and I cannot get the image into it** | Load the image first (it is published on Image Input), then open the page — it gets a bound Page Input; or place a Page Input from the palette's **Pages** band, which binds to the nearest named Output. Nothing to bind to yet? *Go to Image Input* under its Source menu |
| **The Viewer disappeared when I opened the Analysis page** | By design (2026-11-05, the Analysis workspace): on a figure page the docked Viewer, Playback and Channels step aside so the page has the whole centre, the Nodes panel shows the figure's Sources and the Properties panel the Figure widgets over the selection's properties. Show any graph page and they come back at their old size. To keep a Viewer beside the figure, pop it out (⇱ on its title bar) before opening the page — a floating Viewer stays |
| **The start card covers my page / will not go away** | Its **✕** (top right) or *Start empty* hides it for that page; File → New brings the cards back. On a Refinement, Processing or Analysis page it is a banner along the bottom edge, below the page's Page Input |
| **I lose track of my pages** | Use the **tabs** along the top of the canvas — a row of page kinds, and under it the pages of the kind shown (drag to reorder, ✕ to close a tab you do not need on screen) — and the **Pages** panel (View ▸ Panels ▸ Pages): every page by kind, each with its nodes in data-flow order and its Outputs highlighted by variable name |
| **A wire is tinted by a channel but its sockets just say `data`** | Fixed (V4.00 step 11g): a stream carrying one (or some) of the file's channels names it on every Dataset socket downstream — `Cy5` on a generic socket, `raw · DAPI` on a named one (§4 *A stream knows where it came from*). A full bundle keeps `data` / `out`; a graph saved by an older build regains the names on its first pull |
| **Masks for each channel went through one Page Output and every stream on the next page says the same channel** | Fixed (V4.00 step 11h): each item of a several-item Output is its own wire's channel on the next page — on the cards' `out` too, not only their input rows |
| **Downstream of my `m1` position the cards say `m0`** | Fixed (V4.00 step 11i): a one-position stream used to be named by its index in itself — always 0. It now carries the index it had in the file (`position_index`, written when M is first narrowed), so it reads `m1` on every later page |
| **I made an Output per position and they are all `out`, `out2`, …** | A Page Output takes its first wire's name while it is still that placeholder (V4.00 step 11h): wire `1 · B03` in and it reads `B03`; the next page's cards read `B03` too. Type a name in its Name field to call it anything else — your name is kept, and later pages follow a rename |
| **I only want a node's mask (or its labels, or its table), not the image with it** | Wire the card's part socket — `mask only`, `labels only`, … under `out` — instead of `out` (§4 *One kind of data at a time*). A mask arrives as a 0/1 image; `image only` drops every layer. The sockets appear when the output carries more than one kind of data |
| **I want to hand several things to the next page under one name** | Wire them all into one Page Output (a slot appears under the last one wired) and name them in its **Items** field; the next page's Page Input offers each on its own `item · …` socket |
| **A Page Input's `item · …` socket disappeared** | That item was unwired from the Output it reads, or renamed in the Output's **Items** field — a wire from the old socket no longer resolves. Rewire it from the socket the item has now |
| **Muted is greyed out, or `M` leaves a node on** | That node changes the kind of data — it adds a mask, labels, points, tracks, table columns or a picture — so muted, whatever reads that downstream would get nothing (V4.00 step 11e). Hover *Muted* for the reason; mute a filter instead, or delete the node |
| **My Page Output's name changed to `raw2`** | Another Output in the workspace already has that name — variable names are unique across the pages, so a Page Input's Source menu never lists two alike. Rename either Output |
| **Changing a linked page asks me a question** | Its graph is its master's: *Make unique*, *Keep the change on this page* (a modified linked page that still follows the master's other edits) or *Add it to the master, switched off*. Cancel changes nothing (§2 *Linked pages*) |
| **A node I added on a linked page is switched off on the master** | You chose *Add it to the master, switched off*: the master and its other linked pages compute as before. Switch it on for another page from the Pages panel |
| **I closed a page tab and the page is gone** | It is not: closing a tab keeps the page. It is in the **Pages** panel (*tab closed*, in italics) — click it to show it and bring its tab back; or click its kind's tab when every page of that kind is closed |
| **NodeLab closes by itself right after starting** (the terminal shows nothing, or only *Could not parse stylesheet of object QLabel*) | Fixed in V4.00 step 11d. Restoring a panel layout saved by an earlier build — one without the Playback and Channels panels — crashed inside Qt on Windows; the new panels are now placed after the rest of the layout is restored. The stylesheet line was a separate, harmless warning from a label on the LabLink tab, also fixed. If a launch still closes, run `.venv\Scripts\python.exe -X faulthandler run.py` and send the trace it prints |
| **The Viewer's M/T/Z strips or the histograms are gone** | Since V4.00 step 11d they are panels of their own — **Playback** and **Channels** — under the Viewer by default. A closed one comes back from View ▸ Panels; View ▸ Reset layout puts both back under the Viewer |
| **A refinement node seems to work on the first channel only** | Every refinement node works on every channel of the Dataset wired into it, through a Page Input too (tested on every common refinement node). Check what is wired: a Load card's or a Page Input's **channel outputs** (`0 · GFP`, …) carry ONE channel; `image` / `out` carries all of them. Check the **Channels** panel too: a channel switched off there is left out of the composite |
| **A popped-out panel had a white border, or light bars under the Viewer** | Fixed in V4.00 (the dock's frame and the panel bodies paint the theme now). If a light edge ever shows again: View ▸ Reset layout, and report which panel |
| **My panel layout reset itself after updating** | Once, by design: V4.00 changed the default layout (the Viewer is visible from the start), so a layout file saved by an older build is set aside as `layout.json.rejected` and the new default applies; arrange the panels again and they are remembered from then on |
| **Adding, deleting or wiring a node is refused: "this page is linked to its master"** | the page is a linked copy and its graph follows the master. Make the change on the master (every linked page follows), or *Make unique* in the page switcher |
| **The first plot takes several seconds** | matplotlib builds its font cache the first time it draws on a machine; later figures take a fraction of a second |
| **A plot node refuses: needs matplotlib** | `pip install -r requirements.txt` — matplotlib is a core requirement since V4.00 |
| **A plot refuses: "column … holds text"** | a text column (a Table Concat `condition`) cannot be drawn on X, Y or Value; use it as **Group by** |
| **"the figure would be … Mpx"** | the size and resolution ask for more than 100 Mpx — usually a typo such as 6000 dpi; lower Width, Height or Resolution |
| **Table Join refuses: "the join is ambiguous"** | the other table holds a key more than once — On `id` where ids repeat per frame, or a per-object table joined On `m_t`. Pick a finer On, or summarise the other table with Table Aggregate first. A **background** region joined On `m_t` is the usual case: objects split the frame-minus-objects mask into pockets, so Connected Components makes two background rows in that frame — set its Regions to **whole** |
| **Table Concat refuses: "the inputs mix 2D (per-plane) and 3D tables"** | one input was segmented in 2D and another in 3D, so their `z` means different things; use the same 2D/3D lever on every branch |
| **A recipe published from an Analysis page fails on the worker with an unbound Page Input** | it was published before V4.00 step 10, as the page alone. Publish it again: it now carries every page it reads, as one graph |

---

## 19. Verifying a build

```bash
PYTHONUTF8=1 python -m nodegraph.selftest                        # headless core → 58 groups
PYTHONUTF8=1 python scripts/_nodelab_v2_phase5_probe.py out.png  # driven GUI probe
PYTHONUTF8=1 python scripts/_hotreload_probe.py                  # live per-node reload (§12d)
PYTHONUTF8=1 python scripts/_catalog_snapshot.py check           # the catalog is unchanged
python nd2studios_worker.py --print-hello                        # LabLink mode is servable
```

The `--print-hello` line is the cheapest check that this machine could serve LabLink at all:
one JSON handshake naming the worker, the graph format and every optional dependency. The
protocol's own gate is `test_lablink` inside the self-test above (offline, no hub needed);
proving it against a real hub is `python -m lablink hub doctor`, which spawns the worker and
runs one whole session — see [§17b](#17b-lablink-mode--serve-the-lab-or-send-work-out).

The first three must end in `ALL NODEGRAPH SELF-TESTS PASSED` / `ALL PHASE-5 GUI PROBES
PASSED` / `All live per-node reload probes passed.`; the fourth in `CATALOG IDENTICAL`.

**The catalog snapshot** is the gate for anything that moves node definitions between modules.
It compares every op key, in registration order, against `scripts/catalog_baseline.json`:
socket-by-socket and field-by-field, including units, derives, defaults, layer/path/pick
annotations and hover prose, plus each node's modes, footprint, domain declarations and wired
compute. A refactor that drops one socket's `unit`, reorders a pair, or attaches the wrong
compute is invisible to a test that only runs a few nodes — this catches it. Re-bless it with
`save` **only** when a catalog change is intended.

**The reload probe edits real node source on disk** (`nodegraph/catalog/enhance/gamma.py` and
a shared helper) to prove an edit goes live, and restores both byte-for-byte from a `finally`,
including after a failed assertion. If it reports anything other than `every edited file
restored byte-for-byte`, check the working tree before running anything else.

**The run-policy matrix.** The engine's execution policy is configurable (§6), so the
selftest is expected to pass under each setting — and `test_parallel` asserts serial and
parallel results are byte-identical, so a divergence fails the gate rather than becoming a
silent numerical difference:

```bash
for cfg in "" "NODEGRAPH_PARALLEL=off" "NODEGRAPH_PARALLEL=thread" \
           "NODEGRAPH_PARALLEL=process" "NODEGRAPH_FLOAT32=1"; do
  env $cfg PYTHONUTF8=1 python -m nodegraph.selftest >/dev/null && echo "ok: ${cfg:-default}"
done
```

Heavier, not in the fast gate:

```bash
python scripts/_ingest_nd2_smoke.py            # a real ND2 end-to-end
python scripts/_bench_provider_granularity.py  # the storage-layout keystone benchmark
python scripts/_bench_ccl_watershed.py         # CCL / watershed cost
python scripts/_nodelab_v2_shot.py out.png     # one offscreen render (--welcome for launch state)
```

**Adding a node?** Read the **`wire-node-v2`** skill for the concepts, then follow
**`build-node-v2`** for the procedure. Both gates above are that procedure's exit criteria.

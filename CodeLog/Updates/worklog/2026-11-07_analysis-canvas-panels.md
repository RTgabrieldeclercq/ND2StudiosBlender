# Analysis canvas: panels on the page, ⋯ on every live item, live charts, chart popovers, context menus, guides

- **Date:** 2026-11-07
- **Author:** Gabriel Declercq
- **Branch:** analysis-canvas-v2 (on origin/Blender @dd17cab)
- **Base:** dd17cab

## What changed

**The interactive HTML page.** Every live image and every chart on the exported page has a
**⋯** in its top-right corner (also the right-click) that lists what it can do. For an
image: **Playback** (scrub and play M / T / Z), **Channels & LUTs** (a histogram per channel
with its window, gamma and colour), **Overlays** (the layers and their looks), **View &
export** (fit, 1:1, save PNG, scale bar, timestamp), the pixel readout, split channels,
fit / 1:1 / save PNG. A panel opens as a **floating card** beside the image — dragged by
its header, closed with ✕. The controls are now built as *panels for a group of viewers*
(`ND2V.panels.<kind>(group)`, `ViewerGroup`): the standalone viewer page stacks them in
its side bar as before (Overlays collapsed under a ▸), the figure page opens them from the
⋯ menu, and a **panel placed on the page in the editor** (`fig.panels`) is built once for
every live item it drives — one Playback strip scrubs a labels image and a tracking image
of the same frames together on every axis they share (the frames the images have in
common; an image without that axis stays put), one Channels panel re-windows them all.
Charts are **drawn live** by the page from their geometry (`ND2V.ChartView`, SVG in the
item's rect — the same marks the editor paints; the page's own SVG no longer carries
them, only their letter): hover a marker for its values and object id, click a legend
entry to hide that series, ⋯ downloads the values (CSV, embedded) or the chart as SVG.
The page's look is refreshed (menus with ticks, a sheet with the page's dark flag, the
cards, the ⋯ button). `figure_html` carries `panels`, each chart's `csv`, the page's
`font` / `dark`, and the colour-map LUTs.

**Panels on the page** (editor). A new item kind `panel` (`panel.kind` playback /
channels / overlays / view, a title, the axes a Playback offers, fps) and a new link kind
`drive` (`{panel, items}`, one per panel, images only) in the schema, with the lookups
`drive_link` / `panel_targets` / `panels_of`. The *Controls* group of the Figure widgets
places them (linked to the selected image when there is one). A panel item paints a
likeness of the HTML panel in the viewer's dark theme — the strips of the linked images'
axes with the page cursor on them, the channel chips with a coarse histogram, the
window and the gamma curve from the leader's render — so the page looks like the export;
PNG / PDF / SVG exports paint nothing in its rect. The **port** on its right edge starts a
link drag (a cyan curve follows the pointer; dropping on an image links them); the
drive links show as cyan **connectors** from the port to each image (editor furniture,
never exported; right-click → unlink). Properties shows a *Drives* box (one checkbox per
image) for a panel and the drive link under an image's Links. Deleting a driven image
drops it from the link; deleting the panel drops the link.

**Charts, directly.** Double-click a part of a chart to edit that part in place
(`chart_popover.py`): the x or y axis card holds what the chart reads (source or data
entry), the table, the column the axis stands for, label, log, range (y adds the error);
the title card the title and the kind (and sub-kind); the legend card show / where / group
by / colour by / replicate; the plot card draw mode, error, fit, test, bins, colour map.
Every control is the Properties form's own (`props._control`), so edits commit with undo;
the card rebuilds on `document_changed` (a kind change shows that kind's fields), closes
on Esc, ✕, a click outside, when its item goes or the editor rebinds. It is a frameless
Tool window, not a `Qt.Popup`: a popup closes itself whenever focus moves, and every
commit rebuilds the Properties form (found by the probe). `ChartItem.region_at` names the
regions; the scene's `item_double_clicked` carries them.

**Chart look.** `chart_geometry` draws open spines (left and bottom only, a `spines`
segments mark; the `axes` rect mark keeps its role with no stroke) and a faint horizontal
grid under the data by default, markers with a thin halo in the page colour
(`stroke_pt`), bars without an outline; a heat map and a hexbin stay boxed. The page gets
`spines` (open / box) and `grid` ("" / x / y / xy, a bool is accepted) with validation and
two rows in the page form.

**Canvas.** Right-click menus for images (zoom-in, twin, colour bar, histogram, legend,
movie, *Link to a panel* with the existing panels ticked and *New … panel*, share display
range on a multi-selection), charts (the five cards, filter / summarise), panels (drives,
kind), tables, everything (bring to front / send to back, duplicate, delete) and the
page (add, fit, 1:1, select all, re-letter, preview). Alignment **guides** while dragging:
cyan dashed lines where the dragged item's edges or centre line up with another item's
or the page's within 0.4 mm. The toolbar is grouped with separators; ▶ Preview sits
before Interactive HTML and says it is off while editing so the links stay visible.

## Why

Asked for: *every overlay in the HTML viewer needs a triple dot in its top right corner
which asks what this viewer can do — the Playback panel, the LUTs histogram panel, etc.; a
Playback panel can be tied between multiple overlays so they play at the same time (two
page outputs showing a label and a tracking of the same M frame linked to a single
playback panel, so when the HTML is exported the sliders move both in all axes they
share); the preview must look like what is exported, and is off at the start because the
user drags panels to link outputs and the link must show in the editor but not in the
output; make the analysis canvas neater; the plot must be directly interactable —
double-click an axis to change what it stands for and which page output it reads; plots
and widgets more professional.*

Design calls: **panels are items with a link**, not a per-image setting, because the
user's description is of a thing placed on the page and wired to several outputs — the
same model as a zoom link or a LUT share, so Properties, undo, delete and the file all
already know it. **One builder per panel kind for a group of viewers** rather than a
viewer owning its controls: the standalone page, the ⋯ cards and the page panels are then
the same code, and "all axes they share" is one function (`sharedFrames`: the intersection
of the frames the images offer, the union when nothing is common). **Charts drawn live
from the geometry** rather than from the SVG: the geometry already carries every mark in
page millimetres with its series index, so hiding a series or hovering a marker costs
nothing and the picture stays byte-for-byte the editor's. **The popover reuses the
Properties controls** so there is one commit path and one set of choices. **Open spines
and a y grid** are what journals print; the boxed look stays a page option.

## Files

- `nodegraph/figure/schema.py` — `panel` item kind, `PANEL_KINDS`, `drive` link, one drive per panel, `drive_link` / `panel_targets` / `panels_of`, page `spines` / `grid`
- `nodegraph/figure/charts.py` — open spines, grid modes, marker halos, bar outlines off
- `nodegraph/htmlview/viewer.js` — **rewritten around panels**: `Strip` on a target, `ViewerGroup`, `playbackPanel` / `channelsPanel` / `overlaysPanel` / `viewPanel`, `floatCard`, the ⋯ menu (`popMenu`), `ChartView`, `mountFigure` with `fig.panels`
- `nodegraph/htmlview/viewer.css` — the refreshed look, cards, page panels, ⋯, live charts; and a fix: `.nd2v-fig-item .nd2v` never matched (the live item div *is* the `.nd2v` element), so every live item shorter than 480 px was stretched to the viewer's `min-height` — now `.nd2v.compact { min-height: 0 }`
- `nodegraph/htmlview/page.py` — the sheet, `dark`, the help line
- `nodelab_v2/figure_editor/chart_popover.py` — **new**
- `nodelab_v2/figure_editor/items.py` — `PanelItem` (the likeness, the port, the link drag), `LinkItem` (the connector), `ChartItem.region_at` and the live-chart export skip, `FigureItem.mouseDoubleClickEvent` / guides hook, marker `stroke_pt`
- `nodelab_v2/figure_editor/scene.py` — `item_double_clicked`, `link_dropped`, `link_context`, `context_requested`, `live_charts`, the guides (`show_guides`, `drawForeground`), the link drag, `FigureView.contextMenuEvent`
- `nodelab_v2/figure_editor/panel.py` — `add_panel` / `link_panel` / `unlink_panel`, connectors in `_rebuild` / `_update_leaders`, `_panel_state`, `context_menu_for` / `restack`, `open_chart_popover` / `close_popover`, `document_changed`, `export_html` (panels, csv, cmaps, live charts), the toolbar separators, drive links on delete
- `nodelab_v2/figure_editor/properties.py` — page `spines` / `grid` rows, the `panel` fields, `_build_drives`, drive links listed
- `nodelab_v2/figure_editor/widgets.py` — the *Controls* group
- `nodelab_v2/figure_editor/charts_data.py` — passes `grid` / `spines` through
- `nodegraph/selftest.py` — **hotspot**: `test_figure_panels` appended, registered after `test_htmlview`
- `scripts/_nodelab_v2_phase5_probe.py` — the panels / connectors / menus / popover / export section in `_probe_figure_editor`
- `MANUAL.md` — §2c (the workspace paragraph, item 6, item 9, new item 9b)
- `.claude/skills/team-sync/SKILL.md` — the selftest row: a new test goes above the `__main__` guard (a `def` after it is unbound when `main()` runs; `-m nodegraph.selftest` died with `NameError` while an import-then-call passed)
- `codemap/gen/*`, `codemap/STATE.md` — regenerated

## How to verify

Show an Analysis page with an image: *Controls → Playback* places a panel linked to the
selected image; drag its port onto a second image; ▶ Preview: one strip scrubs both.
Double-click under a chart's x axis: the card lists Reads / Table / X stands for. In the
exported HTML, hover an image → ⋯ → Channels & LUTs opens a floating card; click a legend
entry on a chart. Headless: `scratchpad/build_fig2.py` writes a two-image page with a
Playback and a Channels panel and a test script, and headless Chrome reports the strips,
the group scrub, the floats, the legend toggle and the shared window with no console error.

```
PYTHONUTF8=1 NODEGRAPH_MIN_FREE_RAM=1G python -B -m nodegraph.selftest        # test_figure_panels
PYTHONUTF8=1 QT_QPA_PLATFORM=offscreen python -u scripts/_nodelab_v2_phase5_probe.py out.png
```

## Gates

- [x] `PYTHONUTF8=1 NODEGRAPH_MIN_FREE_RAM=1G python -B -m nodegraph.selftest` -> ALL NODEGRAPH SELF-TESTS PASSED (271 checks; `test_figure_panels` is the last)
- [x] `PYTHONUTF8=1 QT_QPA_PLATFORM=offscreen python -u scripts/_nodelab_v2_phase5_probe.py out.png` -> ALL PHASE-5 GUI PROBES PASSED (172 checks; the first run found the popup closing under a commit, fixed)
- [x] `python scripts/_catalog_snapshot.py` -> CATALOG IDENTICAL — 146 ops
- [x] `python scripts/_codemap.py` -> CODEMAP CURRENT (one new module, `chart_popover`)
- [x] `python scripts/_sync_check.py` -> ahead 0 / behind 0 of origin/Blender before the commit, no open PR
- [x] headless Chrome on a two-image page (`scratchpad/build_fig2.py`): strips t:4 / z:2, the group scrub moves both images, a ⋯ float opens, the legend toggle hides series 1, the Channels panel windows both — no console error

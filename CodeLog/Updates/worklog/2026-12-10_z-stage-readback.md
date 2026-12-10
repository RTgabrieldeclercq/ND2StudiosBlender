# Z stage readback

- **Date:** 2026-12-10
- **Author:** Gabriel Declercq
- **Branch:** z-stage-readback
- **Base:** analysis-canvas-v2 @ 9a49b31 (stacked; that branch is 1 ahead of origin/Blender @ dd17cab1)

## What changed

ND2 ingest now reads the focus the Z drive **recorded for every frame**,
`frame_z_um[m][t][k]`, with one `f.events()` call (`nd2_meta._frame_z_log`, carried in
`ingest.STAGE_KEYS`). Measure's `stage_z_um` column and the Viewer's hover readout both use it.

- **Measure:** in all three branches (point, label, pixel), `stage_z_um` is now the recorded
  focus of the row's own position, timepoint and slice. A fractional centroid gets a linear
  value between the two neighbouring recorded slices. Where the file logged no frame, the
  column falls back to the planned focus, as before.
- **Hover readout:** now shows `stage x …, y …, z … µm`. It calls the same function as Measure,
  `placement.stage_position_um` (moved out of `measure._stage_position_columns`, which now
  delegates to it). So a hovered pixel and its Measure row report the same three numbers. When
  there is no per-frame log, the line ends in `(planned z)`.

That shared function changes what the hover shows for X: it now runs image +x along stage
**−x** (`DEFAULT_FLIP`), as Measure, Stitch and Overlay already did. The hover's old private
copy ran +x along +x.

The new key follows the existing metadata families:

- **Per-M:** it is a member of `PER_POSITION_KEYS`, so it is subset, bundled, retired by
  Stitch and the canvas, and dropped by `crop_region`.
- **Per-T:** `time_subset` reindexes its middle level, and `drop_time_lists` drops it on a
  temporal stack.
- **Per-Z:** `z_home_after` reindexes its inner level, for Crop, Select Plane and Trim.
- **Chain onto T:** `chained_metadata` concatenates it per position, then applies the
  interleave order.
- **Solo-scope Z pin:** `pinned_seed_metadata` re-subsets the Z-indexed keys (`z_home_index`
  as well). Before this, a Z pin left them whole.

The reader takes the log only when its shape is exactly `[axes.m][axes.t][axes.z]`. That
covers Z-project, which leaves an inner list longer than `axes.z = 1`, so the stale log is
refused.

## Why

The request: make the Z stage position from the metadata available on hover and in Measure.
Measure already had a `stage_z_um` column, but it came from `stage_z_um[m]`, the **planned**
focus of the XY loop. NIS reads that once per position, and it equals the readback only at
T=0. Measured on the lab's files, recorded minus planned:

| file | drift |
|---|---|
| WellA3 GFP | −6.4 µm by T8 |
| WellA3 640 (mid-stack) | −4.8 µm |
| CRC Run 3 TFM, position 0 | +9.9 µm at T9, +12.2 µm at T18 |

Perfect Focus causes it, by re-finding the coverslip at every visit. Inside a stack the
readback steps with the slice: linear to 0.04–0.07 µm on the 640 file, 0.26–0.43 µm off a
straight line on Run 3. That is why the log is kept per slice, not as one value per stack.

**Size:** 40k values for the 640 stack, 216k for the 453 GB CRC file. Each node's output
fingerprint hashes the whole list: about 37 ms on the 640 stack and 195 ms on the CRC file, per
compute. A NumPy array would hash in 0.5–3 ms, but every metadata subset helper tests
`isinstance(list)`. An array would skip those helpers and leave a stale log behind, so the
cost was accepted.

**Hover XY:** the handedness fix came with the sharing. Measure's handedness was validated on
1189 cross-field IL-8 bead pairs, and the microfluidic overview fit confirms
`X = x − (col − c)·px`. The hover's old copy put a cell up to half a field from its own
Measure row.

## How to verify

- `PYTHONUTF8=1 .venv\Scripts\python.exe -B -c "import nodegraph.selftest as s; s.test_frame_z_log()"`
- On a real file: load `Downloads\WellA3_Time00000_ChannelGFP_Seq0002.nd2` and hover the
  image at T0, then at T15. `z` moves (m0: 5999.74 → 5994.38 µm), while the planned focus
  stays at 5999.74 µm. Measure (point or label) on the same file writes the same `stage_z_um`
  per row.
- Headless reader check, used while building this: `read_nd2_metadata_extended()` on the GFP,
  640 and Run 3 Seq0001 files gave a complete log (0 unrecorded cells), read in 0.11, 0.39 and
  0.15 s.

## Gates

- [x] `PYTHONUTF8=1 python -B -m nodegraph.selftest` -> ALL NODEGRAPH SELF-TESTS PASSED (exit 0; new `test_frame_z_log`)
- [x] `PYTHONUTF8=1 python scripts/_nodelab_v2_phase5_probe.py out.png` -> ALL PHASE-5 GUI PROBES PASSED. The process then
      exited 139 inside the final `os._exit(0)`: the known Windows teardown race, recorded in five earlier worklogs.
      P3 now asserts that the hover's stage part equals `stage_position_um`, that ten pixels right moves stage x toward −x,
      that `z` is the recorded focus, and that `(planned z)` shows without a log.
- [x] `python scripts/_catalog_snapshot.py` -> CATALOG IDENTICAL, after `save`. The only diff was Measure's description,
      which now says what `stage_z_um` is.
- [x] `python scripts/_codemap.py` -> CODEMAP CURRENT. WF-07 was re-read, extended with `STAGE_KEYS` / `frame_z_um`, and
      blessed. All 140 catalog `fp` values moved because their import closure includes `metadata.py`; `params_read` is
      unchanged (the same 20 nodes lack it before and after).
- [x] `python scripts/_node_synopsis.py` -> SYNOPSIS CURRENT, after `write`. Only Measure changed.
- [ ] `python scripts/_sync_check.py` -> run before push.

Hotspot files touched: `nodegraph/selftest.py`, `codemap/gen/*`, `scripts/catalog_baseline.json`.

## Not done / follow-ups

- **Half-pixel XY bias in the shared arithmetic.** `stage_position_um` places pixel *i* at
  `corner + i·px`, so pixel 0's centre lands on the field EDGE: half a pixel off, 0.86 µm at
  1.72 µm/px. Measure always had this bias, and `test_measure_stage_position` pins it. The
  hover now matches Measure exactly and inherits the bias. A fix belongs in the shared
  function, with that test's expected formula updated.
- **JOBS bead files** keep their real per-frame X/Y/Z in `CustomData|X!/Y!/Z!`, and their
  frame metadata repeats the T0 list. This reader takes `f.events()` `Z Coord`. Not tested on
  a JOBS bead file: none was mounted.
- `view.overlay` / `secondary_z_index` still pair focus across files by the planned
  `stage_z_um`, not the per-frame log.

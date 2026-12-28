# CLAUDE.md

Guidance for Claude Code working in this repository. The README is the main
reference for users (options, architecture, scientific notes). This file
covers how to work on the code.

## What this is

ModelAtlasify turns numerical model output (WRF atmosphere, DWM/UMWM waves,
HYCOM ocean, alone or coupled as UWIN-CM) into Cloud-Optimized GeoTIFFs in
the native projection, quick-look maps, and a STAC catalog. Entry point:
`modelatlasify` (`src/modelatlasify/cli.py`).

## Environment and commands

- Use pixi for everything (conda-forge env): `pixi run test` (pytest, about
  2–3 min for the whole suite, which can exceed a 2-minute command timeout),
  `pixi run pytest -q tests/test_x.py -k name`, `pixi run python ...`,
  `pixi run modelatlasify ...`.
- Dependencies go in `pyproject.toml` under `[tool.pixi.dependencies]`;
  update `pixi.lock` with them.
- Pillow from conda-forge has no AVIF support: `pillow-avif-plugin` provides
  it (imported only when `features.check("avif")` is false).

## Layout (see README "Architecture")

- `core/`: model-agnostic pipeline. `processing.py` (discover → compute →
  check → GeoTIFF/maps → STAC; multiprocessing with spawned workers),
  `variables.py` (`VariableDefinition` + registry), `catalog.py`, `storage.py`
  (local or S3), `validation.py`.
- `models/<name>/adapter.py`: one adapter per model (`discover`,
  `supported_variables`, `compute`, optional `prepare`). `compute` runs in
  worker processes and must not depend on earlier calls.
- `variables/*.py`: product definitions (levels, colormaps, `vectors`,
  `directions`, `transparent_below/above`, `basemap`, `levels_shift_step`,
  `max_error`). Products a map needs as inputs are added automatically.
- `plotting/maps.py`: cartopy maps. `plot_field` = per-item 500 px palette PNG
  previews (`PREVIEW` layout); `plot_composite` = 1210 px AVIF composites
  under `model-images/` (`FULL` layout). `plotting/basemaps.py`: satellite tile
  backgrounds. `plotting/animation.py`: animation/summary HTML pages.
- `geospatial/geotiff.py`: COG writer (LERC_ZSTD with the variable's
  `max_error`, else lossless DEFLATE).

## Conventions

- Tests use small synthetic model files from `tests/wrf_fixture.py`,
  `dwm_fixture.py`, `hycom_fixture.py`; no real data is committed. Add or
  update tests with every change; check that a regression test fails on the
  old code.
- Every user-visible change gets a `CHANGELOG.md` entry under "Unreleased"
  and, where behaviour or a scientific choice changes, an update to the
  README's options or "Scientific notes" section.
- Directions: DWM writes radians counterclockwise from east, direction waves
  travel *to*, earth-relative. Published as CF "from" degrees clockwise from
  north: `(270 - degrees(d)) % 360`.
- Colour scales use `BoundaryNorm` with one colour per interval; per-run
  adapted levels (e.g. t2m, shifted in 5 C steps to fit d01 at the first time,
  separately for each `--plot-sub-areas` area) are passed to workers as
  `run_levels[(run_id, var, area)]`.
- OLR maps draw OLR only up to `OLR_CLEAR` (190 W m-2, a 240 K black body)
  over satellite imagery, with a light green coastline on top.
- Domains can cross the antimeridian (the Pacific NW d01 spans 170 E–120 W):
  anything working in lon/lat or Web Mercator must handle that.
- Spelling in user-facing text follows the existing style ("colour").

## Git and PRs

- The user (GitHub `brandonwkerns`, repo `uwincm/model-atlasify`) opens and
  merges the pull requests. Work on a feature branch from an up-to-date
  `main`; commit and push only when asked.

## Testing on real data

A real coupled run (WRF d01/d02 + DWM) is at
`/home/disk/orca3/bkerns/models/uwincm-pac-nw-storms/run`. The full atlas:

```bash
pixi run modelatlasify /home/disk/orca3/bkerns/models/uwincm-pac-nw-storms/run \
  --output /home/disk/orca/bkerns/public_html/atlas -np 24 \
  --plot-sub-areas=pacnw,-135,-110,35,55
```

takes about 12 minutes. For a quick look at one time, symlink a few
`wrfout_d0?_<time>` files (plus the previous hour's, for interval
precipitation) and `namelist.input` into a scratch directory and run with
`--model wrf --variables <name> --no-validate` (about 10 s).

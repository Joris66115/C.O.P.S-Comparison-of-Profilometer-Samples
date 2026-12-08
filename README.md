# C.O.P.S. (Comparison of Profilometer Samples)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23010431.svg)](https://doi.org/10.5281/zenodo.23010431)

C.O.P.S. compares **before and after** surface measurements of the same samples, exported from MarSurf MfM / MountainsMap. Developed to assess whether laser cleaning (MOPA fibre laser and Nd:YAG laser) of glazed ceramic tiles damages the glaze.

For every sample, the tool aligns the before and after measurement, computes where and how much the surface changed, and reports the percentage of changed pixels. Areas with **measurement errors** can be masked by hand and are then left out of the percentages. A keyboard-driven viewer lets you browse all samples, blink between before and after, mask measurement errors, correct the alignment by hand, and flag samples.

## Quick start

Requires Python 3.10 or newer with tkinter (included in the python.org installers), numpy and Pillow (`python3 -m pip install numpy Pillow`). Then, from any folder:

```bash
python3 path/to/C.O.P.S-Comparison-of-Profilometer-Samples/run.py
```

Or, with [uv](https://docs.astral.sh/uv/) installed, run it straight from GitHub without cloning or installing anything (uv fetches Python, numpy and Pillow itself; add `@v1.7.2` to the URL to run an exact release):

```bash
uvx --from git+https://github.com/Joris66115/C.O.P.S-Comparison-of-Profilometer-Samples cops
```

A menu offers the three steps below, and folders are chosen with dialogs. Each dialog opens one level above the folder you chose last (remembered in `~/.config/cops/last-folder.json`), so neighbouring before, after and results folders are close at hand. `run.py` also accepts all commands and options shown under Usage, for example `python3 run.py view RESULTS`. The installed `cops` command (and `uv run cops`) works the same way: on its own it shows the menu.

## Installation (optional)

Installing makes the `cops` command (equivalent to `python -m profilometer_comparison`) and the tests available. The Python package inside keeps its original name, `profilometer_comparison`.

```bash
git clone https://github.com/Joris66115/C.O.P.S-Comparison-of-Profilometer-Samples.git
cd C.O.P.S-Comparison-of-Profilometer-Samples
python3 -m venv ~/.venvs/cops
~/.venvs/cops/bin/pip install -e .
```

The commands below use `python` for `~/.venvs/cops/bin/python`.

**With uv instead:** in the cloned folder, `uv run cops …` (and `uv run pytest`) creates the environment and installs everything on first use. The exact package versions are pinned in `uv.lock`, so every installation gets the same versions as the release.


**macOS tip:** keep the virtual environment **outside** folders synced by iCloud (such as Desktop and Documents). iCloud can mark files there as hidden, and Python 3.13 then skips the file that makes the package importable (`ModuleNotFoundError: No module named 'profilometer_comparison'`). uv puts its environment in `.venv` inside the project folder; to keep it outside iCloud for this project only, make `.venv` a link to a folder elsewhere, once, in the cloned folder:

```bash
uv venv ~/.venvs/cops
ln -s ~/.venvs/cops .venv
```

## Input

Two folders, **before** and **after**, in which the same sample has **exactly the same filename**. Two image types are quantified:

| Type | Filename ends with | What is compared |
|---|---|---|
| `pseudo-colour` | `-pseudo-colour-image.jpg` (full-resolution pseudo-colour export, no axes) | height, in µm |
| `true-colour` | `-true-colour.png` (true-colour view) | colour, as ΔE\*ab |

Any other export (3D views, profiles, histograms, parameter tables) can be browsed side by side in plain view mode.

For true colour, a full-resolution export **without axes** is recommended. Exports with axes are cropped automatically to the plot frame.

## Usage

### 1. Prepare (once per image type)

```bash
python -m profilometer_comparison prepare
```

Folder dialogs ask for the before and after folders. Or give everything on the command line:

```bash
python -m profilometer_comparison prepare --before BEFORE --after AFTER --out RESULTS
```

This writes a results folder with `summary.csv` (one row per sample and region), `prepare-log.txt`, and a cache for the viewer. A full-resolution pseudo-colour pair takes about 12 s (including the rotation search), so 120 samples take about 25 minutes. An interrupted run continues where it stopped. Results folders made with a version before 1.2.0 use different settings and cannot be resumed; prepare into a new folder.

**Samples without a partner.** Only files with the same name in both folders are compared. Samples that have only a before or only an after measurement are reported at the end of the run, in `prepare-log.txt`, in the viewer, and as rows in `summary.csv` with `status` `no after measurement` or `no before measurement` (compared samples have `status` `compared`).

**Measuring in batches.** You can compare the samples that are already measured and add the rest later: put the new after files in the **same** after folder and run `prepare` again with the same folders, settings and output folder. Samples that were already compared are skipped (only the new ones are calculated), masks, flags and manual corrections are kept, and `summary.csv` is rewritten with all samples.

### 2. View

```bash
python -m profilometer_comparison view RESULTS
```

| Key | Action |
|---|---|
| ← / → | previous / next sample |
| s | flag / unflag sample (saved to `flagged.csv`) |
| ↑ / ↓ or slider | change the threshold; percentages update live |
| f | show flagged samples only |
| b | blink between before and after |
| m | mask mode: click points around a measurement error on the BEFORE panel (masked areas are left out of the percentages), Enter closes the polygon, Backspace undoes a point, Delete removes the polygon under the cursor, m or Esc finishes |
| Shift + arrows | move the after image by 1 pixel to correct the alignment (Shift + Alt/Option: 10 pixels) |
| [ / ] | turn the after image by 0.05° clockwise / counter-clockwise to correct the rotation by hand |
| a | back to automatic alignment (shift and rotation) |
| click | open a full-resolution zoom window at that spot |
| e | export the current sample as a JPG figure (also in the zoom window, at full resolution) |
| g | put the sample in a group with a label, e.g. its irradiation time; a sample can be in several groups (see Groups below) |
| Shift + E | export the group(s) of the current sample, one figure per group |
| Shift + G | import the groups of another results folder (see Groups below) |
| Shift + A | export the figures of all groups at once |
| p | choose the folders with the photographs taken before and after (see Photographs below) |
| r / Shift + R | turn the before / after photo of this sample 90° clockwise |

In the difference panel, **blue** means the surface was lowered by at least the threshold (material lost), **red** that it was raised by at least the threshold (material added), **grey** that it changed by less than the threshold (no significant change), and white that there is no data. Δh = height after − height before.

The percentages read, for example, *"Whole surface: 3.21 % of the area changed by ≥ 5 µm (2.90 % lowered, 0.31 % raised)"*: 3.21 % of the measured area changed in height by 5 µm or more, of which 2.90 % became lower and 0.31 % higher. For samples with masks, the percentages leave the masked areas out, and the masked share is reported on its own line, for example *"Without masked measurement errors: 3.21 % of the area changed by ≥ 5 µm (…)"* and *"Masked as measurement error, not counted: 6.30 % of the measured area"*. Exported figures outline the masks in yellow with the legend *"masked: measurement error, not counted in the percentages"*. In a zoom window, *This region* also leaves masked pixels out.

### Groups

Samples that differ in one setting only (for example the same laser settings at 1, 2, 5 and 10 s irradiation) can be grouped and exported together.

- Press **g** on a sample, choose an existing group or type a new name, and enter a **label** such as `1 s`, `0.5 s` or `12 s`. The dialog lists the groups the sample is already in.
- A sample can be in **several groups**, with its own label in each: for example M7 in *Time series A* as `5 s` and in *Fluence series* as `0.8 J/cm²`. Press **g** again and choose another group to add it there; choose one of its groups to change its label there, or press *Remove from this group*.
- Groups are stored in `RESULTS/groups.csv` (one row per group membership: group, sample, label) and appear as `group` and `label` columns in `summary.csv`; for a sample in several groups these list all of them, separated by `; ` and in the same order (e.g. `Fluence series; Time series A` and `0.8 J/cm²; 5 s`).
- **Reusing groups** (e.g. the pseudo-colour groups for the true-colour comparison): press **Shift + G** in the viewer and select the other results folder, or pass `--groups OTHER_RESULTS` (folder or its `groups.csv`) to `prepare`. Imported memberships are added (an imported label replaces the label of the same sample in the same group); the samples' other groups are kept. Samples that are not compared yet are kept too, so later batches are grouped automatically.
- **Shift + E** exports the figure of every group the current sample is in, as `exports/group-<name>-<threshold>.jpg`: one column per sample, ordered by the number in the label (labels without a number last), with rows before / after / difference (with photographs: before photo / before / after photo / after / difference), a scale bar on every panel, the changed area, rotation and shift under each column, and a shared legend.
- **Shift + A** exports the figures of **all** groups at once, at the current threshold. Without opening the viewer: `python -m profilometer_comparison export-groups RESULTS` (optionally `--threshold 5`; default: the threshold last used in the viewer). Groups without compared samples are skipped and listed.

### Photographs

Photographs taken before and after treatment can be shown next to the measurements: the before photo above the BEFORE panel, the after photo above the AFTER panel.

- Press **p** in the viewer and choose the folder with the **before** photos, then the folder with the **after** photos (Cancel keeps the current folder, so you can set one of them later). Or pass `--photos-before FOLDER --photos-after FOLDER` to `prepare`. The folders are remembered in `RESULTS/photos.json`; the photos themselves are not copied.
- A photo belongs to a sample when its name is the sample ID (`M1.jpg`, `m1.JPG`, `M1.png`, `.jpeg` and `.tif` also work) or starts with it (`M1-before.jpg`; `M10.jpg` belongs to M10, not M1). A high-res rescan (`M35-high-res`) uses the photo of its sample (`M35.jpg`). The camera orientation stored in the photo is applied.
- **Turning a photo:** press **r** to turn the before photo and **Shift + R** to turn the after photo of the current sample by 90° clockwise (four presses bring it back). Each photo of each sample keeps its own turn, saved in `photos.json`; the original files are not changed.
- Samples without a photo show *no photo*. After choosing the folders, the status line tells how many samples have a before and an after photo.
- Exported figures (**e**, zoom **e**, **Shift + E**, **Shift + A**) include the photographs, turned as in the viewer. Photos have no scale bar: their scale is not known to C.O.P.S.

### Zoom window

Click a panel to open a zoom window at that spot. The full-resolution images are loaded once (about 2 s); after that everything is instant.

| Key | Action |
|---|---|
| + / − or scroll wheel | zoom in / out: field of view 0.2, 0.4, 0.8, 1.6 or 3.2 mm (150–2400 measured points) |
| arrows | move the view by half its width |
| e | export the current view as a JPG |
| Esc | close |

The window shows the field of view, its position and the percentage of changed pixels in this region.

### Exported figures

Press **e** to save a JPG of the before, after and difference panels in `RESULTS/exports/`, for example `M17-overview-2um.jpg`. In a zoom window, **e** (or the Export button) saves the current view, for example `M17-zoom-x4620um-y4620um-600px-2um.jpg`. Large views are exported at full resolution; small views are enlarged without smoothing to at least 1000 px per panel, so individual measurement points stay visible. The figure lists the percentages of that region and of the whole sample. A small **location map** of the whole sample, with the zoomed area outlined in red (very small areas also get crosshair lines), is added below the difference panel. Every figure has a scale bar on each panel (calculated from the pixel size, so correct at any zoom), a legend (height scale, difference colours, mask outline) and a line with the alignment shift, file name, tool version and date.

Masks are stored in µm, so a `masks.json` made for pseudo-colour can be reused for true colour: `prepare --masks RESULTS/masks.json ...`.

### Plain view (any image type)

```bash
python -m profilometer_comparison view --before BEFORE --after AFTER
```

## Method

1. **Height from pseudo-colour.** The colour scale of the export (0–350 µm) is stored as a lookup table of 393 colours, about 0.9 µm per step. Each pixel gets the height of the nearest scale colour. Pixels far from any scale colour are excluded (`excluded_pct`), and pixels at the ends of the scale are counted as saturated (`saturated_pct`). Heights are therefore quantised to about 0.9 µm, and **thresholds below about 1 µm are not meaningful**. For another scale, run `make-colourmap` on a `-studiable` export.
2. **Colour.** sRGB is converted to CIELAB (D65) and compared as ΔE\*ab (CIE76). `mean_dL` shows a global brightness change, for example from lighting.
3. **Alignment.** First the **rotation around the vertical (Z) axis**, which occurs when a sample is put back into its holder slightly turned: angles from −5° to +5° are tried, coarsely (0.25° steps) on reduced images and then finely (0.05° steps, refined with a parabola), and the angle with the best phase-correlation match is used. The after image is turned back by that angle; the before image stays the reference, so masks stay valid. Only the axis-aligned rectangle measured both before and after is compared, so turned-away corners never count as change, and scale bars stay correct. The rotation (of the after measurement relative to before, counter-clockwise positive) is reported in `summary.csv` (`rotation_deg`), the viewer and every exported figure; switch it off with `--no-rotation-correction`. Then the **shift**: phase correlation runs on 4× downsampled images and is then refined at full resolution. It is repeated using only pixels that did not change much and are not masked, so changed areas and measurement errors do not pull the alignment. `align_confidence` is the peak-to-sidelobe ratio of the correlation. Unrelated surfaces give 7–8, and below 20 the sample is marked "low confidence". Alignment matters: shifting an identical surface by only 3 pixels (4 µm) already makes 3.5 % of the pixels exceed 2 µm, and leaving a rotation of 0.6° uncorrected makes 50.7 % exceed 2 µm (18.5 % exceed 5 µm), against 0.0004 % after correction.
4. **Offset and tilt.** Each scan is levelled on its own (in MarSurf), so the zero height of the before and after scans differs. A plane (offset + tilt) is therefore fitted to the height difference on the glaze pixels and subtracted. The fit is **robust**: after each fit, pixels whose residual is more than 3 robust standard deviations (1.4826 × median absolute deviation, at least 1 µm) from the median residual are left out, and the plane is refitted until that set no longer changes. The plane is then set by the unchanged surface, so a large damaged area does not make the rest of the surface look raised; this holds as long as most of the glaze is unchanged. It also undoes the offset and tilt that MarSurf's own least-squares levelling gives a scan with a large changed area. **Consequences:** a uniform loss of material over the whole field cannot be detected, only local changes. MarSurf's form removal (polynomial of degree 2) is applied to each scan before export, so a very broad, shallow change may already be partly removed from the data. This can be switched off with `--no-plane-correction`.
5. **Percentages.** A pixel counts as changed when |after − before| ≥ threshold. Height changes are split into *lowered* (material lost) and *raised* (material added). Percentages are calculated from full-resolution histograms (bin 0.05) of the overlap area, per region: `all`, `glaze` (outside the masks: the figure that is reported) and `encrustation` (inside the masks). These region names in `summary.csv` date from when masks were meant for encrustation; with masks used for measurement errors, `glaze` is the surface without masked measurement errors and `encrustation` is the masked area (its `region_area_pct` is the masked share). Masked pixels are also left out of the alignment refinement and of the plane fit.

## Validation

**Alignment robustness** (`scripts/robustness.py`, sample M35): the scan was shifted by (150, −230) px and a growing fraction of it was replaced by a changed surface (tiles of 500 px lowered by 8 µm).

| Surface altered | Recovered shift | Correct | Confidence |
|---|---|---|---|
| 0 % | (150, −230) | yes | 956 |
| 10 % | (150, −230) | yes | 729 |
| 30 % | (150, −230) | yes | 556 |
| 50 % | (150, −230) | yes | 432 |
| 70 % | (150, −230) | yes | 197 |
| 85 % | (150, −230) | yes | 170 |

**Noise floor** (`scripts/noise_floor.py`): four samples were measured twice without treatment (normal scan and high-res rescan). The percentages below are what the method reports when **nothing changed**. Thresholds should be chosen well above them.

| Sample | Shift x / y (µm) | % > 1 µm | % > 2 µm | % > 5 µm | % > 10 µm |
|---|---|---|---|---|---|
| M35 | 0.0 / 2.7 | 9.12 | 0.23 | 0.012 | 0.006 |
| M45 | 2.7 / 0.0 | 2.92 | 0.14 | 0.013 | 0.005 |
| M53 | −1.35 / 0.0 | 14.94 | 1.52 | 0.019 | 0.006 |
| M105 | 2.7 / −2.7 | 14.42 | 0.14 | 0.014 | 0.004 |

At 2 µm the noise floor is 0.1–1.5 %; at 5 µm it is 0.01–0.02 %.

**Rotation** (`scripts/robustness.py`, sample M35): the full-resolution scan was turned by known angles and the rotation search had to recover them.

| Rotation | Recovered | Error | Time |
|---|---|---|---|
| +0.37° | +0.366° | 0.004° | 7.3 s |
| −1.60° | −1.600° | 0.000° | 7.4 s |
| +2.50° | +2.500° | 0.000° | 7.2 s |
| −4.90° | −4.900° | 0.000° | 7.5 s |

The rotation search adds about 7 s per sample; a full-resolution pair takes about 12 s in total.

## Limitations

- Alignment corrects rotation around Z (within ±5°), shift in X/Y and offset/tilt in Z; it does not correct scale differences or non-rigid distortion.
- Heights are reconstructed from exported colours (≈ 0.9 µm steps), not read from the native measurement file.
- Uniform material loss over the whole field is removed by the plane correction (see Method 4).
- Masks of measurement errors are drawn by hand.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

or, with uv: `uv run pytest`.

The tests use small crops of real measurements in `tests/data/`.

## How to cite

If you use this software, please cite it: DOI [10.5281/zenodo.23010431](https://doi.org/10.5281/zenodo.23010431) (all versions; each release on Zenodo also has its own version DOI, which is best for citing the exact version you used). GitHub shows the full citation under "Cite this repository", generated from `CITATION.cff`. Please also cite the related paper (reference added on publication).

## Licence

[PolyForm Noncommercial License 1.0.0](LICENSE). Research, teaching and other non-commercial use is allowed; keep the copyright notice. Commercial use requires permission from the author. This is a source-available licence, not an OSI-approved open-source licence.

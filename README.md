# PhotoAlign: align and crop experiment photos

PhotoAlign is for a series of photos that should come from one fixed camera position,
where the camera moved slightly partway through (for example, when the battery was
changed). The program:

1. Reads a folder or a selection of photos and sorts them by EXIF capture time.
2. Groups the photos by **camera position** (Position A, B, C, …) automatically.
3. Aligns every position on the **background** (test frame, foundation, signs). The
   experiment panel is left out of the measurement, because it moves and tilts while
   it is loaded.
4. Crops every photo to the same size. The crop is centred on the area the panel
   covers across all photos, so the panel stays fully in view however it moves. It
   crops as little as possible.

Nothing needs to be marked or dragged by hand. The original photos are never modified.

For a step-by-step explanation of the method, see [METHOD.md](METHOD.md).

## Running

- **Ubuntu:** run `dist/PhotoAlign`.
  - From a terminal: `./PhotoAlign`.
  - From the file manager: right-click → *Run as a Program*. A plain double-click
    in Nautilus does not start programs.
  - The window takes a few seconds to appear.
- **Windows:** run `PhotoAlign.exe`. No installation is needed; copy it anywhere and
  double-click it.
  - On first launch, Windows may show *"Windows protected your PC"*, because the
    program is not code-signed. Click **More info → Run anyway**.
  - Startup takes a few seconds, because the program unpacks itself.

## How to use

1. Click **📂 Open folder…** or **🖼 Choose photos…**.
   Analysis starts immediately.
2. The left panel lists the photos grouped by camera position:
   - **Gap**: time since the previous photo. ⏱ marks a long gap, such as a
     battery change. Photos after a long gap are always checked carefully.
   - **Change**: how far this photo's background moved from the previous one.
   - Each position row shows its shift, **scale** (zoom) and **rotation** relative
     to Position A, the reference.
   - If a photo is in the wrong group: right-click it → *Move … to*.
3. The centre view shows two outlines, both set by the program:
   - **Yellow box**: the area the panel covers in any photo. The panel is detected
     automatically in every photo as the bright, speckle-textured area.
   - **Dashed green line**: the crop.

   To check the alignment, tick **Overlay vs reference**.
   Red is the reference photo and cyan is the selected photo. If the background
   (frame, foundation, signs) looks grey with no coloured fringes, the positions are
   aligned. Coloured fringes on the panel are expected, because the panel itself moves.
4. The right panel holds the settings:
   - **Crop only**: original pixels, nothing is resampled. If the
     camera's zoom or rotation also changed, the program reports how far the crop
     edges are off.
   - **Correct scale, rotation & perspective**: positions whose zoom, rotation,
     viewing direction or lens distortion changed are resampled (Lanczos), so the
     background lines up across the whole photo. Use this when the photos are used to
     measure the wall's movement.
   - The crop is **as large as possible** with the yellow box centred. If a
     photo is not wide enough to centre it exactly, the crop is still made and the
     program reports the offset.
   - **Camera change check**: the fake strain a DIC would see on the panel at each
     camera change, after correction. See [Camera change check](#camera-change-check).
   - **Output format**: see the next section.
5. Click **✂ Crop all photos**.
   - A progress bar appears below the button. It shows the photos saved so far, the
     remaining time, and a **Cancel** button.
   - Output files keep the original names and go to the output folder. The default is
     `aligned/` inside the photo folder.
   - A `crop_log.csv` file records the crop origin and transform of every photo.
   - A `camera_change_check.csv` file holds the camera change check.

## Camera change check

When the photos are used for DIC, a camera change that is not fully corrected turns
into **fake strain** on the panel. A leftover zoom difference of 0.1% looks like 0.1%
strain all over the panel, and a leftover lens bend looks like a "bowl" pattern.

After analysis, the program runs a small DIC of its own on the panel at every camera
change: the last photo before the change against the first photo after it, with the
correction applied. The right panel lists, for each change, the largest fake strain
and the average over the panel, plus a line for two photos taken seconds apart, which
shows the noise level of the check.

On the sample set (with *Correct scale, rotation & perspective*):

| Camera change | Largest | Average |
|---|---|---|
| No camera change (noise level) | 0.02% | |
| A → B | 0.05% | −0.00% |
| B → C | 0.11% | +0.05% |
| C → D | 0.22% | +0.10% |

Notes:

- The check also includes any **real** change of the wall during the pause, for
  example creep while the load was held. A large value means "look at this change
  closely in the DIC software", not "the correction failed".
- The check is a rough, independent estimate. The DIC software's own result is the
  one that counts.
- In *Crop only* mode the check still describes the corrected photos, so the program
  says so; the crop-only output has more fake strain.

## Output formats

After analysis, the program saves one real photo in each format in the background.
It then shows the expected **file size**, **processing time** and **alignment
accuracy** for the whole set.

The first three formats are lossless. Figures are for 12 sample photos of 24 MP from a
4-core laptop, crop only:

| Format | Total size | Time | Alignment | Pixels vs. original |
|---|---|---|---|---|
| TIFF (uncompressed) | ~820 MB | ~3 s | exact (≤1 px) | identical |
| TIFF Deflate | ~550 MB | ~45 s | exact (≤1 px) | identical |
| Lossless JPEG | ~230 MB | ~7 s | off by up to ±8 px horizontally, ±4 px vertically | identical |
| High-quality JPEG | ~185 MB | ~6 s | exact (≤1 px) | mean difference 0.6–1 out of 255 |

- **TIFF (uncompressed)**
  - Fastest to save and to open, and readable by every program.
  - Largest files: about 3.5× the original JPEG.
- **TIFF Deflate**
  - The same pixels as uncompressed TIFF, zip-compressed. Files are about 30% smaller.
  - Saving is much slower, because the compression runs on one CPU core.
- **Lossless JPEG**
  - Cuts the original JPEG data without re-encoding.
  - A JPEG can only be cut along its compression blocks (16×8 px for this camera).
    The crop position is therefore rounded, which is the cause of the alignment error.
  - Not available with scale, rotation & perspective correction.
- **High-quality JPEG**
  - Re-encodes a new JPEG at quality 98, with the same chroma subsampling as the
    original. It is **not lossless**, but the difference is practically invisible.
  - Alignment is exact, the files are slightly smaller than the originals, and the
    full EXIF is kept.
  - Works with scale, rotation & perspective correction.

With **Correct scale, rotation & perspective**, photos from the reference position are still
identical to the originals. Photos from corrected positions are interpolated.

## How detection works (fast for hundreds of photos)

- Only the background is measured. In every photo, the program finds the panel and
  leaves out the panel, a margin of 3% of the photo width around it, and everything
  above it (the loading beam moves with the panel).
- Every photo is decoded at 1/8 resolution. Its background is then compared with the
  previous photo's background using phase correlation.
- Suspicious pairs are re-checked with SIFT feature matching at 1/4 resolution. A pair
  is suspicious if it has a long time gap, a measurable shift, or a weak correlation.
  This step also catches zoom and rotation changes.
- Only one photo per group is measured against the first photo, at 1/2 resolution.
  Groups with the same position are merged into one position.
- The fit gives every area of the background equal weight. Without this, a corner
  that is full of detail (such as a sign) would be aligned while the rest stays off.
- Each position gets these transforms:
  - shift + zoom + rotation, used for grouping and for *Crop only*;
  - a full perspective transform (homography), used when resampling. A camera that
    was put back pointing in a slightly different direction makes the photo slightly
    trapezoidal, which shift + zoom + rotation cannot undo;
  - a lens distortion change, used when resampling. A zoom lens put back at a
    slightly different zoom also bends the photo slightly differently towards the
    corners. This is fitted as one extra number, together with the perspective.
- The perspective fit uses only points the stiffer shift + zoom + rotation model
  accepts. A free perspective fit tends to match one part of the background and
  throw away another side.
- Residual on the sample set, measured on the background of the exported photos
  (full resolution): ≤0.5 px for Position B, ≤0.7 px for C and ≤1.4 px for D. D's
  camera moved up to 83 px at the photo corners; without perspective correction, D
  was off by up to 3.5 px.
- Objects at different distances from the camera shift by different amounts when
  the camera moves (parallax), so the residual cannot reach exactly zero.
- The thresholds are in the toolbar: **Shift tolerance** and **Check gaps ≥** (the
  pause that triggers a careful check). Click **Re-analyse** after changing them.

## Building

An executable must be built on the operating system it targets; it cannot be
cross-compiled. Dependency versions are pinned in `requirements.txt`.

- **Ubuntu:** run `./build_linux.sh`. The output is `dist/PhotoAlign`. The script
  also bundles `libxcb-cursor`, which Qt needs and stock Ubuntu often lacks.
- **Windows:**
  1. Install Python 3.12 from python.org and tick *Add python.exe to PATH*.
  2. Double-click `build_windows.bat`. The output is `dist\PhotoAlign.exe`.
- **On GitHub (no Windows machine needed):** push this folder to a GitHub repository.
  1. The workflow `.github/workflows/build.yml` builds both versions on every push.
  2. Download them from *Actions* → latest run → *Artifacts* (`PhotoAlign-Windows`,
     `PhotoAlign-Linux`).

Quick check without the UI (Linux): `PhotoAlign --selftest <photo folder> <output folder>`.

To run from source: `pip install -r requirements.txt`, then `python main.py`.

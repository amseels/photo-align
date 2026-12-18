# How PhotoAlign works

This document explains the method PhotoAlign uses to align and crop a series of
photos from a wall loading test, where the camera was disturbed between photos.

## The problem

- **The camera moved.** It was meant to stay fixed during the test, but it was
  disturbed between photos, for example when its battery was changed. Each time this
  happened, its position, zoom and viewing direction changed slightly.
- **The wall moves on purpose.** The test panel (the wall with the speckle pattern)
  moves, tilts and deforms under load, and that movement is what the photos are taken
  to measure.

To measure the wall's movement, the camera's movement has to be removed first. The
camera's movement can only be measured on things that do not move during the test:
the **background** (reaction frame, foundation beam, signs). The panel, and anything
attached to it, must be ignored when measuring the camera.

## Overview

```mermaid
flowchart TD
    A[Read photos<br/>sort by EXIF time] --> B[Find the panel in every photo<br/>build a background mask]
    B --> C[Compare each photo with the previous one<br/>background only, 1/8 resolution]
    C --> D{Suspicious pair?<br/>long pause, visible shift<br/>or weak match}
    D -- no --> F
    D -- yes --> E[Careful check with feature matching<br/>background only, 1/4 resolution]
    E --> F[Split the series into runs<br/>wherever the camera moved]
    F --> G[Measure each run against the reference photo<br/>1/2 resolution: similarity + perspective + lens]
    G --> H[Merge runs with the same transform<br/>into camera positions A, B, C …]
    H --> I[Plan one crop for all photos<br/>centred on the area the panel covers]
    I --> J[Export: reference position cropped,<br/>other positions resampled into the reference frame]
    J --> K[crop_log.csv<br/>transform of every photo]
    I --> L[Camera change check<br/>fake strain on the panel at every camera change]
    L --> M[camera_change_check.csv]
```

## Step by step

### 1. Read and sort the photos

The photos are sorted by their EXIF capture time. The pause between consecutive
photos is kept, because a long pause (5 minutes or more by default) usually means
the battery was changed, which is when the camera is most likely to have moved.

### 2. Find the panel and mask it out

In every photo, the panel is found automatically as the large area that is both
**bright** and **finely textured** (the speckle pattern). Both properties are
thresholded with Otsu's method on a 1/8-resolution image, and the result is reduced
to a bounding rectangle.

A **background mask** is then built for each photo. It leaves out:

- the panel;
- a margin of 3% of the photo width around the panel, which covers tilt;
- everything above the panel within its columns. The loading beam on top of the wall
  moves with the wall: measurements showed it moving 15–30 px relative to the frame.

Everything that is left is treated as fixed background. The panel is found in every
photo separately, because it moves between photos.

### 3. Fast comparison of neighbouring photos

Each photo is compared with the previous one using **phase correlation** on the
masked background, at 1/8 resolution. This gives:

- the shift between the two photos;
- a correlation strength: 1.0 means identical, low values mean the photos no longer
  match well.

This step is fast enough for hundreds of photos.

### 4. Careful check of suspicious pairs

A pair of neighbouring photos is checked again more carefully if any of the
following is true:

- the pause between them is long (≥ 5 min by default);
- the measured shift is more than half the shift tolerance (> 2 px by default);
- the correlation is weak (< 0.5).

The careful check uses **SIFT feature matching** on the background at 1/4
resolution:

1. Distinctive points are detected in both photos and paired up.
2. A transform with shift, zoom and rotation (a *similarity transform*) is fitted with
   RANSAC, which ignores wrong pairs.
3. The camera is considered to have moved if this transform moves any part of the
   photo by more than the **shift tolerance** (4 px by default).

### 5. Measure every camera position

The series is split into **runs** of photos between camera moves. For one photo of
each run, the camera change relative to the **reference photo** (the first photo) is
measured on the background at 1/2 resolution. Three models are fitted:

- **Similarity** (shift, zoom, rotation). This is used to group photos into positions
  and for the *Crop only* mode.
- **Perspective** (a homography). This also covers a camera that was put back
  pointing in a slightly different direction, which makes the image slightly
  trapezoidal. It is used when the photos are corrected.
- **Lens distortion change.** Every lens bends straight lines slightly, more towards
  the corners (radial distortion). When a zoom lens is put back at a slightly
  different zoom, or the lens is refocused, that bending changes too. The photo then
  stretches or shrinks a little more at the corners than at the centre, which a
  perspective transform cannot undo. One extra number is fitted together with the
  perspective: a radial term `k` that moves each point outwards or inwards in
  proportion to the cube of its distance from the photo centre. It is limited to
  0.4% of the half-diagonal (about 14 px at the corner of a 24 MP photo). On the
  sample set it was −2.8 px (B), +0.7 px (C) and −3.3 px (D) at the corners.

Two refinements make these fits reliable:

- **Equal weight for every area.** The background's detail is uneven. A sign in one
  corner, for example, produces many more matching points than a plain steel column.
  An unweighted fit would align that corner and leave the rest of the photo off. The
  photo is therefore divided into a 4 × 4 grid, and every occupied cell counts equally
  in the fit.
- **Perspective points chosen by the stiffer model.** A free perspective fit is
  flexible enough to match one part of the background perfectly and discard another
  side as "noise". The points used for the perspective fit are therefore those the
  similarity model accepts within 6 px. The perspective and the lens term are then
  fitted to them together by weighted least squares (Gauss–Newton). It is rejected, and the similarity used
  instead, if it departs from the similarity by more than 2% of the photo size.

Runs whose transforms agree within the shift tolerance are merged into one **camera
position** (A, B, C, …). Position A, the reference, is left unchanged.

### 6. Plan the crop

All photos are cropped to the same size, so that a pixel in one output photo
corresponds to the same place on the background in every other output photo.

1. The panel rectangle of every photo is mapped into the reference frame. Their union
   is the **area the panel covers at any time** (the yellow box in the program).
2. The crop is the **largest rectangle centred on that area** that lies inside every
   photo after correction. So the crop removes as little as possible, and the panel
   is fully visible in every output photo however it moved.

### 7. Export

- **Reference position:** a plain crop. Its pixels are identical to the original.
- **Other positions:** each photo is resampled into the reference frame with its
  position's perspective transform and lens term, using Lanczos interpolation.
- **Crop only:** every position is cropped at a whole-pixel offset instead, with no
  resampling. This keeps the original pixels but cannot undo zoom, rotation or
  perspective, so the edges of the crop can be off. Do not use this mode for
  measurement when the camera's zoom changed.
- **`crop_log.csv`** records, for every photo:
  - its position;
  - the crop;
  - the similarity transform;
  - the full 3 × 3 perspective transform (`H_ref_to_photo`);
  - the lens term, as the displacement it causes at the photo corner
    (`lens_change_px_at_corner`).

  Together these let every correction be traced or reproduced.

### 8. Check every camera change

A background that lines up to within a pixel can still hide a problem for strain
measurement. DIC software turns small, smooth differences across the panel into
strain, so a leftover zoom difference of 0.1% shows up as a fake strain of 0.1%
(1000 µε) all over the panel. A leftover lens bend shows up as a "bowl" pattern.

After the analysis, the program therefore runs a small DIC of its own at every camera
change:

1. It takes the last photo before and the first photo after the change.
2. It divides the panel (less a 150 px border) into 256 px patches, 192 px apart, and
   finds where each patch went, by phase correlation, at full resolution.
3. It removes the movement the correction predicts. What is left is the movement
   that a DIC on the corrected photos would see.
4. It converts what is left into strain and reports:
   - the **average** strain over the panel (a leftover zoom difference);
   - the most negative (5th percentile) and most positive (95th percentile) strain;
   - the **largest** of these, shown in the program.

The same check is run on one pair of photos taken seconds apart without a camera
change. This gives the noise level of the check itself.

The result is shown under *Camera change check* and saved as
`camera_change_check.csv` with the export.

**This is not a substitute for the real DIC.** Two things are mixed into the result:

- whatever the correction could not remove;
- any real change of the wall during the pause. If the load was held, the wall can
  still creep, so a real strain change during a long pause is possible.

A large value is a reason to look closely at that camera change in the DIC
software. It does not prove the correction failed.

## Accuracy

The alignment was checked on the 12 sample photos independently of the method
itself:

1. The exported photos were compared with the exported reference photo by phase
   correlation.
2. The comparison was made on four separate background regions: the left frame, the
   right frame, the bottom-left and the bottom-right.
3. The residual is the remaining offset in each region, at full resolution.

| Position | Camera change vs. reference (zoom; largest displacement in the photo) | Without perspective | With perspective | With perspective + lens |
|---|---|---|---|---|
| B | 0.29%; 14 px | ≤ 0.4 px | ≤ 0.8 px | ≤ 0.5 px |
| C | 0.26%; 12 px | ≤ 1.0 px | ≤ 0.9 px | ≤ 0.7 px |
| D | 1.86%; 83 px | ≤ 3.5 px | ≤ 1.5 px | ≤ 1.4 px |

The "without perspective" column was measured at 1/2 resolution, so it cannot be
compared exactly with the other columns.

Within a camera position, consecutive photos differed by 0.0–0.5 px on the
background.

The fake strain on the panel at each camera change, measured with the check from
step 8 on the exported photos. The values are in µε (1 µε = 0.0001%):

| Camera change | Average, perspective only | Average, perspective + lens | 5th–95th percentile, perspective only | 5th–95th percentile, perspective + lens |
|---|---|---|---|---|
| A → B (0272 → 0273, 72 min) | +271 | −7 | −637 … +860 | −555 … +644 |
| C → D (5824 → 5827, 66 min) | +1210 | +933 | −1688 … +2805 | −1234 … +2166 |
| No camera change (0271 → 0272) | | −4 | | −139 … +177 |

A → B is the cleanest camera change: the pause was short and the camera moved little.
There the lens term removed the leftover zoom almost entirely. Part of what remains
at C → D is likely to be a real change of the wall during the pause, which no
correction should remove.

## Limitations and assumptions

- **Parallax.** When a camera moves, objects at different distances from it shift
  by different amounts. No 2D correction can align all of them perfectly at once,
  which is why the residual does not reach zero. It grows with how far the camera
  moved. The background (frame, foundation) is not exactly in the plane of the
  panel's surface, so a correction fitted on the background is slightly wrong on the
  panel. This is the main error left after the lens correction.
- **Movement within a position is not corrected.** All photos in one camera position
  get the same correction. A slow camera drift smaller than the shift tolerance
  (4 px by default) is not removed. Lower the tolerance if this matters; on the
  sample set, the drift within a position was 0.0–0.5 px.
- **The background is assumed to be fixed.** If the reaction frame deflects under
  load, that deflection is treated as camera movement.
- **The panel must stand out.** Panel detection assumes one large, bright, finely
  textured area. If it is not found in a photo, the program warns, and that photo is
  aligned using its whole content.
- **For measurement:**
  - Use *Correct scale, rotation & perspective* and a TIFF output. Lossless JPEG
    rounds the crop position to JPEG blocks, and high-quality JPEG re-encodes the
    pixels.
  - Photos from the reference position are untouched. Photos from other positions are
    interpolated (Lanczos), which slightly smooths the finest speckle detail.

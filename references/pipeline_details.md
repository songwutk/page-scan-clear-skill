# Scan-Clear Pipeline Details & Tuning Guide

## Processing Stages

1. **Two-Page Split (`--split-pages`)**
   - Scans the central `40%–60%` horizontal band of the image to locate the darkest vertical spine valley (blurred column mean).
   - Splits into left and right pages with a small `0.5%` overlap margin so edge characters are preserved.

2. **Auto-Crop & Perspective Correction (default on, disable with `--no-crop`)**
   - Primary detector: Downscales a working copy to `500px` max dimension, applies morphological closing to erase interior text, estimates the paper's LAB color and adaptive spread (MAD) from the center region, and runs GrabCut to segment the paper sheet from the background (even over low-contrast light floors or with fingers/spiral bindings). Fits 4 straight edges using robust Huber line fitting (`cv2.fitLine`) and intersects them for the 4 page corners.
   - Fallback detector: Canny edge detection + largest convex 4-point contour covering at least `20%` of the frame.
   - Warps the detected quadrilateral to a flat top-down rectangle (`cv2.INTER_CUBIC`).
   - Background halo removal without cropping: the GrabCut page mask is warped into the rectified frame, and non-page pixels in the outer `3%` band — plus thin dark slivers connected to the frame edge (where straight fitted edges overshoot a wavy paper edge) — are repainted with the *local* paper color. Text near the paper edge is never cut. (The Canny fallback has no mask and still trims a `0.8%` outer margin.)
   - Fine residual deskew: Hough lines on the inner page area estimate a small leftover rotation; the rotation expands the canvas instead of clipping corners, and the new corner wedges are filled with local paper color.
   - Falls back to keeping the original frame if no clear page boundary is detected.

3. **Page Dewarping / Curve Flattening (default on, disable with `--no-dewarp`)**
   - **Rule-guided path (forms, receipts, tables; used when at least 2 long horizontal rules are found):**
     - Works on a `1000px`-wide adaptive-threshold copy. Horizontal rules (span ≥ `25%` of width) and vertical rules (span ≥ `8%` of height) are extracted with a tilt-tolerant morphological opening, so lines tilted by a few degrees still count. Broken fragments of the same rule are merged, and each rule gets a robust polynomial centerline.
     - Broken and dashed rules (thin, photocopied table lines) are bridged first: ink pieces at most `0.4%` of the width tall have gaps up to `1.2%` of the width closed along the rule direction, so glyphs are not smeared together.
     - Each rule is then traced past both detected ends, column by column, following its recent slope. This captures ends that bend sharply where the paper curls up at an edge. Tracing stops at a gap, at a column rule, or at a glyph crossing. Rule samples are resampled evenly so the traced ends don't outweigh the body.
     - A candidate rule must have clear paper on at least one side. Speckle inside a halftone fill can be bridged into long fake "lines", and those are rejected.
     - Shaded header bars (solid or halftone fill) are found by closing the speckle into a solid band. A band qualifies if it spans ≥ `25%` of the width and has a steady thickness. Its top and bottom edges become references (weight `2.0`), which often gives the only guide above a table.
     - A vertical rule is kept only if it meets at least 2 horizontal rules. This keeps table columns and rejects tall handwriting strokes.
     - Fragments of one line separated by printed text or handwriting are merged even when the paper bends between them: each side is extended with its own end slope, and they must meet in the middle of the gap.
     - Printed dotted leader lines (`Date ..........`, signature lines) are found by joining small dots into strokes. A candidate is kept only if it is a row of evenly spaced dots, so Thai tone marks and specks don't qualify. Dotted lines are references too (weight `3.0`) and anchor areas the table doesn't reach, such as a form header.
     - Text lines are measured with rules, dots and shaded bars erased, so table cells don't merge into blobs. Title-size lines up to `6.5%` of page height are allowed.
     - Printed lines outrank nearby text. A text line written on a rule or dotted line (filled-in handwriting, cell contents) is dropped, and so is a text line whose slope disagrees with a close printed line by more than `0.025`. Otherwise a slanted signature or date would fight the line below it and fold the field.
     - The global tilt (horizontals) and lean (verticals) are length-weighted medians of the rule slopes, so the table ends up exactly level and plumb.
     - Each rule and text line is assigned its own straight target row (or column). The leftover per-point offsets are spread smoothly over the page with a regularized bilinear membrane (`cell = 2.5%` of the page size). Rules weigh `4.0`, dotted lines `3.0`, shaded-bar edges `2.0` and text lines `0.3`, so content between and around the printed lines follows the same bend.
     - Produces separate `dy` (bow/twist of rows) and `dx` (lean/bend of columns) fields, applied in a single `cv2.remap`.
     - Safety: the field is discarded (falling back to the text-line path) if any shift exceeds `6%` of the page or the local stretch exceeds `±0.3`, which would mean a fold-over.
   - **Text-line path (book pages, letters without rules):**
     - Connects characters horizontally into text-line blobs, fits a quadratic curve to each line, and measures the vertical deviation `dy` from that line's straight baseline.
     - Fits a smooth 2D surface `dy(x, y)` and remaps with `cv2.INTER_CUBIC` to straighten bowed lines. Any vertical lines found add a `dx` correction.
     - Skips remapping if fewer than 30 sample points are found or the maximum curvature is under `2px`.
   - Output is deterministic: GrabCut in stage 2 uses a fixed RNG seed, so the same photo always gives the same result.

4. **Background Illumination Normalization & Text Sharpening**
   - Estimates uneven page lighting by downscaling, applying morphological closing (`MORPH_ELLIPSE`), and Gaussian blurring.
   - Divides the luminance/grayscale channel by the estimated background illumination, turning shadows and off-white paper into uniform bright white.
   - Applies unsharp masking for crisp glyph edges.
   - **Modes**:
     - `bw`: Applies a smooth S-curve contrast boost so paper is pure white (`#FFFFFF`) and text is deep black without jagged edges.
     - `gray`: Keeps natural grayscale tones on a clean white background.
     - `color`: Normalizes only the `L` channel in `LAB` color space, preserving ink, stamps, and highlighter colors.
   - Optional `--pad-left <percent>` appends a pure-white left margin after enhancement.

## Troubleshooting

- **Faint pencil or light ink disappears in `bw` mode**: Lower `--strength` (e.g., `--strength 0.75`) or switch to `--mode gray`.
- **Heavy shadows remain on the page**: Increase `--strength` (e.g., `--strength 1.25`).
- **Outer margins get clipped on borderless white-table photos**: Pass `--no-crop`.
- **Diagrams get slightly distorted by dewarping** (lines that are meant to be curved or slanted): Pass `--no-dewarp`. Ruled tables and forms are the reference for dewarping and should come out square.
- **Checking straightness**: overlay level/plumb guide lines anchored at one end of each table rule. If a rule drifts away from its guide at the other end, the paper was bent or twisted and the rule-guided path should have caught it.
# Scan-Clear Pipeline Details & Tuning Guide

## Processing Stages

1. **Two-Page Split (`--split-pages`)**
   - Scans the central `40%–60%` horizontal band of the image to locate the darkest vertical spine valley (blurred column mean).
   - Splits into left and right pages with a small `0.5%` overlap margin so edge characters are preserved.

2. **Auto-Crop & Perspective Correction (default on, disable with `--no-crop`)**
   - Primary detector: Downscales a working copy to `500px` max dimension, applies morphological closing to erase interior text, estimates the paper's LAB color and adaptive spread (MAD) from the center region, and runs GrabCut to segment the paper sheet from the background (even over low-contrast light floors or with fingers/spiral bindings). Fits 4 straight edges using robust Huber line fitting (`cv2.fitLine`) and intersects them for the 4 page corners.
   - Fallback detector: Canny edge detection + largest convex 4-point contour covering at least `20%` of the frame.
   - Warps the detected quadrilateral to a flat top-down rectangle (`cv2.INTER_CUBIC`) and trims a `0.8%` outer margin to remove background halos.
   - Falls back to keeping the original frame if no clear page boundary is detected.

3. **Page Dewarping / Curve Flattening (default on, disable with `--no-dewarp`)**
   - Binarizes text with adaptive thresholding and connects characters horizontally into text-line blobs.
   - Samples points along each valid text line, fits a quadratic curve to each line, and computes vertical deviation `dy` from each line's straight baseline.
   - Fits a global 2D polynomial surface `dy(x, y)` across the page via least-squares and remaps pixels with `cv2.INTER_CUBIC` to straighten bowed lines.
   - Automatically skips remapping if fewer than 30 sample points are found or maximum curvature is under `2px`.

4. **Background Illumination Normalization & Text Sharpening**
   - Estimates uneven page lighting by downscaling, applying morphological closing (`MORPH_ELLIPSE`), and Gaussian blurring.
   - Divides the luminance/grayscale channel by the estimated background illumination, turning shadows and off-white paper into uniform bright white.
   - Applies unsharp masking for crisp glyph edges.
   - **Modes**:
     - `bw`: Applies a smooth S-curve contrast boost so paper is pure white (`#FFFFFF`) and text is deep black without jagged edges.
     - `gray`: Keeps natural grayscale tones on a clean white background.
     - `color`: Normalizes only the `L` channel in `LAB` color space, preserving ink, stamps, and highlighter colors.

## Troubleshooting

- **Faint pencil or light ink disappears in `bw` mode**: Lower `--strength` (e.g., `--strength 0.75`) or switch to `--mode gray`.
- **Heavy shadows remain on the page**: Increase `--strength` (e.g., `--strength 1.25`).
- **Outer margins get clipped on borderless white-table photos**: Pass `--no-crop`.
- **Diagrams or tables get slightly distorted by dewarping**: Pass `--no-dewarp`.
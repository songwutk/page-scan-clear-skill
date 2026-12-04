---
name: skill-scan-clear
description: >-
  Scan, crop, dewarp (flatten curved book pages), remove shadows, whiten paper
  backgrounds, and sharpen text in document or book photos.
  Use this skill when the user wants to clean up photographed documents,
  flatten curved book pages, whiten scanned backgrounds, sharpen text, or
  batch-process scan images into clean images or PDF.
---

# Scan Clear (Document & Book Enhancement)

This skill transforms raw camera photos of documents or open books into clean,
flat, high-contrast scans with pure white paper backgrounds and crisp text.

## Capabilities

1. **Auto-Crop & Perspective Correction**: Detects page boundaries and warps tilted photos into a flat top-down rectangle.
2. **Two-Page Book Split (Optional)**: Splits a two-page book spread along the center spine gutter into left and right pages before processing.
3. **Page Dewarping (Curve Flattening)**: On forms, receipts and tables, uses the printed lines as the reference: every horizontal rule (solid, broken or dashed, as on photocopies), dotted leader line (`Date ......`) and shaded header-bar edge is mapped to a level line and every column rule to a plumb line, with text lines as secondary guides, so bent or twisted paper comes out square. Pages without rules fall back to straightening curved text baselines. Both paths use 2D displacement remapping.
4. **Illumination & Shadow Removal**: Estimates uneven background lighting and normalizes it so paper turns bright white without losing text detail.
5. **Text Sharpening & Modes**: Supports `bw` (crisp black-on-white), `gray` (clean grayscale), and `color` (white paper with preserved ink/highlight colors), plus optional PDF export.

## Prerequisites

Ensure Python 3.9+ and the required packages are installed before running the script:

```bash
pip install -r "<skill_dir>/requirements.txt"
```

Required packages: `opencv-python`, `numpy`, `pillow`.

## Workflow

### Step 1: Identify Input and Output Paths

Determine:
- **Input**: A single image file (`.jpg`, `.png`, `.webp`, etc.) or a folder of images.
- **Output**: A target `.jpg` file path or an output directory (e.g., `F:\My Documents\scan\output`). Processed images are saved as `.jpg` by default (`<name>_clean.jpg`).

### Step 2: Run the Scan-Clear Script

Execute [scan_clear.py](./scripts/scan_clear.py) with the appropriate options:

**Single image (default `bw` mode, auto-crop + dewarp, saved as `.jpg`):**
```bash
python "<skill_dir>/scripts/scan_clear.py" "<input_image>" -o "<output_image.jpg_or_dir>"
```

**Color document / highlighted book page:**
```bash
python "<skill_dir>/scripts/scan_clear.py" "<input_image>" -o "<output_dir>" --mode color
```

**Two-page open book spread (split + dewarp + export PDF):**
```bash
python "<skill_dir>/scripts/scan_clear.py" "<input_dir_or_image>" -o "<output_dir>" --split-pages --pdf "<output_dir>/scanned.pdf"
```

**Key CLI Flags:**
- `--mode {bw,gray,color}`: Output style (`bw` default for sharpest text; `color` keeps ink/highlight colors).
- `--no-crop`: Skip automatic border/perspective cropping (use if image is already tightly cropped).
- `--no-dewarp`: Skip rule/text-line straightening (use for diagrams or artwork whose lines are meant to be curved or slanted).
- `--split-pages`: Detect the center spine gutter and split 2-page spreads into separate pages.
- `--strength <float>`: Background whitening / contrast strength (default `1.0`, range `0.3–2.5`; try `0.8` for faint pencil/light ink, `1.2` for heavy shadows).
- `--pad-left <percent>`: Add a pure-white margin on the left side, sized as a percent of page width (default `0`; e.g. `--pad-left 5` for forms/receipts whose text sits close to the left paper edge).
- `--quality <int>`: JPEG output quality from `1` to `100` (default `92`).
- `--pdf <path>`: Combine all processed pages into a single PDF file.

For algorithm details and parameter tuning, see [pipeline_details.md](./references/pipeline_details.md).

### Step 3: Validate the Output

1. Confirm the script exits with code `0` and logs each processed file.
2. Check that the output image(s) (and optional `.pdf`) exist and are non-empty.
3. If possible, visually inspect a sample output image to verify:
   - Borders were not over-cropped.
   - Text lines are straight and readable.
   - Shadows are removed without erasing faint text (if faint text fades, re-run with `--strength 0.8` or `--mode gray`).
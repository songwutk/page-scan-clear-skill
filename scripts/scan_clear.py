#!/usr/bin/env python3
"""
Document and book page scanner/enhancer.
Pipeline:
1. Optional two-page spread splitting along the center spine gutter.
2. Automatic page border detection and perspective correction.
3. Text-line curvature estimation and 2D page dewarping.
4. Background illumination normalization (shadow removal + white paper).
5. Text sharpening and mode-specific rendering (bw, gray, color) + optional PDF export.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Iterable
import cv2
import numpy as np
from PIL import Image
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
def imread_unicode(path: Path) -> np.ndarray | None:
    """Read an image from a path that may contain non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
def imwrite_unicode(path: Path, img: np.ndarray, quality: int = 92) -> bool:
    """Write an image to a path that may contain non-ASCII characters."""
    ext = path.suffix.lower() or ".jpg"
    params: list[int] = []
    if ext in {".jpg", ".jpeg"}:
        q = max(1, min(100, int(quality)))
        params = [cv2.IMWRITE_JPEG_QUALITY, q]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect
def split_two_pages(img: np.ndarray) -> list[np.ndarray]:
    """Split a two-page book spread along the darkest vertical gutter near the center."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x_start = int(w * 0.40)
    x_end = int(w * 0.60)
    band = gray[:, x_start:x_end].astype(np.float32)
    col_means = cv2.GaussianBlur(band.mean(axis=0).reshape(1, -1), (1, 31), 0).ravel()
    split_x = x_start + int(np.argmin(col_means))
    margin = max(4, int(w * 0.005))
    left = img[:, : min(w, split_x + margin)]
    right = img[:, max(0, split_x - margin) :]
    return [left, right]
def _intersect_lines(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> np.ndarray | None:
    """Intersect two lines in cv2.fitLine format (vx, vy, x0, y0)."""
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    dx = x2 - x1
    dy = y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)
def _fit_quad_from_mask(mask: np.ndarray) -> np.ndarray | None:
    """Fit 4 straight page edges (top, right, bottom, left) to a binary page mask."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size < h * w * 0.15:
        return None
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    bw = x_max - x_min
    bh = y_max - y_min
    if bw < w * 0.25 or bh < h * 0.25:
        return None
    # Sample interior 70% of each edge so rounded corners or notches don't skew the fit.
    x_lo = x_min + int(bw * 0.15)
    x_hi = x_max - int(bw * 0.15)
    y_lo = y_min + int(bh * 0.15)
    y_hi = y_max - int(bh * 0.15)
    top_pts, bot_pts = [], []
    for x in range(x_lo, x_hi + 1, max(1, bw // 120)):
        col = np.flatnonzero(mask[:, x])
        if col.size > 0:
            top_pts.append([x, int(col[0])])
            bot_pts.append([x, int(col[-1])])
    left_pts, right_pts = [], []
    for y in range(y_lo, y_hi + 1, max(1, bh // 120)):
        row = np.flatnonzero(mask[y, :])
        if row.size > 0:
            left_pts.append([int(row[0]), y])
            right_pts.append([int(row[-1]), y])
    if min(len(top_pts), len(bot_pts), len(left_pts), len(right_pts)) < 10:
        return None
    def fit_huber(pts: list[list[int]]) -> tuple[float, float, float, float]:
        arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        vx, vy, x0, y0 = cv2.fitLine(arr, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return float(vx), float(vy), float(x0), float(y0)
    l_top = fit_huber(top_pts)
    l_bot = fit_huber(bot_pts)
    l_left = fit_huber(left_pts)
    l_right = fit_huber(right_pts)
    tl = _intersect_lines(l_top, l_left)
    tr = _intersect_lines(l_top, l_right)
    br = _intersect_lines(l_bot, l_right)
    bl = _intersect_lines(l_bot, l_left)
    if any(p is None for p in (tl, tr, br, bl)):
        return None
    quad = np.vstack([tl, tr, br, bl]).astype(np.float32)
    # Corners should stay near image bounds (allow small out-of-frame extrapolation).
    margin_x, margin_y = w * 0.08, h * 0.08
    if (
        np.any(quad[:, 0] < -margin_x)
        or np.any(quad[:, 0] > w + margin_x)
        or np.any(quad[:, 1] < -margin_y)
        or np.any(quad[:, 1] > h + margin_y)
    ):
        return None
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return None
    # Validate geometry: all 4 interior angles must be close to 90 deg (70..110)
    # and opposite sides must have reasonable length ratios.
    rect = order_corners(quad)
    for i in range(4):
        p_prev = rect[(i - 1) % 4]
        p_curr = rect[i]
        p_next = rect[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-3 or n2 < 1e-3:
            return None
        cos_ang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = float(np.degrees(np.arccos(cos_ang)))
        if deg < 70.0 or deg > 110.0:
            return None
    w_top = np.linalg.norm(rect[1] - rect[0])
    w_bot = np.linalg.norm(rect[2] - rect[3])
    h_left = np.linalg.norm(rect[3] - rect[0])
    h_right = np.linalg.norm(rect[2] - rect[1])
    if min(w_top, w_bot) / max(w_top, w_bot, 1e-5) < 0.72:
        return None
    if min(h_left, h_right) / max(h_left, h_right, 1e-5) < 0.72:
        return None
    return rect
def _detect_page_quad_grabcut(small: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Segment the paper sheet using LAB paper-color statistics + GrabCut.
    Returns (quad, page_mask) in `small` coordinates; either may be None.
    """
    h, w = small.shape[:2]
    # Suppress interior text so paper appears uniform.
    k = max(9, (min(h, w) // 35) | 1)
    closed = cv2.morphologyEx(
        small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    lab = cv2.cvtColor(closed, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Sample central 36% x 36% as paper color reference.
    cy0, cy1 = int(h * 0.32), int(h * 0.68)
    cx0, cx1 = int(w * 0.32), int(w * 0.68)
    center_lab = lab[cy0:cy1, cx0:cx1].reshape(-1, 3)
    med = np.median(center_lab, axis=0)
    mad = np.median(np.abs(center_lab - med), axis=0)
    # Adaptive color distance from paper (tight on chroma a/b so beige/gray floors separate cleanly).
    s_l = max(20.0, float(mad[0]) * 4.0)
    s_a = max(2.6, float(mad[1]) * 2.8)
    s_b = max(2.6, float(mad[2]) * 2.8)
    dl = (lab[:, :, 0] - med[0]) / s_l
    da = (lab[:, :, 1] - med[1]) / s_a
    db = (lab[:, :, 2] - med[2]) / s_b
    dist = np.sqrt(dl**2 + da**2 + db**2)
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[dist < 1.5] = cv2.GC_PR_FGD
    # Core center pixels close to paper color are sure foreground.
    core = np.zeros((h, w), dtype=bool)
    core[int(h * 0.28) : int(h * 0.72), int(w * 0.28) : int(w * 0.72)] = True
    gc_mask[core & (dist < 1.1)] = cv2.GC_FGD
    # Far-color pixels are sure background.
    gc_mask[dist > 2.1] = cv2.GC_BGD
    if not (np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD)):
        return None, None
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    # GrabCut's GMM init uses OpenCV's global RNG; seed it so the same photo
    # always yields the same crop (batch runs would otherwise drift by a few px).
    cv2.setRNGSeed(12345)
    try:
        cv2.grabCut(closed, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None, None
    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Break any thin bridges to the image border before selecting the paper component.
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    # Keep the largest connected component containing (or closest to) the center.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels <= 1:
        return None, None
    center_label = int(labels[h // 2, w // 2])
    if center_label == 0 or stats[center_label, cv2.CC_STAT_AREA] < h * w * 0.20:
        # Pick largest non-background component.
        areas = stats[1:, cv2.CC_STAT_AREA]
        center_label = int(np.argmax(areas)) + 1
        if stats[center_label, cv2.CC_STAT_AREA] < h * w * 0.20:
            return None, None
    page_mask = np.where(labels == center_label, 255, 0).astype(np.uint8)
    # Smooth small notches/fingers along the boundary.
    page_mask = cv2.morphologyEx(
        page_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    )
    return _fit_quad_from_mask(page_mask), page_mask
def _measure_line_skew(img: np.ndarray) -> tuple[float | None, float | None]:
    """
    Measure median angular deviation (in degrees) of dominant horizontal and
    vertical lines from true 0 deg / 90 deg using HoughLinesP.
    Returns (h_angle_deg, v_angle_deg), where either may be None if too few lines exist.
    """
    h, w = img.shape[:2]
    scale = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    min_len = int(min(small.shape[:2]) * 0.14)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720.0, threshold=80, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return None, None
    h_angles: list[float] = []
    v_angles: list[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        # Normalize to [-90, 90]
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        if abs(ang) < 15.0:
            h_angles.append(ang)
        elif abs(abs(ang) - 90.0) < 15.0:
            # Signed deviation from vertical (90 deg)
            v_dev = ang - 90.0 if ang > 0 else ang + 90.0
            v_angles.append(v_dev)
    h_med = float(np.median(h_angles)) if len(h_angles) >= 3 else None
    v_med = float(np.median(v_angles)) if len(v_angles) >= 3 else None
    return h_med, v_med
def _deskew_and_crop_rect(img: np.ndarray, rect: np.ndarray, angle_deg: float) -> np.ndarray:
    """Apply a pure rotation deskew (no shear) and crop cleanly to the page bounding box."""
    h, w = img.shape[:2]
    out = img
    if 0.25 < abs(angle_deg) < 10.0:
        center = (w * 0.5, h * 0.5)
        rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        out = cv2.warpAffine(
            img, rot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        ones = np.ones((4, 1), dtype=np.float32)
        rect = (rot @ np.hstack([rect, ones]).T).T
    # Use conservative inner edges of the quad so protruding corner glares are excluded.
    x0 = int(np.clip(max(rect[0, 0], rect[3, 0]), 0, w - 1))
    x1 = int(np.clip(min(rect[1, 0], rect[2, 0]), x0 + 1, w))
    y0 = int(np.clip(max(rect[0, 1], rect[1, 1]), 0, h - 1))
    y1 = int(np.clip(min(rect[2, 1], rect[3, 1]), y0 + 1, h))
    if (x1 - x0) < w * 0.45 or (y1 - y0) < h * 0.45:
        return out
    return out[y0:y1, x0:x1]
def auto_crop_perspective(img: np.ndarray) -> np.ndarray:
    """Detect the document boundary and warp perspective to a flat rectangle."""
    h, w = img.shape[:2]
    max_dim = 500.0
    scale = min(1.0, max_dim / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    page_quad, page_mask = _detect_page_quad_grabcut(small)
    if page_quad is not None:
        page_quad = page_quad / scale
    else:
        page_mask = None
        # Fallback: Canny edge 4-point contour detection.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel, iterations=2)
        gray = cv2.cvtColor(closed, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 140)
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        small_area = small.shape[0] * small.shape[1]
        for cnt in contours[:5]:
            area = cv2.contourArea(cnt)
            if area < small_area * 0.20:
                break
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                page_quad = approx.reshape(4, 2).astype(np.float32) / scale
                break
    if page_quad is None:
        return img
    rect = order_corners(page_quad)
    tl, tr, br, bl = rect
    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    max_w = int(round(max(width_top, width_bot)))
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_h = int(round(max(height_left, height_right)))
    if max_w < 100 or max_h < 100:
        return img
    # Skip warp if detected quad already covers >98% of the frame with minimal skew.
    if (max_w * max_h) / (w * h) > 0.98:
        return img
    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        img, matrix, (max_w, max_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    # Orthogonality guard: if the page contains straight horizontal/vertical lines
    # (e.g., tables, forms, CAD drawings) and perspective warping introduced shear
    # rather than reducing skew, fall back to pure rotation deskew + clean rect crop.
    h_before, v_before = _measure_line_skew(img)
    h_after, v_after = _measure_line_skew(warped)
    if v_before is not None and v_after is not None:
        if abs(v_after) > abs(v_before) + 1.2 and abs(v_after) > 1.5:
            deskew_ang = h_before if h_before is not None else v_before
            return _deskew_and_crop_rect(img, rect, deskew_ang)
    if h_before is not None and h_after is not None:
        if abs(h_after) > abs(h_before) + 1.2 and abs(h_after) > 1.5:
            return _deskew_and_crop_rect(img, rect, h_before)
    if page_mask is not None:
        # Paint background slivers (where the straight-edge quad overshoots a wavy
        # paper edge) with paper color instead of trimming, so no page content is lost.
        warped = _fill_outside_page(warped, page_mask, matrix, scale)
    else:
        # Fallback detector has no page mask: trim a tiny 0.8% border to
        # eliminate any dark background halo on the outer edge.
        trim_x = max(2, int(max_w * 0.008))
        trim_y = max(2, int(max_h * 0.008))
        if max_w > trim_x * 4 and max_h > trim_y * 4:
            warped = warped[trim_y : max_h - trim_y, trim_x : max_w - trim_x]
    return _fine_deskew_by_lines(warped)
def _fill_outside_page(
    warped: np.ndarray, small_mask: np.ndarray, matrix: np.ndarray, scale: float
) -> np.ndarray:
    """
    Warp the (downscaled) page mask into the rectified frame and replace
    non-page pixels near the outer border with the median paper color.
    Only a thin border band is touched, so interior content is never altered.
    """
    h, w = warped.shape[:2]
    # Homography from small-mask coordinates straight into the warped frame.
    to_full = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    m_small = (matrix @ to_full).astype(np.float64)
    mask = cv2.warpPerspective(
        small_mask.astype(np.float32) / 255.0, m_small, (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    # Smooth away the 1-small-pixel staircase of the upscaled mask before thresholding.
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, 0.8 / scale))
    page = (mask > 0.5).astype(np.uint8) * 255
    # Fill interior holes: only background connected to the outer contour counts.
    contours, _ = cv2.findContours(page, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return warped
    page = np.zeros_like(page)
    cv2.drawContours(page, [max(contours, key=cv2.contourArea)], -1, 255, thickness=-1)
    # The mask is ~1-3 small-pixels accurate; erode by that much to swallow the
    # halo and the shaded paper-edge line (about the width of the old 0.8% trim,
    # but only background/edge pixels are repainted instead of cropping content).
    e = max(3, int(np.ceil(3.0 / scale)))
    page = cv2.erode(page, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    # Restrict edits to a 3% border band.
    band = np.zeros((h, w), dtype=bool)
    bx, by = max(2, int(w * 0.03)), max(2, int(h * 0.03))
    band[:by, :] = band[-by:, :] = True
    band[:, :bx] = band[:, -bx:] = True
    outside = band & (page == 0)
    # Background slivers thinner than one mask pixel (where the straight quad edge
    # overshoots the paper by a few px) are invisible to the coarse mask. Catch them
    # as dark pixels inside a thin outer ring that are connected to the frame edge;
    # text near the edge is surrounded by paper, so it is not connected and stays.
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    inside_px = gray[page > 0]
    if inside_px.size:
        paper_lvl = float(np.median(inside_px[:: max(1, inside_px.size // 200000)]))
        ring = np.zeros((h, w), dtype=bool)
        ring[:e, :] = ring[-e:, :] = True
        ring[:, :e] = ring[:, -e:] = True
        dark = (ring & (gray < paper_lvl * 0.88)).astype(np.uint8)
        n, labels, _, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        if n > 1:
            edge_labels = np.unique(
                np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
            )
            edge_labels = edge_labels[edge_labels > 0]
            if edge_labels.size:
                sliver = np.isin(labels, edge_labels).astype(np.uint8)
                sliver = cv2.dilate(sliver, np.ones((5, 5), np.uint8)) > 0
                outside |= sliver & ring
    if not np.any(outside) or np.mean(outside) > 0.25:
        return warped
    return _fill_with_local_paper(warped, outside)
def _fill_with_local_paper(img: np.ndarray, fill_mask: np.ndarray) -> np.ndarray:
    """
    Replace `fill_mask` pixels with a smooth local paper-color estimate taken from
    the remaining pixels (text suppressed by a max filter), feathered at the seam.
    Matching local paper brightness keeps the fill invisible after illumination
    normalization; a single flat color would leave gray seams next to shaded paper.
    """
    if not np.any(fill_mask):
        return img
    h, w = img.shape[:2]
    s = min(1.0, 400.0 / max(h, w))
    sw, sh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    if small.ndim == 2:
        small = small[..., None]
    valid = cv2.resize((~fill_mask).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    valid = (valid > 0.99).astype(np.float32)
    # Max filter removes text strokes so the estimate follows the paper, not the ink.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    paper = cv2.dilate(small * valid[..., None], k)
    paper = paper.reshape(sh, sw, -1)
    valid_d = cv2.dilate(valid, k)
    # Normalized convolution: average only over valid (paper) pixels.
    sigma = max(2.0, max(sw, sh) * 0.02)
    num = cv2.GaussianBlur(paper * valid_d[..., None], (0, 0), sigmaX=sigma).reshape(sh, sw, -1)
    den = cv2.GaussianBlur(valid_d, (0, 0), sigmaX=sigma)[..., None]
    fallback = np.median(small[valid > 0], axis=0) if np.any(valid > 0) else small.reshape(-1, small.shape[2]).max(axis=0)
    est = np.where(den > 1e-3, num / np.maximum(den, 1e-3), fallback)
    est = cv2.resize(est, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, -1)
    alpha = cv2.GaussianBlur(fill_mask.astype(np.float32), (0, 0), sigmaX=2.0)
    alpha = np.maximum(alpha, fill_mask.astype(np.float32))[..., None]
    src = img.astype(np.float32).reshape(h, w, -1)
    out = np.clip(src * (1.0 - alpha) + est * alpha, 0, 255).astype(np.uint8)
    return out.reshape(img.shape)
def _fine_deskew_by_lines(img: np.ndarray) -> np.ndarray:
    """Apply a fine rotation deskew if clear straight edges/lines share a residual tilt."""
    h, w = img.shape[:2]
    # Estimate the angle on the inner page area (skip a 0.8% border band) so
    # page-edge artifacts and fill seams don't steer the Hough statistics.
    bx, by = max(2, int(w * 0.008)), max(2, int(h * 0.008))
    inner = img[by : h - by, bx : w - bx] if (w > bx * 4 and h > by * 4) else img
    ih, iw = inner.shape[:2]
    scale = min(1.0, 900.0 / max(ih, iw))
    small = cv2.resize(inner, (int(iw * scale), int(ih * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    min_len = int(min(small.shape[:2]) * 0.12)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720.0, threshold=60, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return img
    h_angles: list[float] = []
    h_weights: list[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0
        if abs(ang) < 10.0:
            h_angles.append(ang)
            h_weights.append(float(np.hypot(x2 - x1, y2 - y1)))
    if len(h_angles) < 6:
        return img
    arr = np.asarray(h_angles, dtype=np.float64)
    w_arr = np.asarray(h_weights, dtype=np.float64)
    order = np.argsort(arr)
    arr_s, w_s = arr[order], w_arr[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    q25 = float(np.interp(0.25, cdf, arr_s))
    q50 = float(np.interp(0.50, cdf, arr_s))
    q75 = float(np.interp(0.75, cdf, arr_s))
    if (q75 - q25) > 2.5 or abs(q50) <= 0.35 or abs(q50) >= 8.0:
        return img
    center = (w * 0.5, h * 0.5)
    rot = cv2.getRotationMatrix2D(center, float(q50), 1.0)
    # Expand the canvas so rotated corners (and the text near them) are not clipped.
    cos_a, sin_a = abs(rot[0, 0]), abs(rot[0, 1])
    new_w = int(np.ceil(h * sin_a + w * cos_a))
    new_h = int(np.ceil(h * cos_a + w * sin_a))
    rot[0, 2] += (new_w - w) * 0.5
    rot[1, 2] += (new_h - h) * 0.5
    out = cv2.warpAffine(
        img, rot, (new_w, new_h), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    # Fill the new corner wedges (and the interpolated seam) with local paper
    # color; replicating edge pixels would smear page-edge shading into streaks.
    coverage = cv2.warpAffine(
        np.full((h, w), 255, np.uint8), rot, (new_w, new_h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    wedge = cv2.dilate((coverage < 250).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return _fill_with_local_paper(out, wedge)
def _estimate_vertical_dewarp_field(gray: np.ndarray) -> np.ndarray | None:
    """
    Estimate a smooth 2D vertical displacement field dy(y, x) from curved text lines.
    Returns None if too few reliable text lines are detected.
    """
    h, w = gray.shape
    work_w = min(1000, w)
    scale = work_w / float(w)
    work_h = max(1, int(round(h * scale)))
    small = cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
    # Highlight dark text on light paper.
    bw = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    # Connect characters horizontally into text-line blobs.
    kx = max(15, int(work_w * 0.035))
    line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3))
    blobs = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, line_kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    sample_xs: list[float] = []
    sample_ys: list[float] = []
    sample_dys: list[float] = []
    valid_lines = 0
    line_y_centers: list[float] = []
    min_line_w = work_w * 0.25
    max_line_h = max(12, work_h * 0.05)
    for label_id in range(1, num_labels):
        x, y, cw, ch, area = stats[label_id]
        if cw < min_line_w or ch > max_line_h or ch < 3:
            continue
        if cw / float(ch) < 5.0:
            continue
        roi = labels[y : y + ch, x : x + cw] == label_id
        col_xs: list[float] = []
        col_ys: list[float] = []
        step = max(2, cw // 30)
        for cx in range(0, cw, step):
            ys_in_col = np.flatnonzero(roi[:, cx])
            if ys_in_col.size > 0:
                col_xs.append(float(x + cx))
                col_ys.append(float(y + ys_in_col.mean()))
        if len(col_xs) < 8:
            continue
        xs_arr = np.asarray(col_xs)
        ys_arr = np.asarray(col_ys)
        # Reject steeply slanted strokes (signatures, borders, diagram lines).
        lin_slope, _ = np.polyfit(xs_arr, ys_arr, deg=1)
        if abs(lin_slope) > 0.07:
            continue
        # Fit quadratic curve y = a*x^2 + b*x + c to the text line.
        xn = (xs_arr - work_w * 0.5) / (work_w * 0.5)
        coeffs = np.polyfit(xn, ys_arr, deg=2)
        fitted = np.polyval(coeffs, xn)
        residual = np.mean(np.abs(ys_arr - fitted))
        if residual > max(3.0, ch * 0.35):
            continue
        # Target straight baseline is the median y of this line.
        baseline = float(np.median(fitted))
        dy = fitted - baseline
        # Ignore extreme outliers (> 3.5% of page height).
        if np.max(np.abs(dy)) > work_h * 0.035:
            continue
        valid_lines += 1
        line_y_centers.append(baseline / work_h)
        for px, py, pdy in zip(xs_arr, fitted, dy):
            sample_xs.append(px / work_w)
            sample_ys.append(py / work_h)
            sample_dys.append(pdy / work_h)
    # Require enough well-distributed text lines across the page before dewarping.
    if valid_lines < 6 or len(sample_xs) < 60:
        return None
    if (max(line_y_centers) - min(line_y_centers)) < 0.35:
        return None
    # Fit a lightly regularized 2D surface (deg 2 in x, deg 1 in y)
    # for dy(x, y), and clamp evaluation coordinates to the text bounding box
    # so blank margins never suffer polynomial extrapolation blow-up.
    sx = np.asarray(sample_xs) * 2.0 - 1.0
    sy = np.asarray(sample_ys) * 2.0 - 1.0
    sd = np.asarray(sample_dys)
    design = np.column_stack(
        [
            np.ones_like(sx),
            sx,
            sx**2,
            sy,
            sx * sy,
            (sx**2) * sy,
        ]
    )
    reg = np.eye(design.shape[1], dtype=np.float64) * 0.05
    reg[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + reg, design.T @ sd)
    # Check if curvature/tilt is significant enough to warrant remapping.
    pred = design @ weights
    if np.max(np.abs(pred)) * work_h < 2.0:
        return None
    # Evaluate the smooth displacement field on full-resolution grid,
    # clamping coordinates to the observed text region so margins stay flat.
    grid_x = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    grid_y = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    gx, gy = np.meshgrid(grid_x, grid_y)
    gx_c = np.clip(gx, float(sx.min()), float(sx.max()))
    gy_c = np.clip(gy, float(sy.min()), float(sy.max()))
    dy_norm = (
        weights[0]
        + weights[1] * gx_c
        + weights[2] * (gx_c**2)
        + weights[3] * gy_c
        + weights[4] * gx_c * gy_c
        + weights[5] * (gx_c**2) * gy_c
    )
    # Safety guard: abort if displacement exceeds 8% of page height
    # or causes severe vertical stretching/compression.
    if float(np.max(np.abs(dy_norm))) > 0.08:
        return None
    dy_px = (dy_norm * h).astype(np.float32)
    ddy = np.diff(dy_px, axis=0)
    if float(np.min(1.0 + ddy)) < 0.85 or float(np.max(1.0 + ddy)) > 1.15:
        return None
    return dy_px
def _estimate_horizontal_dewarp_field(gray: np.ndarray) -> np.ndarray | None:
    """
    Estimate a smooth 2D horizontal displacement field dx(y, x) from vertical lines
    (such as table borders, ruled columns, and page frames).
    Returns None if too few reliable vertical lines are detected.
    """
    h, w = gray.shape
    work_w = min(1000, w)
    scale = work_w / float(w)
    work_h = max(1, int(round(h * scale)))
    small = cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    # Isolate vertical line segments and suppress horizontal text/rules.
    ky = max(19, int(work_h * 0.045))
    vert_only = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, ky)), iterations=1
    )
    # Bridge small gaps along vertical lines (e.g., where text or stamps cross a border).
    bridge_y = max(9, int(work_h * 0.02))
    vert_only = cv2.morphologyEx(
        vert_only, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, bridge_y)), iterations=1
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(vert_only, connectivity=8)
    sample_xs: list[float] = []
    sample_ys: list[float] = []
    sample_dxs: list[float] = []
    valid_lines = 0
    line_x_centers: list[float] = []
    min_line_h = work_h * 0.18
    max_line_w = max(10, work_w * 0.025)
    for label_id in range(1, num_labels):
        x, y, cw, ch, _ = stats[label_id]
        if ch < min_line_h or cw > max_line_w or cw < 1:
            continue
        if ch / float(cw) < 6.0:
            continue
        roi = labels[y : y + ch, x : x + cw] == label_id
        row_xs: list[float] = []
        row_ys: list[float] = []
        step = max(2, ch // 40)
        for ry in range(0, ch, step):
            xs_in_row = np.flatnonzero(roi[ry, :])
            if xs_in_row.size > 0:
                row_xs.append(float(x + xs_in_row.mean()))
                row_ys.append(float(y + ry))
        if len(row_ys) < 10:
            continue
        xs_arr = np.asarray(row_xs)
        ys_arr = np.asarray(row_ys)
        # Reject diagonal strokes (must be within ~6 deg of vertical).
        lin_slope, _ = np.polyfit(ys_arr, xs_arr, deg=1)
        if abs(lin_slope) > 0.10:
            continue
        yn = (ys_arr - work_h * 0.5) / (work_h * 0.5)
        coeffs = np.polyfit(yn, xs_arr, deg=2)
        fitted = np.polyval(coeffs, yn)
        residual = np.mean(np.abs(xs_arr - fitted))
        if residual > 2.5:
            continue
        baseline = float(np.median(fitted))
        dx = fitted - baseline
        if np.max(np.abs(dx)) > work_w * 0.04:
            continue
        valid_lines += 1
        line_x_centers.append(baseline / work_w)
        for px, py, pdx in zip(fitted, ys_arr, dx):
            sample_xs.append(px / work_w)
            sample_ys.append(py / work_h)
            sample_dxs.append(pdx / work_w)
    if valid_lines < 2 or len(sample_ys) < 30:
        return None
    if (max(line_x_centers) - min(line_x_centers)) < 0.25:
        return None
    # Fit a lightly regularized 2D surface (deg 1 in x, deg 2 in y) for dx(x, y)
    # so perspective trapezoid skew (x*y) and vertical bowing (y^2) are straightened.
    sx = np.asarray(sample_xs) * 2.0 - 1.0
    sy = np.asarray(sample_ys) * 2.0 - 1.0
    sd = np.asarray(sample_dxs)
    design = np.column_stack(
        [
            np.ones_like(sx),
            sx,
            sy,
            sy**2,
            sx * sy,
            sx * (sy**2),
        ]
    )
    reg = np.eye(design.shape[1], dtype=np.float64) * 0.05
    reg[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + reg, design.T @ sd)
    pred = design @ weights
    if np.max(np.abs(pred)) * work_w < 1.5:
        return None
    grid_x = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    grid_y = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    gx, gy = np.meshgrid(grid_x, grid_y)
    gx_c = np.clip(gx, float(sx.min()), float(sx.max()))
    gy_c = np.clip(gy, float(sy.min()), float(sy.max()))
    dx_norm = (
        weights[0]
        + weights[1] * gx_c
        + weights[2] * gy_c
        + weights[3] * (gy_c**2)
        + weights[4] * gx_c * gy_c
        + weights[5] * gx_c * (gy_c**2)
    )
    if float(np.max(np.abs(dx_norm))) > 0.08:
        return None
    dx_px = (dx_norm * w).astype(np.float32)
    ddx = np.diff(dx_px, axis=1)
    if float(np.min(1.0 + ddx)) < 0.85 or float(np.max(1.0 + ddx)) > 1.15:
        return None
    return dx_px


def _robust_polyfit(u: np.ndarray, v: np.ndarray, deg: int, iters: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial fit v(u) with iterative outlier rejection. Returns (inlier_mask, fitted_v)."""
    c, s = float(u.mean()), max(1.0, float(np.ptp(u)) * 0.5)
    un = (u - c) / s
    keep = np.ones(u.size, dtype=bool)
    coeffs = np.polyfit(un, v, deg)
    for _ in range(iters):
        res = np.abs(v - np.polyval(coeffs, un))
        new_keep = res < max(1.2, 3.0 * float(np.median(res[keep])) + 0.4)
        if new_keep.sum() < max(8, deg + 2) or np.array_equal(new_keep, keep):
            break
        keep = new_keep
        coeffs = np.polyfit(un[keep], v[keep], deg)
    return keep, np.polyval(coeffs, un)


def _fragments_join(
    gu: np.ndarray, gv: np.ndarray, us: np.ndarray, vs: np.ndarray, tol: float, max_gap: float
) -> bool:
    """
    True when fragment (us, vs) continues the line (gu, gv) across a gap (text or
    handwriting printed over it). Each side is extended with its own end slope and
    the two must meet in the middle of the gap, so a line on a bent sheet, whose
    halves have different slopes, is still recognised as one line.
    """
    if float(us.min()) >= float(gu.max()) - tol:
        left, right = (gu, gv), (us, vs)
    elif float(us.max()) <= float(gu.min()) + tol:
        left, right = (us, vs), (gu, gv)
    else:
        return False

    def end_line(u: np.ndarray, v: np.ndarray, at_right: bool) -> tuple[float, float, float]:
        order = np.argsort(u)
        u, v = u[order], v[order]
        m = max(5, u.size // 4)
        u, v = (u[-m:], v[-m:]) if at_right else (u[:m], v[:m])
        k = np.polyfit(u, v, 1)
        x_end = float(u[-1] if at_right else u[0])
        return x_end, float(np.polyval(k, x_end)), float(k[0])

    xl, yl, kl = end_line(*left, at_right=True)
    xr, yr, kr = end_line(*right, at_right=False)
    gap = xr - xl
    if gap > max_gap or abs(kl - kr) > 0.03:
        return False
    xm = 0.5 * (xl + xr)
    return abs((yl + kl * (xm - xl)) - (yr + kr * (xm - xr))) < tol + 0.01 * max(gap, 0.0)


def _bridge_thin_strokes(bw: np.ndarray, max_h: int, gap: int) -> np.ndarray:
    """
    Close small gaps along thin horizontal strokes, so a broken or dashed rule (common
    on photocopied forms) reads as one continuous line. Only components at most
    `max_h` px tall are bridged, so text glyphs are not smeared together.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    thin = stats[:, 3] <= max_h
    thin[0] = False
    pieces = thin[labels].astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1))
    return cv2.bitwise_or(bw, cv2.morphologyEx(pieces, cv2.MORPH_CLOSE, kernel))


def _trace_rule_ends(
    bw: np.ndarray, u: np.ndarray, v: np.ndarray, max_gap: int, max_run: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Follow a rule past both ends of its detected span, column by column, so a sharply
    bent end (paper curling up at an edge) is measured too. Each step looks for a thin
    ink run next to the position predicted from the recent slope. Tracing stops at a
    gap longer than `max_gap`, at an ink run taller than `max_run` (a column rule or a
    glyph crossing), or at the image border. Returns the extended (u, v) samples.
    """
    h, w = bw.shape
    pieces_u: list[np.ndarray] = []
    pieces_v: list[np.ndarray] = []
    for direction in (-1, 1):
        tail = slice(-8, None) if direction > 0 else slice(0, 8)
        hist_u, hist_v = list(u[tail]), list(v[tail])
        k = float(np.polyfit(hist_u, hist_v, 1)[0]) if len(hist_u) >= 2 else 0.0
        x = int(round(u[-1] if direction > 0 else u[0]))
        y = float(v[-1] if direction > 0 else v[0])
        found_u: list[float] = []
        found_v: list[float] = []
        miss = 0
        while True:
            x += direction
            if x < 0 or x >= w:
                break
            y_pred = y + k * direction
            yi = int(round(y_pred))
            lo, hi = max(0, yi - 2), min(h, yi + 3)
            rows = np.flatnonzero(bw[lo:hi, x]) + lo
            if rows.size == 0:
                y = y_pred
                miss += 1
                if miss > max_gap:
                    break
                continue
            top = bot = int(rows[np.argmin(np.abs(rows - y_pred))])
            while top > 0 and bw[top - 1, x]:
                top -= 1
            while bot < h - 1 and bw[bot + 1, x]:
                bot += 1
            if bot - top + 1 > max_run:
                break
            y = 0.5 * (top + bot)
            miss = 0
            found_u.append(float(x))
            found_v.append(y)
            hist_u.append(float(x))
            hist_v.append(y)
            if len(found_u) >= 4:
                k = float(np.clip(np.polyfit(hist_u[-16:], hist_v[-16:], 1)[0], -0.35, 0.35))
        if direction < 0:
            pieces_u.insert(0, np.asarray(found_u[::-1]))
            pieces_v.insert(0, np.asarray(found_v[::-1]))
        else:
            pieces_u.append(np.asarray(found_u))
            pieces_v.append(np.asarray(found_v))
    return (
        np.concatenate([pieces_u[0], u, pieces_u[1]]),
        np.concatenate([pieces_v[0], v, pieces_v[1]]),
    )


def _rule_curves(bw: np.ndarray, min_span_frac: float) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Extract long horizontal ruled lines (table borders, underlines) from a binary ink
    mask as centerline samples. Collinear fragments are merged so one physical rule
    gets one straightening target. Call on `bw.T` for vertical rules (coords swap).
    Returns (curves as (u_along, v_center) arrays, rule pixel mask).
    """
    h, w = bw.shape
    length = max(15, int(w * 0.04))
    # Thicken across the rule direction first so a rule tilted by a few degrees
    # still contains long straight runs (a thin 3-degree line would otherwise be
    # chopped into short pieces by the opening), then keep only real ink pixels.
    thick = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    rules = cv2.morphologyEx(
        thick, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
    )
    rules = cv2.bitwise_and(rules, bw)
    rules = cv2.morphologyEx(
        rules, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, length // 3), 1))
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(rules, connectivity=8)
    max_thick = max(3.0, h * 0.008)
    frags: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if cw < w * 0.06 or area / float(cw) > max_thick:
            continue
        roi = labels[y : y + ch, x : x + cw] == i
        us: list[float] = []
        vs: list[float] = []
        for c in range(0, cw, max(1, cw // 160)):
            r = np.flatnonzero(roi[:, c])
            if 0 < r.size <= 2 * max_thick + 2:
                us.append(float(x + c))
                vs.append(float(y + r.mean()))
        if len(us) >= 10:
            frags.append((np.asarray(us), np.asarray(vs)))
    # Merge collinear fragments (a rule broken by handwriting or faint ink).
    frags.sort(key=lambda f: -float(np.ptp(f[0])))
    tol = max(2.5, h * 0.004)
    groups: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for us, vs in frags:
        slope_f = np.polyfit(us, vs, 1)[0]
        for g in groups:
            gu = np.concatenate([p[0] for p in g])
            gv = np.concatenate([p[1] for p in g])
            k = np.polyfit(gu, gv, 1)
            if (
                abs(k[0] - slope_f) < 0.02 and float(np.median(np.abs(np.polyval(k, us) - vs))) < tol
            ) or _fragments_join(gu, gv, us, vs, tol, max_gap=w * 0.35):
                g.append((us, vs))
                break
        else:
            groups.append([(us, vs)])
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    for g in groups:
        gu = np.concatenate([p[0] for p in g])
        gv = np.concatenate([p[1] for p in g])
        if float(np.ptp(gu)) < w * min_span_frac:
            continue
        order = np.argsort(gu)
        gu, gv = gu[order], gv[order]
        keep, fitted = _robust_polyfit(gu, gv, 3 if np.ptp(gu) > w * 0.5 else 2)
        # Allow up to ~7 deg: on a bent sheet single table columns can lean 4-5 deg
        # while their neighbours are nearly upright (diagonal handwriting is rejected
        # later because it does not meet the ruled grid).
        if abs(float(np.polyfit(gu[keep], fitted[keep], 1)[0])) > 0.12:
            continue
        cu, cv = _trace_rule_ends(bw, gu[keep], fitted[keep], max_gap=max(4, int(w * 0.01)), max_run=int(max_thick))
        # Resample evenly: traced ends are found pixel by pixel and would otherwise
        # outweigh the body of the rule in later medians.
        step = max(1.0, float(np.median(np.diff(gu[keep]))))
        u_even = np.arange(cu[0], cu[-1] + 1e-6, step)
        cu, cv = u_even, np.interp(u_even, cu, cv)
        # A real rule has clear paper on at least one side. Inside a halftone fill
        # (a shaded header band) bridged speckle can form long "lines" that do not.
        xi = np.clip(np.round(cu).astype(int), 0, w - 1)
        yi = np.round(cv).astype(int)

        def ink_frac(o1: int, o2: int) -> float:
            hit = np.zeros(xi.size, dtype=bool)
            for o in range(o1, o2 + 1):
                yy = yi + o
                ok = (yy >= 0) & (yy < h)
                hit[ok] |= bw[yy[ok], xi[ok]] > 0
            return float(hit.mean())

        side = max(3, int(round(max_thick * 0.6)))
        if min(ink_frac(-side - 2, -side), ink_frac(side, side + 2)) > 0.3 * ink_frac(-1, 1):
            continue
        rules[np.clip(np.round(cv).astype(int), 0, h - 1), np.clip(cu.astype(int), 0, w - 1)] = 255
        curves.append((cu, cv))
    return curves, rules


def _dotted_line_curves(bw: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Find printed dotted leader lines ("Date ..........") and return them like ruled
    lines: (curves, pixel mask). Small dots are joined into strokes and traced with
    the rule extractor; a candidate is kept only if it is a row of evenly spaced dots,
    so Thai tone marks and paper specks are not mistaken for a leader line.
    """
    h, w = bw.shape
    dmax = max(3, int(round(w * 0.005)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    is_dot = (stats[:, 2] <= dmax) & (stats[:, 3] <= dmax) & (stats[:, 4] >= 2)
    is_dot[0] = False
    if int(is_dot.sum()) < 10:
        return [], np.zeros_like(bw)
    dots = is_dot[labels].astype(np.uint8) * 255
    kx = max(5, int(round(w * 0.009)))
    joined = cv2.morphologyEx(dots, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    candidates, mask = _rule_curves(joined, min_span_frac=0.06)
    pts = cents[is_dot]
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    for xs, ys in candidates:
        y_at = np.interp(pts[:, 0], xs, ys)
        inside = (pts[:, 0] >= xs[0]) & (pts[:, 0] <= xs[-1])
        px = np.sort(pts[inside & (np.abs(pts[:, 1] - y_at) <= 2.0), 0])
        if px.size < 10:
            continue
        gaps = np.diff(px)
        med = float(np.median(gaps))
        q1, q3 = np.percentile(gaps, [25, 75])
        if med <= 0 or med > kx or (q3 - q1) > 0.6 * med:
            continue
        curves.append((xs, ys))
    return curves, mask


def _filled_bar_edges(bw: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Top and bottom edges of shaded bars (table header bands printed as a solid or
    halftone fill). Their edges are straight printed lines too, and often the only
    reference above a table. Returns (edge curves, bar mask).
    """
    h, w = bw.shape
    k = max(5, int(round(w * 0.007)))
    m = max(9, int(round(w * 0.015)))
    solid = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (m, m)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    mask = np.zeros_like(bw)
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        if cw < w * 0.25:
            continue
        roi = labels[y : y + ch, x : x + cw] == i
        us: list[float] = []
        tops: list[float] = []
        bots: list[float] = []
        for c in range(0, cw, max(1, cw // 160)):
            r = np.flatnonzero(roi[:, c])
            if r.size:
                us.append(float(x + c))
                tops.append(float(y + r[0]))
                bots.append(float(y + r[-1]))
        if len(us) < 10:
            continue
        thick = np.asarray(bots) - np.asarray(tops)
        t10, t50, t90 = np.percentile(thick, [10, 50, 90])
        # A printed bar has a steady thickness; merged bold text or a photo does not.
        if t50 > h * 0.08 or (t90 - t10) > 0.5 * t50:
            continue
        u = np.asarray(us)
        edges = []
        for edge in (np.asarray(tops), np.asarray(bots)):
            keep, fitted = _robust_polyfit(u, edge, 3 if np.ptp(u) > w * 0.5 else 2)
            edges.append((u[keep], fitted[keep]))
        if any(abs(float(np.polyfit(eu, ev, 1)[0])) > 0.12 for eu, ev in edges):
            continue
        curves.extend(edges)
        mask[labels == i] = 255
    return curves, cv2.dilate(mask, np.ones((k, k), np.uint8))


def _text_line_curves(bw_text: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fit smooth centerline curves (x, y) to text lines (characters joined horizontally)."""
    h, w = bw_text.shape
    kx = max(15, int(w * 0.035))
    blobs = cv2.morphologyEx(
        bw_text, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3))
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    max_line_h = max(12, h * 0.065)
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        if cw < w * 0.20 or ch > max_line_h or ch < 3 or cw / float(ch) < 5.0:
            continue
        roi = labels[y : y + ch, x : x + cw] == i
        xs: list[float] = []
        ys: list[float] = []
        for cx in range(0, cw, max(2, cw // 40)):
            r = np.flatnonzero(roi[:, cx])
            if r.size:
                xs.append(float(x + cx))
                ys.append(float(y + r.mean()))
        if len(xs) < 8:
            continue
        xs_a, ys_a = np.asarray(xs), np.asarray(ys)
        if abs(np.polyfit(xs_a, ys_a, 1)[0]) > 0.07:
            continue
        keep, fitted = _robust_polyfit(xs_a, ys_a, 2)
        if float(np.mean(np.abs(ys_a[keep] - fitted[keep]))) > max(3.0, ch * 0.35):
            continue
        curves.append((xs_a[keep], fitted[keep]))
    return curves


def _membrane_field(
    px: np.ndarray, py: np.ndarray, val: np.ndarray, wts: np.ndarray,
    w: int, h: int, cell: float, lam: float = 0.1, ridge: float = 1e-3,
) -> np.ndarray:
    """
    Smooth scattered displacement samples onto a coarse node grid by minimizing
    sum w*(F(p)-val)^2 + lam*|grad F|^2 (bilinear F). Between reference lines this
    interpolates; far from data it decays gently instead of extrapolating wildly.
    Returns the node grid (rows = y, cols = x), node (i, j) at (j*cell, i*cell).
    """
    gw, gh = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    nx, ny = gw + 1, gh + 1
    n = nx * ny
    fx = np.clip(px / cell, 0.0, gw - 1e-6)
    fy = np.clip(py / cell, 0.0, gh - 1e-6)
    ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ax, ay = fx - ix, fy - iy
    m = px.size
    a_mat = np.zeros((m, n), dtype=np.float64)
    rows = np.arange(m)
    base = iy * nx + ix
    np.add.at(a_mat, (rows, base), (1 - ax) * (1 - ay))
    np.add.at(a_mat, (rows, base + 1), ax * (1 - ay))
    np.add.at(a_mat, (rows, base + nx), (1 - ax) * ay)
    np.add.at(a_mat, (rows, base + nx + 1), ax * ay)
    ata = (a_mat * wts[:, None]).T @ a_mat
    atb = a_mat.T @ (wts * val)
    idx = np.arange(n).reshape(ny, nx)
    for a, b in ((idx[:, :-1].ravel(), idx[:, 1:].ravel()), (idx[:-1, :].ravel(), idx[1:, :].ravel())):
        np.add.at(ata, (a, a), lam)
        np.add.at(ata, (b, b), lam)
        np.add.at(ata, (a, b), -lam)
        np.add.at(ata, (b, a), -lam)
    ata[np.diag_indices(n)] += ridge
    return np.linalg.solve(ata, atb).reshape(ny, nx)


def _weighted_median(values: list[float], weights: list[float]) -> float:
    v = np.asarray(values, dtype=np.float64)
    wt = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v)
    cdf = np.cumsum(wt[order]) / np.sum(wt)
    return float(np.interp(0.5, cdf, v[order]))


def _estimate_rule_guided_fields(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Straighten a page using its printed table/form rules as the primary reference
    (text lines as secondary). Every horizontal rule is mapped onto a perfectly
    horizontal line and every table column rule onto a perfectly vertical line;
    a smooth membrane field carries the correction to the content in between.
    Returns full-resolution (dx, dy) sampling offsets, or None when the page has
    no usable ruled lines (callers then fall back to text-line dewarping).
    """
    h, w = gray.shape
    work_w = min(1000, w)
    s = work_w / float(w)
    work_h = max(1, int(round(h * s)))
    small = cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    # Rules on photocopied forms are often broken or dashed: bridge thin pieces first.
    def bridged(b: np.ndarray) -> np.ndarray:
        return _bridge_thin_strokes(b, max(3, int(round(b.shape[1] * 0.004))), max(5, int(round(b.shape[1] * 0.012))))

    h_rules, h_mask = _rule_curves(bridged(bw), min_span_frac=0.25)
    if len(h_rules) < 2:
        return None
    v_cand, v_mask_t = _rule_curves(bridged(np.ascontiguousarray(bw.T)), min_span_frac=0.08)
    # Keep only vertical rules that belong to the ruled grid: they must meet at
    # least two horizontal rules (rejects tall handwriting strokes).
    v_rules: list[tuple[np.ndarray, np.ndarray]] = []
    tol = work_h * 0.015
    for ys_v, xs_v in v_cand:
        x_mid = float(np.median(xs_v))
        hits = 0
        for xs_h, ys_h in h_rules:
            if xs_h[0] - tol <= x_mid <= xs_h[-1] + tol:
                y_h = float(np.interp(x_mid, xs_h, ys_h))
                if ys_v.min() - tol <= y_h <= ys_v.max() + tol:
                    hits += 1
        if hits >= 2:
            v_rules.append((ys_v, xs_v))
    # Printed dotted leader lines ("Date ......") are straight references too; they
    # anchor areas the table does not reach (e.g. the header of a form).
    dotted, dot_mask = _dotted_line_curves(bw)
    # Edges of shaded header bars: straight references above the table.
    bars, bar_mask = _filled_bar_edges(bw)
    # Text lines, measured with rules, dots and bars erased so table cells don't merge into blobs.
    rule_px = cv2.dilate(
        cv2.bitwise_or(cv2.bitwise_or(cv2.bitwise_or(h_mask, v_mask_t.T), dot_mask), bar_mask),
        np.ones((5, 5), np.uint8),
    )
    text_lines = _text_line_curves(cv2.bitwise_and(bw, cv2.bitwise_not(rule_px)))
    # Printed lines outrank text near them. Text written on a rule or dotted line
    # (filled-in handwriting, cell contents) is guided by that line instead, and a
    # text line whose slope disagrees with a close printed line is a mis-detection
    # (e.g. merged with a signature). Either would otherwise fight the printed line
    # and fold the field between them.
    refs = h_rules + dotted + bars
    near = work_h * 0.05

    def overruled_by_reference(xs: np.ndarray, ys: np.ndarray) -> bool:
        slope_t = float(np.polyfit(xs, ys, 1)[0])
        for u, v in refs:
            lo, hi = max(xs[0], u[0]), min(xs[-1], u[-1])
            if hi - lo < 0.5 * float(np.ptp(xs)):
                continue
            sel = (xs >= lo) & (xs <= hi)
            ref_y = np.interp(xs[sel], u, v)
            gap = float(np.median(ref_y - ys[sel]))
            if 0.0 < gap < near:
                return True
            if abs(gap) < 2.0 * near and abs(float(np.polyfit(xs[sel], ref_y, 1)[0]) - slope_t) > 0.025:
                return True
        return False

    text_lines = [c for c in text_lines if not overruled_by_reference(*c)]
    xc, yc = work_w * 0.5, work_h * 0.5
    # Global tilt of horizontal lines from the rules (length-weighted median).
    tan_t = _weighted_median(
        [np.polyfit(u, v, 1)[0] for u, v in h_rules], [float(np.ptp(u)) for u, _ in h_rules]
    )
    # Lean of vertical lines; a pure rotation is assumed when there are no column rules.
    if v_rules:
        tan_l = _weighted_median(
            [np.polyfit(u, v, 1)[0] for u, v in v_rules], [float(np.ptp(u)) for u, _ in v_rules]
        )
    else:
        tan_l = -tan_t
    cell = max(12.0, max(work_w, work_h) * 0.025)
    # dy samples: each horizontal curve -> its own straight target row.
    py_l, px_l, pv_l, pw_l = [], [], [], []
    # Printed rules are precise references (weight 4), dotted leaders nearly so (3),
    # shaded-bar edges are slightly ragged (2); text lines are noisier (Thai
    # above/below marks and handwriting shift their centroid), so they only guide gently.
    for curves, weight in ((h_rules, 4.0), (dotted, 3.0), (bars, 2.0), (text_lines, 0.3)):
        for xs, ys in curves:
            tgt = float(np.median(ys - (xs - xc) * tan_t))
            step = max(1, int(len(xs) // max(8, int(np.ptp(xs) / (cell * 0.5)))))
            xs_s, ys_s = xs[::step], ys[::step]
            px_l.append(xs_s - (tgt - yc) * tan_l)
            py_l.append(np.full(xs_s.size, tgt))
            pv_l.append(ys_s - tgt - (xs_s - xc) * tan_t)
            pw_l.append(np.full(xs_s.size, weight))
    dy_grid = _membrane_field(
        np.concatenate(px_l), np.concatenate(py_l), np.concatenate(pv_l), np.concatenate(pw_l),
        work_w, work_h, cell,
    )
    # dx samples: each vertical rule -> its own straight target column.
    if v_rules:
        px_l, py_l, pv_l, pw_l = [], [], [], []
        for ys, xs in v_rules:
            tgt = float(np.median(xs - (ys - yc) * tan_l))
            step = max(1, int(len(ys) // max(8, int(np.ptp(ys) / (cell * 0.5)))))
            ys_s, xs_s = ys[::step], xs[::step]
            px_l.append(np.full(ys_s.size, tgt))
            py_l.append(ys_s - (tgt - xc) * tan_t)
            pv_l.append(xs_s - tgt - (ys_s - yc) * tan_l)
            pw_l.append(np.full(ys_s.size, 4.0))
        dx_grid = _membrane_field(
            np.concatenate(px_l), np.concatenate(py_l), np.concatenate(pv_l), np.concatenate(pw_l),
            work_w, work_h, cell,
        )
    else:
        dx_grid = np.zeros_like(dy_grid)
    # Evaluate on the full-resolution grid (node lookup via remap), back in full-res px.
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    nodes_x = gx * np.float32(s / cell)
    nodes_y = gy * np.float32(s / cell)
    dy_res = cv2.remap(dy_grid.astype(np.float32), nodes_x, nodes_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dx_res = cv2.remap(dx_grid.astype(np.float32), nodes_x, nodes_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dy = (dy_res / s + (gx - w * 0.5) * np.float32(tan_t)).astype(np.float32)
    dx = (dx_res / s + (gy - h * 0.5) * np.float32(tan_l)).astype(np.float32)
    # Safety: no large displacements and no fold-over / strong local stretching.
    if float(np.max(np.abs(dy))) > h * 0.06 or float(np.max(np.abs(dx))) > w * 0.06:
        return None
    ddy = np.diff(dy[::4, ::4], axis=0) / 4.0
    ddx = np.diff(dx[::4, ::4], axis=1) / 4.0
    if float(np.min(ddy)) < -0.3 or float(np.max(ddy)) > 0.3 or float(np.min(ddx)) < -0.3 or float(np.max(ddx)) > 0.3:
        return None
    return dx, dy


def dewarp_page(img: np.ndarray) -> np.ndarray:
    """
    Flatten curved/tilted lines on a photographed page. Pages with printed rules
    (tables, forms) are straightened from those rules plus text lines; other pages
    use text-line curvature and any vertical lines.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fields = _estimate_rule_guided_fields(gray)
    if fields is not None:
        dx, dy = fields
    else:
        dy = _estimate_vertical_dewarp_field(gray)
        dx = _estimate_horizontal_dewarp_field(gray)
    if dy is None and dx is None:
        return img
    h, w = gray.shape
    map_x, map_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    # Sample from (x + dx, y + dy) so curved/tilted lines map onto straight axes.
    map_x_warped = np.clip(map_x + dx, 0, w - 1) if dx is not None else map_x
    map_y_warped = np.clip(map_y + dy, 0, h - 1) if dy is not None else map_y
    return cv2.remap(
        img,
        map_x_warped,
        map_y_warped,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
def _estimate_background(channel: np.ndarray) -> np.ndarray:
    """Estimate smooth background illumination using downscaled morphological closing."""
    h, w = channel.shape
    scale = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(
        channel,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    k = max(15, int(min(small.shape) * 0.04) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(5.0, k * 0.6))
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
def _unsharp_mask(img: np.ndarray, amount: float = 0.6) -> np.ndarray:
    """Apply subtle unsharp masking to sharpen text edges."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
def enhance_scan(img: np.ndarray, mode: str = "bw", strength: float = 1.0) -> np.ndarray:
    """Remove shadows, whiten paper background, and sharpen text."""
    strength = float(np.clip(strength, 0.3, 2.5))
    if mode == "color":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        bg = np.maximum(_estimate_background(l_ch), 1.0)
        norm_l = np.clip((l_ch.astype(np.float32) / bg) * 255.0, 0, 255)
        # Stretch luminance so paper hits pure white and black ink deepens cleanly.
        white_pt = np.clip(236.0 - 14.0 * (strength - 1.0), 205.0, 248.0)
        black_pt = np.clip(22.0 + 12.0 * (strength - 1.0), 5.0, 50.0)
        stretched = np.clip((norm_l - black_pt) / max(1.0, white_pt - black_pt) * 255.0, 0, 255)
        norm_l_u8 = _unsharp_mask(stretched.astype(np.uint8), amount=0.55 * strength)
        # Desaturate paper-like pixels (bright & low chroma) to pure neutral white
        # while keeping blue/red ink, stamps, and highlights vivid.
        a_f = a_ch.astype(np.float32) - 128.0
        b_f = b_ch.astype(np.float32) - 128.0
        chroma = np.sqrt(a_f**2 + b_f**2)
        # Smoothly blend chroma to 0 for bright paper pixels.
        paper_weight = np.clip((norm_l_u8.astype(np.float32) - 215.0) / 30.0, 0.0, 1.0)
        low_chroma = np.clip((18.0 - chroma) / 10.0, 0.0, 1.0)
        keep_color = 1.0 - (paper_weight * low_chroma)
        a_clean = np.clip(128.0 + a_f * keep_color * 1.15, 0, 255).astype(np.uint8)
        b_clean = np.clip(128.0 + b_f * keep_color * 1.15, 0, 255).astype(np.uint8)
        merged = cv2.merge([norm_l_u8, a_clean, b_clean])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = np.maximum(_estimate_background(gray), 1.0)
    norm = np.clip((gray.astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)
    sharpened = _unsharp_mask(norm, amount=0.6 * strength)
    if mode == "gray":
        white_pt = max(210.0, 245.0 - 15.0 * (strength - 1.0))
        out = np.clip((sharpened.astype(np.float32) / white_pt) * 255.0, 0, 255).astype(np.uint8)
        return out
    # "bw" mode: soft-thresholding S-curve for pure white paper and crisp dark text
    # while preserving anti-aliased glyph edges.
    f = sharpened.astype(np.float32) / 255.0
    # Pivot around ~0.72 (adjustable by strength): pixels above pivot push to 1.0 (white).
    pivot = np.clip(0.75 - 0.06 * (strength - 1.0), 0.55, 0.88)
    gain = 14.0 * strength
    s_curve = 1.0 / (1.0 + np.exp(-gain * (f - pivot)))
    # Rescale so values well above pivot become pure 255 and dark ink stays near 0.
    lo = 1.0 / (1.0 + np.exp(-gain * (0.15 - pivot)))
    hi = 1.0 / (1.0 + np.exp(-gain * (0.92 - pivot)))
    rescaled = np.clip((s_curve - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    return (rescaled * 255.0).astype(np.uint8)
def process_image(
    img: np.ndarray,
    crop: bool = True,
    dewarp: bool = True,
    split_pages: bool = False,
    mode: str = "bw",
    strength: float = 1.0,
    pad_left: float = 0.0,
) -> list[np.ndarray]:
    """Run the full scan-clear pipeline on a single input image."""
    pages = split_two_pages(img) if split_pages else [img]
    results: list[np.ndarray] = []
    for page in pages:
        current = auto_crop_perspective(page) if crop else page
        if dewarp:
            current = dewarp_page(current)
        enhanced = enhance_scan(current, mode=mode, strength=strength)
        if pad_left > 0:
            enhanced = add_white_margin(enhanced, left_pct=pad_left)
        results.append(enhanced)
    return results


def add_white_margin(img: np.ndarray, left_pct: float = 0.0) -> np.ndarray:
    """Add a pure-white margin on the left, sized as a percent of page width."""
    px = int(round(img.shape[1] * float(np.clip(left_pct, 0.0, 50.0)) / 100.0))
    if px <= 0:
        return img
    return cv2.copyMakeBorder(img, 0, 0, px, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
def iter_input_images(input_path: Path) -> Iterable[Path]:
    """Yield image files from a single file or directory."""
    if input_path.is_file():
        yield input_path
        return
    for p in sorted(input_path.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            yield p
def save_pdf(image_paths: list[Path], pdf_path: Path) -> None:
    """Combine processed images into a single multi-page PDF."""
    pil_images: list[Image.Image] = []
    for p in image_paths:
        with Image.open(p) as im:
            pil_images.append(im.convert("RGB"))
    if not pil_images:
        return
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    first, rest = pil_images[0], pil_images[1:]
    first.save(str(pdf_path), save_all=True, append_images=rest, resolution=200.0)
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Document scanner: crop, dewarp, whiten paper, sharpen text."
    )
    parser.add_argument("input", type=Path, help="Input image file or directory of images.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output image file (for single input) or output directory.",
    )
    parser.add_argument(
        "--mode",
        choices=["bw", "gray", "color"],
        default="bw",
        help="Enhancement mode: bw (default), gray, or color.",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Disable automatic border detection and perspective correction.",
    )
    parser.add_argument(
        "--no-dewarp",
        action="store_true",
        help="Disable rule/text-line straightening (dewarping).",
    )
    parser.add_argument(
        "--split-pages",
        action="store_true",
        help="Split two-page book spreads along the center spine gutter.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Whitening and contrast strength (default: 1.0, range 0.3-2.5).",
    )
    parser.add_argument(
        "--pad-left",
        type=float,
        default=0.0,
        help="Add a white margin on the left side, as a percent of page width (e.g. 5). Default: 0.",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=92,
        help="JPEG output quality from 1 to 100 (default: 92).",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_clean",
        help="Filename suffix before .jpg when writing to an output directory (default: _clean).",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Optional path to export all processed pages as a single PDF.",
    )
    return parser
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        print(f"Error: input path not found: {args.input}", file=sys.stderr)
        return 1
    inputs = list(iter_input_images(args.input))
    if not inputs:
        print(f"Error: no supported images found in: {args.input}", file=sys.stderr)
        return 1
    single_file_output = (
        args.input.is_file() and not args.split_pages and args.output.suffix.lower() in SUPPORTED_EXTS
    )
    saved_paths: list[Path] = []
    for src in inputs:
        img = imread_unicode(src)
        if img is None:
            print(f"Warning: could not read {src}, skipping.", file=sys.stderr)
            continue
        pages = process_image(
            img,
            crop=not args.no_crop,
            dewarp=not args.no_dewarp,
            split_pages=args.split_pages,
            mode=args.mode,
            strength=args.strength,
            pad_left=args.pad_left,
        )
        for idx, page in enumerate(pages, start=1):
            if single_file_output:
                out_path = args.output
            else:
                page_tag = f"_p{idx}" if len(pages) > 1 else ""
                file_suffix = args.suffix[:-4] if args.suffix.lower().endswith(".jpg") else args.suffix
                out_name = f"{src.stem}{page_tag}{file_suffix}.jpg"
                out_path = args.output / out_name
            if imwrite_unicode(out_path, page, quality=args.quality):
                saved_paths.append(out_path)
                print(f"Saved: {out_path}")
            else:
                print(f"Error: failed to write {out_path}", file=sys.stderr)
                return 1
    if args.pdf and saved_paths:
        save_pdf(saved_paths, args.pdf)
        print(f"Saved PDF: {args.pdf}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())

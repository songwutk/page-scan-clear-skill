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
def _detect_page_quad_grabcut(small: np.ndarray) -> np.ndarray | None:
    """Segment the paper sheet using LAB paper-color statistics + GrabCut."""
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
        return None
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(closed, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # Break any thin bridges to the image border before selecting the paper component.
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    # Keep the largest connected component containing (or closest to) the center.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels <= 1:
        return None
    center_label = int(labels[h // 2, w // 2])
    if center_label == 0 or stats[center_label, cv2.CC_STAT_AREA] < h * w * 0.20:
        # Pick largest non-background component.
        areas = stats[1:, cv2.CC_STAT_AREA]
        center_label = int(np.argmax(areas)) + 1
        if stats[center_label, cv2.CC_STAT_AREA] < h * w * 0.20:
            return None
    page_mask = np.where(labels == center_label, 255, 0).astype(np.uint8)
    # Smooth small notches/fingers along the boundary.
    page_mask = cv2.morphologyEx(
        page_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    )
    return _fit_quad_from_mask(page_mask)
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
    page_quad = _detect_page_quad_grabcut(small)
    if page_quad is not None:
        page_quad = page_quad / scale
    else:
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
    # Trim a tiny 0.8% border to eliminate any dark background halo on the outer edge.
    trim_x = max(2, int(max_w * 0.008))
    trim_y = max(2, int(max_h * 0.008))
    if max_w > trim_x * 4 and max_h > trim_y * 4:
        warped = warped[trim_y : max_h - trim_y, trim_x : max_w - trim_x]
    return _fine_deskew_by_lines(warped)
def _fine_deskew_by_lines(img: np.ndarray) -> np.ndarray:
    """Apply a fine rotation deskew if clear straight edges/lines share a residual tilt."""
    h, w = img.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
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
    return cv2.warpAffine(
        img, rot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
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
def dewarp_page(img: np.ndarray) -> np.ndarray:
    """Flatten curved text lines and straighten vertical lines on a photographed page."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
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
) -> list[np.ndarray]:
    """Run the full scan-clear pipeline on a single input image."""
    pages = split_two_pages(img) if split_pages else [img]
    results: list[np.ndarray] = []
    for page in pages:
        current = auto_crop_perspective(page) if crop else page
        if dewarp:
            current = dewarp_page(current)
        enhanced = enhance_scan(current, mode=mode, strength=strength)
        results.append(enhanced)
    return results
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
        help="Disable curved text-line dewarping.",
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

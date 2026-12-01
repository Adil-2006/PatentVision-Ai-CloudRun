"""End-to-end two-stage pipeline:
Stage 1 (Background Removal & Validation):
  load & detect existing transparency -> automatic background removal -> localization ->
  segmentation -> mask validation -> save background-removed RGBA cutout & preview.
Stage 2 (Patent Technical Drawing Generation from Isolated Product):
  mask-isolated detail-preserving edge extraction on original photo -> outer silhouette extraction ->
  internal structural contour extraction -> combine contours -> branding cleanup ->
  rendering (PNG + SVG) -> measurable quality & output validation.
"""
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.ai.background import (
    BackgroundRemover,
    ClassicalBackgroundRemover,
    RembgBackgroundRemover,
    cutout_preview_bgr,
    cutout_rgba,
    get_background_remover,
)
from app.ai.branding import clean_branding_and_text, suppress_branding_on_image
from app.ai.contour import ContourSet, extract_contours
from app.ai.errors import PipelineError
from app.ai.hand_removal import exclude_hands_from_mask
from app.ai.imaging import encode_png, load_image, scale_box
from app.ai.localization import gap_for, localize_product
from app.ai.mask_validation import assess_border_cropping, choose_mask, clean_mask, evaluate_mask
from app.ai.rendering import overlay_outline, render_drawing, render_svg, validate_drawing
from app.ai.segmentation import ClassicalSegmenter, Segmenter, get_segmenter
from app.core.config import Settings, get_settings

STAGES = (
    "load",
    "background_removal",
    "localization",
    "segmentation",
    "mask_validation",
    "contour_extraction",
    "branding_cleanup",
    "rendering",
    "output_validation",
)


@dataclass
class PipelineOutput:
    background_removed: bytes  # RGBA PNG
    mask: bytes  # binary PNG, white product on black
    outline: bytes  # PNG: extracted outline over the source photo
    drawing: bytes  # PNG: white background, black outline
    drawing_svg: bytes  # SVG: the same drawing as vector paths
    metrics: dict
    diagnostics: dict[str, bytes] = field(default_factory=dict)


def _chaikin_smooth(pts: np.ndarray, iterations: int = 1, closed: bool = False) -> np.ndarray:
    """Corner-cutting algorithm to produce smooth, publication-grade technical curves without staircase artifacts."""
    if len(pts) < 3:
        return pts
    curr = pts.copy()
    for _ in range(iterations):
        res = []
        n = len(curr)
        end = n if closed else n - 1
        if not closed:
            res.append(curr[0])
        for i in range(end):
            p0 = curr[i]
            p1 = curr[(i + 1) % n]
            res.append(0.75 * p0 + 0.25 * p1)
            res.append(0.25 * p0 + 0.75 * p1)
        if not closed:
            res.append(curr[-1])
        curr = np.array(res, dtype=np.float32)
    return curr


def extract_photo_edges(
    bgr: np.ndarray,
    view_type: str | None = None,
    edge_low: float | None = None,
    edge_high: float | None = None,
    smoothing_strength: float | None = None,
    texture_suppression: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool]:
    """Extract clean structural patent-style edges using adaptive smoothing and Canny."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Detect high-frequency surface texture (woven fabric mesh, felt, knurling, cloth grain)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hp = gray.astype(float) - cv2.GaussianBlur(gray, (5, 5), 1.0).astype(float)
    hp_energy = float(np.mean(np.abs(hp)))
    is_textured = bool(texture_suppression or (lap_var > 200.0 and hp_energy > 2.4))

    if is_textured:
        # Suppress stochastic surface micro-texture (felt, fabric, grain) while keeping real housing seams
        s_val = float(smoothing_strength if smoothing_strength is not None else 95.0)
        low_t = float(edge_low if edge_low is not None else 65.0)
        high_t = float(edge_high if edge_high is not None else 165.0)
        denoised = cv2.medianBlur(gray, 15)
        blurred = cv2.bilateralFilter(denoised, d=9, sigmaColor=s_val, sigmaSpace=s_val)
        blurred = cv2.GaussianBlur(blurred, (7, 7), 2.2)
        raw_edges = cv2.Canny(blurred, int(low_t), int(high_t), L2gradient=True)
        k_heal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        photo_edges = cv2.morphologyEx(raw_edges, cv2.MORPH_CLOSE, k_heal)
        edges_weak = cv2.Canny(blurred, int(max(15.0, low_t * 0.6)), int(low_t), L2gradient=True)
    else:
        # Clean, consistent extraction for molded/machined products across all 7 views
        s_val = float(smoothing_strength if smoothing_strength is not None else 45.0)
        low_t = float(edge_low if edge_low is not None else 26.0)
        high_t = float(edge_high if edge_high is not None else 78.0)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.bilateralFilter(enhanced, d=7, sigmaColor=s_val, sigmaSpace=s_val)
        raw_edges = cv2.Canny(blurred, int(low_t), int(high_t), L2gradient=True)
        k_heal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        photo_edges = cv2.morphologyEx(raw_edges, cv2.MORPH_CLOSE, k_heal)
        edges_weak = cv2.Canny(blurred, int(max(8.0, low_t * 0.6)), int(low_t), L2gradient=True)

    return photo_edges, gray, blurred, edges_weak, low_t, high_t, is_textured


def _extract_clustered_perforations(
    gray: np.ndarray, eroded_mask: np.ndarray, branding_mask: np.ndarray
) -> list[np.ndarray]:
    """Recover subtle clustered geometric holes/perforations (e.g. strainer vents) even in soft photos."""
    h, w = gray.shape
    min_side = min(h, w)
    if min_side < 300 or not eroded_mask.any():
        return []
    k = max(13, int(min_side / 65) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    roi = cv2.erode(eroded_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if branding_mask.any():
        roi[branding_mask > 0] = 0
    if not roi.any():
        return []

    cand = np.where((bh >= 14) & (roi > 0), 255, 0).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_c, labels_c, stats_c, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)

    holes = []
    min_area = max(16, int(0.000012 * h * w))
    max_area = max(120, int(0.00055 * h * w))
    for i in range(1, n_c):
        x, y, bw, bh_c, area = stats_c[i]
        if not (min_area <= area <= max_area):
            continue
        ar = bw / float(max(1, bh_c))
        if not (0.40 <= ar <= 2.5):
            continue
        if area / float(max(1, bw * bh_c)) < 0.45:
            continue
        if float(bh[labels_c == i].max()) < 16.0:
            continue
        holes.append({"idx": i, "cx": x + bw / 2.0, "cy": y + bh_c / 2.0, "area": float(area)})

    if len(holes) < 4:
        return []

    radius = 0.16 * max(h, w)
    out: list[np.ndarray] = []
    for h_item in holes:
        neighbors = sum(
            1
            for o in holes
            if o is not h_item
            and 0.35 <= (o["area"] / h_item["area"]) <= 2.8
            and np.hypot(o["cx"] - h_item["cx"], o["cy"] - h_item["cy"]) <= radius
        )
        if neighbors >= 3:
            comp_mask = np.where(labels_c == h_item["idx"], 255, 0).astype(np.uint8)
            cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                pts = c.reshape(-1, 2).astype(np.float32)
                if len(pts) >= 5:
                    sm = cv2.approxPolyDP(pts, 0.015 * cv2.arcLength(pts, True), True)
                    smoothed = _chaikin_smooth(sm.reshape(-1, 2).astype(np.float32), iterations=2, closed=True)
                    out.append(smoothed)
    return out


def _trim_background_rim_halo(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trim narrow 2-5px background color bleed clinging to the outer rim of a mask."""
    h, w = mask.shape
    ring = max(4, int(0.03 * min(h, w)))
    border = np.ones((h, w), dtype=bool)
    border[ring : max(ring + 1, h - ring), ring : max(ring + 1, w - ring)] = False

    core = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    if not core.any() or not border.any():
        return mask

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    border_lab = np.median(lab[border], axis=0)
    core_lab = np.median(lab[core > 0], axis=0)
    if float(np.linalg.norm(core_lab - border_lab)) < 25.0:
        return mask

    rim = (mask > 0) & (core == 0)
    if not rim.any():
        return mask

    rim_lab = lab[rim]
    d_bg = np.linalg.norm(rim_lab - border_lab, axis=1)
    d_core = np.linalg.norm(rim_lab - core_lab, axis=1)
    # Only strip pixels that actually match the background color (never dark stickers on light bodies)
    halo = (d_bg < 22.0) & (d_bg + 12.0 < d_core)
    if not halo.any():
        return mask

    trimmed = mask.copy()
    ys, xs = np.nonzero(rim)
    trimmed[ys[halo], xs[halo]] = 0
    trimmed = cv2.morphologyEx(trimmed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return trimmed if trimmed.any() else mask


def _filter_internal_contours(
    raw_cnts: list[np.ndarray],
    smoothed_gray: np.ndarray,
    shape: tuple[int, int],
    min_cnt_len: float,
    suppress_tex: bool,
) -> list[np.ndarray]:
    """Filter noise specks and shading ticks while keeping structural seams and perforation clusters."""
    h, w = shape
    min_side = min(h, w)
    long_thresh = max(min_cnt_len, 0.022 * min_side)
    if suppress_tex:
        long_thresh = max(long_thresh, 0.04 * min_side)
    loop_min_len = max(10.0, 0.008 * min_side)

    gx = cv2.Sobel(smoothed_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    candidates: list[dict] = []
    loop_entries: list[dict] = []

    for c in raw_cnts:
        length = float(cv2.arcLength(c, False))
        if len(c) < 3 or length < 5.0:
            continue
        x_c, y_c, bw_c, bh_c = cv2.boundingRect(c)
        dist_ends = float(np.linalg.norm(c[0][0] - c[-1][0]))
        pts_xy = c.reshape(-1, 2)
        ys_p = np.clip(pts_xy[:, 1], 0, h - 1)
        xs_p = np.clip(pts_xy[:, 0], 0, w - 1)
        mean_grad = float(grad_mag[ys_p, xs_p].mean())

        is_loop = dist_ends <= 8.0 and len(c) >= 5 and bw_c >= 4 and bh_c >= 4 and length >= loop_min_len
        diag = float(np.hypot(bw_c, bh_c))
        # Reject chaotic wandering noise/texture scribbles (perimeter >> bbox diagonal)
        if length > 3.2 * max(diag, 1.0):
            continue
        if suppress_tex and (not is_loop) and (length > 2.6 * max(diag, 1.0)):
            continue

        entry = {
            "c": c,
            "length": length,
            "bw": bw_c,
            "bh": bh_c,
            "cx": x_c + bw_c / 2.0,
            "cy": y_c + bh_c / 2.0,
            "area": max(1.0, float(bw_c * bh_c)),
            "mean_grad": mean_grad,
            "is_loop": is_loop,
            "keep": False,
        }
        if is_loop:
            loop_entries.append(entry)
        candidates.append(entry)

    # Identify clustered perforation loops (e.g., strainer holes, vent grids) vs isolated noise specks
    cluster_radius = 0.16 * max(h, w)
    for le in loop_entries:
        min_iso_len = max(48.0, 0.045 * min_side) if suppress_tex else max(36.0, 0.032 * min_side)
        if le["length"] >= min_iso_len and le["mean_grad"] >= 18.0:
            le["keep"] = True
            continue
        if suppress_tex:
            continue
        if le["length"] > 140.0 or not (0.35 <= le["bw"] / max(1, le["bh"]) <= 2.8):
            continue
        neighbors = 0
        for other in loop_entries:
            if other is le:
                continue
            area_ratio = other["area"] / le["area"]
            if not (0.30 <= area_ratio <= 3.3):
                continue
            dist = float(np.hypot(other["cx"] - le["cx"], other["cy"] - le["cy"]))
            if dist <= cluster_radius:
                neighbors += 1
                if neighbors >= 2:
                    break
        if neighbors >= 2:
            le["keep"] = True

    out: list[np.ndarray] = []
    for entry in candidates:
        if not entry["is_loop"]:
            if entry["length"] < long_thresh:
                continue
            if max(entry["bw"], entry["bh"]) < max(6, int(0.008 * min_side)):
                continue
            # Suppress faint short shading ticks while preserving crisp structural seams
            if entry["length"] < 0.08 * min_side and entry["mean_grad"] < 22.0:
                continue
            if suppress_tex and entry["length"] < 0.06 * min_side:
                continue
            entry["keep"] = True

        if not entry["keep"]:
            continue

        c = entry["c"]
        length = entry["length"]
        is_loop = entry["is_loop"]
        eps_int = (0.0025 if not is_loop else 0.0018) * length
        if is_loop:
            c_closed = np.vstack([c, c[0:1]])
            sm = cv2.approxPolyDP(c_closed.astype(np.float32), eps_int, True)
            smoothed_c = _chaikin_smooth(sm.reshape(-1, 2).astype(np.float32), iterations=2, closed=True)
        else:
            sm = cv2.approxPolyDP(c.astype(np.float32), eps_int, False)
            smoothed_c = _chaikin_smooth(sm.reshape(-1, 2).astype(np.float32), iterations=1, closed=False)

        pts = smoothed_c.reshape(-1, 2).astype(np.float32)
        if len(pts) >= 2:
            out.append(pts)
    return out


def fill_enclosed_cavities(mask: np.ndarray) -> np.ndarray:
    """Fill fully enclosed background cavities inside the product (such as transparent bodies, inner liquid chambers)."""
    h, w = mask.shape[:2]
    inv = cv2.bitwise_not(mask)
    n_inv, labels_inv, stats_inv, _ = cv2.connectedComponentsWithStats(inv)
    solid = mask.copy()
    for i in range(1, n_inv):
        x, y, bw, bh, area = stats_inv[i]
        if x > 0 and y > 0 and x + bw < w and y + bh < h:
            solid[labels_inv == i] = 255
    return solid


def validate_view_geometry(view_type: str | None, contours: ContourSet, shape: tuple[int, int]) -> list[str]:
    """View-specific geometry and orientation validation."""
    warnings: list[str] = []
    if not contours.outer or not view_type:
        return warnings
    all_pts = np.concatenate(contours.outer)
    mn, mx = all_pts.min(axis=0), all_pts.max(axis=0)
    bw, bh = float(mx[0] - mn[0]), float(mx[1] - mn[1])
    if bh <= 0 or bw <= 0:
        warnings.append("Extracted geometry has degenerate dimensions.")
        return warnings
    ratio = bw / bh
    vt = view_type.strip().lower().replace("_", "").replace(" ", "")
    if vt in ("top", "topview", "bottom", "bottomview"):
        if ratio < 0.40 or ratio > 2.5:
            warnings.append(f"{view_type} has unusual aspect ratio ({ratio:.2f}); verify capture orientation.")
    elif vt in ("front", "frontview", "rear", "rearview", "left", "leftside", "right", "rightside"):
        if ratio > 3.0:
            warnings.append(f"{view_type} has disproportionate width ({ratio:.2f}); verify boundary isolation.")
    return warnings


def run_pipeline(
    data: bytes,
    settings: Settings | None = None,
    on_stage: Callable[[str], None] | None = None,
    remover: BackgroundRemover | None = None,
    segmenter: Segmenter | None = None,
    view_type: str | None = None,
    product_description: str | None = None,
    product_name: str | None = None,
    detail_level: str | None = None,
    edge_low: float | None = None,
    edge_high: float | None = None,
    smoothing_strength: float | None = None,
    min_contour_length: float | None = None,
    texture_suppression: bool | None = None,
    line_width: float | None = None,
) -> PipelineOutput:
    settings = settings or get_settings()
    remover = remover or get_background_remover(settings.background_remover)
    segmenter = segmenter or get_segmenter(
        settings.segmenter, settings.sam_checkpoint, settings.sam_model_type
    )
    stage = on_stage or (lambda _name: None)

    stage("load")
    loaded = load_image(data, settings.processing_max_side)
    bgr = loaded.bgr
    w, h = loaded.size
    vt_norm = (view_type or "").strip().lower().replace("_", "").replace(" ", "")

    # STAGE 1: Mandatory Automatic Background Removal (or Transparency Validation) BEFORE Edge/Drawing Extraction
    stage("background_removal")
    foreground = remover.remove(bgr, loaded.prior_mask)
    bg_method = getattr(remover, "last_method", "prior_alpha" if loaded.has_transparency else "classical")
    bg_fallback = bool(getattr(remover, "fallback_used", False))
    hand_removed = False
    if not loaded.has_transparency:
        foreground, hand_removed = exclude_hands_from_mask(bgr, foreground)

    stage("localization")
    loc = localize_product(foreground)
    if loc.foreground.shape != bgr.shape[:2]:
        raise PipelineError("localization", "Detector and segmenter coordinate spaces do not match.")

    stage("segmentation")
    if loaded.has_transparency:
        fg_name = "prior-alpha"
    elif bg_method == "rembg":
        fg_name = "rembg"
    else:
        fg_name = "foreground-mask"

    gap = gap_for((h, w))
    # Fast path: when an AI/alpha cutout already produces a clean, single-component, non-clipped mask,
    # it mathematically outranks any GrabCut candidate in choose_mask() (-0.55/-0.65 preference bonus),
    # so running two extra GrabCut passes would waste several seconds with identical results.
    fast_chosen = None
    if isinstance(segmenter, ClassicalSegmenter) and fg_name in ("rembg", "prior-alpha"):
        cleaned_fg = clean_mask(loc.foreground, gap, settings.keep_openings)
        fg_rep = evaluate_mask(fg_name, cleaned_fg, loc.foreground)
        if fg_rep.accepted and fg_rep.border_contact <= 0.08:
            n_comp, _, _, _ = cv2.connectedComponentsWithStats(cleaned_fg, connectivity=8)
            if max(1, n_comp - 1) == 1:
                fast_chosen = (cleaned_fg, fg_name, [fg_rep])

    if fast_chosen is not None:
        stage("mask_validation")
        raw_mask, chosen, reports = fast_chosen
    else:
        candidates = segmenter.segment(
            bgr, loc.box, loc.foreground, view_type=view_type, foreground_name=fg_name
        )
        stage("mask_validation")
        raw_mask, chosen, reports = choose_mask(
            candidates, loc.foreground, gap, settings.keep_openings
        )
    if not settings.keep_openings:
        mask = fill_enclosed_cavities(raw_mask)
    else:
        mask = raw_mask

    # Morphological mask cleanup to bridge specular chamfers and eliminate small notches
    k_mask = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_mask)

    # Bottom text banner suppression (for cropped mobile UI screenshots)
    bot_y = int(h * 0.84)
    row_sum = (mask_clean[bot_y:, :] > 0).sum(axis=1)
    for r_idx in range(len(row_sum) - 1):
        if row_sum[r_idx] == 0 and row_sum[r_idx + 1] > 0:
            mask_clean[bot_y + r_idx:, :] = 0
            break

    if bg_method == "rembg" and not loaded.has_transparency:
        mask_clean = _trim_background_rim_halo(bgr, mask_clean)

    # Build validated Stage 1 outputs (background-removed RGBA cutout & white-matte preview)
    cutout_rgba_img = cutout_rgba(bgr, mask_clean)
    cutout_preview_img = cutout_preview_bgr(bgr, mask_clean)
    cutout_rgba_bytes = encode_png(cutout_rgba_img)
    cutout_preview_bytes = encode_png(cutout_preview_img)

    # STAGE 2: Detail-Preserving Edge & Structural Contour Extraction from Original Photo (Mask-Restricted)
    stage("contour_extraction")
    # Isolate original photo pixels inside the validated foreground mask with rim-matched exterior
    # so room walls/furniture outside the mask never bleed into CLAHE or bilateral smoothing.
    eroded_rim = cv2.erode(mask_clean, np.ones((3, 3), np.uint8), iterations=1)
    rim_pixels = (mask_clean > 0) & (eroded_rim == 0)
    fill_color = (
        np.median(bgr[rim_pixels], axis=0).astype(np.uint8)
        if rim_pixels.any()
        else np.array([255, 255, 255], np.uint8)
    )
    bgr_isolated = np.empty_like(bgr)
    bgr_isolated[:, :] = fill_color
    keep_region = cv2.dilate(mask_clean, np.ones((3, 3), np.uint8), iterations=1) > 0
    bgr_isolated[keep_region] = bgr[keep_region]

    bgr_clean, branding_mask, branding_regions = suppress_branding_on_image(bgr_isolated, mask_clean)

    photo_edges, gray, smoothed, edges_weak, low_t, high_t, is_textured = extract_photo_edges(
        bgr_clean,
        view_type=view_type,
        edge_low=edge_low,
        edge_high=edge_high,
        smoothing_strength=smoothing_strength,
        texture_suppression=texture_suppression,
    )
    if branding_mask.any():
        photo_edges[branding_mask > 0] = 0

    # Restrict photo edges strictly inside the interior of the validated product mask
    erode_iters = max(2, round(min(h, w) / 150)) if min(h, w) >= 600 else 2
    eroded_mask = cv2.erode(mask_clean, np.ones((3, 3), np.uint8), iterations=erode_iters)
    internal_edges = cv2.bitwise_and(photo_edges, photo_edges, mask=eroded_mask)

    min_area = 8 if is_textured else 5

    # Filter tiny isolated noise specks (< min_area px)
    n_ie, labels_ie, stats_ie, _ = cv2.connectedComponentsWithStats(internal_edges, connectivity=8)
    clean_internal = np.zeros_like(internal_edges)
    for i in range(1, n_ie):
        if stats_ie[i, cv2.CC_STAT_AREA] >= min_area:
            clean_internal[labels_ie == i] = 255

    # External product silhouette extracted separately from validated Stage 1 mask
    silhouette_contours = extract_contours(mask_clean, keep_openings=settings.keep_openings)
    smoothed_outer: list[np.ndarray] = []
    for oc in silhouette_contours.outer:
        length = float(cv2.arcLength(oc.astype(np.float32), True))
        eps_out = 0.0008 * length
        sm = cv2.approxPolyDP(oc.astype(np.float32), eps_out, True)
        smoothed_o = _chaikin_smooth(sm.reshape(-1, 2).astype(np.float32), iterations=1, closed=True)
        smoothed_outer.append(smoothed_o)

    # Extract internal structural contours directly from photographic edges
    raw_int_cnts, _ = cv2.findContours(clean_internal, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    edge_density = float(np.count_nonzero(clean_internal)) / max(1.0, float(np.count_nonzero(eroded_mask)))
    heavy_texture = (is_textured and edge_density > 0.03) or (edge_density > 0.045)
    default_len = max(55.0, 0.06 * min(h, w)) if heavy_texture else (18.0 if is_textured else 6.0)
    min_cnt_len = float(min_contour_length if min_contour_length is not None else default_len)
    suppress_tex = bool(texture_suppression or getattr(settings, "texture_suppression", False) or is_textured or heavy_texture)
    internal_contours = _filter_internal_contours(
        raw_int_cnts, smoothed, (h, w), min_cnt_len=min_cnt_len, suppress_tex=suppress_tex
    )
    if not suppress_tex and not is_textured:
        # Recover any faint clustered perforations (e.g. soft-focus strainer holes) without duplicating existing ones
        perf_holes = _extract_clustered_perforations(gray, eroded_mask, branding_mask)
        if perf_holes:
            existing_centers = [c.mean(axis=0) for c in internal_contours if len(c) > 0]
            min_dist = max(8.0, 0.012 * min(h, w))
            for ph in perf_holes:
                pc = ph.mean(axis=0)
                if not any(np.linalg.norm(pc - ec) < min_dist for ec in existing_centers):
                    internal_contours.append(ph)
                    existing_centers.append(pc)

    # Combine external silhouette and internal structural lines
    has_internal_active = view_type is not None or getattr(settings, "preserve_internal_features", False)

    contours = ContourSet(
        outer=smoothed_outer if smoothed_outer else silhouette_contours.outer,
        holes=silhouette_contours.holes,
        internal=internal_contours if has_internal_active else [],
    )

    stage("branding_cleanup")
    contours, branding_warnings = clean_branding_and_text(contours, branding_regions, (h, w))

    stage("rendering")
    default_lw = 4.8
    effective_line_width = float(line_width if line_width is not None else default_lw)
    drawing = render_drawing(
        contours, long_side=settings.drawing_long_side, line_width=effective_line_width
    )
    drawing_svg_bytes = render_svg(
        contours, long_side=settings.drawing_long_side, line_width=effective_line_width
    ).encode("utf-8")

    # Build diagnostic visualizations (including Stage 1 background-removed cutout & preview)
    sil_canvas = np.full((h, w), 255, np.uint8)
    for c in contours.outer + contours.holes:
        pts = np.round(c).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(sil_canvas, [pts], isClosed=True, color=0, thickness=2, lineType=cv2.LINE_AA)

    comb_canvas = sil_canvas.copy()
    for c in contours.internal:
        pts = np.round(c).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(comb_canvas, [pts], isClosed=False, color=0, thickness=1, lineType=cv2.LINE_AA)

    overlay_diag = overlay_outline(bgr, contours)

    # Encode each unique raster once and share bytes across primary outputs & aliases
    original_png = encode_png(bgr, compression=1)
    mask_png = encode_png(mask_clean)
    outline_png = encode_png(overlay_diag)
    smoothed_png = encode_png(smoothed, compression=1)
    photo_edges_png = encode_png(photo_edges, compression=1)
    clean_internal_png = encode_png(clean_internal, compression=1)
    comb_canvas_png = encode_png(comb_canvas, compression=1)
    drawing_png = encode_png(drawing.image)

    diagnostics = {
        # Standard Diagnostic Stages
        "original_image": original_png,
        "background_removed": cutout_rgba_bytes,
        "background_removed_preview": cutout_preview_bytes,
        "segmentation_mask": mask_png,
        "segmentation_overlay": outline_png,
        "grayscale_image": encode_png(gray, compression=1),
        "smoothed_image": smoothed_png,
        "weak_edges": encode_png(edges_weak, compression=1),
        "strong_edges": photo_edges_png,
        "structural_edges": clean_internal_png,
        "external_silhouette": encode_png(sil_canvas, compression=1),
        "combined_edges": comb_canvas_png,
        "patent_drawing": drawing_png,
        # Backward-compatible aliases for test suites and frontend components (zero extra encode cost)
        "original_normalized": original_png,
        "denoised_image": smoothed_png,
        "photo_edges": photo_edges_png,
        "internal_edges": clean_internal_png,
        "refined_contours": comb_canvas_png,
        "cleaned_contours": comb_canvas_png,
        "final_patent_drawing": drawing_png,
    }

    stage("output_validation")
    drawing_report = validate_drawing(drawing)
    view_warnings = validate_view_geometry(view_type, contours, (w, h))
    cropped_edges = assess_border_cropping(mask_clean)

    # Measure short disconnected fragments inside internal contours
    short_fragments = sum(1 for c in contours.internal if float(cv2.arcLength(c, False)) < 18.0)
    frag_ratio = round(short_fragments / max(1, len(contours.internal)), 4)

    quality_warnings: list[str] = list(branding_warnings) + list(view_warnings)
    chosen_report = next((r for r in reports if r.name == chosen), None)
    if chosen_report:
        if chosen != "center-grabcut" and chosen_report.contamination > 0.08:
            quality_warnings.append(
                f"Elevated background contamination detected ({chosen_report.contamination * 100:.1f}%)."
            )
        if chosen_report.border_contact > 0.05:
            quality_warnings.append(
                f"Product boundary touches image border ({chosen_report.border_contact * 100:.1f}%)."
            )
    if bg_fallback:
        quality_warnings.append("AI background removal was unavailable; fallback classical segmentation used.")
    if chosen == "foreground-mask" and len(reports) > 1 and bg_method != "rembg":
        quality_warnings.append("Primary segmentation failed; conservative foreground mask used.")
    if loaded.background_kind == "complex" and bg_method == "classical" and chosen != "center-grabcut" and not loaded.has_transparency:
        if not any("segmentation" in q.lower() for q in quality_warnings):
            quality_warnings.append("Complex room background isolated with classical segmentation; inspect boundary accuracy.")
    if len(contours.outer) > 1:
        quality_warnings.append(
            f"Multiple outer components detected ({len(contours.outer)}). User review required."
        )
    if short_fragments > 65 and frag_ratio > 0.70 and not is_textured:
        quality_warnings.append(
            f"Excessive fragmented internal noise detected ({short_fragments} short fragments); inspect detail quality."
        )
    if drawing_report.get("ink_fraction", 0.0) < 0.0012:
        quality_warnings.append("Generated drawing has very low contour completeness; inspect product outline.")

    quality_status = "review_required" if quality_warnings else "passed"

    quality_checks = {
        "input_kind": "transparent_cutout" if loaded.has_transparency else f"{loaded.background_kind}_background",
        "background_removal_method": bg_method,
        "foreground_area_ratio": round(float(np.count_nonzero(mask_clean)) / mask_clean.size, 4),
        "border_contact_ratio": round(chosen_report.border_contact, 4) if chosen_report else 0.0,
        "cropped_edges": cropped_edges,
        "contamination_ratio": round(chosen_report.contamination, 4) if chosen_report else 0.0,
        "outer_components": len(contours.outer),
        "openings": len(contours.holes),
        "fragmented_noise_count": short_fragments,
        "fragmented_noise_ratio": frag_ratio,
        "ink_fraction": drawing_report.get("ink_fraction"),
        "line_width_ratio": drawing_report.get("line_width_ratio"),
    }

    metrics = {
        "original_size": list(loaded.original_size),
        "processed_size": [w, h],
        "scale": round(loaded.scale, 5),
        "box": list(loc.box),
        "box_original": list(scale_box(loc.box, 1.0 / loaded.scale)),
        "segmenter": settings.segmenter,
        "background_remover_method": bg_method,
        "hand_removed": hand_removed,
        "input_kind": quality_checks["input_kind"],
        "mask_candidate": chosen,
        "mask_area_ratio": quality_checks["foreground_area_ratio"],
        "fallback_used": (chosen == "foreground-mask" and len(reports) > 1) or bg_fallback,
        "candidates": [r.as_dict() for r in reports],
        "contours": len(contours.outer),
        "openings": len(contours.holes),
        "internal_lines": len(contours.internal),
        "contour_points": contours.point_count,
        "drawing": drawing_report,
        "branding_regions": [r.as_dict() for r in branding_regions],
        "quality_status": quality_status,
        "quality_warnings": quality_warnings,
        "quality_checks": quality_checks,
        "detail_level": detail_level or getattr(settings, "drawing_detail_level", "standard"),
        "texture_suppression": suppress_tex,
        "texture_detected": is_textured,
        "edge_thresholds": [low_t, high_t],
        "diagnostics": {k: True for k in diagnostics.keys()},
    }
    return PipelineOutput(
        background_removed=cutout_rgba_bytes,
        mask=mask_png,
        outline=outline_png,
        drawing=drawing_png,
        drawing_svg=drawing_svg_bytes,
        metrics=metrics,
        diagnostics=diagnostics,
    )

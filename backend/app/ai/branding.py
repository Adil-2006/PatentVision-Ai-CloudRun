"""Branding, sticker, decal, logo, and printed text detection, inpainting, and cleanup.

Detects flat printed decals/stickers (via Lab color contrast + internal stroke density)
and rotation-invariant printed text/logo clusters (via Top-Hat / Black-Hat luminance
contrast), inpaints them before edge extraction, and filters any residual contours
while preserving genuine 3D structural seams, divider walls, and perforations.
"""
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from app.ai.contour import ContourSet


@dataclass
class BrandingRegion:
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    description: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "bbox": [int(v) for v in self.bbox],
            "confidence": round(float(self.confidence), 3),
            "description": self.description,
        }


def _compute_branding_masks(
    bgr: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, list[BrandingRegion]]:
    """Return (binary branding_mask inside product, list of BrandingRegion)."""
    if not mask.any():
        return np.zeros_like(mask), []

    orig_h, orig_w = mask.shape
    scale = min(1.0, 800.0 / max(orig_h, orig_w))
    if scale < 1.0:
        sw, sh = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
        work_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        work_mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        work_bgr, work_mask = bgr, mask

    h, w = work_mask.shape
    product_area = float(np.count_nonzero(work_mask))
    edge_pad = max(3, int(0.005 * min(h, w)))
    interior_mask = cv2.erode(
        work_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge_pad + 1, 2 * edge_pad + 1)),
    )
    if not interior_mask.any():
        interior_mask = work_mask

    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2Lab)
    l_ch = lab[:, :, 0]
    k_hat = max(11, int(min(h, w) / 45) | 1)
    hat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_hat, k_hat))
    tophat = cv2.morphologyEx(l_ch, cv2.MORPH_TOPHAT, hat_kernel)
    blackhat = cv2.morphologyEx(l_ch, cv2.MORPH_BLACKHAT, hat_kernel)
    stroke_contrast = np.maximum(tophat, blackhat)

    branding_mask = np.zeros_like(work_mask)
    detected: list[BrandingRegion] = []

    # 1. Surface decal / sticker detector (handles torn, curved, rotated, and edge-adjacent labels)
    med_lab = np.median(lab[interior_mask > 0].astype(np.float32), axis=0)
    lab_f = lab.astype(np.float32)
    dl = lab_f[:, :, 0] - med_lab[0]
    da = lab_f[:, :, 1] - med_lab[1]
    db = lab_f[:, :, 2] - med_lab[2]
    delta_e = np.sqrt(dl * dl + 1.5 * da * da + 1.5 * db * db)

    decal_cand = np.where((delta_e > 52.0) & (interior_mask > 0), 255, 0).astype(np.uint8)
    k_decal = max(7, int(min(h, w) / 90) | 1)
    decal_closed = cv2.morphologyEx(
        decal_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_decal, k_decal))
    )
    decal_closed = cv2.bitwise_and(decal_closed, interior_mask)

    ys_m, xs_m = np.nonzero(work_mask)
    prod_w = max(1, int(xs_m.max() - xs_m.min()))
    prod_h = max(1, int(ys_m.max() - ys_m.min()))

    n_d, labels_d, stats_d, _ = cv2.connectedComponentsWithStats(decal_closed, connectivity=8)
    for i in range(1, n_d):
        x, y, bw, bh, area = stats_d[i]
        if area < 0.0015 * product_area or area > 0.28 * product_area:
            continue
        comp = labels_d == i
        # Guard against curved side-wall crescents / shadows wrapping > 55% of the product span
        if bw > 0.55 * prod_w or bh > 0.55 * prod_h:
            continue
        # Verify printed ink/text transitions or strong localized chromatic badge shift
        comp_contrast = stroke_contrast[comp]
        p98_stroke = float(np.percentile(comp_contrast, 98)) if comp_contrast.size else 0.0
        max_stroke = float(comp_contrast.max()) if comp_contrast.size else 0.0
        comp_ab = float(np.hypot(np.median(da[comp]), np.median(db[comp])))
        has_printed_content = p98_stroke > 68.0 and max_stroke > 95.0
        is_colored_badge = comp_ab > 16.0 and area <= 0.15 * product_area and max(bw, bh) <= 0.40 * max(prod_w, prod_h)
        if not (has_printed_content or is_colored_badge):
            continue

        branding_mask[comp] = 255
        conf = 0.94 if has_printed_content else 0.85
        inv = 1.0 / scale
        detected.append(
            BrandingRegion(
                bbox=(round(x * inv), round(y * inv), round(bw * inv), round(bh * inv)),
                confidence=conf,
                description=f"Surface decal/sticker at ({round(x * inv)},{round(y * inv)})",
            )
        )

    # 2. Rotation-invariant printed text & logo stroke clusters (inside deeper margin)
    text_pad = max(6, int(0.015 * min(h, w)))
    text_roi = cv2.erode(
        work_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * text_pad + 1, 2 * text_pad + 1)),
    )
    if text_roi.any():
        raw_strokes = np.where((stroke_contrast > 72) & (text_roi > 0), 255, 0).astype(np.uint8)
        k_grp = max(5, int(min(h, w) / 85) | 1)
        grouped = cv2.morphologyEx(
            raw_strokes, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_grp, k_grp))
        )
        n_t, labels_t, stats_t, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        for i in range(1, n_t):
            x, y, bw, bh, area = stats_t[i]
            box_area = bw * bh
            if box_area < 36 or box_area > 0.15 * product_area:
                continue
            if max(bw, bh) > 0.35 * max(w, h):
                continue
            if bw < 5 or bh < 5:
                continue
            comp = labels_t == i
            # Skip already-captured decal regions
            if np.mean(branding_mask[comp] > 0) > 0.70:
                continue

            stroke_dens = float(np.count_nonzero(raw_strokes[y : y + bh, x : x + bw])) / float(box_area)
            max_c = float(stroke_contrast[comp].max())
            # Guard against 1D structural crevices/rim arcs (thin elongated edge strips)
            if max(bw, bh) > 0.14 * max(w, h) and stroke_dens < 0.28:
                continue
            if max_c >= 80.0 and stroke_dens >= 0.16:
                branding_mask[comp] = 255
                conf = float(np.clip(0.65 + (max_c - 75.0) / 200.0, 0.72, 0.95))
                inv = 1.0 / scale
                detected.append(
                    BrandingRegion(
                        bbox=(round(x * inv), round(y * inv), round(bw * inv), round(bh * inv)),
                        confidence=conf,
                        description=f"Surface text/logo cluster at ({round(x * inv)},{round(y * inv)})",
                    )
                )

    if branding_mask.any():
        k_dil = max(5, int(0.008 * min(h, w)) | 1)
        branding_mask = cv2.dilate(
            branding_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
        )
        branding_mask = cv2.bitwise_and(branding_mask, interior_mask)

    if scale < 1.0:
        branding_mask = cv2.resize(branding_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        orig_pad = max(3, int(0.005 * min(orig_h, orig_w)))
        orig_interior = cv2.erode(
            mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * orig_pad + 1, 2 * orig_pad + 1)),
        )
        if orig_interior.any():
            branding_mask = cv2.bitwise_and(branding_mask, orig_interior)

    return branding_mask, detected


def detect_branding_regions(bgr: np.ndarray, mask: np.ndarray) -> list[BrandingRegion]:
    """Identify regions on the product surface likely to contain printed text, logos, or stickers."""
    _, regions = _compute_branding_masks(bgr, mask)
    return regions


def suppress_branding_on_image(
    bgr: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[BrandingRegion]]:
    """Detect printed stickers/logos/text and inpaint them cleanly prior to edge extraction."""
    branding_mask, regions = _compute_branding_masks(bgr, mask)
    if not branding_mask.any():
        return bgr, branding_mask, regions

    h, w = bgr.shape[:2]
    cleaned = bgr.copy()
    # Inpaint per bounding region (+padding) to stay fast on high-res photos
    n_b, _, stats_b, _ = cv2.connectedComponentsWithStats(branding_mask, connectivity=8)
    pad = max(12, int(0.015 * min(h, w)))
    for i in range(1, n_b):
        x, y, bw, bh, area = stats_b[i]
        if area < 15:
            continue
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        roi_bgr = cleaned[y0:y1, x0:x1]
        roi_mask = branding_mask[y0:y1, x0:x1]
        cleaned[y0:y1, x0:x1] = cv2.inpaint(roi_bgr, roi_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    return cleaned, branding_mask, regions


def clean_branding_and_text(
    contours: ContourSet,
    branding_regions: list[BrandingRegion],
    mask_shape: tuple[int, int],
) -> tuple[ContourSet, list[str]]:
    """Remove residual branding/text contours while preserving outer silhouette and structural seams."""
    warnings: list[str] = []
    if not branding_regions:
        return contours, warnings

    h, w = mask_shape[:2]

    filtered_holes = []
    removed_count = 0
    for h_pts in contours.holes:
        hx, hy, hw, hh = cv2.boundingRect(h_pts.astype(np.int32))
        hcx, hcy = hx + hw / 2.0, hy + hh / 2.0
        is_branding_hole = False
        for reg in branding_regions:
            if reg.confidence < 0.70:
                continue
            rx, ry, rw, rh = reg.bbox
            if rx - 5 <= hcx <= rx + rw + 5 and ry - 5 <= hcy <= ry + rh + 5:
                is_branding_hole = True
                break
        if is_branding_hole:
            removed_count += 1
        else:
            filtered_holes.append(h_pts)

    filtered_internal = []
    for line_pts in contours.internal:
        lx, ly, lw, lh = cv2.boundingRect(line_pts.astype(np.int32))
        lcx, lcy = lx + lw / 2.0, ly + lh / 2.0
        arc_len = float(cv2.arcLength(line_pts.astype(np.float32), False))
        straightness = arc_len / float(max(lw, lh, 1))

        is_branding = False
        for reg in branding_regions:
            if reg.confidence < 0.70:
                continue
            rx, ry, rw, rh = reg.bbox
            inside_center = rx - 4 <= lcx <= rx + rw + 4 and ry - 4 <= lcy <= ry + rh + 4
            contained_in_box = (
                lx >= rx - 6 and ly >= ry - 6 and lx + lw <= rx + rw + 6 and ly + lh <= ry + rh + 6
            )
            if (lw > 0.90 * rw or lh > 0.90 * rh) and straightness <= 1.6 and lw > 0.25 * w:
                continue
            if contained_in_box or (lw <= 0.25 * w and lh <= 0.25 * h and inside_center):
                is_branding = True
                break

        if not is_branding:
            filtered_internal.append(line_pts)

    if removed_count > 0:
        warnings.append(
            f"Suppressed {removed_count} surface branding/text loop(s) from technical drawing."
        )

    new_contours = ContourSet(
        outer=list(contours.outer),
        holes=filtered_holes,
        internal=filtered_internal,
    )
    return new_contours, warnings

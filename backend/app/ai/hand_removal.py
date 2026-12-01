"""Border-anchored human hand, finger, and arm exclusion for product masks.

Separates human skin regions entering from the image frame from the centered product
while safeguarding tan/wood-colored products that lack a distinct non-skin core.
"""
import cv2
import numpy as np


def detect_skin_pixels(bgr: np.ndarray) -> np.ndarray:
    """Return a conservative 0/255 mask of pixels matching human skin chromaticity."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b_ch, g_ch, r_ch = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]

    ycrcb_skin = (
        (y_ch >= 72)
        & (cr_ch >= 140)
        & (cr_ch <= 178)
        & (cb_ch >= 77)
        & (cb_ch <= 126)
        & ((cr_ch.astype(np.int16) - cb_ch.astype(np.int16)) >= 22)
    )
    hsv_skin = ((h_ch <= 22) | (h_ch >= 168)) & (s_ch >= 32) & (s_ch <= 190) & (v_ch >= 75)
    rgb_skin = (
        (r_ch > g_ch)
        & (r_ch > b_ch)
        & ((r_ch.astype(np.int16) - b_ch.astype(np.int16)) >= 22)
    )
    raw = np.where(ycrcb_skin & hsv_skin & rgb_skin, 255, 0).astype(np.uint8)
    # Break narrow 1-2px rim bridges before tracing border-connected hand components
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return raw


def _refine_hand_boundary(
    bgr: np.ndarray,
    full_mask: np.ndarray,
    non_skin_fg: np.ndarray,
    hand_mask: np.ndarray,
) -> np.ndarray:
    """Snap the product-hand boundary to the real visible edge using color-guided GrabCut."""
    h, w = full_mask.shape
    scale = min(1.0, 640.0 / max(h, w))
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    small_full = cv2.resize(full_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) if scale < 1 else full_mask
    small_ns = cv2.resize(non_skin_fg, (sw, sh), interpolation=cv2.INTER_NEAREST) if scale < 1 else non_skin_fg
    small_hand = cv2.resize(hand_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) if scale < 1 else hand_mask

    k_fg = max(5, sw // 60) | 1
    k_bg = max(5, sw // 70) | 1
    sure_fg = cv2.erode(small_ns, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_fg, k_fg)))
    sure_hand = cv2.erode(small_hand, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg)))
    hand_fringe = cv2.dilate(small_hand, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg + 6, k_bg + 6)))
    # Restrict GrabCut adjustments strictly to a local zone around the hand; never alter distant product edges.
    hand_zone = cv2.dilate(small_hand, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))

    if not sure_fg.any() or not sure_hand.any():
        return non_skin_fg

    gc = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    gc[small_full > 0] = cv2.GC_FGD
    gc[(small_full > 0) & (hand_zone > 0)] = cv2.GC_PR_FGD
    gc[hand_fringe > 0] = cv2.GC_PR_BGD
    gc[sure_hand > 0] = cv2.GC_BGD
    gc[sure_fg > 0] = cv2.GC_FGD

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small_bgr, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return non_skin_fg

    refined = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if scale < 1:
        refined = np.where(cv2.resize(refined, (w, h), interpolation=cv2.INTER_LINEAR) > 127, 255, 0).astype(np.uint8)
    # Never expand beyond the original foreground mask or re-include the hand core
    refined = cv2.bitwise_and(refined, full_mask)
    refined = cv2.bitwise_and(refined, cv2.bitwise_not(hand_mask))
    return refined if refined.any() else non_skin_fg


def _repair_hand_occlusion(mask: np.ndarray, hand_scar: np.ndarray) -> np.ndarray:
    """Repair concave edge bites left where removed fingers occluded a smooth outer rim."""
    if not mask.any() or not hand_scar.any():
        return mask
    h, w = mask.shape
    scar_zone = cv2.dilate(hand_scar, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    repaired = mask.copy()
    for c in cnts:
        if len(c) < 10:
            continue
        hull_idx = cv2.convexHull(c, returnPoints=False)
        if hull_idx is None or len(hull_idx) < 3:
            continue
        try:
            defects = cv2.convexityDefects(c, hull_idx)
        except cv2.error:
            continue
        if defects is None:
            continue
        perim = float(cv2.arcLength(c, True))
        pts = c.reshape(-1, 2)
        max_chord = max(160.0, 0.25 * min(h, w))
        for s_i, e_i, _f_i, depth_fp in defects.reshape(-1, 4):
            depth = depth_fp / 256.0
            if depth < 8.0:
                continue
            arc = pts[s_i : e_i + 1] if s_i <= e_i else np.vstack([pts[s_i:], pts[: e_i + 1]])
            if len(arc) < 3:
                continue
            arc_len = float(cv2.arcLength(arc.astype(np.float32), False))
            chord_len = float(np.linalg.norm(pts[s_i] - pts[e_i]))
            if arc_len > 0.22 * perim or chord_len > max_chord:
                continue
            on_scar = sum(
                1 for px, py in arc if scar_zone[min(int(py), h - 1), min(int(px), w - 1)] > 0
            )
            if on_scar / max(1, len(arc)) >= 0.40:
                cv2.fillPoly(repaired, [arc.astype(np.int32)], 255)
    return repaired


def exclude_hands_with_mask(
    bgr: np.ndarray, mask: np.ndarray, *, allow_periphery: bool = False
) -> tuple[np.ndarray, bool, np.ndarray]:
    """Remove border/periphery-anchored human hands from a foreground mask while preserving the product.

    Returns (cleaned_mask, hand_removed, removed_skin_mask).
    """
    empty_hand = np.zeros_like(mask)
    fg_pixels = int(np.count_nonzero(mask))
    if fg_pixels == 0:
        return mask, False, empty_hand

    h, w = mask.shape
    border_margin = max(16, int(0.03 * min(h, w)))
    border_band = np.zeros((h, w), dtype=bool)
    border_band[:border_margin, :] = True
    border_band[-border_margin:, :] = True
    border_band[:, :border_margin] = True
    border_band[:, -border_margin:] = True

    if not allow_periphery and not np.any((mask > 0) & border_band):
        return mask, False, empty_hand

    # Run skin/hand detection at <=640px for fast processing with identical spatial accuracy
    det_scale = min(1.0, 640.0 / max(h, w))
    if det_scale < 1.0:
        dw, dh = max(1, round(w * det_scale)), max(1, round(h * det_scale))
        bgr_s = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
        bm_s = max(8, int(0.03 * min(dh, dw)))
        bb_s = np.zeros((dh, dw), dtype=bool)
        bb_s[:bm_s, :] = bb_s[-bm_s:, :] = bb_s[:, :bm_s] = bb_s[:, -bm_s:] = True
    else:
        bgr_s, mask_s, bb_s = bgr, mask, border_band

    if allow_periphery:
        # For transparent cutouts whose hand may not touch canvas borders, anchor to outer mask rim
        periph_erode = cv2.erode(mask_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        bb_s = bb_s | ((mask_s > 0) & (periph_erode == 0))

    skin_s = detect_skin_pixels(bgr_s)
    skin_in_fg_s = cv2.bitwise_and(skin_s, mask_s)
    if not skin_in_fg_s.any():
        return mask, False, empty_hand

    skin_core_s = cv2.erode(skin_in_fg_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if not skin_core_s.any():
        return mask, False, empty_hand

    fg_s_pixels = int(np.count_nonzero(mask_s))
    n_s, labels_s, stats_s, _ = cv2.connectedComponentsWithStats(skin_core_s, connectivity=8)
    border_hand_s = np.zeros_like(mask_s)
    for i in range(1, n_s):
        area_i = int(stats_s[i, cv2.CC_STAT_AREA])
        if area_i < 25:
            continue
        if allow_periphery and area_i > 0.30 * fg_s_pixels:
            continue
        comp = labels_s == i
        if np.any(comp & bb_s):
            border_hand_s[comp] = 255

    if not border_hand_s.any():
        return mask, False, empty_hand

    border_hand_s = cv2.dilate(border_hand_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    border_hand_s = cv2.bitwise_and(border_hand_s, skin_in_fg_s)

    if int(np.count_nonzero(border_hand_s)) < max(40, int(0.003 * fg_s_pixels)):
        return mask, False, empty_hand

    near_hand_s = cv2.dilate(border_hand_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n_all, labels_all, stats_all, _ = cv2.connectedComponentsWithStats(skin_in_fg_s, connectivity=8)
    for i in range(1, n_all):
        if stats_all[i, cv2.CC_STAT_AREA] < 25:
            continue
        comp = labels_all == i
        if not np.any(border_hand_s[comp]) and np.any(comp & near_hand_s):
            if stats_all[i, cv2.CC_STAT_AREA] < 0.08 * fg_s_pixels:
                border_hand_s[comp] = 255

    # Also capture small dark shadow pockets trapped adjacent to the hand along the upper/outer grip
    hand_near_s = cv2.dilate(border_hand_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    lab_pre_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2Lab)
    non_skin_pre_s = cv2.bitwise_and(mask_s, cv2.bitwise_not(border_hand_s))
    core_pre_s = cv2.erode(non_skin_pre_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if core_pre_s.any() and float(np.median(lab_pre_s[core_pre_s > 0, 0])) > 160.0:
        dark_adj_s = np.where(
            (hand_near_s > 0) & (mask_s > 0) & (border_hand_s == 0) & (lab_pre_s[:, :, 0] < 110), 255, 0
        ).astype(np.uint8)
        if dark_adj_s.any():
            n_sp, labels_sp, stats_sp, _ = cv2.connectedComponentsWithStats(dark_adj_s, connectivity=8)
            for i in range(1, n_sp):
                if stats_sp[i, cv2.CC_STAT_AREA] < 0.025 * fg_s_pixels:
                    border_hand_s[labels_sp == i] = 255

    border_hand = (
        cv2.resize(border_hand_s, (w, h), interpolation=cv2.INTER_NEAREST)
        if det_scale < 1.0
        else border_hand_s
    )
    border_hand = cv2.bitwise_and(border_hand, mask)

    non_skin_fg = cv2.bitwise_and(mask, cv2.bitwise_not(border_hand))
    non_skin_area = int(np.count_nonzero(non_skin_fg))

    # Safeguard: do not remove a skin/tan-colored product itself (must have a substantial color-distinct product)
    min_non_skin_frac = 0.45 if allow_periphery else 0.25
    if non_skin_area < min_non_skin_frac * fg_pixels:
        return mask, False, empty_hand

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    hand_lab = np.median(lab[border_hand > 0], axis=0)
    core_erode = cv2.erode(non_skin_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    core_mask = core_erode if core_erode.any() else non_skin_fg
    prod_lab = np.median(lab[core_mask > 0], axis=0)
    color_sep = float(np.linalg.norm(hand_lab - prod_lab))
    min_sep = 18.0 if allow_periphery else 14.0
    if color_sep < min_sep or (allow_periphery and float(hand_lab[1]) < 134.0):
        return mask, False, empty_hand

    refined = _refine_hand_boundary(bgr, mask, non_skin_fg, border_hand)

    # Smooth residual finger-indentation spikes ONLY within the local hand-scar neighborhood
    hand_zone = cv2.dilate(border_hand, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    opened = cv2.morphologyEx(refined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    refined = np.where(hand_zone > 0, opened, refined).astype(np.uint8)

    n_p, labels_p, stats_p, _ = cv2.connectedComponentsWithStats(refined, connectivity=8)
    if n_p > 2:
        max_a = float(stats_p[1:, cv2.CC_STAT_AREA].max())
        keep = [i for i in range(1, n_p) if stats_p[i, cv2.CC_STAT_AREA] >= 0.05 * max_a]
        cleaned = np.zeros_like(refined)
        cleaned[np.isin(labels_p, keep)] = 255
        refined = cleaned

    if not refined.any():
        return mask, False, empty_hand

    removed_scar = cv2.subtract(mask, refined)
    refined = _repair_hand_occlusion(refined, removed_scar)
    return refined, True, cv2.bitwise_or(border_hand, removed_scar)


def exclude_hands_from_mask(bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """Remove border-connected human hands/fingers from a foreground mask while preserving the product."""
    cleaned, removed, _ = exclude_hands_with_mask(bgr, mask, allow_periphery=False)
    return cleaned, removed

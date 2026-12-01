import cv2
import numpy as np
import pytest

from app.ai.branding import detect_branding_regions
from app.ai.contour import extract_contours
from app.ai.pipeline import run_pipeline
from app.core.config import get_settings
from tests import synthetic


def test_quality_validation_flags_multiple_outer_components():
    """Verify that multiple disjoint outer contours result in Review required, never silent Completed."""
    # Create an image with two components within grouping distance but geometrically disjoint
    img = np.full((400, 500, 3), 245, dtype=np.uint8)
    cv2.circle(img, (200, 200), 55, (30, 30, 30), -1)  # object 1
    cv2.circle(img, (290, 200), 30, (30, 30, 30), -1)  # object 2 (disjoint but within grouping distance)
    data = synthetic.encode(img)

    out = run_pipeline(data, get_settings())
    assert out.metrics["quality_status"] == "review_required"
    assert any("Multiple outer components detected" in w for w in out.metrics["quality_warnings"])


def test_branding_detection_detects_surface_text_patterns():
    """Verify that printed surface text patterns are detected and flagged."""
    # Create product with simulated text block inside
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (350, 350), 255, -1)
    
    bgr = np.full((400, 400, 3), 200, dtype=np.uint8)
    cv2.rectangle(bgr, (50, 50), (350, 350), (180, 180, 180), -1)
    # Add high-contrast text lines inside the product
    for y in [180, 200, 220]:
        for x in range(120, 280, 12):
            cv2.rectangle(bgr, (x, y), (x + 8, y + 10), (20, 20, 20), -1)

    regions = detect_branding_regions(bgr, mask)
    assert len(regions) > 0
    assert any(r.confidence > 0.5 for r in regions)


def test_clean_single_object_passes_quality_checks():
    """Verify that a clean single object photo passes without review required."""
    img = np.full((400, 400, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), (30, 30, 30), -1)
    data = synthetic.encode(img)

    out = run_pipeline(data, get_settings())
    assert out.metrics["quality_status"] == "passed"
    assert len(out.metrics["quality_warnings"]) == 0


def test_rembg_background_remover_initialization_and_fallback():
    """Verify that RembgBackgroundRemover initializes properly and falls back gracefully."""
    from app.ai.background import RembgBackgroundRemover, get_background_remover

    remover = get_background_remover("rembg")
    assert isinstance(remover, RembgBackgroundRemover)

    # Test on a small synthetic image
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.circle(img, (50, 50), 30, (0, 0, 0), -1)
    mask = remover.remove(img)
    assert mask.shape == (100, 100)
    assert mask.dtype == np.uint8


def test_hand_exclusion_strips_border_skin_but_keeps_tan_product():
    from app.ai.hand_removal import exclude_hands_from_mask

    # White cup held by a skin-colored hand entering from the right border
    bgr = np.full((300, 300, 3), (120, 140, 160), dtype=np.uint8)
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(bgr, (70, 80), (190, 240), (235, 238, 235), -1)
    cv2.rectangle(mask, (70, 80), (190, 240), 255, -1)
    # Skin-colored palm/arm touching the right border (BGR: B=90, G=130, R=185)
    cv2.rectangle(bgr, (190, 90), (300, 220), (90, 130, 185), -1)
    cv2.rectangle(mask, (190, 90), (300, 220), 255, -1)

    cleaned, removed = exclude_hands_from_mask(bgr, mask)
    assert removed is True
    assert (cleaned[100:220, 90:170] > 0).mean() > 0.90
    assert (cleaned[100:200, 220:295] > 0).mean() < 0.05

    # Whole centered tan/wood product without non-skin core must not be stripped
    wood_bgr = np.full((300, 300, 3), (40, 40, 40), dtype=np.uint8)
    wood_mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(wood_bgr, (20, 60), (280, 240), (110, 150, 200), -1)
    cv2.rectangle(wood_mask, (20, 60), (280, 240), 255, -1)
    kept, removed_wood = exclude_hands_from_mask(wood_bgr, wood_mask)
    assert removed_wood is False
    assert np.count_nonzero(kept) == np.count_nonzero(wood_mask)


def test_branding_suppression_inpaints_dark_sticker_with_text():
    from app.ai.branding import suppress_branding_on_image

    bgr = np.full((360, 360, 3), 240, dtype=np.uint8)
    mask = np.zeros((360, 360), dtype=np.uint8)
    cv2.rectangle(bgr, (60, 50), (300, 310), (220, 224, 218), -1)
    cv2.rectangle(mask, (60, 50), (300, 310), 255, -1)
    # Dark brown torn-like sticker with bright logo/text inside
    cv2.rectangle(bgr, (160, 130), (275, 220), (50, 62, 82), -1)
    cv2.putText(bgr, "LOGO", (170, 185), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 3)

    cleaned, bmask, regions = suppress_branding_on_image(bgr, mask)
    assert len(regions) >= 1
    assert bmask[150:200, 180:250].mean() > 200
    # After inpainting, sticker area should be close to surrounding light cup luminance
    assert cleaned[150:200, 180:250].mean() > 180


def test_bottom_view_preserves_internal_geometry():
    # Smooth circular product with internal divider seam and clustered holes must retain internal lines in Bottom view
    img = np.full((400, 400, 3), 180, dtype=np.uint8)
    cv2.circle(img, (200, 200), 140, (235, 235, 235), -1)
    cv2.line(img, (100, 140), (300, 140), (150, 150, 150), 4)
    for cx in (160, 200, 240):
        cv2.circle(img, (cx, 110), 7, (165, 165, 165), -1)
    data = synthetic.encode(img)

    out = run_pipeline(data, get_settings(), view_type="Bottom")
    assert out.metrics["internal_lines"] >= 1


def test_attached_side_handle_preserved_below_ten_percent_ratio():
    from app.ai.masks import select_product_components

    mask = np.zeros((500, 500), dtype=np.uint8)
    cv2.rectangle(mask, (100, 100), (260, 400), 255, -1)  # cup body: area 48,000
    cv2.rectangle(mask, (286, 150), (326, 225), 255, -1)  # handle bar: ~6% area, 26px gap
    cv2.circle(mask, (470, 30), 6, 255, -1)  # far corner speck

    out = select_product_components(mask, gap_px=15)
    assert (out[155:220, 290:320] > 0).mean() > 0.90
    assert (out[20:40, 460:480] > 0).mean() == 0.0


def test_precutout_transparent_png_strips_clinging_hand():
    bgra = np.zeros((400, 400, 4), dtype=np.uint8)
    # White/cream cup cutout centered
    cv2.rectangle(bgra, (90, 90), (240, 320), (235, 238, 240, 255), -1)
    # Peripheral skin finger clinging on right rim of cutout
    cv2.rectangle(bgra, (240, 130), (320, 200), (88, 128, 188, 255), -1)
    ok, buf = cv2.imencode(".png", bgra)
    assert ok

    out = run_pipeline(buf.tobytes(), get_settings(), view_type="Perspective")
    assert out.metrics["hand_removed"] is True
    out_mask = cv2.imdecode(np.frombuffer(out.mask, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert (out_mask[110:300, 110:220] > 0).mean() > 0.90
    assert (out_mask[140:190, 275:315] > 0).mean() < 0.05


def test_repeating_mesh_extracted_and_not_flagged_as_noise():
    img = np.full((500, 500, 3), 185, dtype=np.uint8)
    cv2.circle(img, (250, 250), 190, (228, 228, 228), -1)
    # Dense periodic cross-hatched mesh inside inner disc
    for offset in range(-140, 141, 20):
        cv2.line(img, (250 + offset, 120), (250 + offset, 380), (175, 175, 175), 4)
        cv2.line(img, (120, 250 + offset), (380, 250 + offset), (175, 175, 175), 4)
    # Clip grid cleanly inside inner radius 135
    y_idx, x_idx = np.ogrid[:500, :500]
    outside_collar = (x_idx - 250) ** 2 + (y_idx - 250) ** 2 > 135 ** 2
    img[outside_collar & (((x_idx - 250) ** 2 + (y_idx - 250) ** 2) <= 190 ** 2)] = (228, 228, 228)
    data = synthetic.encode(img)

    out = run_pipeline(data, get_settings(), view_type="Bottom")
    assert out.metrics["internal_lines"] >= 20
    assert out.metrics["quality_status"] == "passed"


def test_missing_interior_photo_structure_flags_review_required():
    img = np.full((420, 420, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (360, 360), (225, 225, 225), -1)
    # High-contrast structural seams inside the product
    for y in range(120, 300, 35):
        cv2.line(img, (110, y), (310, y), (130, 130, 130), 4)
    data = synthetic.encode(img)

    # Raising edge thresholds drops all internal seams while photo has strong interior structure
    out = run_pipeline(
        data, get_settings(), view_type="Front", edge_low=2500.0, edge_high=5000.0
    )
    assert out.metrics["quality_status"] == "review_required"
    assert any("interior photo structure" in w.lower() for w in out.metrics["quality_warnings"])

"""Phase 3.4 Tests: Full AvatarSkinSet Pipeline, Color Calibration, 6 PNGs, and Save/Load."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from human2sl.core.models import TextureData
from human2sl.core.skin_pipeline import (
    AvatarSkinSet,
    calibrate_skin_tone,
    run_full_avatar_skin_pipeline,
)

SL_REF_DIR = Path("assets/reference/sl_avatar")
MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
FEMALE_TARGET = MH_DATA / "targets" / "macrodetails" / "african-female-young.target"
REAL_SKIN_JPG = Path(r"C:\Users\Administrator\3d-gen\public\assets\textures\skin_young_african_female.jpg")


def test_skin_tone_calibration_preserves_alpha_and_protected() -> None:
    head_px = np.full((32, 32, 4), (160, 110, 90, 255), dtype=np.uint8)
    part_px = np.full((32, 32, 4), (120, 80, 65, 255), dtype=np.uint8)
    part_px[0:4, 0:4, 3] = 0  # transparent native blank
    prot = np.zeros((32, 32), dtype=bool)
    prot[10:14, 10:14] = True
    part_px[prot] = (10, 20, 240, 255)

    cal = calibrate_skin_tone(
        TextureData(head_px, "h"), TextureData(part_px, "u"), part_prot=prot, strength=0.7
    )
    # Alpha=0 blank untouched
    assert np.all(cal.pixels[0:4, 0:4, 3] == 0)
    # Protected region untouched
    assert np.array_equal(cal.pixels[prot], part_px[prot])
    # Skin moved closer to head_px
    assert cal.pixels[20, 20, 0] > part_px[20, 20, 0]


@pytest.mark.skipif(
    not (
        (SL_REF_DIR / "head" / "avatar_head.llm").is_file()
        and (SL_REF_DIR / "upper" / "avatar_upper_body.llm").is_file()
        and (SL_REF_DIR / "lower" / "avatar_lower_body.llm").is_file()
        and REAL_BASE_OBJ.is_file()
        and FEMALE_TARGET.is_file()
        and REAL_SKIN_JPG.is_file()
    ),
    reason="Real MakeHuman or SL assets not present",
)
def test_full_avatar_skin_pipeline_6_pngs_save_load_and_seams(tmp_path: Path) -> None:
    skin_set = run_full_avatar_skin_pipeline(
        REAL_BASE_OBJ,
        REAL_SKIN_JPG,
        sl_ref_dir=SL_REF_DIR,
        target_paths=[FEMALE_TARGET],
        project_name="test_full_skin",
    )

    assert set(skin_set.regions.keys()) == {"head", "upper", "lower"}
    assert skin_set.neck_seam_report.after_mean_diff < skin_set.neck_seam_report.before_mean_diff
    assert skin_set.waist_seam_report.after_mean_diff < skin_set.waist_seam_report.before_mean_diff
    assert skin_set.color_calibration.upper_luma_diff_after <= skin_set.color_calibration.upper_luma_diff_before + 1e-3
    assert skin_set.color_calibration.lower_luma_diff_after <= skin_set.color_calibration.lower_luma_diff_before + 1e-3

    # Verify protected center face pixels in Head 1024 are 0-modified
    h_reg = skin_set.regions["head"]
    y0, y1 = int((1.0 - 0.72) * 1023) + 2, int((1.0 - 0.35) * 1023) - 2
    x0, x1 = int(0.30 * 1023) + 2, int(0.70 * 1023) - 2
    assert np.array_equal(
        h_reg.texture_1024_final.pixels[y0:y1, x0:x1],
        h_reg.texture_1024_raw.pixels[y0:y1, x0:x1],
    )

    # Save 6 PNGs + manifest and reload
    manifest = skin_set.save_project(tmp_path)
    assert manifest.is_file()
    for rname in ("head", "upper", "lower"):
        p1024 = tmp_path / f"{rname}_1024.png"
        p2048 = tmp_path / f"{rname}_2048.png"
        assert p1024.is_file() and p2048.is_file()
        with Image.open(p1024) as im1:
            assert im1.size == (1024, 1024) and im1.mode == "RGBA"
        with Image.open(p2048) as im2:
            assert im2.size == (2048, 2048) and im2.mode == "RGBA"
        # 1024/2048 coverage consistency
        c1 = skin_set.regions[rname].trace_summary_1024["sampled_successfully"] / (1024 * 1024)
        c2 = skin_set.regions[rname].trace_summary_2048["sampled_successfully"] / (2048 * 2048)
        assert abs(c1 - c2) < 0.02

    reloaded = AvatarSkinSet.load_project(manifest)
    assert reloaded.project_name == "test_full_skin"
    assert set(reloaded.regions.keys()) == {"head", "upper", "lower"}

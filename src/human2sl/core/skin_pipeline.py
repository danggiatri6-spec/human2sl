"""Full Avatar Skin Pipeline: unified AvatarSkinSet, color calibration, seams, and 1024/2048 export."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.coordinate_engine import (
    CoordinateSystem,
    apply_transform_to_mesh,
    normalize_avatar_orientation,
)
from human2sl.core.head_uv_diagnostics import (
    compute_uv_islands,
    rasterize_theoretical_uv_mask,
)
from human2sl.core.models import TextureData
from human2sl.core.pose_normalization import normalize_pose_to_sl
from human2sl.core.split_engine import split_body_upper_lower, split_head_and_body
from human2sl.core.surface_correspondence import (
    CorrespondenceReport,
    SurfaceCorrespondenceEngine,
)
from human2sl.core.texture_engine import load_texture, save_texture
from human2sl.core.texture_remap import bake_texture_3d
from human2sl.core.texture_seam import (
    ProtectedUVRegion,
    SeamColorDiffReport,
    _build_protected_mask,
    fuse_neck_seam,
)
from human2sl.core.uv_mapping import UVMappingData, UVMappingEngine
from human2sl.io.llm_loader import load_llm
from human2sl.io.makehuman_importer import import_makehuman_obj
from human2sl.logging_config import AssetLoadError


@dataclass(frozen=True)
class ColorCalibrationReport:
    """Skin tone calibration metrics across Head (anchor), Upper, and Lower."""

    head_mean_rgb: Tuple[float, float, float]
    upper_before_rgb: Tuple[float, float, float]
    upper_after_rgb: Tuple[float, float, float]
    lower_before_rgb: Tuple[float, float, float]
    lower_after_rgb: Tuple[float, float, float]
    upper_luma_diff_before: float
    upper_luma_diff_after: float
    lower_luma_diff_before: float
    lower_luma_diff_after: float


@dataclass
class AvatarSkinRegionAsset:
    """Complete per-region asset record for Head, Upper, or Lower."""

    region_name: str
    uv_reference_path: str
    correspondence_report: CorrespondenceReport
    protected_regions: List[ProtectedUVRegion]
    invalid_face_count: int
    invalid_face_indices: List[int]
    texture_1024_raw: TextureData
    texture_1024_final: TextureData
    texture_2048_raw: TextureData
    texture_2048_final: TextureData
    trace_summary_1024: Dict[str, int] = field(default_factory=dict)
    trace_summary_2048: Dict[str, int] = field(default_factory=dict)
    output_1024_path: Optional[Path] = None
    output_2048_path: Optional[Path] = None
    generation_params: Dict[str, object] = field(default_factory=dict)
    asset_version: str = "1.0.0"


@dataclass
class AvatarSkinSet:
    """Unified Second Life Avatar Skin project containing Head, Upper, and Lower."""

    project_name: str
    source_mesh_path: str
    source_skin_path: str
    regions: Dict[str, AvatarSkinRegionAsset]
    color_calibration: ColorCalibrationReport
    neck_seam_report: SeamColorDiffReport
    waist_seam_report: SeamColorDiffReport
    neck_comparison_image: Optional[TextureData] = None
    waist_comparison_image: Optional[TextureData] = None
    asset_version: str = "1.0.0"

    def save_project(self, output_dir: str | Path) -> Path:
        """Save all 6 final PNGs, raw backups, and skin_set_manifest.json."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_regions: Dict[str, dict] = {}

        for name, reg in self.regions.items():
            p1024 = save_texture(reg.texture_1024_final, out / f"{name}_1024.png")
            p2048 = save_texture(reg.texture_2048_final, out / f"{name}_2048.png")
            save_texture(reg.texture_1024_raw, out / "backups" / f"{name}_1024_raw.png")
            save_texture(reg.texture_2048_raw, out / "backups" / f"{name}_2048_raw.png")
            reg.output_1024_path = p1024
            reg.output_2048_path = p2048

            manifest_regions[name] = {
                "region_name": name,
                "uv_reference_path": reg.uv_reference_path,
                "output_1024": p1024.name,
                "output_1024_sha256": _sha256(p1024),
                "output_2048": p2048.name,
                "output_2048_sha256": _sha256(p2048),
                "correspondence_report": asdict(reg.correspondence_report),
                "protected_regions": [asdict(pr) for pr in reg.protected_regions],
                "invalid_face_count": reg.invalid_face_count,
                "invalid_face_indices": reg.invalid_face_indices,
                "trace_summary_1024": reg.trace_summary_1024,
                "trace_summary_2048": reg.trace_summary_2048,
                "generation_params": reg.generation_params,
                "asset_version": reg.asset_version,
            }

        manifest = {
            "project_name": self.project_name,
            "asset_version": self.asset_version,
            "source_mesh_path": self.source_mesh_path,
            "source_skin_path": self.source_skin_path,
            "color_calibration": asdict(self.color_calibration),
            "neck_seam_report": asdict(self.neck_seam_report),
            "waist_seam_report": asdict(self.waist_seam_report),
            "regions": manifest_regions,
        }
        manifest_path = out / "skin_set_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest_path

    @classmethod
    def load_project(cls, manifest_path: str | Path) -> AvatarSkinSet:
        """Reload a saved AvatarSkinSet project from skin_set_manifest.json."""
        mpath = Path(manifest_path)
        if not mpath.is_file():
            raise AssetLoadError(f"Skin set manifest not found: {mpath}")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        out = mpath.parent

        regions: Dict[str, AvatarSkinRegionAsset] = {}
        for name, rdata in data["regions"].items():
            t1024 = load_texture(out / rdata["output_1024"])
            t2048 = load_texture(out / rdata["output_2048"])
            raw1024_p = out / "backups" / f"{name}_1024_raw.png"
            raw2048_p = out / "backups" / f"{name}_2048_raw.png"
            r1024 = load_texture(raw1024_p) if raw1024_p.is_file() else t1024
            r2048 = load_texture(raw2048_p) if raw2048_p.is_file() else t2048

            regions[name] = AvatarSkinRegionAsset(
                region_name=name,
                uv_reference_path=rdata["uv_reference_path"],
                correspondence_report=CorrespondenceReport(**rdata["correspondence_report"]),
                protected_regions=[ProtectedUVRegion(**pr) for pr in rdata["protected_regions"]],
                invalid_face_count=rdata["invalid_face_count"],
                invalid_face_indices=rdata["invalid_face_indices"],
                texture_1024_raw=r1024,
                texture_1024_final=t1024,
                texture_2048_raw=r2048,
                texture_2048_final=t2048,
                trace_summary_1024=rdata.get("trace_summary_1024", {}),
                trace_summary_2048=rdata.get("trace_summary_2048", {}),
                output_1024_path=out / rdata["output_1024"],
                output_2048_path=out / rdata["output_2048"],
                generation_params=rdata.get("generation_params", {}),
                asset_version=rdata.get("asset_version", "1.0.0"),
            )

        return cls(
            project_name=data["project_name"],
            source_mesh_path=data["source_mesh_path"],
            source_skin_path=data["source_skin_path"],
            regions=regions,
            color_calibration=ColorCalibrationReport(**data["color_calibration"]),
            neck_seam_report=SeamColorDiffReport(**data["neck_seam_report"]),
            waist_seam_report=SeamColorDiffReport(**data["waist_seam_report"]),
            asset_version=data.get("asset_version", "1.0.0"),
        )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _mean_skin_rgb(tex: TextureData, protected_mask: Optional[NDArray[np.bool_]] = None) -> NDArray[np.float32]:
    valid = tex.pixels[..., 3] > 200
    if protected_mask is not None:
        valid &= ~protected_mask
    if not np.any(valid):
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)
    return tex.pixels[valid, :3].astype(np.float32).mean(axis=0)


def _luma(rgb: NDArray[np.float32]) -> float:
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def calibrate_skin_tone(
    head_tex: TextureData,
    part_tex: TextureData,
    head_prot: Optional[NDArray[np.bool_]] = None,
    part_prot: Optional[NDArray[np.bool_]] = None,
    strength: float = 0.65,
) -> TextureData:
    """Align part_tex skin tone/luminance toward head_tex on opaque non-protected pixels."""
    ref_rgb = _mean_skin_rgb(head_tex, head_prot)
    src_rgb = _mean_skin_rgb(part_tex, part_prot)
    gain = np.clip(ref_rgb / np.maximum(src_rgb, 1.0), 0.75, 1.35)
    blended_gain = 1.0 + strength * (gain - 1.0)

    out = part_tex.pixels.copy()
    valid = out[..., 3] > 0
    if part_prot is not None:
        valid &= ~part_prot
    scaled = np.clip(out[valid, :3].astype(np.float32) * blended_gain[None, :], 0.0, 255.0)
    out[valid, :3] = scaled.astype(np.uint8)
    return TextureData(pixels=out, name=f"{part_tex.name}_calibrated")


def run_full_avatar_skin_pipeline(
    obj_path: str | Path,
    skin_path: str | Path,
    sl_ref_dir: str | Path = "assets/reference/sl_avatar",
    target_paths: Optional[List[Path]] = None,
    project_name: str = "avatar_skin_set",
) -> AvatarSkinSet:
    """Run the complete Head + Upper + Lower SL skin pipeline at 1024 and 2048."""
    sl_dir = Path(sl_ref_dir)
    real_skin = load_texture(skin_path)
    bundle = import_makehuman_obj(obj_path, target_paths=target_paths, body_group_only=True)
    _, tf = normalize_avatar_orientation(bundle.mesh, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    split_hb = split_head_and_body(bundle.mesh)
    mh_head = apply_transform_to_mesh(split_hb.head_mesh, tf)
    mh_body = apply_transform_to_mesh(split_hb.body_mesh, tf)
    mh_upper, _ = split_body_upper_lower(mh_body, waist_ratio=0.62)
    _, mh_lower = split_body_upper_lower(mh_body, waist_ratio=0.72)

    specs = {
        "head": (mh_head, sl_dir / "head" / "avatar_head.llm", 0.04, False, [ProtectedUVRegion("face_center", 0.30, 0.70, 0.35, 0.72)]),
        "upper": (mh_upper, sl_dir / "upper" / "avatar_upper_body.llm", 0.06, True, []),
        "lower": (mh_lower, sl_dir / "lower" / "avatar_lower_body.llm", 0.06, True, []),
    }

    sl_meshes = {}
    raw_1024: Dict[str, TextureData] = {}
    raw_2048: Dict[str, TextureData] = {}
    prot_masks_1024: Dict[str, NDArray[np.bool_]] = {}
    prot_masks_2048: Dict[str, NDArray[np.bool_]] = {}
    corr_reports: Dict[str, CorrespondenceReport] = {}
    inv_indices: Dict[str, List[int]] = {}
    trace_1024: Dict[str, Dict[str, int]] = {}
    trace_2048: Dict[str, Dict[str, int]] = {}

    for rname, (mh_part, sl_path, max_d, lr_sym, prot_regs) in specs.items():
        sl_m = load_llm(sl_path)
        sl_meshes[rname] = sl_m
        _, f2i = compute_uv_islands(sl_m)
        _, isl_1024 = rasterize_theoretical_uv_mask(sl_m, 1024, supersample=2, face_to_island=f2i)
        _, isl_2048 = rasterize_theoretical_uv_mask(sl_m, 2048, supersample=1, face_to_island=f2i)

        pose = normalize_pose_to_sl(mh_part, sl_m, rname)
        corr = SurfaceCorrespondenceEngine(
            max_distance_m=max_d, max_normal_angle_deg=65.0, max_roundtrip_m=max_d
        ).compute_correspondence(pose.normalized_mesh, sl_m, rname, enforce_lr_symmetry=lr_sym)

        corr_reports[rname] = corr.report
        inv_indices[rname] = list(corr.invalid_face_indices)

        valid_pairs = [(p.source_face_idx, p.target_face_idx) for p in corr.projections if p.is_valid]
        reg_map = UVMappingEngine().build_region_mapping(
            mh_part, sl_m.uvs, sl_m.face_uv_indices, valid_pairs, rname, skip_degenerate=True
        )
        mapping = UVMappingData(f"mh_{rname}", f"sl_{rname}", {rname: reg_map})

        p1024 = _build_protected_mask(1024, 1024, prot_regs)
        p2048 = _build_protected_mask(2048, 2048, prot_regs)
        prot_masks_1024[rname] = p1024
        prot_masks_2048[rname] = p2048

        valid_src = None
        if rname == "head" and mh_part.has_uvs and mh_part.face_uv_indices is not None:
            uv_c = mh_part.uvs[mh_part.face_uv_indices].mean(axis=1)
            valid_src = ~(
                ((uv_c[:, 0] < 0.20) & (uv_c[:, 1] > 0.40) & (uv_c[:, 1] < 0.65))
                | ((uv_c[:, 0] > 0.70) & (uv_c[:, 1] < 0.145))
            )

        cos_min = 0.0 if rname == "head" else 0.25
        max_dist = 0.12 if rname == "lower" else 0.10
        res1 = bake_texture_3d(
            real_skin, pose.normalized_mesh, sl_m, rname,
            target_size=1024, max_distance_m=max_dist, min_normal_cos=cos_min,
            valid_source_faces=valid_src, padding_iterations=8,
            island_mask=isl_1024, protected_mask=p1024,
            keep_native_blank_transparent=True, enable_trace=True,
            k_vert=24, enforce_lr_side=True, exclude_small_target_islands=(rname == "head"),
        )
        res2 = bake_texture_3d(
            real_skin, pose.normalized_mesh, sl_m, rname,
            target_size=2048, max_distance_m=max_dist, min_normal_cos=cos_min,
            valid_source_faces=valid_src, padding_iterations=10,
            island_mask=isl_2048, protected_mask=p2048,
            keep_native_blank_transparent=True, enable_trace=True,
            k_vert=24, enforce_lr_side=True, exclude_small_target_islands=(rname == "head"),
        )
        raw_1024[rname] = res1.remapped_texture
        raw_2048[rname] = res2.remapped_texture
        trace_1024[rname] = res1.pixel_trace_summary or {}
        trace_2048[rname] = res2.pixel_trace_summary or {}

    # Full-body skin color calibration (Upper & Lower calibrated toward Head anchor)
    h_rgb = _mean_skin_rgb(raw_1024["head"], prot_masks_1024["head"])
    u_bef = _mean_skin_rgb(raw_1024["upper"])
    l_bef = _mean_skin_rgb(raw_1024["lower"])

    cal_u_1024 = calibrate_skin_tone(raw_1024["head"], raw_1024["upper"], prot_masks_1024["head"])
    cal_l_1024 = calibrate_skin_tone(raw_1024["head"], raw_1024["lower"], prot_masks_1024["head"])
    cal_u_2048 = calibrate_skin_tone(raw_2048["head"], raw_2048["upper"], prot_masks_2048["head"])
    cal_l_2048 = calibrate_skin_tone(raw_2048["head"], raw_2048["lower"], prot_masks_2048["head"])

    u_aft = _mean_skin_rgb(cal_u_1024)
    l_aft = _mean_skin_rgb(cal_l_1024)

    cal_report = ColorCalibrationReport(
        head_mean_rgb=(float(h_rgb[0]), float(h_rgb[1]), float(h_rgb[2])),
        upper_before_rgb=(float(u_bef[0]), float(u_bef[1]), float(u_bef[2])),
        upper_after_rgb=(float(u_aft[0]), float(u_aft[1]), float(u_aft[2])),
        lower_before_rgb=(float(l_bef[0]), float(l_bef[1]), float(l_bef[2])),
        lower_after_rgb=(float(l_aft[0]), float(l_aft[1]), float(l_aft[2])),
        upper_luma_diff_before=abs(_luma(u_bef) - _luma(h_rgb)),
        upper_luma_diff_after=abs(_luma(u_aft) - _luma(h_rgb)),
        lower_luma_diff_before=abs(_luma(l_bef) - _luma(h_rgb)),
        lower_luma_diff_after=abs(_luma(l_aft) - _luma(h_rgb)),
    )

    # Neck seam (Head <-> Upper), paired by exact 3D nearest-neighbor boundary positions
    h_nv = np.where(sl_meshes["head"].positions[:, 2] <= sl_meshes["head"].positions[:, 2].min() + 0.015)[0]
    u_nv = np.where(sl_meshes["upper"].positions[:, 2] >= sl_meshes["upper"].positions[:, 2].max() - 0.015)[0]
    if len(h_nv) > 0 and len(u_nv) > 0:
        d_nu = np.linalg.norm(
            sl_meshes["head"].positions[h_nv][:, None, :] - sl_meshes["upper"].positions[u_nv][None, :, :],
            axis=2,
        )
        u_match = u_nv[np.argmin(d_nu, axis=1)]
        nn = min(len(h_nv), 32)
        h_seam_uvs = np.clip(sl_meshes["head"].uvs[h_nv[:nn]], 0.01, 0.99).astype(np.float32)
        u_seam_uvs = np.clip(sl_meshes["upper"].uvs[u_match[:nn]], 0.01, 0.99).astype(np.float32)
    else:
        nn = min(len(h_nv), len(u_nv), 32)
        h_seam_uvs = np.clip(sl_meshes["head"].uvs[h_nv[:nn]], 0.01, 0.99).astype(np.float32)
        u_seam_uvs = np.clip(sl_meshes["upper"].uvs[u_nv[:nn]], 0.01, 0.99).astype(np.float32)

    neck_res_1024 = fuse_neck_seam(
        raw_1024["head"], cal_u_1024, h_seam_uvs, u_seam_uvs,
        fusion_strength=0.6, feather_width_px=8, protected_regions=specs["head"][4],
    )
    neck_res_2048 = fuse_neck_seam(
        raw_2048["head"], cal_u_2048, h_seam_uvs, u_seam_uvs,
        fusion_strength=0.6, feather_width_px=16, protected_regions=specs["head"][4],
    )

    # Waist seam (Upper <-> Lower), paired by exact 3D nearest-neighbor boundary positions
    u_wv = np.where(sl_meshes["upper"].positions[:, 2] <= sl_meshes["upper"].positions[:, 2].min() + 0.015)[0]
    l_wv = np.where(sl_meshes["lower"].positions[:, 2] >= sl_meshes["lower"].positions[:, 2].max() - 0.015)[0]
    if len(u_wv) > 0 and len(l_wv) > 0:
        d_wl = np.linalg.norm(
            sl_meshes["upper"].positions[u_wv][:, None, :] - sl_meshes["lower"].positions[l_wv][None, :, :],
            axis=2,
        )
        l_match = l_wv[np.argmin(d_wl, axis=1)]
        nw = min(len(u_wv), 32)
        uw_seam_uvs = np.clip(sl_meshes["upper"].uvs[u_wv[:nw]], 0.01, 0.99).astype(np.float32)
        lw_seam_uvs = np.clip(sl_meshes["lower"].uvs[l_match[:nw]], 0.01, 0.99).astype(np.float32)
    else:
        nw = min(len(u_wv), len(l_wv), 32)
        uw_seam_uvs = np.clip(sl_meshes["upper"].uvs[u_wv[:nw]], 0.01, 0.99).astype(np.float32)
        lw_seam_uvs = np.clip(sl_meshes["lower"].uvs[l_wv[:nw]], 0.01, 0.99).astype(np.float32)

    waist_res_1024 = fuse_neck_seam(
        neck_res_1024.body_texture, cal_l_1024, uw_seam_uvs, lw_seam_uvs,
        fusion_strength=0.6, feather_width_px=8,
    )
    waist_res_2048 = fuse_neck_seam(
        neck_res_2048.body_texture, cal_l_2048, uw_seam_uvs, lw_seam_uvs,
        fusion_strength=0.6, feather_width_px=16,
    )

    final_1024 = {
        "head": neck_res_1024.head_texture,
        "upper": waist_res_1024.head_texture,
        "lower": waist_res_1024.body_texture,
    }
    final_2048 = {
        "head": neck_res_2048.head_texture,
        "upper": waist_res_2048.head_texture,
        "lower": waist_res_2048.body_texture,
    }

    regions: Dict[str, AvatarSkinRegionAsset] = {}
    for rname, (_, sl_path, max_d, lr_sym, prot_regs) in specs.items():
        regions[rname] = AvatarSkinRegionAsset(
            region_name=rname,
            uv_reference_path=str(sl_path),
            correspondence_report=corr_reports[rname],
            protected_regions=prot_regs,
            invalid_face_count=corr_reports[rname].invalid_count,
            invalid_face_indices=inv_indices[rname],
            texture_1024_raw=raw_1024[rname],
            texture_1024_final=final_1024[rname],
            texture_2048_raw=raw_2048[rname],
            texture_2048_final=final_2048[rname],
            trace_summary_1024=trace_1024[rname],
            trace_summary_2048=trace_2048[rname],
            generation_params={
                "max_distance_m": max_d,
                "max_normal_angle_deg": 65.0,
                "enforce_lr_symmetry": lr_sym,
            },
        )

    return AvatarSkinSet(
        project_name=project_name,
        source_mesh_path=str(obj_path),
        source_skin_path=str(skin_path),
        regions=regions,
        color_calibration=cal_report,
        neck_seam_report=neck_res_1024.report,
        waist_seam_report=waist_res_1024.report,
        neck_comparison_image=neck_res_1024.comparison_image,
        waist_comparison_image=waist_res_1024.comparison_image,
    )

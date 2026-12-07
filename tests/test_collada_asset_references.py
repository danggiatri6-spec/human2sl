from pathlib import Path

import pytest

from human2sl.core.asset_manifest import collada_image_files, validate_collada_asset_references


NS = "http://www.collada.org/2005/11/COLLADASchema"


def _write_dae(path: Path, image_refs: list[str]) -> None:
    images = "".join(
        f"<image id='image_{i}'><init_from>{ref}</init_from></image>"
        for i, ref in enumerate(image_refs)
    )
    path.write_text(
        f"<COLLADA xmlns='{NS}' version='1.4.1'><library_images>{images}</library_images></COLLADA>",
        encoding="utf-8",
    )


def test_collada_image_references_collect_all_component_textures(tmp_path):
    (tmp_path / "head_diffuse.png").write_bytes(b"head")
    (tmp_path / "body_diffuse.png").write_bytes(b"body")
    dae = tmp_path / "avatar.dae"
    _write_dae(dae, ["head_diffuse.png", "body_diffuse.png", "head_diffuse.png"])

    files = collada_image_files(dae)
    assert [item.name for item in files] == ["body_diffuse.png", "head_diffuse.png"]
    assert validate_collada_asset_references(dae) == files


def test_collada_image_reference_rejects_missing_sidecar(tmp_path):
    dae = tmp_path / "avatar.dae"
    _write_dae(dae, ["missing.png"])
    with pytest.raises(FileNotFoundError, match="referenced by DAE is missing"):
        validate_collada_asset_references(dae)


@pytest.mark.parametrize("reference", ["../outside.png", "/tmp/outside.png", "https://example.com/texture.png"])
def test_collada_image_reference_rejects_external_or_traversal_paths(tmp_path, reference):
    dae = tmp_path / "avatar.dae"
    _write_dae(dae, [reference])
    with pytest.raises(ValueError):
        validate_collada_asset_references(dae)


def test_collada_image_reference_normalizes_windows_separators(tmp_path):
    texture_dir = tmp_path / "textures"
    texture_dir.mkdir()
    texture = texture_dir / "head.png"
    texture.write_bytes(b"pixels")
    dae = tmp_path / "avatar.dae"
    _write_dae(dae, ["textures\\\\head.png"])

    assert collada_image_files(dae) == [texture]

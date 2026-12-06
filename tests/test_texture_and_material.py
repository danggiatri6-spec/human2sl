"""Tests for Texture Engine, Material Engine, and MakeHuman Importer."""

from pathlib import Path

from human2sl.core.material_engine import load_mhmat
from human2sl.core.texture_engine import create_checker_texture, load_texture, save_texture
from human2sl.io.makehuman_importer import import_makehuman_obj

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"


def test_checker_texture_save_and_reload(tmp_path: Path) -> None:
    tex = create_checker_texture(size=128, tile_size=16)
    out = save_texture(tex, tmp_path / "checker.png")
    loaded = load_texture(out)
    assert loaded.width == 128
    assert loaded.height == 128
    assert loaded.channels == 4


def test_mhmat_and_importer_bundle(tmp_path: Path) -> None:
    tex = create_checker_texture(size=64, tile_size=8)
    tex_path = save_texture(tex, tmp_path / "skin.png")

    mhmat_path = tmp_path / "skin.mhmat"
    mhmat_path.write_text(
        f"name TestSkin\ndiffuseTexture {tex_path.name}\ndiffuseColor 0.9 0.8 0.7\nroughness 0.4\n",
        encoding="utf-8",
    )

    mat = load_mhmat(mhmat_path)
    assert mat.name == "TestSkin"
    assert mat.diffuse_texture == tex_path.resolve()

    bundle = import_makehuman_obj(FIXTURE_OBJ, mhmat_path=mhmat_path)
    assert bundle.mesh.vertex_count == 13
    assert bundle.material is not None
    assert bundle.diffuse_texture is not None
    assert bundle.diffuse_texture.width == 64

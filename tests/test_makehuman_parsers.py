"""Tests for MakeHuman .mhm, .mhmat, .mhclo, and .target parsers."""

from pathlib import Path

import pytest

from human2sl.core.material_engine import load_mhclo, load_mhmat
from human2sl.core.morph_engine import load_target
from human2sl.io.makehuman_importer import load_mhm
from human2sl.logging_config import AssetLoadError

MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")


def test_load_mhm_preset_and_reject_invalid(tmp_path: Path) -> None:
    mhm_file = tmp_path / "female_test.mhm"
    mhm_file.write_text(
        "# MakeHuman preset\n"
        "version v1.2.0\n"
        "name FemaleTest\n"
        "modifier macrodetails/Gender 0.0\n"
        "modifier macrodetails/Age 0.5\n"
        "skinMaterial skins/default.mhmat\n"
        "skeleton rigs/default.mhskel\n"
        "eyes high-poly/high-poly.mhclo\n",
        encoding="utf-8",
    )
    mhm = load_mhm(mhm_file)
    assert mhm.name == "FemaleTest"
    assert mhm.version == "v1.2.0"
    assert mhm.modifiers["macrodetails/Gender"] == pytest.approx(0.0)
    assert mhm.skin_material == "skins/default.mhmat"
    assert len(mhm.attachments) == 1

    bad_mhm = tmp_path / "empty.mhm"
    bad_mhm.write_text("# empty\n", encoding="utf-8")
    with pytest.raises(AssetLoadError):
        load_mhm(bad_mhm)


@pytest.mark.skipif(not (MH_DATA / "3dobjs" / "base.mhclo").is_file(), reason="Real MakeHuman data not present")
def test_real_makehuman_mhclo_and_mhmat() -> None:
    mhclo = load_mhclo(MH_DATA / "3dobjs" / "base.mhclo")
    assert mhclo.name == "base"
    assert mhclo.basemesh == "alpha_7"
    assert mhclo.vertex_count > 1000

    mhmat = load_mhmat(MH_DATA / "skins" / "default.mhmat")
    assert mhmat.name == "DefaultSkin"
    assert mhmat.properties.get("sssEnabled") == "true"


def test_load_target_synthetic_and_invalid(tmp_path: Path) -> None:
    t_file = tmp_path / "jaw.target"
    t_file.write_text("# delta\n0 0.1 -0.2 0.3\n2 0.0 0.5 0.0\n", encoding="utf-8")
    morph = load_target(t_file, vertex_count=5)
    assert morph.vertex_deltas.shape == (5, 3)
    assert morph.vertex_deltas[0, 1] == pytest.approx(-0.2)

    empty_t = tmp_path / "empty.target"
    empty_t.write_text("# empty\n", encoding="utf-8")
    with pytest.raises(AssetLoadError):
        load_target(empty_t, vertex_count=5)


@pytest.mark.parametrize(
    "contents",
    [
        "0 0.1 0.2\n",
        "0 nan 0.0 0.0\n",
        "0 1e100 0.0 0.0\n",
        "0 0.1 0.2 0.3\n0 0.4 0.5 0.6\n",
    ],
)
def test_load_target_rejects_malformed_duplicate_and_nonfinite_entries(tmp_path: Path, contents: str) -> None:
    from human2sl.logging_config import ValidationError

    target = tmp_path / "invalid.target"
    target.write_text(contents, encoding="utf-8")
    with pytest.raises((AssetLoadError, ValidationError)):
        load_target(target, vertex_count=4)


def test_load_target_rejects_nonpositive_vertex_count(tmp_path: Path) -> None:
    target = tmp_path / "valid.target"
    target.write_text("0 0.1 0.2 0.3\n", encoding="utf-8")
    from human2sl.logging_config import ValidationError

    with pytest.raises(ValidationError, match="vertex_count must be positive"):
        load_target(target, vertex_count=0)

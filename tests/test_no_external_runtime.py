"""Architecture compliance tests: zero external 3D software & UI-core separation."""

from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "human2sl"
FORBIDDEN_TERMS = ("blender", "bpy", "makehuman", "daz", "maya", "3dsmax")


def test_no_external_3d_software_calls_in_source() -> None:
    """Ensure no source file invokes Blender, MakeHuman, DAZ, Maya, or 3ds Max."""
    for py_file in SRC_ROOT.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        assert "subprocess" not in content, f"Unexpected subprocess usage in {py_file}"
        assert "os.system" not in content, f"Unexpected os.system usage in {py_file}"
        for term in ("bpy", "blender.exe", "makehuman.exe"):
            assert term not in content, f"Forbidden runtime dependency '{term}' in {py_file}"


def test_core_modules_do_not_import_ui() -> None:
    """Ensure core engines have zero dependency on PySide6 or preview UI."""
    core_dir = SRC_ROOT / "core"
    for py_file in core_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "PySide6" not in content, f"Core module {py_file} must not import PySide6"
        assert "human2sl.app" not in content, f"Core module {py_file} must not import app"
        assert "human2sl.preview" not in content, f"Core module {py_file} must not import preview"

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_submodules

hidden_imports = collect_submodules("OpenGL")

a = Analysis(
    ["../src/human2sl/app/main.py"],
    pathex=["../src"],
    binaries=[],
    datas=[
        ("../assets/reference/sl_avatar", "assets/reference/sl_avatar"),
        ("../assets/reference/makehuman", "assets/reference/makehuman"),
        ("../tests/fixtures/makehuman", "tests/fixtures/makehuman"),
    ],
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="human2sl",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="human2sl",
)

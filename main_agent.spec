# -*- mode: python ; coding: utf-8 -*-
import akshare
import os
akshare_dir = os.path.dirname(akshare.__file__)
calendar_file = os.path.join(akshare_dir, 'file_fold', 'calendar.json')

a = Analysis(
    ['main_agent.py'],
    pathex=[],
    binaries=[],
    datas=[(calendar_file, 'akshare/file_fold')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='main_agent',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='main_agent',
)

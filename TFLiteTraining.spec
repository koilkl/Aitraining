# -*- mode: python ; coding: utf-8 -*-
import sys
from PyInstaller.utils.hooks import collect_all

datas = [('app.py', '.'), ('camera_permission.py', '.'), ('dataset_io.py', '.'), ('trainer.py', '.'), ('ui_styles.py', '.'), ('serial_device.py', '.'), ('record_controller.py', '.'), ('image_preprocess.py', '.'), ('mac_camera.py', '.'),
         # OCR/sign runtime modules — imported by app.py, trainer.py and
         # record_controller.py (some lazily).  Missing these made the
         # packaged app die with ModuleNotFoundError: ocr_dataset.
         ('ocr_dataset.py', '.'), ('ocr_preprocess.py', '.'), ('ocr_trainer.py', '.')]
# App resources that must ship INSIDE the bundle: the hero icon, the
# licensing artifacts (first-launch EULA, third-party notices, Apache text)
# and the optional EMNIST template bank.  Without these the packaged app
# silently falls back or loses its license declarations — a commercial
# distribution must carry them.
datas += [('AIoScouts.png', '.'), ('THIRD_PARTY_NOTICES.md', '.'),
          ('LICENSE', '.'), ('EULA.md', '.'), ('models', 'models'),
          # Phase 1 single-origin shell.  RecordController serves this at /;
          # without it the direct pywebview window has nothing to load.
          ('../AIoScout_UI_Shell.html', '.')]
binaries = []
hiddenimports = []

# multiprocessing support — critical for frozen apps using spawn
hiddenimports += [
    'multiprocessing',
    'multiprocessing.process',
    'multiprocessing.queues',
    'multiprocessing.synchronize',
    'multiprocessing.pool',
    'multiprocessing.spawn',
    'multiprocessing.heap',
    'multiprocessing.reduction',
    'multiprocessing.resource_tracker',
    '_multiprocessing',
    'ctypes',
    'ctypes.macholib',
    # Windows pyserial backend (list_ports resolves to this on Windows)
    'serial.tools.list_ports_windows',
    'serial.tools.list_ports_common',
]

tmp_ret = collect_all('streamlit')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('streamlit_drawable_canvas')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cv2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

tmp_ret = collect_all('tensorflow')
# Exclude the C++ headers under tensorflow/include — they are dev-only, bloat
# the bundle by ~1 GB, and their deep paths exceed Windows MAX_PATH in the
# installer (Inno Setup fails with "系统找不到指定的路径").
tf_datas = [d for d in tmp_ret[0] if '/tensorflow/include/' not in str(d[0]).replace('\\', '/')]
datas += tf_datas; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

tmp_ret = collect_all('serial')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

tmp_ret = collect_all('webview')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

tmp_ret = collect_all('PIL')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

tmp_ret = collect_all('numpy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

tmp_ret = collect_all('tkinter')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

if sys.platform == 'darwin':
    tmp_ret = collect_all('pywebview')
    datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
    # Camera names in the packaged app: AVFoundation (pyobjc) provides the
    # device list; without bundling these the app falls back to unnamed
    # "Camera 0/1" labels.
    # mac_camera.py also needs CoreMedia / Quartz (CoreVideo) / Foundation
    for _pkg in ('AVFoundation', 'objc', 'Quartz', 'CoreMedia', 'Foundation'):
        try:
            tmp_ret = collect_all(_pkg)
            datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
        except Exception:
            pass


a = Analysis(
    ['desktop_launcher.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# App icon: AIoScouts.icns (macOS .app bundle) / AIoScouts.ico (Windows .exe),
# generated from the repo-root AIoScouts.png.
app_icon = 'AIoScouts.icns' if sys.platform == 'darwin' else 'AIoScouts.ico'

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='TFLiteTraining',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                     # UPX can corrupt macOS dylibs
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=True,           # needed for macOS .app file-open events
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=app_icon,
)
exe_console = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='TFLiteTrainingConsole',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=True,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=app_icon,
)
coll = COLLECT(
    exe,
    exe_console,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='TFLiteTraining',
)
# macOS: bundle into .app; Windows: COLLECT alone produces a dist folder with the .exe
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name='TFLiteTraining.app',
        icon='AIoScouts.icns',
        bundle_identifier='ai.tflite.training',
        info_plist={
            'NSCameraUsageDescription': 'TFLiteTraining needs camera access to capture training samples.',
            'NSHighResolutionCapable': True,
        },
    )

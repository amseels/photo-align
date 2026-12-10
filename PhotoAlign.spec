# PyInstaller spec — build with:  pyinstaller PhotoAlign.spec
import shutil, sys
import glob, os
import jpeglib

# jpeglib finds its compiled libjpeg builds by listing jpeglib/cjpeglib, so ship
# them as plain files in that exact folder (not as relocated extension modules).
_cj = os.path.join(os.path.dirname(jpeglib.__file__), "cjpeglib")
datas = [(f, "jpeglib/cjpeglib") for f in glob.glob(os.path.join(_cj, "cjpeglib_*"))]
binaries = []
# Qt >= 6.5 needs libxcb-cursor0 on X11, which a stock Ubuntu desktop often lacks.
if sys.platform.startswith("linux"):
    binaries += [(f, ".") for f in glob.glob("vendor/linux/*.so*")]
hiddenimports = ["jpeglib.cjpeglib"]

a = Analysis(["main.py"], pathex=["."], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports,
             excludes=["tkinter", "matplotlib", "PySide6.QtWebEngineCore", "PySide6.QtQml",
                       "PySide6.QtQuick", "PySide6.Qt3DCore", "PySide6.QtMultimedia"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="PhotoAlign",
          console=False, upx=False, onefile=True)

import multiprocessing
import sys


def selftest(folder, out):
    """Headless check of the whole pipeline: PhotoAlign --selftest <photo folder> <output folder>."""
    from pathlib import Path
    from photoalign import core
    photos, positions, warnings = core.analyse(core.list_images(Path(folder)), core.AnalysisSettings())
    print(f"{len(photos)} photos, {len(positions)} positions", warnings)
    W, H = photos[0].width, photos[0].height
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for mode, fmt, mcu in (("crop", "jpeg", photos[0].mcu), ("resample", "tiff", None),
                           ("resample", "jpeg_hq", None)):
        box = core.default_box(positions, W, H, 50, mode, mcu)
        plan = core.plan_crop(positions, W, H, box, 50, mode, mcu)
        for jt in ((core.find_jpegtran(), None) if fmt == "jpeg" else (None,)):
            sub = out / fmt
            sub.mkdir(exist_ok=True)
            dst = core.export_one(photos[-1], plan, fmt, sub, jt)
            print(mode, fmt, "jpegtran" if jt else "builtin", dst.name, dst.stat().st_size)
    print("OK")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) == 4 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2], sys.argv[3])
    else:
        from photoalign.gui import main
        main()

#!/usr/bin/env python3
"""Build AI-OS.app's app icon from the SVG sources in resources/.

The mark is the "Voice Orb": a cyan orb with five voice bars on deep navy.
  resources/icon.svg        source artwork
  resources/icon-small.svg  3 thicker bars and a larger orb, for 16 and 32 px
Output:
  resources/icon-1024.png   the master 1024x1024 PNG (opaque RGB)
  resources/AppIcon.icns    macOS icon pack (iconutil -c icns)

Usage: .venv/bin/python scripts/make_icon.py [--png-only]

Rendering uses PySide6 (the [desktop] extra); no other tool is needed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "resources"
SOURCE = RESOURCES / "icon.svg"
SMALL_SOURCE = RESOURCES / "icon-small.svg"
MASTER = RESOURCES / "icon-1024.png"
ICNS = RESOURCES / "AppIcon.icns"

SIZE = 1024
SMALL_MAX = 32  # at this size and below the five bars blur together

# macOS .iconset naming that iconutil expects.
ICONSET_SIZES = {
    "icon_16x16.png": 16,
    "icon_16x16@2x.png": 32,
    "icon_32x32.png": 32,
    "icon_32x32@2x.png": 64,
    "icon_128x128.png": 128,
    "icon_128x128@2x.png": 256,
    "icon_256x256.png": 256,
    "icon_256x256@2x.png": 512,
    "icon_512x512.png": 512,
    "icon_512x512@2x.png": 1024,
}


def source_for(pixels: int) -> Path:
    return SMALL_SOURCE if pixels <= SMALL_MAX else SOURCE


def render(pixels: int) -> QImage:
    """Draw the SVG straight at the target size (sharper than downscaling)."""
    renderer = QSvgRenderer(str(source_for(pixels)))
    if not renderer.isValid():
        raise SystemExit(f"cannot read {source_for(pixels)}")
    image = QImage(pixels, pixels, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.black)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter)
    painter.end()
    return image.convertToFormat(QImage.Format.Format_RGB888)


def write_png(pixels: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not render(pixels).save(str(path), "PNG"):
        raise SystemExit(f"could not write {path}")


def make_icns(icns: Path) -> None:
    if shutil.which("iconutil") is None:
        raise SystemExit("iconutil not found (macOS only); resources/icon-1024.png is still written")
    with tempfile.TemporaryDirectory(prefix="aios-iconset-") as tmp:
        iconset = Path(tmp) / "AppIcon.iconset"
        for filename, pixels in ICONSET_SIZES.items():
            write_png(pixels, iconset / filename)
        subprocess.run(
            ["/usr/bin/iconutil", "-c", "icns", "-o", str(icns), str(iconset)],
            check=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png-only", action="store_true",
                        help="write resources/icon-1024.png without building the .icns")
    args = parser.parse_args()

    write_png(SIZE, MASTER)
    print(f"wrote {MASTER.relative_to(ROOT)} ({MASTER.stat().st_size / 1024:.1f} KiB, {SIZE}x{SIZE})")

    if args.png_only:
        return 0
    make_icns(ICNS)
    print(f"wrote {ICNS.relative_to(ROOT)} ({ICNS.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
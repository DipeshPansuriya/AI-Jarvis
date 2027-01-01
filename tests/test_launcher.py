"""Launcher assets: the AI-OS.app bundle and the .command scripts.

These are shipped deliverables, so they get the same guardrails as code:
bundle identity/permission strings, executable bits, clean `bash -n` syntax,
and the wiring each launcher promises - a native desktop window, no HTTP
server, no browser, no port.
"""

import plistlib
import re
import runpy
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "AI-OS.app"
APP_EXEC = APP / "Contents" / "MacOS" / "AI-OS"
INFO_PLIST = APP / "Contents" / "Info.plist"
INSTALL = REPO / "Install AI-OS.command"
RUN = REPO / "Run AI-OS.command"


def test_app_bundle_identity_and_permission_strings():
    data = plistlib.loads(INFO_PLIST.read_bytes())
    assert data["CFBundleName"] == "AI-OS"
    assert data["CFBundleDisplayName"] == "AI-OS"
    assert data["CFBundleIdentifier"] == "com.dipesh.aios"
    assert data["CFBundleExecutable"] == "AI-OS"
    assert data["CFBundlePackageType"] == "APPL"
    assert data["LSUIElement"] is False  # a real Dock/Launchpad app
    assert data["NSMicrophoneUsageDescription"].strip()
    assert data["NSCalendarsUsageDescription"].strip()


def test_launchers_are_executable_and_parse():
    for path in (APP_EXEC, INSTALL, RUN):
        assert path.is_file(), path
        assert path.stat().st_mode & 0o111, f"{path} is not executable"
        subprocess.run(["/bin/bash", "-n", str(path)], check=True)


def test_app_launcher_starts_the_native_desktop_app():
    text = APP_EXEC.read_text()
    # The CLI dispatcher picks Qt when PySide6 imports, Tk otherwise; calling
    # the Tk module directly would silently bypass the Qt app.
    assert "-m jarvis.cli desktop" in text
    assert "-m jarvis.desktop" not in text
    assert "--voice-log" in text and "voice.log" in text
    assert "--app-log" in text and "app.log" in text
    # The runtime pointer comes from the installer, not a hardcoded user path.
    assert "repo.txt" in text
    assert "$HOME/AI-OS/app" in text
    # The Desktop warning: the runtime must not live behind the TCC folder gate.
    assert "$HOME\"/Desktop/*" in text


def test_app_launcher_has_no_server_browser_or_port():
    text = APP_EXEC.read_text()
    for forbidden in (" ui --host", "/api/status", "/usr/bin/open", "curl", "28700"):
        assert forbidden not in text, f"the native app must not use {forbidden!r}"


def test_installer_builds_a_runtime_outside_the_checkout_and_copies_the_app():
    text = INSTALL.read_text()
    assert "/usr/bin/ditto" in text
    assert "/usr/bin/rsync" in text
    assert "AIOS_RUNTIME" in text
    assert "$HOME/AI-OS/app" in text
    assert "/Applications/AI-OS.app" in text
    assert '"$HOME/Applications/AI-OS.app"' in text
    assert "repo.txt" in text
    assert "--check" in text and "--refresh" in text
    # The runtime is a copy: no .git, no logs, no venv carried over.
    assert "--exclude '.git'" in text
    assert "--exclude 'out'" in text
    assert "--exclude '.venv'" in text
    # No actual sudo invocation (the message "no sudo is used" is fine).
    assert not re.search(r"(?m)^\s*sudo\b", text)


def test_installer_verifies_the_desktop_module_in_the_runtime():
    text = INSTALL.read_text()
    assert '"jarvis.desktop_qt"' in text
    assert "PySide6.QtWidgets" in text
    assert '"jarvis.desktop"' in text
    assert "tkinter" in text
    assert "venv --python 3.12" in text
    assert 'install_runtime_deps "$RT_PY"' in text
    deps = (INSTALL.parent / "scripts" / "runtime_deps.sh").read_text()
    extras = re.search(r'(?m)^RUNTIME_EXTRAS="([^"]*)"', deps).group(1).split()
    assert {"mic", "wakeword", "browser", "desktop", "pdf", "phone", "mcp", "macos"} <= set(extras)


def test_run_command_is_a_desktop_launcher_without_a_server():
    text = RUN.read_text()
    assert "-m jarvis.cli desktop" in text
    assert "curl" not in text
    assert "/api/status" not in text
    assert "JARVIS_UI_PORT" not in text


def _png_size(path: Path) -> tuple[int, int]:
    """Read the PNG IHDR dimensions without pulling in Pillow for a test."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    assert data[12:16] == b"IHDR", f"{path} has no IHDR chunk"
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def test_app_icon_master_is_a_1024_square_png():
    png = REPO / "resources" / "icon-1024.png"
    assert png.is_file(), "resources/icon-1024.png is missing (run scripts/make_icon.py)"
    data = png.read_bytes()
    assert _png_size(png) == (1024, 1024)
    # Color type 2 = truecolour RGB: opaque artwork the system can mask.
    assert data[25] == 2, f"unexpected PNG color type {data[25]} (expected 2 = RGB)"


def test_app_icon_icns_is_a_valid_pack_with_the_full_size_set():
    icns = REPO / "resources" / "AppIcon.icns"
    assert icns.is_file(), "resources/AppIcon.icns is missing (run scripts/make_icon.py)"
    assert icns.stat().st_size > 10_000
    assert icns.read_bytes()[:4] == b"icns"
    if shutil.which("iconutil"):
        with tempfile.TemporaryDirectory() as tmp:
            iconset = Path(tmp) / "AppIcon.iconset"
            subprocess.run(
                ["/usr/bin/iconutil", "-c", "iconset", "-o", str(iconset), str(icns)],
                check=True,
            )
            names = {path.name for path in iconset.iterdir()}
            assert {"icon_16x16.png", "icon_128x128@2x.png", "icon_512x512@2x.png"} <= names


def test_app_icon_is_built_from_the_svg_sources_without_pillow():
    for name in ("icon.svg", "icon-small.svg"):
        assert (REPO / "resources" / name).is_file(), f"resources/{name} is missing"
    script = (REPO / "scripts" / "make_icon.py").read_text()
    assert "QSvgRenderer" in script
    assert "PIL" not in script


def test_only_the_16_and_32_pixel_images_use_the_small_icon():
    icon = runpy.run_path(str(REPO / "scripts" / "make_icon.py"))
    for pixels in icon["ICONSET_SIZES"].values():
        expected = "icon-small.svg" if pixels <= 32 else "icon.svg"
        assert icon["source_for"](pixels).name == expected, pixels


def test_repo_bundle_pins_the_icon_and_display_name():
    data = plistlib.loads(INFO_PLIST.read_bytes())
    assert data["CFBundleIconFile"] == "AppIcon"
    assert data["CFBundleDisplayName"] == "AI-OS"


def test_installer_copies_and_pins_the_icon_in_the_installed_bundle():
    text = INSTALL.read_text()
    assert 'ICON_SRC="$HERE/resources/AppIcon.icns"' in text
    assert '"$APP_DEST/Contents/Resources/AppIcon.icns"' in text
    assert 'plutil -replace CFBundleIconFile -string "AppIcon"' in text
    assert 'plutil -replace CFBundleDisplayName -string "AI-OS"' in text
    # The icon is part of the install contract, so --check fails without it.
    assert 'CFBundleIconFile raw "$FOUND_APP/Contents/Info.plist"' in text
    assert "CHECK FAILED: app icon is missing" in text

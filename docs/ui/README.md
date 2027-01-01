# UI screenshots

Static captures of the real window, rendered offscreen by the scripts in
`scripts/`. They are used for design review and for the theme-parity checks in
`tests/test_ui_theme_design.py`.

| File | Script | What it shows |
| --- | --- | --- |
| `theme-{dark,light}-talk.png` | `scripts/capture_theme.py` | the voice home (orb, composer, transcript) |
| `theme-{dark,light}-things.png` | `scripts/capture_theme.py` | Things > Tasks on the section card |
| `theme-{dark,light}-settings.png` | `scripts/capture_theme.py` | Settings deck: privacy, schedules, footer |
| `theme-{dark,light}-command.png` | `scripts/capture_theme.py` | Command Center HUD cards and gauges |
| the rest | `scripts/capture_ui.py` | feature states (history, privacy, onboarding, orb states…) |

Regenerate after a visual change:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_theme.py
QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_ui.py
```

Both scripts write only to a temp folder for config, conversations and logs;
nothing is spoken and no network call is made. `capture_theme.py` disables the
microphone (`JARVIS_QT_NO_MIC=1`) so a headless machine reads "Microphone is
off" instead of raising its diagnostic banner in every frame.

The light/dark pairs must be the *same* window switched through
`desktop_qt.apply_theme` / `DesktopWindow._apply_theme_to_window`, never two
hand-made mockups: that is what makes them evidence of parity.

## HUD command mockup (reference-driven)

`hud-mockup.html` + `hud-mockup.png` are a JARVIS/Stark-style command
dashboard mockup built from Dipesh's 2026-12-19 reference images: central orb
with radar rings, HUD cards (system health, AI core, network, next up), today's
briefing, live telemetry, and a floating mic nav. It is a static direction
mockup only and is not wired to the app.

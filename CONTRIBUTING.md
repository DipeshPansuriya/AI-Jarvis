# Contributing

Issues and pull requests are welcome. For a larger change, open an issue first.

## You need
macOS on Apple Silicon, Python 3.12 and [uv](https://docs.astral.sh/uv/).

## Build and check
```sh
uv sync --frozen --extra dev --extra desktop
QT_QPA_PLATFORM=offscreen uv run pytest tests/test_config.py   # the files that cover your change
uvx ruff@0.17.8 check --isolated --select E9,F63,F7,F82 src tests scripts
```
Run the test files that relate to your change. CI runs a fixed subset of configuration, secrets,
network-egress and tool-safety tests; it does not run the full suite.

## Pull requests
- Keep one change per pull request and describe how you checked it.
- Do not commit secrets, `.env` files, personal data or machine-specific paths.
- Report security problems as described in [SECURITY.md](SECURITY.md), not in a pull request.
- By contributing you agree that your work is released under the [MIT license](LICENSE).
- Follow the [code of conduct](CODE_OF_CONDUCT.md).

"""``python -m jarvis ...`` (the login service starts the scheduler this way)."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

# Channels (row 2363)

A channel lets you reach Jarvis from a chat app. All channels are **default OFF** and share one safety gateway
(`src/jarvis/channels/base.py`): allowlist of chat ids (an empty list rejects everyone, with no reply),
message size cap, per-chat rate limit, scrubbed and capped replies, and **read-only tools only**
(a tool must be flagged `read_only=True` in code and listed in `channels.<name>.tools`).

Implemented: **Telegram** (`channels/telegram.py`, standard library only). Not implemented, by design: Slack,
Discord, WhatsApp, Matrix. To add one, see the checklist in the `channels/base.py` docstring: a `Channel`
subclass (`poll`, `send`), a factory, `register_channel_factory`, a config section, tests with a fake local server.

## Telegram setup

1. Create a bot with BotFather and put the token in the project `.env` (gitignored) as `TELEGRAM_BOT_TOKEN=...`
   (or `jarvis secrets set TELEGRAM_BOT_TOKEN` for the macOS Keychain, or export it). The token is read by variable name only and is never logged or written to config (see `docs/secrets.md`).
2. In `config/jarvis.yaml` set `channels.telegram.enabled: true` and list your chat id(s) in `allowed_chat_ids`. In a group chat every member shares that chat id, so also set `allowed_sender_ids` (Telegram user ids) to limit who can drive the bot; empty = anyone in an allowed chat.
3. Run `python -m jarvis.channels` (`--once` polls one time).

Status: tested against a fake local server only. **Live test UNVERIFIED until a real token exists.**

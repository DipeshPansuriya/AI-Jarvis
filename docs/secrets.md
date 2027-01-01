# Keys and passwords (secrets)

One rule: a key or password is never in a config file, a log, a message or a command line. The app asks one
place, `jarvis.secrets`, for every key it needs.

## Where a key is looked up (first match wins)

1. **The environment** of the running process (a key you `export`ed).
2. **The macOS Keychain**, service `AI-OS`, account = the key name. This is the default place `jarvis secrets set` uses.
3. **The project `.env` file** (`AI-Jarvis/.env`, or the file named in `JARVIS_ENV_FILE`). It is read by name only and is
   never copied into the environment, so tools and MCP servers you start do not inherit your other keys.

A blank value counts as not set.

## The keys the app knows

| Name | Used for | Needed when |
|---|---|---|
| `SARVAM_API_KEY` | Sarvam voice | `voice.provider: sarvam` |
| `FAL_KEY` | fal.ai images and video | `media.backend: fal` |
| `JARVIS_EMAIL_PASSWORD` | mailbox app password (IMAP, read-only) | `email.backend: imap` |
| `TELEGRAM_BOT_TOKEN` | Telegram bot | `channels.telegram.enabled: true` |
| `NOUS_API_KEY` | Hermes models on the Nous Portal (feature "LLM (Hermes)") | `jarvis run --profile hermes` only |

Any other name your config points at (`password_env`, `api_key_env`, `token_env`, `mcp.servers.*.env`) is listed too.
`jarvis secrets export-names` prints them. The config stores only the NAME.

## The Hermes key (optional LLM profile)

The `hermes` profile (`llm.profiles.hermes`, Nous Portal, OpenAI-compatible, model `Hermes-4-70B`) is never the
active profile; it runs only with `jarvis run --profile hermes`. The config holds the NAME `NOUS_API_KEY`
(`api_key_env`), never the value. Put the key in one of two places:

* the project `.env`: `AI-Jarvis/.env`, line `NOUS_API_KEY=` and the key after the `=` sign; or
* **Settings > Keys and passwords** (stored in the Keychain).

`AI-Jarvis/.env` ships as a blank placeholder (mode 600, git-ignored) with one line per known name; `.env.example`
is the same list and may be committed. A blank value counts as not set, and a blank `.env` line never hides a key that
is already in the Keychain. With no key, the profile stops with a plain message that names `NOUS_API_KEY`.

## Command line

```
jarvis secrets list                     # name, feature, set / missing, where; never values
jarvis secrets set FAL_KEY              # value typed hidden (or one line on stdin); Keychain by default
jarvis secrets set FAL_KEY --dotenv     # project .env instead, written with mode 600
jarvis secrets check [NAME] [--online]  # shape check; --online makes one real call (email login, Telegram getMe)
jarvis secrets delete FAL_KEY           # Keychain and .env (asks first; --yes to skip, --only keychain|dotenv)
jarvis secrets export-names             # names only
```

A value is never an argument: it would stay in your shell history. `set` prints only `stored NAME in ...`.
In the app: **Settings > Keys and passwords** does the same (Set key / Replace key / Remove key / Test key). The
field is cleared when you press the button and the value is never shown again. Test key is off until you tick
"Allow a test over the internet".

## Safety checks

* `jarvis doctor` (`doctor_secrets.py`): the `.env` must be mode 600 and git-ignored (`.gitignore` has `.env`); keys
  needed by a feature that is switched on must be set. Names and states only.
* Settings Save refuses a pasted key or token (`sk-`, `ghp_`, `AIza`, `hf_`, `xox`, JWT, AWS, long hex or base64) in
  any field.
* Errors and logs name the variable, never the value; a `Secret` object prints `***` in `print`, f-strings, `repr` and JSON.

## Honest limits

* The Keychain write goes through `/usr/bin/security`, which briefly shows the value in `ps` to the same user. A key
  you `export` is as safe as your shell. A `.env` is plain text on disk (mode 600, git-ignored).
* Sarvam and fal have no free authenticated call, so `check --online` says so instead of spending credit.
* Live behaviour against the real Keychain and real services is UNVERIFIED here: tests use a fake Keychain and fakes.

## Rotating a key

Create the new key at the provider, run `jarvis secrets set NAME` again, then delete the old key at the provider.
Each key's rotation hint is in `secrets.REGISTRY`.

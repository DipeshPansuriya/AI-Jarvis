# Phone dashboard (row 2368, Lane H4)

A small page on your phone: one text box, one mic button, big text. It talks to the Jarvis running on your
Mac. **Default OFF. Loopback only until a security review passes** (`phone.allow_lan` stays `false`).
The first security review (row 2377) found problems; the fixes are in (row 2378). The re-test (row 2380) found seven small
leftovers (N-01..N-07); those are fixed too (row 2388). LAN mode is still off, see "What still blocks LAN mode" below.

## Turn it on (loopback)
1. In `config/jarvis.yaml` (or `~/.jarvis/config.yaml`): `phone:` -> `enabled: true`.
2. Install the optional QR package: `pip install 'jarvis[phone]'` (only `qrcode`, BSD-3). Without it the URL is still printed.
3. Run `jarvis ui`. It starts the phone server on `https://127.0.0.1:28743/phone` (a second, separate server).
4. Run `jarvis phone pair --name "My iPhone"`. It prints a URL, a QR and a short fingerprint (6 groups of 4 letters/digits).
5. On the phone the page shows its own copy of that fingerprint. Compare the two. Pairing does **not** finish until
   you tap **They match**. If they differ, tap "They are different" and stop.

While `allow_lan` is false the server listens on 127.0.0.1, so a phone cannot reach it yet. That is on purpose.

## Commands
- `jarvis phone pair [--name N] [--json] [--no-qr]`: one-time code, valid 2 minutes, works once.
- `jarvis phone devices [--json]`: paired phones (id, name, dates). Tokens are never shown.
- `jarvis phone revoke <id|name>` or `--all`: ends sessions on the next request.

## What the phone can do (exact allowlist)
| route | what |
|---|---|
| `GET /phone` | the page |
| `POST /phone/api/pair/hello`, `/pair/confirm`, `/pair/complete` | pairing in three steps (no login needed, code based) |
| `GET /phone/api/status` | tiny status (version, voice on/off, device name) |
| `POST /phone/api/chat` | text chat (the same tool-less chat as the web dashboard; no profile or tool fields) |
| `POST /phone/api/voice`, `GET /phone/api/voice/audio/<id>` | voice upload to the existing voice path, reply audio |
| `GET /phone/api/conversations` | saved conversation titles only: `id`, `title`, `updated_at` (no message text, no preview, no count) |
| `POST /phone/api/logout` | unpair this phone |

Everything else is 404: no config, files, memory write, reminders, scheduler, presets, desktop control or
mutation tools, and none of the admin dashboard routes. Only GET, HEAD and POST are accepted; every other method
(PUT, DELETE, PATCH, OPTIONS, TRACE, CONNECT, odd names) gets a JSON 405 before any handler runs. The phone handler
defines each `do_*` method itself and does not inherit one from the admin handler (a test fails if that changes).

## How it is protected
- **Pairing in three steps, enforced by the server** (per one-time code): `hello` (server proof) -> `confirm`
  (the person compared the fingerprint and tapped "They match"; the call carries the one-time code and the value the
  phone showed, and the server checks it against its own certificate) -> `complete` (only now the long-lived token is
  made). `complete` before `confirm` answers 409 and issues nothing. There is no flag or setting that skips it.
- **Pairing code**: 128-bit random, expires in 2 minutes, works once, stored hashed. A code dies after 5 wrong tries.
  Guessing at a live code locks only that address for 15 minutes (IPv6 counts per /64). Requests with an unknown or
  malformed code id are only throttled (20 per minute per address, 120 per minute in total) and never lock anyone, and
  requests with a live code id are never counted in that budget, so a flood cannot stop you pairing.
- **Fragment**: the QR URL keeps the secrets after `#`, so they are never sent in a request, a log or a Referer.
- **Server proof (not a MITM defence)**: before the code is sent the page asks the server for an HMAC (keyed by the
  code hash, over the certificate fingerprint from the QR) and verifies it. It stops an impostor that does not know the
  code. It does not stop a relay that forwards to the real Mac (see the honest limit below).
- **Session token**: 256-bit random, only its SHA-256 is stored, sent as `Authorization: Bearer` (never a cookie),
  constant-time compare, per-phone rate limit (60/min), at most 2 chat/voice calls at once per phone, revoke one or all.
  Life: **7 days idle** (sliding, `phone.session_idle_days`) and **30 days at most** (`phone.session_ttl_days`).
  Expired phones are purged and never count toward the 10 phone limit.
- **Host and Origin**: `Host` must equal the paired `host:port` exactly; `Origin`, if present, must be our own
  https origin. Blocks DNS rebinding and cross-site calls.
- **Bind address**: `bind_host` and `advertise_host` must be one explicit address. `0.0.0.0`, `::`, `*`, `0`, multicast and
  public (global) addresses are refused when the config is read, and again when the server is built. Loopback unless
  `allow_lan` and `advertise_host` are both set.
- **TLS**: self-signed P-256 leaf certificate from the system `/usr/bin/openssl` (no shell): `CA:FALSE`, key usage
  digitalSignature, extended key usage serverAuth, SAN for the advertised host, 365 days, dir 0700, key 0600, TLS 1.2
  or newer. The expiry is read from the certificate (renewed 30 days before the end), a certificate made by an older
  version is replaced, and a running server reloads a regenerated certificate by itself (hourly and when pairing).
- **Slow connections**: a reaper thread gives every phase a total deadline, however slowly bytes arrive: TLS handshake
  10 s, request line + headers 15 s, a body 5 s + size at 64 KB/s (60 s at most). Nothing limits the handler while it
  works (a chat can take long).
- **Socket budgets** (40 worker slots = 16 unauthenticated + 24 paired). Unauthenticated: 4 per address, 16 in total.
  Paired phones: 6 per phone, 24 in total, and one connection lives 15 minutes at most (the phone just reconnects). When a
  budget is full, the source holding the MOST sockets pays first, with its oldest idle socket, so an attacker evicts
  its own sockets, not yours. A young socket (under 2 s) of another address is never pushed out: the newcomer waits
  outside instead. A socket inside a chat/voice call is never evicted; a phone whose 6 sockets are all mid-call gets
  429 for the 7th and no other phone loses a socket. Stolen-token floods therefore stay inside that one phone's 6.
- **Calls**: at most 2 chat/voice calls per phone, and the slot is taken BEFORE the body is read, so a slowly trickled
  upload holds one of the 2 and the third gets 429 at once. A phone voice upload is capped at `phone.max_voice_bytes`
  (4 MB, 413 on the header alone), under the body deadline above.
- **Limits**: bodies are capped (pairing 4 KB, chat 64 KB, voice `phone.max_voice_bytes`), 413 on the header alone.
  The failure and throttle tables are bounded (LRU, 1000 keys, expired entries dropped), so many source addresses
  cannot grow them. `Expect: 100-continue` gets a flat 417 (never `100 Continue` before the checks); odd HTTP versions
  get a normal JSON reply with the security headers; the certificate and key are read together under a lock.
- **Errors and logs**: the phone gets short generic error text (no endpoint, path or ffmpeg output; the detail goes to
  the local terminal). Control and escape characters (ESC, BEL, C1, bidi marks) are removed from everything written to
  the terminal and to the audit log. Stdlib error pages are replaced by JSON with the security headers.
- **Audit log** `~/.jarvis/phone/audit.jsonl` (0600, capped): events, device id, route, status, client address.
  Never message text, codes or tokens.

## The honest limit: a relay on the same Wi-Fi
Browsers cannot pin a certificate from a QR, and there is no CA certificate here. The pairing page itself is served
by whatever answers the connection, so a determined attacker who sits between the phone and the Mac on the same
network (relays the traffic, terminates TLS itself) can show the page's own JavaScript, press "They match" for you, and
read the code. The mandatory fingerprint compare protects against passive listeners and casual attackers, and it
catches a relay if you also do the extra check: the page tells you to open the certificate details in the browser and
confirm the SHA-256 starts with the same digits as on your Mac. Software alone cannot make that check for you.
Because of this:
- LAN mode stays **off by default**: `phone.allow_lan: false` stays false until karan-security re-tests (conditions in
  `.agents/reports/ai-jarvis-phone-security-review-2026-12-16.md`) and a real phone run is recorded.
- If you ever turn it on: only on a trusted home WPA2/WPA3 network, never on public Wi-Fi, never behind a port forward
  or tunnel. A real DNS name with a public CA certificate (or Tailscale HTTPS certificates) is the real fix.
On iPhone Safari you must accept the self-signed certificate once; microphone access needs that secure page.
The page itself is UNVERIFIED on a real phone (no device was used; tests use a local TLS client only).

## What still blocks LAN mode
`phone.allow_lan` stays `false` (and the `# security review pending` note stays in `config/jarvis.yaml`) until BOTH are done:
1. **A browser-verifiable certificate.** Today the certificate is self-signed, so the relay risk above is reduced, not
   closed. The real fix is a real DNS name with a public CA certificate, or Tailscale HTTPS certificates; then the
   browser itself proves it reached the Mac and the manual fingerprint compare is no longer the only defence.
2. **A real run on a phone**: iOS Safari and Android Chrome, recorded: accept the certificate, microphone prompt, pair
   (QR + fingerprint compare), chat, voice, logout. No device was used so far (tests use a local TLS client only), so
   this is UNVERIFIED.
Then karan-security re-tests once more. The socket-flood findings (N-01, N-02, N-03) no longer block; Dipesh decides
whether the remaining relay risk is acceptable on his own home Wi-Fi.

## Good to know
- The pairing lock counts 5 wrong codes per address in 15 minutes. It also counts a malformed request that carries a live
  code id, and a person who mis-reads the fingerprint. Behind one home router every phone shares one address, so one
  fumbling phone can lock the others out of pairing for 15 minutes. A restart of `jarvis ui` clears it (it lives in memory).

## Open points
1. Not changed (Info only): the `Host` header tolerates a trailing space; the audit file can lose a line when the CLI and
   the server trim it at the same moment; `jarvis phone devices` does not show the last client address; the standard
   library accepts a bare LF and folded header lines (no request smuggling was found, the reviewer sent pipelined requests).
2. A distributed flood from 16+ source addresses can still fill the unauthenticated budget for a few seconds (its sockets
   die at the 10 s / 15 s deadlines); a new phone then waits outside rather than pushing out someone else's socket.
3. State lives in a flock-guarded JSON file; the token hash is a plain SHA-256 (the token has 256 bits of entropy).
4. The CLI and the server share `~/.jarvis/phone`; a local attacker with the user's account can read it (same trust as `~/.jarvis/config.yaml`).

## Files
`src/jarvis/phone.py` (config, store, guards, audit, pairing), `src/jarvis/webui.py` (phone handler, `create_phone_server`,
`start_phone_server`), `src/jarvis/cli_phone.py`, `src/jarvis/tls_util.py`, `src/jarvis/static/phone.html`,
tests `tests/test_phone_*.py` (incl. `test_phone_laneP.py`, the reviewer's repros), `tests/test_tls_util.py`, `tests/test_cli_phone.py`.

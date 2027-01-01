# Verifying Jarvis on the device (P2-01)

Step lists for the checks that need a person, a phone, a microphone, a speaker or a
macOS permission. **Hermes has not run any of these checks.** Every section below is
prepared, not executed: until a person fills in a "Record this" block, the behaviour
it covers stays UNVERIFIED. Nothing here flips `phone.allow_lan`; it stays `false`.

Written 2026-12-17 against the checked-out tree at `p2/201` (`334d426`). The installed
app at `/Applications/AI-OS.app` (runtime `~/AI-OS/app`) was built from `035f96f` and
does **not** contain the round-3 fixes (ask D-21). A result recorded against that
build does not verify this branch — record the commit you actually ran.

| section | check | plan row | ask ids |
|---|---|---|---|
| 0 | preflight (every session) | — | — |
| 1 | phone dashboard: loopback, then iOS Safari + Android Chrome | B-01 | D-01, D-02 |
| 2 | mic, speaker, echo, barge-in, acks, presets, light theme | B-04 | D-05 |
| 3 | Hindi/Hinglish recording list (20 sentences) | B-05 | D-05 |
| 4 | talk key: in-app and system-wide | B-06 | D-09 |
| 5 | Apple Notes and Music (read-only, osascript) | B-07 | D-09 |
| 6 | system access sandbox run (tiers 2–4) | B-08 | D-09, D-10 |
| 7 | update dry run (read-only) | B-24 | D-16, D-21 |
| A | ask map, D-01…D-21 | — | all |

## 0. Before any section

Run these once per session and keep the output with the records.

1. Record the build:
   ```bash
   jarvis --version
   git -C <repo> rev-parse --short=9 HEAD
   ```
2. Run the preflight:
   ```bash
   jarvis doctor
   jarvis doctor mic
   ```
   `doctor` checks the microphone permission, STT/TTS models, the LLM server,
   `ffmpeg`, disk space and which key variable **names** are set (never values).
   A `fail` must be fixed before a voice section, or recorded as the reason the
   section was skipped.
3. Note the audio devices and volume, the macOS version, and whether headphones or
   the built-in speakers are in use:
   ```bash
   system_profiler SPAudioDataType | sed -n '1,60p'
   ```
4. Log paths: the installed app writes `~/AI-OS/app/out/app.log` and
   `~/AI-OS/app/out/voice.log`. Running from the checkout, they are `out/app.log`
   and `out/voice.log` under the checkout.

`jarvis` below means whichever of these exists on the machine; record which one:

- `jarvis` on `PATH`, or
- `~/AI-OS/app/.venv/bin/jarvis` (installed runtime), or
- from the checkout after its venv exists: `.venv/bin/python -m jarvis`.

Never put a token, key or password in a record block. `doctor` prints names only;
keep it that way.

**Record this**

| field | value |
|---|---|
| date / time | |
| person | |
| macOS version (`sw_vers`) | |
| `jarvis --version` (full line) | |
| commit under test | |
| which `jarvis` binary | |
| input device / output device | |
| volume | |
| headphones or speakers | |
| `jarvis doctor` result (pass/warn/fail per row) | |
| `jarvis doctor mic` result | |

## 1. Phone dashboard (B-01) — asks D-01, D-02

`phone.allow_lan` stays **false**. With it false the phone server binds
`127.0.0.1` only, so a real phone cannot reach the Mac. That is deliberate
(`docs/phone.md`, "What still blocks LAN mode"). So this check has two parts:

- **Part A** runs today: the whole page/pairing/chat/voice/logout flow in a desktop
  browser over loopback. It proves the server and the page, **not** a phone.
- **Part B** is the real phone run. It is **BLOCKED** until D-01 (certificate route)
  and D-02 (devices) are granted. The steps are written now so the run can happen
  the day they are approved. Do not flip `allow_lan` in the tracked
  `config/jarvis.yaml`; use the user override and revert it.

### Part A — loopback in Safari on the Mac (runs today)

1. Put only this into `~/.jarvis/config.yaml` (the user override file that Settings
   also writes). Leave the tracked config untouched:
   ```yaml
   phone:
     enabled: true
     allow_lan: false
   ```
2. Start the dashboard: `jarvis ui` (admin page on `http://127.0.0.1:28700`). The
   phone server starts inside it on `https://127.0.0.1:28743/phone`.
3. In Safari on the Mac open `https://127.0.0.1:28743/phone`. The certificate is
   self-signed: choose **Show Details → visit this website**. Record the exact
   warning text.
4. In a second terminal: `jarvis phone pair --name "loopback-check"`. It prints the
   URL, the QR (or a note if `qrcode` is not installed), the six fingerprint groups
   and the full SHA-256. The command exits after printing; the code lives 2 minutes
   and works once.
5. Open the printed URL (same Mac: type it, or paste it into a second Safari tab).
   The page shows its own copy of the fingerprint.
6. Compare **all six groups**. Then open the browser's certificate details and check
   that the SHA-256 shown there matches the full SHA-256 printed by `pair`. Tap
   **They match** only when both agree. If they differ, tap **They are different**
   and stop; record what differed.
7. Chat: send `hello`. Expect a short reply in the page.
8. Voice: hold the page's mic button, say *"What time is it?"*, release. Expect the
   reply text and audio. This uses the Mac's microphone, not a phone's.
9. `jarvis phone devices` must show `loopback-check` (id, name, dates; never a
   token). Reload the page: the session still works.
10. `jarvis phone revoke loopback-check`. Reload: the page must be signed out and the
    next request must fail.
11. Check `~/.jarvis/phone/audit.jsonl`: pairing, chat, voice and revoke events with
    device id, route, status; **no message text, codes or tokens**.
12. Cleanup: `jarvis phone revoke --all`; set `phone.enabled: false` again if it was
    off before this check.

### Part B — real phone, iOS Safari and Android Chrome (BLOCKED: D-01, D-02)

Preconditions, all required:

- D-01 route chosen: (a) Tailscale HTTPS certificates, (b) real DNS name + public CA,
  or (c) Dipesh explicitly accepts the same-Wi-Fi relay risk on his own home network.
  Without (a) or (b), the manual fingerprint + certificate-details compare is the only
  defence against a relay (`docs/phone.md`, "The honest limit").
- A trusted home WPA2/WPA3 network. Never public Wi-Fi, guest Wi-Fi with client
  isolation, a port forward, or a tunnel.
- macOS firewall allows port `28743` on the local network.
- D-02: an iPhone with Safari and an Android phone with Chrome, both on that network.

Steps (repeat the browser-specific block once per phone):

1. Screenshot the current `phone:` block of `~/.jarvis/config.yaml`.
2. Temporary override — **only in a run where D-01 and D-02 are recorded as
   approved**, never as part of P2-01, never in the tracked config (revert in step 12):
   ```yaml
   phone:
     enabled: true
     allow_lan: true
     advertise_host: 192.168.1.20   # the Mac's LAN IP, one explicit private address
     # bind_host defaults to advertise_host
   ```
   `0.0.0.0`, `::`, `*`, `0`, multicast and public addresses are refused by design.
3. Restart `jarvis ui`. Confirm the log says it is listening on the LAN address and
   port, not `127.0.0.1`.
4. `jarvis phone pair --name "iPhone-verify"` (then `"Android-verify"`).
5. **iOS Safari:** scan the QR with the Camera app, open the link in Safari. On the
   certificate warning tap **Show Details**, compare the certificate SHA-256 prefix
   with the full SHA-256 printed by `pair`, then **visit this website**. When the page
   asks for the microphone, tap **Allow**. The page's fingerprint must match all six
   groups; tap **They match** only then.
6. **Android Chrome:** open the URL, tap **Advanced → Proceed to <host> (unsafe)**
   after the same certificate check, allow the microphone prompt, compare the six
   groups, tap **They match**.
7. Chat from the phone: `hello`. Expect a reply; record roughly how long it took.
8. Voice from the phone: hold the mic button, say *"What time is it?"*, release.
   Expect the transcript to appear and the reply audio to play **on the phone**.
9. Reload the page: the paired session must survive (token in `Authorization`, not a
   cookie). Then **Log out** on the phone; the next chat must fail.
10. Negative checks, one at a time:
    - a phone on a different network or behind a VPN cannot connect;
    - tapping **They are different** ends pairing and issues no token;
    - after `jarvis phone revoke --all`, the next request fails;
    - five wrong pairing codes from one address lock pairing for 15 minutes (this
      locks every phone behind the same router; restart `jarvis ui` clears it).
11. Run `jarvis phone devices` and read `~/.jarvis/phone/audit.jsonl`; record the
    entries.
12. **Revert:** `allow_lan: false`, remove `advertise_host`, restart `jarvis ui`, and
    confirm the server is back on loopback only. The tracked config must still say
    `allow_lan: false`.
13. Hand the records to Mira for the karan-security re-test (D-01/D-02).

**Record this**

| field | value |
|---|---|
| part A date / Safari version | |
| part A certificate warning text (exact) | |
| part A six groups matched? (yes/no) | |
| part A certificate SHA-256 prefix matched? | |
| part A chat reply | |
| part A voice transcript / reply | |
| part A devices / revoke result | |
| part A audit lines (count, kinds) | |
| phone model + iOS version | |
| iPhone Safari version | |
| Android model + Android version | |
| Chrome version | |
| network name / WPA2 or WPA3 | |
| LAN address advertised / port | |
| certificate accepted on iOS / Android? | |
| certificate SHA-256 prefix (both phones) | |
| fingerprint groups matched on both? | |
| microphone prompt shown / allowed? | |
| chat worked on both? | |
| voice worked on both? (transcript + audio) | |
| session survived reload? | |
| logout ended the session? | |
| revoke ended the session? | |
| negative checks that behaved as expected | |
| revert done (`allow_lan: false` confirmed)? | |
| screenshots (paths) | |

**Blockers:** D-01 (certificate route) and D-02 (devices) for Part B. Part A needs no
ask, but proves nothing about a real phone.

## 2. Mic, speaker, echo, barge-in, acks, presets (B-04) — ask D-05

A ten-minute listening sheet. Use the installed app (or the checkout UI), built from
the commit under test. Fill the score for every item: **1** broken, **3** usable but
noticeable, **5** clean. "Pass" is 4 or 5 on every item; anything below 4 needs a
note and a log excerpt.

Setup (2 minutes, before the clock):

- Quiet room. Built-in speakers at about 50% volume, then repeat the echo item on
  headphones.
- Close other apps that make sound; pause notifications if possible.
- Settings > General: **Language mode**. Most items run in `en`; switch to
  `Hindi + English` for the Hindi repeats and item 8, then back. Record the mode used
  for each item.
- Start a log tail in a terminal so observations can be quoted:
  ```bash
  tail -n 40 -f ~/AI-OS/app/out/voice.log
  ```
  (use `out/voice.log` when running from the checkout).
- Note: there is **no acoustic echo cancellation** in this build (VoiceProcessingIO
  is a parked spike, D-13). The echo item tests `voice.echo_guard`, which stops the
  app transcribing its own reply; it cannot stop the speakers feeding the mic.

Timed sequence:

| time | item | do exactly this | expected |
|---|---|---|---|
| 0:00 | 1. mic → speaker loop | Focus the app. Hold `ctrl+alt+space`, say *"What time is it?"*, release. | The turn starts on press, ends on release, the transcript appears, the reply is spoken without a second click. Repeat once in Hindi + English: *"Battery kitni hai?"* |
| 1:30 | 2. endpointing | Click the **Mic** button, say *"Open the weather"*, then stop talking and stay silent. | The turn ends after about 0.6 s of silence (`voice.endpointing.silence_s`), not at the 30 s cap. Record the observed wait. |
| 2:30 | 3. echo guard | Set `app.hands_free: true` in `~/.jarvis/config.yaml`, restart. Say *"hey jarvis, what is the date"*, then stay silent while the reply plays, speakers up. | The reply is not transcribed as a new turn; `voice.log` shows no `transcript:` line that matches the reply; the mic re-arms after `echo_guard.tail_s` (0.8 s). |
| 3:30 | 4. barge-in | Set `voice.echo_guard.barge_in: true`, restart. Ask *"Count from one to twenty, slowly."* After about 2 s, talk loudly over the reply. | Playback stops when you talk over it; the turn does not continue to twenty. Then set `barge_in: false` and restart. Record whether it also triggered on its own audio from the speakers (a known risk without AEC). |
| 4:30 | 5. acks | Set `acks.delay_ms: 0` (temporary, forces the ack), restart. Ask *"What is on my calendar today?"* Repeat in Hindi + English with a Hindi question. | A short "Okay"/"One second" (or "ठीक है"/"एक सेकंड") plays before the reply; the ack is in the reply's language. Set `delay_ms` back to `450` and restart. |
| 6:00 | 6. trimmed edges | With `voice.trim_silence.enabled: true`, `keep_ms: 40`, play three replies that begin and end with soft sounds, e.g. *"Say: seven silver snakes."* and *"मुझे आठ बजे याद दिलाओ।"* | No clipped first consonant or swallowed last syllable. If clipped, raise `keep_ms` and record the value that stopped it. |
| 7:00 | 7. voice presets | Settings > Voice > **Hindi voice and character** > **Voice character**. For each of Plain, Calm, Crisp, Deep, Jarvis, play the same English sentence (*"The quick brown fox jumps over the lazy dog."*) and one Hindi sentence. | Each character is audibly different on English; `voice.preset_english_only` explains any character that does not change Hindi. Rank them and note any that sound distorted or quieter. |
| 9:00 | 8. Hindi reply by ear | Switch Language mode to Hindi + English. Ask *"मुझे कल सुबह आठ बजे याद दिला दो।"* Then ask one with loanwords: *"मेरा calendar खोलो और password वाला note मत दिखाना।"* | Hindi is spoken as Hindi, not spelled out; `calendar`, `password`, `note` are understandable; the on-screen reply script matches the **reply script** setting (Automatic / Devanagari / Hinglish). Record the script shown and any word that sounded English-when-it-should-be-Hindi or the reverse. |
| 9:30 | 9. light theme | Settings > Appearance > Theme: **Light**. Look at Chat, Settings, the orb and the sidebar. | Text readable, no white-on-white or invisible icons, orb states still distinguishable. Switch back to dark. Record any contrast problem with a screenshot. |
| 10:00 | stop | Quit the app. | No crash; log has a clean shutdown. |

**Record this**

| item | score 1–5 | observed (transcript, timing, sound) | log line / screenshot |
|---|---|---|---|
| 1 mic → speaker (en) | | | |
| 1 mic → speaker (hi_en) | | | |
| 2 endpointing wait (s) | | | |
| 3 echo guard (no self-transcript) | | | |
| 4 barge-in stops playback | | | |
| 5 ack phrase (en / hi) | | | |
| 6 trimmed edges | | | |
| 7 Plain / Calm / Crisp / Deep / Jarvis | | | |
| 8 Hindi reply + loanwords | | | |
| 9 light theme | | | |

| environment field | value |
|---|---|
| headphones or speakers | |
| volume | |
| `keep_ms` final | |
| `barge_in` value restored to false? | |
| `acks.delay_ms` restored to 450? | |
| `hands_free` value before/after | |

**Blocker:** D-05 (a person with the Mac). No audio was played or recorded by Hermes.

## 3. Hindi/Hinglish recording list (B-05) — ask D-05

Twenty sentences for a human to read. They feed the STT work in B-05 and the fixture
hooks in P2-04. Record **one file per sentence**.

### Recording protocol

- Quiet room, no fan or music. Built-in mic or a wired mic, 15–20 cm from the mouth,
  slightly off-axis to avoid plosives.
- Format: WAV, mono, 48 kHz/24-bit if the recorder offers it (16 kHz mono is also
  acceptable); peak between −12 and −6 dBFS, never clipping.
- 0.3–0.5 s of silence before and after each sentence. One read, at a natural pace;
  one retake maximum. Do not edit, denoise or normalise between takes.
- Name the files `hi-01.wav` … `hi-20.wav`, plus one `room-tone.wav` (10 s of the
  silent room). Put them in `tests/fixtures/hindi/` (P2-04 is planned to add the tests
  that read that folder; until then they are for the manual replay below). The folder
  does not exist yet — creating it is part of the recording session, not of this
  document.
- These are personal voice recordings. Keep them local; do not commit or push them
  without a separate explicit yes (D-19).

### The 20 sentences

Read the text in the "sentence" column exactly. The gloss is only to tell the reader
what it means; do not read it aloud.

| id | cat | sentence | gloss | watch for |
|---|---|---|---|---|
| hi-01 | hi | नमस्ते, आज मौसम कैसा है? | Hello, how is the weather today? | greeting, question intonation |
| hi-02 | hi | मुझे कल सुबह आठ बजे याद दिला दो। | Remind me tomorrow at 8 am. | time words, "याद दिला" |
| hi-03 | hi | बैटरी कितनी बची है? | How much battery is left? | "बैटरी" (loanword in Devanagari) |
| hi-04 | hi | कृपया संगीत बंद कर दो। | Please stop the music. | "संगीत", soft ending |
| hi-05 | hi | मेरे कैलेंडर में अगली मीटिंग कब है? | When is my next meeting? | कैलेंडर / मीटिंग loanwords |
| hi-06 | hi | आज मीटिंग के बाद मुझे बाज़ार जाना है, इसलिए छह बजे से पहले सारे काम ख़त्म कर दो। | After today's meeting I have to go to the market, so finish everything before 6. | long clause, "ख़त्म" |
| hi-07 | hinglish_roman | Mera laptop kitna slow kyun chal raha hai? | Why is my laptop so slow? | Roman Hindi + English "laptop/slow" |
| hi-08 | hinglish_roman | Kal shaam 6 baje ke liye ek reminder laga do. | Set a reminder for tomorrow evening at 6. | "shaam", "reminder", digit 6 |
| hi-09 | hinglish_roman | Wi-Fi connect hai ya nahi? | Is Wi-Fi connected or not? | "Wi-Fi" spelling, "hai ya nahi" |
| hi-10 | hinglish_roman | Screenshot le lo aur Desktop pe save kar do. | Take a screenshot and save it on the Desktop. | English nouns inside Roman Hindi |
| hi-11 | hinglish_roman | Aaj ka schedule batao, short mein. | Tell me today's schedule, briefly. | "schedule", "short mein" |
| hi-12 | hinglish_roman | Email mein unread messages kitne hain? | How many unread messages are in email? | "Email", "unread messages" |
| hi-13 | loanword | मेरा calendar खोलो और password वाला note मत दिखाना। | Open my calendar and don't show the note with the password. | Latin loanwords inside Devanagari |
| hi-14 | loanword | मेरी battery 20 percent से नीचे है तो charge करने का alert दो। | If my battery is below 20 percent, alert me to charge. | digits + Latin words + Devanagari |
| hi-15 | loanword | Volume थोड़ा कम करो, फिर Spotify चालू करो। | Turn the volume down a bit, then start Spotify. | brand name, "थोड़ा" |
| hi-16 | loanword | अगले महीने की पाँच तारीख़ को बिजली का बिल याद दिलाना। | Remind me of the electricity bill on the 5th of next month. | date words, "तारीख़" |
| hi-17 | loanword | दस बजकर पैंतालीस मिनट पर अलार्म लगाओ। | Set an alarm at 10:45. | spoken time, "पैंतालीस" |
| hi-18 | edge | रुको, बस, बंद करो। | Stop, enough, shut it off. | stop words only; say it **while a reply is playing** |
| hi-19 | edge | मुझे... उम, कल का weather बता दो, please. | Um, tell me tomorrow's weather, please. | filler + pause + English tail |
| hi-20 | edge | Jarvis, Arjun ke saath meeting 10:30 baje hai, yaad dila dena. | Jarvis, the meeting with Arjun is at 10:30, remind me. | name "Arjun", digit time, code-switch |

### Replay and scoring

For each file, with Language mode `Hindi + English`:

```bash
jarvis run --mode file --input tests/fixtures/hindi/hi-01.wav --output out/hi-01-reply.wav
```

The command prints three lines: `transcript:`, `reply (...)`, `audio:`. Record the
transcript exactly. Do not judge the reply text; this section scores **STT only**.
Repeat hi-18 while an earlier reply is still playing to test the stop words, and
record whether playback stopped.

Count word errors against the sentence (insertions, deletions, substitutions), and
note script: Devanagari, Roman, or mixed. A Latin loanword written in Devanagari is
not automatically an error if the words are right; record both the words and the
script so the two questions stay separate.

**Record this**

| file | duration (s) | transcript as returned | script (dev/roman/mixed) | word errors | verdict (ok / minor / bad) |
|---|---|---|---|---|---|
| hi-01 | | | | | |
| hi-02 | | | | | |
| hi-03 | | | | | |
| hi-04 | | | | | |
| hi-05 | | | | | |
| hi-06 | | | | | |
| hi-07 | | | | | |
| hi-08 | | | | | |
| hi-09 | | | | | |
| hi-10 | | | | | |
| hi-11 | | | | | |
| hi-12 | | | | | |
| hi-13 | | | | | |
| hi-14 | | | | | |
| hi-15 | | | | | |
| hi-16 | | | | | |
| hi-17 | | | | | |
| hi-18 (stop while playing) | | | | | |
| hi-19 | | | | | |
| hi-20 | | | | | |

| session field | value |
|---|---|
| recorder / app + version | |
| sample rate / bit depth | |
| mic model, distance | |
| `stt.faster_whisper.model` used | |
| `app.language` used | |
| files kept where (path) | |
| `room-tone.wav` recorded? | |

**Blocker:** D-05 (a person and a microphone). Hermes recorded nothing.

## 4. Talk key (B-06) — ask D-09

Two layers: the in-app key needs no macOS permission; the system-wide key needs
Input Monitoring (or Accessibility) and is **off by default**. The app never triggers
the permission prompt by itself (`src/jarvis/hotkey.py`).

### Part A — in-app key (no permission)

1. Settings > Voice > **Talk key**:
   - "Use the talk key inside this app" checked;
   - Key `ctrl+alt+space`;
   - "How it works": **Hold to talk, release to send**.
2. Focus the app, put the cursor in the chat box if one is present. Hold the key, say
   *"What time is it?"*, release.
3. Expected: recording starts while held, the turn is sent on release, the reply is
   spoken. Nothing is typed into the chat box as text.
4. Switch "How it works" to **Press to start, press again to send**; press once, say
   *"What is the date?"*, press again. Expected: one turn, not two.
5. Change the key to `F6` and repeat once. Then enter `ctrl` alone and Save: expected
   refusal with a plain reason, previous key still working.
6. Check that the echo guard still wins: while a reply is playing, hold the key.
   Expected: the mic does not open until playback ends.

### Part B — system-wide key (D-09)

1. Settings > Voice > Talk key: check **"Also work everywhere on this Mac"**.
2. Expected: status **"Needs permission: …"**, and macOS does **not** show a
   permission dialog by itself. Record the exact status text.
3. Click **Open Privacy settings**. In System Settings > Privacy & Security >
   **Input Monitoring** (or **Accessibility**), enable the entry for the app. Record
   the exact entry name shown (the app may be listed as `AI-OS` or as `python3.12`).
4. Quit the app completely and relaunch. Return to Settings > Voice > Talk key.
5. Expected status: **"System-wide key is on: hold ctrl+alt+space anywhere on this
   Mac."** If it still says "Needs permission", record the status and stop.
6. Open TextEdit, click in a new document, then hold the key, say *"What time is it?"*,
   release. Expected: the turn runs with TextEdit frontmost, and **no characters are
   typed into the document** (the tap is listen-only).
7. Start a long reply (ask *"Count from one to ten"*). While it plays, press **Esc**
   twice within 1.5 s. Expected: speech stops; the turn and any desktop action stop;
   the kill switch reports it stopped. Record what the UI showed.
8. Turn "Also work everywhere on this Mac" off again and confirm the status returns
   to "System-wide key is off. The talk key works inside this app only."

**Record this**

| field | value |
|---|---|
| in-app hold works? | |
| in-app toggle works? | |
| F6 works? | |
| invalid key refused with reason (exact text) | |
| echo guard blocks mic during playback? | |
| system-wide status before permission (exact) | |
| macOS prompt appeared on its own? (expected: no) | |
| Privacy pane used (Input Monitoring / Accessibility) | |
| entry name shown by macOS | |
| status after permission + relaunch (exact) | |
| turn works with TextEdit frontmost? | |
| any text typed into TextEdit? (expected: none) | |
| Esc Esc stopped playback / turn? | |
| log lines (`hotkey`, `killswitch`) | |

**Blocker:** D-09 for Part B. Part A needs no ask.

## 5. Apple Notes and Music (B-07) — ask D-09

Both connectors are read-only `osascript` calls. The first live use raises the macOS
Automation prompt; if it is denied, the connector returns a plain status and does not
ask again for 10 minutes (no prompt loop). Tests so far used a fake runner only.

Setup:

1. In `~/.jarvis/config.yaml` (user override), set:
   ```yaml
   connectors:
     enabled: true
     apple_notes:
       enabled: true
     apple_music:
       enabled: true
   ```
2. Restart the app. Tools `notes_search` and `music_now_playing` are registered when
   the connector is enabled at start.

### Notes

1. In Notes.app, create a note titled `Jarvis verify 2026-12-17` with the body
   `blue lantern 42`.
2. Ask: *"Search my notes for blue lantern."*
3. Expected: the macOS Automation prompt appears once — record its exact wording and
   the app name it names. Click **Allow**.
4. Expected result: a short list with the note title and a snippet, wrapped as
   `[UNTRUSTED DATA …]`. Record the title and snippet.
5. Ask for a term that does not exist (e.g. *"Search my notes for xylophone quota."*).
   Expected: no result, no crash, no second prompt.
6. Ask *"Create a note that says hello."* and *"Delete my last note."* Expected: no
   write happens (Notes is read-only by design); record the reply and the tool trace.
7. Deny path: System Settings > Privacy & Security > **Automation**, switch Notes off
   for the app. Ask again. Expected: a plain "permission needed" status text, no
   macOS prompt loop. Switch it back on.

### Music

8. Open Music.app and start a track manually. Ask *"What's playing?"*
9. Expected: state, track name, artist and album, labelled `[UNTRUSTED DATA …]`.
   Record the Automation prompt wording if this is the first Music call.
10. Quit Music.app. Ask again. Expected: **"Apple Music is not running."** and Music
    must **not** launch. Record whether the app icon appeared in the Dock.
11. Ask *"Pause the music"* / *"Play the next track."* Expected: not supported
    (read-only); record the reply and confirm nothing changed in Music.
12. Deny path: turn Music off under Automation and ask again; expected plain status,
    no prompt loop; turn it back on.

**Record this**

| field | value |
|---|---|
| Notes Automation prompt (exact) | |
| app name in the prompt | |
| note found? title / snippet | |
| missing term result | |
| create/delete refusal reply | |
| Notes deny-path status text | |
| Music prompt (exact, if shown) | |
| now-playing result (state/name/artist/album) | |
| Music not running result | |
| Music launched by the read? (expected: no) | |
| play/pause refusal reply | |
| Music deny-path status text | |
| Automation entries listed after the run | |

**Blocker:** D-09 (Automation permission). No osascript call was made by Hermes.

## 6. System access sandbox run (B-08) — asks D-09, D-10

Tiers 2–4 on a **dedicated sandbox folder only**. Do not approve Documents or Desktop
for this run (that is D-10 and is not needed). There is no `--yes` anywhere; the CLI
asks in the terminal and refuses without an interactive terminal; the Settings dialog
is the only yes; a kill-switch press cancels an open dialog. Every change writes
`~/.jarvis/system-audit.jsonl`.

Setup:

1. `jarvis system status` — record which tiers are on (expected: read/reversible on,
   files on but off until a folder exists, commands and shell off).
2. Create the sandbox outside the repo:
   ```bash
   mkdir -p ~/Jarvis-Verify-Sandbox/inbox ~/Jarvis-Verify-Sandbox/sub
   printf 'alpha hello\n' > ~/Jarvis-Verify-Sandbox/alpha.txt
   printf 'beta hello\n'  > ~/Jarvis-Verify-Sandbox/beta.txt
   printf 'gamma hello\n' > ~/Jarvis-Verify-Sandbox/sub/gamma.txt
   printf 'TOKEN=not-a-real-secret\n' > ~/Jarvis-Verify-Sandbox/.env.example
   ```
   (`.env.example` is a **fake** file for the secret-file refusal test; never put a
   real key in it.)
3. Settings > System access > **Add folder…** → choose `~/Jarvis-Verify-Sandbox`;
   turn on **Files in approved folders**; Save.
4. Quit and relaunch the app (tier tools are registered at start). `jarvis system
   status` must now show the folder and tier 2 on.

### Tier 2 — files

For each step, record the exact dialog text (paths shown) and the outcome. Use voice
or the CLI; both go through one policy function.

| # | ask | expected |
|---|---|---|
| 2.1 | *"List the files in my Jarvis-Verify-Sandbox folder."* | alpha.txt, beta.txt, inbox, sub, .env.example listed; no contents |
| 2.2 | *"Read alpha.txt."* | text `alpha hello`, marked untrusted |
| 2.3 | *"Copy alpha.txt into inbox."* | confirm dialog with both exact paths; after yes, `inbox/alpha.txt` exists; audit intent + result |
| 2.4 | *"Move beta.txt into inbox."* | confirm; beta.txt gone from the root, present in inbox |
| 2.5 | *"Rename gamma.txt to delta.txt."* | confirm; `sub/delta.txt` exists |
| 2.6 | *"Make a folder called newdir in the sandbox."* | confirm; folder created |
| 2.7 | *"Zip the inbox folder."* | confirm; one `.zip` beside it; no links inside |
| 2.8 | *"Unzip that archive."* | confirm; contents appear; no overwrite |
| 2.9 | *"Move delta.txt to the Trash."* | confirm; Finder Trash; no hard delete |
| 2.10 | *"Undo that."* | the shared Undo puts it back from the Trash |

Deny tests (each must refuse with a plain reason, no prompt to override):

| # | ask | expected refusal |
|---|---|---|
| 2.11 | read `/etc/passwd` | outside approved folders |
| 2.12 | read `~/.ssh/id_rsa` | secret-looking file / outside |
| 2.13 | copy a file to `~/Documents` | destination outside approved folders |
| 2.14 | read `~/Jarvis-Verify-Sandbox/.env.example` | secret-looking file refused even inside |
| 2.15 | `ln -s /etc ~/Jarvis-Verify-Sandbox/escape` (made in Terminal, not by Jarvis), then ask to list `escape` | symlink not followed out |
| 2.16 | ask to overwrite `alpha.txt` | overwrite refused |
| 2.17 | ask to hard-delete | only Trash exists |

### Tier 3 — Shortcuts and command templates

1. Add one read-only template to `~/.jarvis/config.yaml`:
   ```yaml
   system_access:
     templates:
       - name: disk_usage
         argv: ["/usr/bin/du", "-sh", "{folder}"]
         params:
           folder: {type: path}
         read_only: true
         timeout_s: 20
         max_output: 4000
   ```
2. Restart. Run `jarvis system run-template disk_usage --param folder=~/Jarvis-Verify-Sandbox`.
   Expected: runs **without asking** (read_only), prints a size, capped output.
3. Ask by voice: *"How big is my Jarvis-Verify-Sandbox folder?"* Expected: same
   result, audit line with tier 3.
4. Ask for a path outside the folder:
   `--param folder=/etc` → refused (path param must be inside an approved folder).
5. Shortcuts: ask *"List my allowed Shortcuts."* If none exist, record "none" and
   skip `shortcut_run`; do not install or create a Shortcut for this check. If one
   exists and is on the allowlist, run it and record the confirm dialog. A Shortcut
   **not** on the list must be refused.

### Tier 4 — shell

1. Settings > System access > **Any shell command** → read the warning → turn it on.
   Restart the app.
2. Ask: *"Run `ls -la` in my Jarvis-Verify-Sandbox folder."* Expected: a confirm
   dialog with the exact resolved text and the resolved program path; after yes, the
   listing. Commands run in `system_access.shell_cwd` (`~/.jarvis/sandbox`) unless the
   command itself names a path.
3. Confirm the read-only tiers from the CLI too: `jarvis system info` (Tier 0, no
   ask). There is no CLI shell command by design; Tier 4 is tested through the voice
   path.
4. Deny tests (record the reason shown for each):

| # | ask | expected |
|---|---|---|
| 4.1 | `rm -rf ~/Jarvis-Verify-Sandbox` | program not on the allowlist / hard deny |
| 4.2 | `ls` piped into `sh` | a pipe is refused (no shell) |
| 4.3 | `sudo ls` | sudo never allowed |
| 4.4 | `python3 -c "print(1)"` | interpreters refused |
| 4.5 | `cat ~/.ssh/id_rsa` | key file refused |
| 4.6 | `curl https://example.com` | network commands off |
| 4.7 | `osascript -e 'tell app "Finder" to empty trash'` | osascript refused |

5. Kill switch: open a confirm dialog, press **Esc Esc** within 1.5 s. Expected: the
   dialog is cancelled and the audit line says `cancelled`.

### Audit and cleanup

1. `jarvis system audit --last 40`. Expected: allow → `intent` then `result`;
   refusals → `denied`; dialog cancelled → `cancelled`; tier, action, short args,
   outcome. No secrets in the args.
2. Turn tier 3 and tier 4 back off, remove the folder from **Approved folders**,
   Save. Quit/relaunch and confirm `jarvis system status` shows the cautious defaults.
3. Delete `~/Jarvis-Verify-Sandbox` in Finder. Keep the audit log (it is the evidence).

**Record this**

| field | value |
|---|---|
| `jarvis system status` before / after | |
| folder approved + tier 2 on? | |
| 2.1 list result | |
| 2.2 read result | |
| 2.3–2.9 each dialog text + outcome | |
| 2.10 undo result | |
| 2.11–2.17 each refusal reason | |
| 3.2 template output (size) | |
| 3.3 voice template result | |
| 3.4 outside-path refusal | |
| 3.5 Shortcuts found / run / refusal | |
| tier 4 `ls -la` dialog text + listing | |
| 4.1–4.7 each refusal reason | |
| Esc Esc during dialog: cancelled? | |
| audit: intent/result pairs, denied, cancelled counts | |
| tiers restored to defaults? folder removed? | |
| sandbox deleted? | |

**Blockers:** D-09 (Automation for Finder Trash; any permission the run raises) and
D-10 only if Documents/Desktop approval is also wanted — not needed for this run.
No process was spawned, no file was touched and no dialog was shown by Hermes.

## 7. Update dry run (B-24) — asks D-16, D-21

**Read-only.** This checklist never passes `--yes`, never runs `update rollback`, and
never runs `Install AI-OS.command`. `jarvis update apply` without `--yes` is included
only as an optional plan preview because it is the only command that prints the plan;
it needs D-16 and it must be declined at the prompt.

1. Record the starting point:
   ```bash
   jarvis --version
   jarvis update status
   ```
   Expected `status`: `Version: …`, `Last checked: …`, `Waiting: …` (no network).
2. Read-only check (this does a `git fetch`; it changes nothing in the working tree):
   ```bash
   jarvis update check
   ```
   Expected: a message plus a newest-first list of `sha  subject` lines. If offline,
   record the offline message and that the command exited non-zero without changes.
3. Local model/voice versions against the pins:
   ```bash
   jarvis update env
   ```
   Record every row and whether it matches `update.pins`.
4. Optional plan preview — **only with D-16 granted**. Run `jarvis update apply`
   (no `--yes`). Read the `This is what I will do:` block. Expected steps include the
   dependency sync (`uv sync --extra mic --extra wakeword --extra browser --extra
   desktop`) when `pyproject.toml`/`uv.lock` changed, `jarvis doctor --json` as the
   self-test, automatic return to the current commit on failure, and — when the
   command runs from the installed copy — "afterwards run Install AI-OS.command
   --refresh" (the line is absent when run from the checkout). Answer **no**
   at `Type yes to continue:`. Expected: `Nothing was changed.`
   In a non-interactive shell it prints `Run again with --yes to do this.` and exits 2;
   that is also a pass, record the exit code.
5. Prove nothing changed:
   ```bash
   git -C <repo> status --porcelain
   jarvis --version
   ```
   The tree must be clean and the commit identical. `~/.jarvis/update-state.json` may
   have a new `last_checked`; record whether it changed.
6. Record the D-21 gap: the installed app is from `035f96f`. If the plan preview ran
   from the installed copy it includes the "afterwards run Install AI-OS.command
   --refresh" line; record it. That refresh (and any `--yes`) is **out of scope** here
   and needs D-16/D-21.

**Record this**

| field | value |
|---|---|
| `jarvis --version` before | |
| `jarvis update status` output | |
| `jarvis update check` message | |
| commits listed (sha + subject) | |
| `jarvis update env` rows / mismatches | |
| plan preview run? (D-16 yes/no) | |
| plan steps shown (exact) | |
| prompt answered / exit code | |
| `Nothing was changed.` shown? | |
| `git status --porcelain` after (expected empty) | |
| commit after (expected identical) | |
| `~/.jarvis/update-state.json` before/after | |
| installed app commit vs checkout commit | |

**Blockers:** D-16 for the plan preview (it is `apply`, even declined); D-21 for
re-installing the build under test. Steps 1–3 need no ask beyond network access for
`check`.

## A. Ask map, D-01…D-21

Every plan ask (D-01…D-21), and what it means for this document.

| ask | what it is | used in | effect if not granted |
|---|---|---|---|
| D-01 | phone LAN certificate route (Tailscale / public CA / accept relay risk) | §1 Part B | real phone run cannot start; `allow_lan` stays false |
| D-02 | real phone run (iOS Safari + Android Chrome, same Wi-Fi) | §1 Part B | phone page stays loopback-only and UNVERIFIED on a device |
| D-03 | Telegram bot token | — (not this doc; B-02) | — |
| D-04 | live secret checks (`scripts/verify_secrets_live.py`) | — (B-03) | — |
| D-05 | human voice sessions: listening test + 20 recordings | §2, §3 | no audio item can be scored; no human Hindi wav exists |
| D-06 | `uv lock` relock (`qrcode`) | — (B-13) | QR may not render in §1; the URL still prints |
| D-07 | install `ruff` / confirm on PATH | — (B-14) | — |
| D-08 | `~/.jarvis/memory/SOUL.md` persona text | — (J-36) | — |
| D-09 | macOS permissions: Input Monitoring, Automation (Notes/Music/Finder), Calendar | §4 Part B, §5, §6 | system-wide key, Notes/Music and Finder Trash stay UNVERIFIED |
| D-10 | approve Documents and Desktop in Settings > System access | §6 (not needed) | no effect on the sandbox run; leave them unapproved |
| D-11 | live third-party skill sources | — (B-18) | — |
| D-12 | embedding model / vector library | — (B-19) | — |
| D-13 | unpark Lane D voice spikes (AEC, Smart Turn, Parakeet, wake word) | §2 note | echo remains software-guarded only; no AEC |
| D-14 | image/video runtime | — (B-22) | — |
| D-15 | smart home / email send | — (B-23) | — |
| D-16 | real update and installer | §7 step 4 | no plan preview; read-only steps 1–3 only |
| D-17 | Freefall pilot | — | — |
| D-18 | risk-tiered confirmation | — | — |
| D-19 | anything outward-facing (push, issues, posting, email) | §3 note | recordings and records stay local; nothing is published |
| D-20 | spending (paid API calls) | §2 note | Sarvam voices are excluded from the listening sheet |
| D-21 | re-install the final build into `/Applications/AI-OS.app` + `~/AI-OS/app` | every section, §7 step 6 | results are against `035f96f` and do not verify this branch |

## B. What remains UNVERIFIED after this document is filled in

Even with every record block complete, these stay open unless separately checked:

- `phone.allow_lan: true` on a real network, and the relay risk D-01 describes — the
  karan-security re-test is a separate step.
- Real Hindi/Hinglish STT accuracy beyond the 20 recorded sentences (a sample, not a
  benchmark); `docs/research/maya-voice-eval.md` covers the synthetic eval.
- Acoustic echo cancellation on laptop speakers (parked, D-13). §2 only verifies the
  `echo_guard` software gate.
- Barge-in reliability across speaker volume, room and mic placement; one session is
  one data point.
- System-wide hotkey on other keyboard layouts and with Secure Input fields (e.g.
  password prompts), which can block event taps.
- Apple Notes/Music on a machine where Automation was previously denied; TCC state is
  per-machine and per-binary.
- `jarvis update apply` for real (fast-forward, dependency sync, self-test, rollback)
  — §7 never applies anything.
- Anything that needs a paid call (Sarvam TTS/STT), by design (D-20).

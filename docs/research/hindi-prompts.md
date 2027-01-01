# Hindi + English recording prompts (P2-03, 2026-12-17)

**Purpose.** The voice eval (`scripts/voice_eval_hindi.py`) scores synthetic macOS `say`
speech and text-level proxies. Synthetic speech has no accent, hesitation or room noise,
so Hindi/Hinglish accuracy on a human voice stays UNVERIFIED. This is the list Dipesh
reads once, so P2-04 can score real wavs from `tests/fixtures/hindi/` against references.

**Who records.** Dipesh only. Do not record another person without their written consent
in this file, and do not use a public dataset: its licence and consent are not checked.

**Before you start.**
- Quiet room, no fan or music. Mic about 20 cm from the mouth, slightly off to the side.
- One take per prompt, a second take only if you stumble. If you correct yourself
  mid-sentence, stop and keep the whole take; do not edit the audio.
- Read exactly as written, at normal speed and volume. Do not switch on a "demo voice":
  the point is how you really speak Hinglish.
- Voice Memos or QuickTime. 16 kHz mono wav is ideal; m4a is accepted, the eval resamples.
- File names `hi-mixed-01.wav` to `hi-mixed-20.wav`, one file per prompt, in
  `tests/fixtures/hindi/` (created by P2-04). Keep the numbering of the table.
- The app is not involved: no mic capture, no playback, nothing is uploaded.

Record this block (fill it in before the first take):

    Recorded by:
    Date:
    Device and mic:
    Room:
    Takes kept:
    Consent (self, or attached):

## Prompts

| # | Prompt (read exactly as written) | What it exercises |
|---|---|---|
| 1 | मेरा calendar check करो और अगली meeting का time बताओ। | command, English nouns inside Hindi grammar |
| 2 | आज का weather कैसा है, बाहर जाने के लिए ठीक है? | question, two clauses |
| 3 | मुझे कल सुबह 10:30 बजे एक reminder set कर दो। | time and digits inside Hindi grammar |
| 4 | यह file Downloads folder में है, उसे Desktop पर copy कर दो। | paths and English folder names |
| 5 | मेरी train 6:45 पर है, क्या मैं airport के लिए 5 बजे निकल जाऊँ? | time, travel, question |
| 6 | उस email का reply भेज दो, but tone polite रखना। | email, style instruction |
| 7 | Laptop की battery 15 percent है, charger लेकर आना। | device, percentage |
| 8 | मुझे आज Starbucks से एक large cappuccino order करना है। | brand and product name |
| 9 | Project की deadline अगले Friday है, सबको update भेज दो। | work words, weekday |
| 10 | यह code सही है, but performance के लिए एक बार profile कर लो। | coding terms |
| 11 | मेरा phone silent mode पर है, इसलिए missed calls देख लो। | phone settings |
| 12 | Doctor का appointment Tuesday को 4 बजे है, उसे cancel नहीं करना। | negation, weekday, time |
| 13 | GST invoice में total ₹12,500 है, उसमें 18 percent tax शामिल है। | currency, digits (read the amount in Hindi), tax |
| 14 | मुझे Hindi और English दोनों में answer दो, short रखना। | language names, short instruction |
| 15 | Wi-Fi काम नहीं कर रहा, router restart कर दो। | network troubleshooting |
| 16 | आज gym skip करना है, क्योंकि मौसम बहुत खराब है। | reason clause, English verb |
| 17 | नहीं, मैंने Tuesday कहा था, Wednesday नहीं, calendar फिर से check करो। | self-correction, contrast |
| 18 | Meeting में Arjun ने कहा कि budget approve हो गया है। | reported speech, person name |
| 19 | क्या तुम मेरी Hindi pronunciation improve करने में help कर सकते हो? | long question, light verb |
| 20 | System update के बाद app crash हो रहा है, log check करो। | troubleshooting, past marker |

## Why these 20

The set leans towards the failure modes the eval already sees: English content words
inside Hindi grammar, times and currency, a brand and a person name, a correction,
reported speech, a negation, file and path words, and two troubleshooting sentences. It
is not a balanced corpus and must not be reported as one.

Keep the synthetic fixture set `tests/fixtures/voice_eval_hindi.json` as the regression
set. These recordings are a separate human-voice check; do not overwrite or merge the
fixture file from the recordings.

## How the recordings will be scored

- P2-04 adds the fixture hook and skips cleanly while `tests/fixtures/hindi/` is empty.
- The judge uses the same references as the text prompt: best of the acceptable
  spellings, so an English loanword may come back in Latin or Devanagari script.
- Numbers read in Hindi and numbers in digits normalise to the same string through
  `jarvis.text_norm`; do not "fix" a transcript that spells a number out.
- CER and WER measure words, not naturalness. Accent, prosody and the listening sheet
  stay with the device checklist in `docs/VERIFY-ON-DEVICE.md` (B-04 and B-05).

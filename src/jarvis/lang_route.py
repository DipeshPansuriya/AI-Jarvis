"""Per-sentence language and voice routing for Hindi + English speech (Lane V, row 2366).

Why: the English G2P of Kokoro's English voices cannot say Devanagari at all, and
reads romanized Hindi ("Aaj mausam bahut accha hai") with English spelling
rules. Kokoro 0.9.4 ships a Hindi G2P (lang_code ``h``) that also keeps English
words English, so a sentence with Hindi in it is spoken by the Hindi voice and a
purely English sentence stays on the English voice.

Rules per sentence:
  * Devanagari anywhere            -> Hindi voice (English words stay Latin).
  * Latin that is romanized Hindi  -> transliterated to Devanagari (Hindi words
                                      only, from a lexicon) and the Hindi voice.
  * everything else                -> English voice.
Text is then normalised (numbers, dates, money, acronyms) in the sentence's
language. Pure functions, no model and no I/O; the flags live in config
(``tts.kokoro.routing.*``) and are read by the Kokoro stage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .sentence_segmenter import split_sentences
from .text_norm import apply_hindi_overrides, normalize_for_speech
from .voice_models import kokoro_lang_for_voice

__all__ = [
    "MAX_UTTERANCE_CHARS",
    "Route",
    "RouteConfig",
    "detect_script",
    "is_romanized_hindi",
    "plan_utterance",
    "route_sentence",
    "split_runs",
    "transliterate_hindi_words",
]

#: One utterance is cut here: about 25 minutes of speech, and it keeps planning linear.
MAX_UTTERANCE_CHARS = 20000

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")
_LATIN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# roman spellings -> Devanagari. One entry per spelling; slash = spelling variants.
_LEXICON_SRC = """
hai=है hain=हैं ho=हो hoon/hun=हूँ hoga=होगा hogi=होगी honge=होंगे hua=हुआ hui=हुई hue=हुए
hota=होता hoti=होती hote=होते hona=होना tha=था thi=थी
nahi/nahin/nhi=नहीं kya=क्या kyun/kyon=क्यों kaise=कैसे kaisa=कैसा kaisi=कैसी kab=कब
kahan/kaha=कहाँ kaun=कौन kitna=कितना kitni=कितनी kitne=कितने kisne=किसने kisko=किसको
kiska=किसका kyunki=क्योंकि aap=आप aapka=आपका aapki=आपकी aapke=आपके aapko=आपको
aapse=आपसे tum=तुम tumhara=तुम्हारा tumhari=तुम्हारी tumhare=तुम्हारे tumhe/tumhein=तुम्हें
tumse=तुमसे tumne=तुमने mera=मेरा meri=मेरी mere=मेरे mujhe=मुझे mujhko=मुझको mujhse=मुझसे
maine=मैंने mai=मैं hum=हम hamara=हमारा hamari=हमारी hamare=हमारे humein/hume=हमें
humne=हमने woh/wo/vo=वो ye=ये yeh/yah=यह isko=इसको iska=इसका iski=इसकी isse=इससे uska=उसका
uski=उसकी usko=उसको usne=उसने usse=उससे unka=उनका unko=उनको unhe/unhein=उन्हें
unhone=उन्होंने inka=इनका inhe=इन्हें tera=तेरा teri=तेरी tere=तेरे apna=अपना apni=अपनी
apne=अपने khud=ख़ुद ka=का ki=की ke=के ko=को se=से mein=में tak=तक liye=लिए aur=और lekin=लेकिन
magar=मगर toh=तो bhi=भी shayad=शायद abhi=अभी ab=अब phir/fir=फिर kyunke=क्योंकि
kal=कल aaj=आज parso=परसों kabhi=कभी hamesha=हमेशा roz=रोज़ subah=सुबह shaam=शाम raat=रात
dopahar=दोपहर kar=कर karo=करो karna=करना karne=करने karta=करता karti=करती karte=करते
kiya=किया karunga=करूँगा karungi=करूँगी karenge=करेंगे kijiye/kariye=कीजिए karein=करें
jao=जाओ jana/jaana=जाना jata=जाता jaati=जाती jaate=जाते gaya=गया gayi=गई gaye=गए
jaunga=जाऊँगा jayenge=जाएँगे aao=आओ aana=आना aata=आता aati=आती aaya=आया aayi=आई aaye=आए
aaunga=आऊँगा aayega=आएगा dena=देना diya=दिया dijiye=दीजिए dunga=दूँगा lena=लेना liya=लिया
bolo=बोलो bolna=बोलना bola=बोला bataiye=बताइए batao=बताओ batana=बताना bata=बता
bataunga=बताऊँगा dekho=देखो dekhna=देखना dekha=देखा dekhiye=देखिए suno=सुनो sunna=सुनना
suniye=सुनिए chalo=चलो chalna=चलना chalta=चलता chalega=चलेगा ruko=रुको rukna=रुकना
raho=रहो rehna/rahna=रहना rahe=रहे raha/rha=रहा rahi/rhi=रही rahega=रहेगा rahenge=रहेंगे
milna=मिलना milte=मिलते milenge=मिलेंगे mila=मिला chahiye=चाहिए chahta=चाहता
chahti=चाहती chahte=चाहते sakta=सकता sakti=सकती sakte=सकते pata=पता samajh=समझ
samjha=समझा samjhe=समझे samjhao=समझाओ accha/acha/achha=अच्छा achhi/achi/acchi=अच्छी
acche/achhe/ache=अच्छे bura=बुरा theek/thik=ठीक sahi=सही galat=ग़लत bahut/bohot/bhot=बहुत
thoda=थोड़ा thodi=थोड़ी zyada/jyada=ज़्यादा sab=सब sabhi=सभी kuch/kuchh=कुछ koi=कोई
kaafi/kafi=काफ़ी bilkul=बिल्कुल naya=नया nayi=नई purana=पुराना bada=बड़ा badi=बड़ी
chhota=छोटा chhoti=छोटी ghar=घर kaam=काम paisa=पैसा paise=पैसे khana=खाना
paani/pani=पानी chai=चाय dost=दोस्त baat=बात baatein=बातें hafta=हफ़्ता mahina=महीना
saal=साल sawal=सवाल jawab=जवाब madad=मदद namaste=नमस्ते namaskar=नमस्कार
dhanyavaad=धन्यवाद shukriya=शुक्रिया maaf=माफ़ kripya=कृपया swagat=स्वागत mausam=मौसम
garmi=गर्मी sardi=सर्दी barish=बारिश dhoop=धूप bhai=भाई bhaiya=भैया didi=दीदी behen=बहन
maa=माँ papa=पापा beta=बेटा beti=बेटी sirf=सिर्फ़ ek=एक doosra=दूसरा teesra=तीसरा
pehla/pahla=पहला wahan=वहाँ yahan=यहाँ idhar=इधर udhar=उधर upar=ऊपर neeche=नीचे
andar=अंदर bahar=बाहर saath=साथ bina=बिना baad=बाद pehle=पहले zaroor/jarur=ज़रूर
zaruri=ज़रूरी shuru=शुरू khatam=ख़त्म khol=खोल kholo=खोलो chalu=चालू wala=वाला wali=वाली
wale=वाले yaar=यार arre/arey=अरे haan=हाँ ji=जी wah=वाह jaldi=जल्दी dheere/dhire=धीरे
tez=तेज़ pasand=पसंद pyaar=प्यार khushi=ख़ुशी dukh=दुख mushkil=मुश्किल aasan=आसान
sochna=सोचना soch=सोच socho=सोचो likho=लिखो likhna=लिखना padho=पढ़ो padhna=पढ़ना
wapas=वापस lagta=लगता lagti=लगती
"""

_LEXICON_SRC += """
zaroori=ज़रूरी bhejna=भेजना bhejo=भेजो bhejne=भेजने bhej=भेज dekhne=देखने dekhta=देखता chalte=चलते
chali=चली chalao=चलाओ laga=लगा lagao=लगाओ lagana=लगाना lagane=लगाने dikhao=दिखाओ sunao=सुनाओ
padhne=पढ़ने khelna=खेलना kharidna=ख़रीदना kharid=ख़रीद bulao=बुलाओ uthao=उठाओ rakho=रखो
rakhna=रखना rakh=रख hatao=हटाओ badlo=बदलो badal=बदल yaad=याद samay=समय waqt=वक़्त tarah=तरह
tarika=तरीका wajah=वजह zindagi=ज़िंदगी kahani=कहानी kitab=किताब naam=नाम aajkal=आजकल
lagbhag=लगभग agle=अगले agla=अगला pichle=पिछले hafte=हफ़्ते mahine=महीने baje=बजे jaise=जैसे
waise=वैसे isliye=इसलिए balki=बल्कि agar=अगर warna=वरना sach=सच pakka=पक्का chinta=चिंता
dhyan=ध्यान sambhal=संभाल milta=मिलता milti=मिलती milte=मिलते milega=मिलेगा hoge=होगे
kahin=कहीं jahan=जहाँ jaisa=जैसा bhoolna=भूलना
chhodo=छोड़ो chhod=छोड़ aaiye=आइए baithiye=बैठिए baitho=बैठो bolte=बोलते kehna=कहना
kaho=कहो kehte=कहते kaha=कहा suna=सुना pehchano=पहचानो jaanta=जानता jaanti=जानती jaante=जानते
maloom=मालूम thakaan=थकान bhookh=भूख pyaas=प्यास neend=नींद
"""

# Lane W1 (row 2384): QA round 2 found "khaunga" left in Latin letters. Regular verbs are
# generated (stem + ending, the endings are the same for every consonant-final stem);
# verbs whose stem ends in a vowel (kha, pi, so, le, de, ja, aa) change shape, so they are listed.
_STEMS_SRC = """
uth=उठ baith=बैठ likh=लिख padh=पढ़ bol=बोल dekh=देख mil=मिल bhej=भेज rakh=रख chal=चल pahunch=पहुँच
sun=सुन poochh/puch=पूछ samajh=समझ soch=सोच rok=रोक khol=खोल band=बंद seekh=सीख jaan=जान maang=माँग
bech=बेच kharid=ख़रीद bhool=भूल chhod=छोड़ utar=उतर lag=लग shuru=शुरू badal=बदल hat=हट
"""
_ENDINGS = (
    ("unga", "ूँगा"), ("ungi", "ूँगी"), ("enge", "ेंगे"), ("ega", "ेगा"), ("egi", "ेगी"),
    ("oge", "ोगे"), ("ogi", "ोगी"), ("ta", "ता"), ("ti", "ती"), ("te", "ते"), ("na", "ना"),
    ("ne", "ने"), ("o", "ो"), ("iye", "िए"),
)
_VOWEL_VERBS_SRC = """
khaunga=खाऊँगा khaungi=खाऊँगी khayenge=खाएँगे khayega=खाएगा khayegi=खाएगी khaoge=खाओगे khaogi=खाओगी
khao=खाओ khaiye=खाइए khaya=खाया khayi=खाई khata=खाता khati=खाती khate=खाते khane=खाने
piunga/piyunga=पिऊँगा piungi/piyungi=पिऊँगी piyenge=पिएँगे piyega=पिएगा piyegi=पिएगी piyo/pio=पियो
piya=पिया peena/pina=पीना peeta=पीता peeti=पीती peete=पीते peene=पीने
sounga=सोऊँगा soungi=सोऊँगी soyenge=सोएँगे soyega=सोएगा soyegi=सोएगी sona=सोना soya=सोया soyi=सोई
sota=सोता soti=सोती sote=सोते sone=सोने
lunga=लूँगा lungi=लूँगी lenge=लेंगे lega=लेगा legi=लेगी loge=लोगे logi=लोगी leta=लेता leti=लेती
lete=लेते lene=लेने
dungi=दूँगी denge=देंगे dega=देगा degi=देगी doge=दोगे dogi=दोगी deta=देता deti=देती dete=देते dene=देने
jaungi=जाऊँगी jaoge=जाओगे jaogi=जाओगी jayega=जाएगा jayegi=जाएगी jaane=जाने
aaungi=आऊँगी aaoge=आओगे aaogi=आओगी aayegi=आएगी aayenge=आएँगे aane=आने
karoge=करोगे karogi=करोगी karega=करेगा karegi=करेगी karke=करके
banunga=बनूँगा banenge=बनेंगे banega=बनेगा banegi=बनेगी banao=बनाओ banana=बनाना banaya=बनाया
bataungi=बताऊँगी batayenge=बताएँगे batayega=बताएगा bataoge=बताओगे dikhaunga=दिखाऊँगा
dikhayenge=दिखाएँगे dikhaya=दिखाया nashta=नाश्ता khaana=खाना
"""

#: Words that are also common English words. Converted only inside a sentence
#: already judged Hindi, and never counted as evidence that it is Hindi.
_AMBIGUOUS_SRC = """
do=दो me=में to=तो main=मैं par=पर pe=पे hi=ही na=ना lo=लो kam=कम mat=मत bas=बस ya=या
din=दिन sun=सुन le=ले de=दे tab=तब jab=जब dekh=देख
"""


def _parse(src: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for entry in src.split():
        spellings, _, deva = entry.partition("=")
        for spelling in spellings.split("/"):
            table[spelling.lower()] = deva
    return table


def _conjugate(src: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for roman, deva in _parse(src).items():
        for r_end, d_end in _ENDINGS:
            table[roman + r_end] = deva + d_end
    return table


_HINDI = {**_conjugate(_STEMS_SRC), **_parse(_VOWEL_VERBS_SRC), **_parse(_LEXICON_SRC)}  # listed words win
_AMBIGUOUS = _parse(_AMBIGUOUS_SRC)


def detect_script(text: str) -> str:
    """"devanagari" | "latin" | "mixed" | "none" for the letters in `text`."""
    has_d = bool(_DEVANAGARI.search(text or ""))
    has_l = bool(_LATIN.search(text or ""))
    if has_d and has_l:
        return "mixed"
    if has_d:
        return "devanagari"
    return "latin" if has_l else "none"


def _latin_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in _LATIN_WORD.finditer(text)]


def is_romanized_hindi(text: str) -> bool:
    """True when Latin-script `text` is Hindi written in Roman letters.

    Evidence is lexicon hits that are not also common English words: at least two,
    or at least a third of the Latin words.
    """
    if detect_script(text) != "latin":
        return False
    tokens = _latin_tokens(text)
    if not tokens:
        return False
    hits = sum(1 for t in tokens if t in _HINDI)
    return hits >= 2 or (hits >= 1 and hits / len(tokens) >= 0.34)


def transliterate_hindi_words(text: str, in_hindi_sentence: bool = False) -> str:
    """Replace known romanized Hindi words by Devanagari; every other word stays as written."""

    def sub(m: re.Match) -> str:
        key = m.group(0).lower()
        if key in _HINDI:
            return _HINDI[key]
        if in_hindi_sentence and key in _AMBIGUOUS:
            return _AMBIGUOUS[key]
        return m.group(0)

    return _LATIN_WORD.sub(sub, text)


def _char_class(ch: str) -> str:
    """"d" Devanagari letter or matra, "l" other letter, "" neutral (digit, space, punctuation, danda)."""
    if "ऀ" <= ch <= "ॿ":
        return "" if "।" <= ch <= "॰" else "d"
    return "l" if ch.isalpha() else ""


def split_runs(text: str) -> list[tuple[str, str]]:
    """Split into (script, text) runs: "devanagari" runs and "latin" runs.

    Digits, spaces, punctuation and the danda are neutral: they stay with the run
    before them (leading ones join the first run). Nothing is dropped; every run
    holds at least one letter. Run text is stripped of outer spaces.
    """
    runs: list[list[str]] = []  # [class, text]
    lead = ""  # neutral characters before the first letter
    for ch in text or "":
        cls = _char_class(ch)
        if cls and (not runs or runs[-1][0] != cls):
            runs.append([cls, lead])
            lead = ""
        if runs:
            runs[-1][1] += ch
        else:
            lead += ch
    return [("devanagari" if cls == "d" else "latin", chunk.strip()) for cls, chunk in runs]


@dataclass
class RouteConfig:
    english_voice: str = "af_heart"
    #: "" turns Hindi routing off: every sentence goes to the English voice.
    hindi_voice: str = "hf_alpha"
    romanized: bool = True
    normalize: bool = True
    hindi_overrides: dict = field(default_factory=dict)
    #: Lane V2: split a Hindi sentence into script runs; Latin runs (loanwords such as
    #: "password") go to the English voice, Devanagari runs to the Hindi voice.
    run_level: bool = False
    #: How `03/04/2026` is read: auto (English month-first, Hindi day-first) | dmy | mdy.
    date_order: str = "auto"

    @property
    def english_lang_code(self) -> str:
        return kokoro_lang_for_voice(self.english_voice) or "a"

    @property
    def hindi_lang_code(self) -> str:
        return kokoro_lang_for_voice(self.hindi_voice) or "h"


@dataclass
class Route:
    text: str  # what the synthesizer reads
    lang: str  # "hi" | "en"
    voice: str
    lang_code: str
    script: str  # script of the SOURCE sentence
    reason: str  # why: devanagari | romanized-hindi | mixed-script | latin
    joined: bool = False  # run-level: crossfade with the previous route (same sentence)
    multi: bool = False  # run-level: part of a multi-run sentence (never merged by voice)


def route_sentence(sentence: str, cfg: RouteConfig) -> Route | None:
    """Route one sentence. None when it has nothing to say (no letters or digits)."""
    text = (sentence or "").strip()
    if not any(ch.isalnum() for ch in text):
        return None
    script = detect_script(text)
    hindi_on = bool(cfg.hindi_voice)

    if hindi_on and script in ("devanagari", "mixed"):
        spoken = apply_hindi_overrides(text, cfg.hindi_overrides)
        if cfg.romanized and script == "mixed":
            spoken = transliterate_hindi_words(spoken, in_hindi_sentence=False)
        if cfg.normalize:
            spoken = normalize_for_speech(spoken, "hi", cfg.date_order)
        return Route(spoken, "hi", cfg.hindi_voice, cfg.hindi_lang_code, script,
                     "devanagari" if script == "devanagari" else "mixed-script")

    if hindi_on and cfg.romanized and script == "latin" and is_romanized_hindi(text):
        spoken = transliterate_hindi_words(text, in_hindi_sentence=True)
        spoken = apply_hindi_overrides(spoken, cfg.hindi_overrides)
        if cfg.normalize:
            spoken = normalize_for_speech(spoken, "hi", cfg.date_order)
        return Route(spoken, "hi", cfg.hindi_voice, cfg.hindi_lang_code, script, "romanized-hindi")

    spoken = normalize_for_speech(text, "en", cfg.date_order) if cfg.normalize else text
    return Route(spoken, "en", cfg.english_voice, cfg.english_lang_code, script, "latin")


def _split_route(route: Route, cfg: RouteConfig) -> list[Route]:
    """Run-level: one Route per script run of an already routed Hindi sentence."""
    runs = split_runs(route.text) if route.lang == "hi" else []
    if len(runs) < 2:
        return [route]
    out = []
    for i, (script, text) in enumerate(runs):
        hindi = script == "devanagari"
        out.append(Route(
            text, "hi" if hindi else "en",
            cfg.hindi_voice if hindi else cfg.english_voice,
            cfg.hindi_lang_code if hindi else cfg.english_lang_code,
            route.script, route.reason, joined=i > 0, multi=True))
    return out


def plan_utterance(text: str, cfg: RouteConfig, max_chars: int = 220) -> list[Route]:
    """Split into sentences, route each, merge neighbours that share a voice.

    One synthesis call per run of same-voice sentences keeps prosody natural and
    avoids a model call per short sentence. With `cfg.run_level` a Hindi sentence
    that also holds Latin words is split into script runs (never merged).
    """
    plan: list[Route] = []
    texts: list[list[str]] = []  # texts[i] = pieces of plan[i], joined once at the end
    for sentence in split_sentences((text or "")[:MAX_UTTERANCE_CHARS], min_chars=0, max_chars=max_chars):
        route = route_sentence(sentence, cfg)
        if route is None:
            continue
        parts = _split_route(route, cfg) if cfg.run_level else [route]
        if len(parts) == 1 and plan and not plan[-1].multi and plan[-1].voice == route.voice:
            texts[-1].append(route.text)
        else:
            plan.extend(parts)
            texts.extend([p.text] for p in parts)
    for route, pieces in zip(plan, texts):
        if len(pieces) > 1:
            route.text = " ".join(pieces)
    return plan

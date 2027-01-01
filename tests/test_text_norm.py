"""Lane V: number/date/time/money/acronym normalisation for Hindi and English TTS text."""

from jarvis.text_norm import (
    apply_hindi_overrides,
    english_number_words,
    hindi_number_words,
    normalize_for_speech,
)


def test_hindi_number_words_core():
    assert hindi_number_words(0) == "शून्य"
    assert hindi_number_words(7) == "सात"
    assert hindi_number_words(23) == "तेईस"
    assert hindi_number_words(99) == "निन्यानवे"
    assert hindi_number_words(100) == "एक सौ"
    assert hindi_number_words(250) == "दो सौ पचास"
    assert hindi_number_words(2026) == "दो हज़ार छब्बीस"
    assert hindi_number_words(150000) == "एक लाख पचास हज़ार"


def test_hindi_number_words_crore_and_lakh():
    assert hindi_number_words(10000000) == "एक करोड़"
    assert hindi_number_words(2500000) == "पच्चीस लाख"


def test_english_number_words_indian_grouping():
    assert english_number_words(150000) == "one lakh fifty thousand"
    assert english_number_words(25000000) == "two crore fifty lakh"
    assert english_number_words(42) == "forty-two"


def test_hindi_currency_percent_decimal():
    assert normalize_for_speech("कीमत ₹500 है", "hi") == "कीमत पाँच सौ रुपये है"
    assert normalize_for_speech("Rs. 1,50,000 बचे", "hi") == "एक लाख पचास हज़ार रुपये बचे"
    assert normalize_for_speech("छूट 50% है", "hi") == "छूट पचास प्रतिशत है"
    assert normalize_for_speech("तापमान 3.5 डिग्री", "hi") == "तापमान तीन दशमलव पाँच डिग्री"


def test_hindi_dates_and_times():
    assert normalize_for_speech("16/12/2026 को मिलेंगे", "hi") == (
        "सोलह दिसंबर दो हज़ार छब्बीस को मिलेंगे"
    )
    assert normalize_for_speech("16 December 2026 को", "hi") == (
        "सोलह दिसंबर दो हज़ार छब्बीस को"
    )
    assert normalize_for_speech("मीटिंग 10:30 पर", "hi") == "मीटिंग दस बजकर तीस मिनट पर"
    assert normalize_for_speech("मीटिंग 9:00 पर", "hi") == "मीटिंग नौ बजे पर"


def test_hindi_acronym_to_devanagari_letters():
    assert normalize_for_speech("UPI से भुगतान", "hi") == "यू पी आई से भुगतान"
    assert normalize_for_speech("AI और ML", "hi") == "ए आई और एम एल"


def test_english_acronym_spelled_but_words_kept():
    assert normalize_for_speech("Use the API and UPI", "en") == "Use the A P I and U P I"
    assert normalize_for_speech("NASA and OK are words", "en") == "NASA and OK are words"
    assert normalize_for_speech("L L M stays", "en") == "L L M stays"


def test_english_money_percent_time_date():
    assert normalize_for_speech("It costs ₹1,50,000", "en") == (
        "It costs one lakh fifty thousand rupees"
    )
    assert normalize_for_speech("Rs. 500 only", "en") == "five hundred rupees only"
    assert normalize_for_speech("A 50% discount", "en") == "A fifty percent discount"
    assert normalize_for_speech("at 10:30", "en") == "at ten thirty"
    assert normalize_for_speech("at 14:05", "en") == "at fourteen oh five"
    assert normalize_for_speech("on 16/12/2026", "en") == (
        "on sixteenth of December, twenty twenty-six"
    )


def test_long_digit_strings_read_digit_by_digit():
    assert normalize_for_speech("call 9876543210", "en").endswith(
        "nine eight seven six five four three two one zero"
    )
    assert normalize_for_speech("कॉल 9876543210", "hi").endswith(
        "नौ आठ सात छह पाँच चार तीन दो एक शून्य"
    )


def test_plain_text_is_untouched_and_empty_safe():
    assert normalize_for_speech("", "en") == ""
    assert normalize_for_speech("Hello there, friend.", "en") == "Hello there, friend."
    assert normalize_for_speech("नमस्ते दोस्त।", "hi") == "नमस्ते दोस्त।"


def test_hindi_overrides_respect_devanagari_word_boundaries():
    table = {"दीपक": "दीपक्", "Jarvis": "जार्विस"}
    assert apply_hindi_overrides("दीपक आया", table) == "दीपक् आया"
    # Not a whole word: a following matra/letter keeps the override out.
    assert apply_hindi_overrides("दीपकों का", table) == "दीपकों का"
    assert apply_hindi_overrides("hello Jarvis!", table) == "hello जार्विस!"
    assert apply_hindi_overrides("Jarvisx", table) == "Jarvisx"
    assert apply_hindi_overrides("text", {}) == "text"


def test_codes_are_read_digit_by_digit():
    assert normalize_for_speech("Your OTP is 482910", "en") == (
        "Your O T P is four eight two nine one zero"
    )
    assert normalize_for_speech("OTP 4829 बताइए", "hi") == "ओ टी पी चार आठ दो नौ बताइए"
    assert normalize_for_speech("PIN: 1234", "en") == "PIN: one two three four"
    # Not a code: stays a number.
    assert normalize_for_speech("We sold 1500 units", "en") == "We sold 1500 units"


# ---- Lane W1 (row 2384): QA round 2 fixes ----


def test_hindi_time_followed_by_baje_is_not_doubled():
    assert normalize_for_speech("शाम 5:30 बजे मिलते हैं", "hi") == "शाम पाँच बजकर तीस मिनट मिलते हैं"
    assert normalize_for_speech("मीटिंग 9:00 बजे है", "hi") == "मीटिंग नौ बजे है"
    # the bare form keeps its own "बजे"
    assert normalize_for_speech("मीटिंग 9:00 पर", "hi") == "मीटिंग नौ बजे पर"
    # a word that only starts with the same letters is not eaten
    assert normalize_for_speech("5:30 बजेंगे", "hi") == "पाँच बजकर तीस मिनट बजेंगे"


def test_english_ambiguous_date_is_month_first_by_default():
    assert normalize_for_speech("on 03/04/2026", "en") == "on March fourth, twenty twenty-six"


def test_date_order_config_and_unambiguous_parts():
    assert normalize_for_speech("on 03/04/2026", "en", date_order="dmy") == (
        "on third of April, twenty twenty-six"
    )
    assert normalize_for_speech("on 03/04/2026", "en", date_order="mdy") == "on March fourth, twenty twenty-six"
    # a part above 12 decides, whatever the order says
    assert normalize_for_speech("on 16/12/2026", "en", date_order="mdy") == (
        "on sixteenth of December, twenty twenty-six"
    )
    assert normalize_for_speech("on 12/16/2026", "en", date_order="dmy") == "on December sixteenth, twenty twenty-six"
    # Hindi stays day-first unless config says otherwise
    assert normalize_for_speech("03/04/2026 को", "hi") == "तीन अप्रैल दो हज़ार छब्बीस को"
    assert normalize_for_speech("03/04/2026 को", "hi", date_order="mdy") == "चार मार्च दो हज़ार छब्बीस को"
    # nonsense order falls back to auto
    assert normalize_for_speech("on 03/04/2026", "en", date_order="zzz") == "on March fourth, twenty twenty-six"


def test_invalid_date_parts_stay_as_written():
    assert normalize_for_speech("code 31/31/2026", "en") == "code 31/31/2026"

"""Row 2399 (lane K3) item 4: natural-language schedules (English, Hinglish, a little Devanagari)."""

from pathlib import Path

import pytest

from jarvis import schedule_parse
from jarvis.schedule_parse import describe_schedule, parse_when
from jarvis.scheduler import parse_schedule

GOOD = [
    # text, canonical, a phrase the echo must contain
    ("every weekday at 9", "0 9 * * 1-5", "Every weekday at 9:00 AM"),
    ("Every Weekday at 9am", "0 9 * * 1-5", "Every weekday at 9:00 AM"),
    ("weekdays at 9:30am", "30 9 * * 1-5", "9:30 AM"),
    ("daily 07:30", "daily 07:30", "Every day at 7:30 AM"),
    ("every day at 6pm", "daily 18:00", "Every day at 6:00 PM"),
    ("everyday at 21:15", "daily 21:15", "9:15 PM"),
    ("every 2 hours", "every 2 hours", "Every 2 hours"),
    ("every hour", "every 1 hour", "Every hour"),
    ("hourly", "every 1 hour", "Every hour"),
    ("every 30 minutes", "every 30 minutes", "Every 30 minutes"),
    ("every half hour", "every 30 minutes", "Every 30 minutes"),
    ("on the 1st of every month", "0 9 1 * *", "On the 1st of every month at 9:00 AM"),
    ("monthly on the 15th at noon", "0 12 15 * *", "On the 15th of every month at 12:00 PM"),
    ("the 3rd of every month at 8", "0 8 3 * *", "On the 3rd of every month at 8:00 AM"),
    ("every monday at 8:30", "30 8 * * 1", "Every Monday at 8:30 AM"),
    ("every mon, wed and fri at 7am", "0 7 * * 1,3,5", "Every Monday, Wednesday and Friday at 7:00 AM"),
    ("every monday to friday at 7", "0 7 * * 1-5", "Every weekday"),
    ("every weekend at 10", "0 10 * * 0,6", "Every weekend at 10:00 AM"),
    ("every morning", "daily 08:00", "Every day at 8:00 AM"),
    ("every evening", "daily 18:00", "Every day at 6:00 PM"),
    ("every night at 10", "daily 22:00", "10:00 PM"),
    ("every day at midnight", "daily 00:00", "12:00 AM"),
    ("every 2 weeks", "every 14 days", "Every 14 days"),
    ("every 3 days", "every 3 days", "Every 3 days"),
    ("*/15 * * * *", "*/15 * * * *", "Every 15 minutes"),
    ("0 7 * * 1-5", "0 7 * * 1-5", "Every weekday at 7:00 AM"),
    ("@hourly", "@hourly", "Every hour"),
    ("on startup", "on startup", "starts"),
    # Hinglish and Devanagari
    ("roz subah 8 baje", "daily 08:00", "Every day at 8:00 AM"),
    ("roz shaam 6 baje", "daily 18:00", "6:00 PM"),
    ("rozana raat 9 baje", "daily 21:00", "9:00 PM"),
    ("har din subah 7 baje", "daily 07:00", "7:00 AM"),
    ("har somvar", "0 9 * * 1", "Every Monday at 9:00 AM"),
    ("har somvar shaam 6 baje", "0 18 * * 1", "Every Monday at 6:00 PM"),
    ("har shukravar subah 10 baje", "0 10 * * 5", "Every Friday"),
    ("har 2 ghante", "every 2 hours", "Every 2 hours"),
    ("har ghante", "every 1 hour", "Every hour"),
    ("har 15 minute", "every 15 minutes", "Every 15 minutes"),
    ("har mahine ki 1 tarikh", "0 9 1 * *", "On the 1st of every month"),
    ("रोज़ सुबह 8 बजे", "daily 08:00", "Every day at 8:00 AM"),
    ("हर सोमवार", "0 9 * * 1", "Every Monday"),
]

BAD = [
    "", "   ", "sometime", "every", "banana", "every banana", "every 0 minutes", "every 10 seconds",
    "every day at 25:00", "daily 25:00", "every day at 9:75", "tomorrow at 9", "in 5 minutes", "next monday at 9",
    "on 5 march", "every year", "yearly", "every week", "weekly", "every monday on the 1st",
    "every 2 days at 9", "last day of every month", "on the 32nd of every month", "every day at 9 and 17",
    "every 500000 hours", "x" * 500, "\x00\x01 every day", "every blursday",
]


@pytest.mark.parametrize("text,canonical,echo", GOOD)
def test_understands(text, canonical, echo):
    result = parse_when(text)
    assert result.ok, (text, result.error)
    assert result.schedule == canonical
    assert echo in result.echo, result.echo
    parse_schedule(result.schedule)  # the scheduler accepts exactly what we hand back


@pytest.mark.parametrize("text", BAD)
def test_refuses_ambiguous_or_invalid(text):
    result = parse_when(text)
    assert not result.ok and result.schedule == "" and result.error, (text, result)
    assert len(result.error) < 300


def test_errors_teach_a_working_example():
    assert "every weekday at 9" in parse_when("banana").error
    assert "day" in parse_when("every week").error.lower()
    assert "reminder" in parse_when("tomorrow at 9").error.lower()


def test_assumptions_are_stated_not_hidden():
    result = parse_when("on the 1st of every month")
    assert any("9:00 AM" in note for note in result.assumptions)
    result = parse_when("har somvar")
    assert result.assumptions
    assert parse_when("every day at 6pm").assumptions == ()


def test_day_30_and_31_warn_about_short_months():
    result = parse_when("on the 31st of every month at 8")
    assert result.ok and any("31" in note and "skipped" in note for note in result.assumptions)


def test_hinglish_echo_has_hindi_and_english():
    result = parse_when("roz subah 8 baje", lang="hi_en")
    assert "हर दिन" in result.echo and "(Every day at 8:00 AM)" in result.echo
    result = parse_when("har somvar", lang="hi_en")
    assert "सोमवार" in result.echo


def test_echo_names_the_time_zone():
    assert describe_schedule("daily 07:30", tz="local").endswith("(your local time)")
    assert describe_schedule("daily 07:30", tz="Asia/Kolkata").endswith("(Asia/Kolkata)")
    assert describe_schedule("daily 07:30", tz="").endswith("(UTC)")


def test_describe_unknown_cron_falls_back_plainly():
    text = describe_schedule("5 4 2 6 *")
    assert "cron" in text.lower() and "5 4 2 6 *" in text


def test_describe_interval_units():
    assert describe_schedule("every 90 seconds") == "Every 90 seconds"
    assert describe_schedule("every 1 day") == "Every day"
    assert describe_schedule("every 120 minutes") == "Every 2 hours"


def test_module_has_no_network_or_model_calls():
    source = Path(schedule_parse.__file__).read_text(encoding="utf-8")
    for word in ("requests", "urllib", "socket", "subprocess", "httpx"):
        assert word not in source

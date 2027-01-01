"""Round-2 review F1 (ReDoS in _strip_html) and F3 (non-UTF-8 DOCTYPE bypass)."""

import time

import pytest

from jarvis.connectors.common import ConnectorError
from jarvis.connectors.news import _strip_html, parse_feed

RSS = "<?xml version='1.0'?><rss><channel><item><title>{t}</title><description>{d}</description></item></channel></rss>"


def test_strip_html_hostile_open_brackets_is_fast():
    start = time.monotonic()
    out = _strip_html("<" * 200000)
    assert time.monotonic() - start < 1.0
    assert len(out) <= 200


@pytest.mark.parametrize("payload", ["<a" * 100000, "<" * 100000 + ">", "&lt;" * 50000, "<!--" * 50000, "<a " * 80000 + ">"])
def test_strip_html_other_hostile_shapes_fast(payload):
    start = time.monotonic()
    _strip_html(payload)
    assert time.monotonic() - start < 1.0


def test_strip_html_still_strips_tags_and_unescapes():
    assert _strip_html("<p>Hello <b>big</b> &amp; world</p>") == "Hello big & world"
    assert _strip_html("&lt;script&gt;x&lt;/script&gt;hi") == "xhi"


def test_parse_feed_with_hostile_title_is_fast():
    body = RSS.format(t="&lt;" * 100000, d="&lt;" * 100000).encode()
    start = time.monotonic()
    parse_feed(body)
    assert time.monotonic() - start < 2.0


BOMB = '<?xml version="1.0" encoding="{enc}"?><!DOCTYPE l [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;">]><rss><channel><item><title>&b;</title></item></channel></rss>'


@pytest.mark.parametrize("enc", ["utf-16", "utf-16-le", "utf-16-be", "utf-32"])
def test_non_utf8_doctype_is_refused(enc):
    body = BOMB.format(enc=enc).encode(enc)
    with pytest.raises(ConnectorError):
        parse_feed(body)


def test_utf16_without_doctype_also_refused():
    body = (RSS.format(t="hi", d="x")).encode("utf-16")
    with pytest.raises(ConnectorError, match="UTF-8"):
        parse_feed(body)


def test_declared_foreign_encoding_in_ascii_body_refused():
    body = b'<?xml version="1.0" encoding="utf-16"?><rss><channel><item><title>a</title></item></channel></rss>'
    with pytest.raises(ConnectorError):
        parse_feed(body)


def test_utf8_with_bom_and_unicode_title_ok():
    body = b"\xef\xbb\xbf" + (RSS.format(t="Café news", d="x")).encode("utf-8")
    assert parse_feed(body)[0]["title"] == "Café news"


def test_utf8_doctype_still_refused():
    with pytest.raises(ConnectorError):
        parse_feed(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><rss/>')

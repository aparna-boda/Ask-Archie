"""Offline tests for turning a documentation page into text."""

from ingestion.fetcher import extract_html_content

TEXT = "Raise max.poll.interval.ms when a batch takes longer than five minutes. " * 5


def extract(body):
    return extract_html_content(f"<html><title>Docs</title><body>{body}</body></html>", "u")[0]


def test_nested_menus_are_removed_without_crashing():
    text = extract(
        '<div class="sidebar"><ul class="menu"><li class="nav item">Home</li></ul></div>'
        '<nav><header class="navbar">Top</header></nav>'
        f"<main>{TEXT}</main>"
    )
    assert "max.poll.interval.ms" in text
    assert "Home" not in text and "Top" not in text


def test_main_text_survives_a_block_named_after_its_sidebar():
    text = extract(
        '<div class="left-menu">Links</div>'
        f'<div class="content-with-sidebar" id="content">{TEXT}</div>'
    )
    assert "max.poll.interval.ms" in text and "Links" not in text


def test_words_that_only_contain_a_keyword_are_kept():
    text = extract(
        f"<main>{TEXT}"
        '<div class="downloads">Download section</div>'
        '<div id="unavailable-replicas">Replica section</div>'
        '<h2 id="cookies">Cookie heading</h2></main>'
    )
    assert "Download section" in text
    assert "Replica section" in text
    assert "Cookie heading" in text

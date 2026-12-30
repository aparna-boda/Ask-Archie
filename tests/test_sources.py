"""The corpus list is data, so a typo in it would otherwise only show up at ingestion."""

from collections import Counter

import yaml

from retrieval.tools import SOURCES_PATH

SOURCES = yaml.safe_load(SOURCES_PATH.read_text())["sources"]


def test_every_source_is_complete_and_no_page_is_listed_twice():
    for source in SOURCES:
        assert source["tool"] and source["category"] and source["urls"]
        assert source["source_type"] in {"html", "pdf", "markdown"}
    urls = [url for source in SOURCES for url in source["urls"]]
    assert all(url.startswith("https://") for url in urls)
    assert [url for url, count in Counter(urls).items() if count > 1] == []


def test_the_main_tools_list_real_pages_not_just_a_landing_page():
    pages = {source["tool"]: len(source["urls"]) for source in SOURCES}
    for tool in ("Apache Spark", "Apache Kafka", "Apache Airflow", "Apache Iceberg"):
        assert pages[tool] >= 15

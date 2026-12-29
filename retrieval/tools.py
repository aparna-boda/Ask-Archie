"""Work out which indexed tools a question names, so each one can be searched separately.

A question such as "can I undo adding Kafka partitions or expiring Iceberg snapshots?" makes
one search vector, and the results can all come from whichever tool matches it best.
"""

import re
from functools import lru_cache
from pathlib import Path

import yaml

SOURCES_PATH = Path(__file__).resolve().parent.parent / "corpus" / "sources.yaml"
VENDOR_PREFIX = re.compile(r"^(?:Apache|Amazon|AWS|Google)\s+")


@lru_cache(maxsize=1)
def known_tools():
    with open(SOURCES_PATH, "r") as f:
        return tuple(source["tool"] for source in yaml.safe_load(f)["sources"])


def tools_named_in(question, tools=None):
    """Return the tools the question names, in the order they appear.

    "Kafka" matches "Apache Kafka", because people rarely write the vendor's name.
    """
    found = []
    for tool in tools if tools is not None else known_tools():
        short_name = VENDOR_PREFIX.sub("", tool)
        match = re.search(rf"(?<![\w-]){re.escape(short_name)}(?![\w-])", question, re.IGNORECASE)
        if match:
            found.append((match.start(), tool))
    return [tool for _, tool in sorted(found)]

import io
import json
import logging
from collections.abc import Iterator

import pytest

from sentinelml.logging import configure_logging


@pytest.fixture
def stream() -> Iterator[io.StringIO]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield io.StringIO()
    root.handlers = handlers
    root.setLevel(level)


def test_writes_json_with_extra_fields(stream: io.StringIO) -> None:
    configure_logging(stream=stream)

    logging.getLogger("demo").info("scored %s", "t1", extra={"model_version": "1", "level": "x"})

    entry = json.loads(stream.getvalue())
    assert entry["message"] == "scored t1"
    assert entry["logger"] == "demo"
    assert entry["model_version"] == "1"
    assert entry["level"] == "INFO"


def test_includes_exception(stream: io.StringIO) -> None:
    configure_logging(stream=stream)

    try:
        raise ValueError("broken")
    except ValueError:
        logging.getLogger("demo").exception("failed")

    assert "ValueError: broken" in json.loads(stream.getvalue())["exception"]


def test_repeated_setup_respects_level_and_does_not_duplicate(stream: io.StringIO) -> None:
    configure_logging("WARNING", stream)
    configure_logging("WARNING", stream)

    logging.getLogger("demo").info("hidden")
    logging.getLogger("demo").warning("shown")

    assert len(stream.getvalue().splitlines()) == 1

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

VECTORS = Path(__file__).with_name("vectors")


@pytest.fixture(scope="session")
def positions():
    return json.loads((VECTORS / "positions.json").read_text())


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)

import io
import json
from unittest.mock import Mock
from uuid import uuid4

import pytest

from scripts.download_movements import export_cases


def test_export_pages_and_reject_unconsented(tmp_path):
    records = [dict(schema="anomaly.movement/1", consent="agent-improvement-v1",
                    participant=str(uuid4()), id=str(uuid4())) for _ in range(2)]
    client = Mock()
    keys = [f"v1/{r['participant']}/{r['id']}.json" for r in records]
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": key}]} for key in keys]
    client.get_object.side_effect = lambda Bucket, Key: {
        "Body": io.BytesIO(json.dumps(records[keys.index(Key)]).encode())}
    dest = tmp_path / "logs.jsonl"
    assert export_cases(client, dest) == 2
    assert [json.loads(line) for line in dest.read_text().splitlines()] == records
    original = dest.read_bytes()
    records[1].pop("consent")
    with pytest.raises(ValueError, match="consent"):
        export_cases(client, dest)
    assert dest.read_bytes() == original
    assert list(tmp_path.iterdir()) == [dest]

"""Runs where the KServe SDK is installed: the inference image (see README), skipped elsewhere."""

import base64
import json

import pytest


def test_kserve_request_parsing():
    pytest.importorskip("kserve", reason="the KServe SDK is installed only in the inference image")
    from kserve.errors import InvalidInput

    from src.deployment.kserve_model import parse_request

    encoded = base64.b64encode(b"jpeg bytes").decode()
    images, top_k = parse_request({"instances": [{"image": {"b64": encoded}}], "top_k": 5})
    assert images == [b"jpeg bytes"] and top_k == 5
    raw = json.dumps({"instances": [{"image": {"b64": encoded}}]}).encode()
    assert parse_request(raw) == ([b"jpeg bytes"], 3)
    for bad in (
        b"not json",
        {},
        {"instances": []},
        {"instances": [{"image": "x"}]},
        {"instances": [{"image": {"b64": "%%%"}}]},
    ):
        with pytest.raises(InvalidInput):
            parse_request(bad)

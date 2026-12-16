"""Offline safety contracts for bounded options qualification, no API calls."""

import importlib.util
import io
import json
from pathlib import Path
import sys
import urllib.error

import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3, 12) or not (ROOT / ".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+", allow_module_level=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".cache/PFE/src"))
spec = importlib.util.spec_from_file_location("options_download", ROOT / "scripts/pfe/options/download_us_options_pfe.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from pfe.data.qualification import DiscoveryError


class Response(io.BytesIO):
    def __init__(self, payload, status=200, **headers):
        data = json.dumps(payload).encode()
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data)), **headers}


class Opener:
    def __init__(self, payload, status=200, **headers):
        self.payload, self.status, self.headers = payload, status, headers
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        return Response(self.payload, self.status, **self.headers)


def transport(payload=None, status=200, **headers):
    opener = Opener(payload if payload is not None else [], status, **headers)
    return module.transport_class()("test-secret", opener=opener), opener


@pytest.mark.parametrize("limit", [0, 5001, True])
def test_row_limit_is_explicit_and_bounded(limit):
    client, opener = transport()
    with pytest.raises(DiscoveryError, match="row limit"):
        client.get("/options/flow", {"limit": limit}, max_bytes=1000)
    assert not opener.requests


def test_unknown_endpoint_and_parameters_rejected():
    client, _ = transport()
    for endpoint, params in [("/export", {"limit": 1}),
                              ("/options/flow", {"limit": 1, "sql": "anything"})]:
        with pytest.raises(DiscoveryError, match="Unsupported"):
            client.get(endpoint, params, max_bytes=1000)


def test_credentials_never_accepted_in_query_or_returned_payload():
    client, opener = transport([{"api_key": "test-secret", "description": "test-secret", "id": 1}])
    with pytest.raises(DiscoveryError, match="Credentials"):
        client.get("/options/flow", {"underlying": "test-secret", "limit": 1}, max_bytes=1000)
    result = client.get("/options/flow", {"underlying": "AAPL", "limit": 1}, max_bytes=1000)
    assert result.payload == [{"description": "[redacted]", "id": 1}]
    assert "test-secret" not in opener.requests[0].full_url


@pytest.mark.parametrize("payload", [[{"x": "long response"}], {"rows": []}])
def test_oversized_or_wrong_shape_responses_refused(payload):
    client, _ = transport(payload)
    with pytest.raises(DiscoveryError):
        client.get("/options/flow", {"limit": 1}, max_bytes=3 if isinstance(payload, list) else 1000)


@pytest.mark.parametrize("status,headers", [(206, {}), (200, {"Content-Range": "bytes 0-1/9"})])
def test_partial_http_evidence_refused(status, headers):
    client, _ = transport([], status, **headers)
    with pytest.raises(DiscoveryError, match="complete HTTP 200"):
        client.get("/options/flow", {"limit": 1}, max_bytes=1000)


def test_provider_error_body_not_exposed():
    client, _ = transport()

    class Broken:
        def open(self, request, timeout):
            raise urllib.error.HTTPError(request.full_url, 403, "secret body", {}, io.BytesIO(b"test-secret"))

    client._opener = Broken()
    with pytest.raises(DiscoveryError, match="HTTP 403") as caught:
        client.get("/options/flow", {"limit": 1}, max_bytes=1000)
    assert "test-secret" not in str(caught.value) and "secret body" not in str(caught.value)


@pytest.mark.parametrize("status", [200, 201, 202])
def test_export_creation_accepts_complete_success_responses(status):
    client, opener = transport({"job_id": "one-job"}, status)
    assert module.export_metadata(client, "/export", {"dataset": "options"}) == {"job_id": "one-job"}
    assert opener.requests[0].method == "POST"


def test_export_get_still_requires_200_and_safe_job_path():
    client, _ = transport({}, 201)
    with pytest.raises(DiscoveryError):
        module.export_metadata(client, "/export/one-job")
    with pytest.raises(ValueError, match="Unsupported"):
        module.export_metadata(client, "/export/../../anything")


def test_probe_reuses_verified_bytes_without_second_request(tmp_path):
    client, opener = transport([{"id": 1}])
    args = (client, tmp_path, "sample", "/options/flow", {"underlying": "AAPL", "limit": 1})
    module.probe(*args)
    module.probe(*args)
    assert len(opener.requests) == 1
    path = tmp_path / "qualification/sample.json"
    changed = json.loads(path.read_text())
    changed["payload"] = [{"id": 2}]
    module.atomic_json(path, changed)
    with pytest.raises(ValueError, match="checksum"):
        module.probe(*args)

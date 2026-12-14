"""Unit and property tests for cv_edge_sdk.observability."""

from __future__ import annotations

import base64
import io
import json
import threading
from enum import StrEnum

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cv_edge_sdk.observability import (
    CORE_ERROR_META,
    DEFAULT_ERROR_REGISTRY,
    AppError,
    ErrorMeta,
    ErrorRegistry,
    StructuredLogger,
    get_logger,
    scrub_secrets,
)


class _DummyP2Code(StrEnum):
    CV_MODEL_002 = "CV_MODEL_002"
    CV_LPR_001 = "CV_LPR_001"


def test_core_error_registry_contains_all_core_codes() -> None:
    expected = {
        "CV_INGEST_001",
        "CV_INGEST_002",
        "CV_INGEST_003",
        "CV_INGEST_004",
        "CV_MODEL_001",
        "CV_MODEL_002",
        "CV_MODEL_003",
        "CV_MODEL_004",
        "CV_MODEL_005",
        "CV_TRACK_001",
        "CV_MTMC_001",
        "CV_MTMC_002",
        "CV_MTMC_004",
        "CV_REID_001",
        "CV_API_001",
        "CV_VRAM_001",
        "CV_VRAM_002",
    }
    assert DEFAULT_ERROR_REGISTRY.codes() == expected
    assert set(CORE_ERROR_META.keys()) == expected
    for code in expected:
        assert code in DEFAULT_ERROR_REGISTRY
        assert DEFAULT_ERROR_REGISTRY.get(code) is not None


def test_error_registry_extend_is_immutable_and_supports_strenum() -> None:
    p2_registry = DEFAULT_ERROR_REGISTRY.extend(
        {
            "CV_MODEL_002": ErrorMeta("P0", True, None),
            "CV_LPR_001": ErrorMeta("P2", False, 422),
        }
    )
    assert DEFAULT_ERROR_REGISTRY.require("CV_MODEL_002").retryable is False
    assert "CV_LPR_001" not in DEFAULT_ERROR_REGISTRY
    assert p2_registry.require("CV_MODEL_002").retryable is True
    assert p2_registry.require("CV_LPR_001").http_status == 422

    err = AppError(_DummyP2Code.CV_MODEL_002, "runtime error")
    assert err.code.value == "CV_MODEL_002"
    assert err.code_str == "CV_MODEL_002"
    assert err.meta.retryable is False
    assert err.meta_in(p2_registry).retryable is True
    assert p2_registry.meta_of(err).retryable is True

    with pytest.raises(KeyError):
        DEFAULT_ERROR_REGISTRY.require("CV_LPR_001")

    with pytest.raises(ValueError):
        ErrorRegistry({"BAD_CODE": ErrorMeta("P1", False, None)})


@given(
    user=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122), min_size=2, max_size=8
    ),
    secret=st.text(
        alphabet=st.characters(min_codepoint=65, max_codepoint=122).filter(
            lambda c: c.isalnum() and c not in ":@/ "
        ),
        min_size=6,
        max_size=16,
    ),
)
def test_scrub_secrets_property_redacts_uri_bearer_basic_kgat_and_keys(
    user: str, secret: str
) -> None:
    rtsp_url = f"rtsp://{user}:{secret}@10.0.0.5:554/stream1"
    assert secret not in scrub_secrets(rtsp_url)
    assert "***:***@" in scrub_secrets(rtsp_url)

    bearer = f"Authorization: Bearer {secret}"
    assert secret not in scrub_secrets(bearer)

    b64_basic = base64.b64encode(f"{user}:{secret}".encode()).decode("ascii")
    basic_hdr = f"Basic {b64_basic}"
    assert b64_basic not in scrub_secrets(basic_hdr)
    assert scrub_secrets(basic_hdr) == "Basic [REDACTED]"

    kgat_tok = f"KGAT_{secret}_01"
    assert kgat_tok not in scrub_secrets(f"token is {kgat_tok}")

    nested = {
        "url": rtsp_url,
        "kaggle_key": secret,
        "nested_list": [f"api_key={secret}", RuntimeError(f"password={secret}")],
    }
    scrubbed = scrub_secrets(nested)
    assert scrubbed["kaggle_key"] == "[REDACTED]"
    assert secret not in json.dumps(scrubbed)


def test_scrub_secrets_avoids_false_positive_on_plain_english_basic() -> None:
    msg = "Basic usage instructions for RTSP"
    assert scrub_secrets(msg) == msg
    assert scrub_secrets(b"password=mysecret") == "password=[REDACTED]"


def test_scrub_secrets_extended_patterns_and_non_str_logger_msg() -> None:
    # bytearray scrubbing
    assert scrub_secrets(bytearray(b"token=abc123")) == "token=[REDACTED]"

    # Substring sensitive key matching in dicts
    scrubbed_dict = scrub_secrets(
        {
            "my_api_key_value": "secret-api",
            "db_password_hash": "hashval",
            "safe_field": "ok",
        }
    )
    assert scrubbed_dict == {
        "my_api_key_value": "[REDACTED]",
        "db_password_hash": "[REDACTED]",
        "safe_field": "ok",
    }

    # Quoted KV values, idempotent [REDACTED], and user-only URI
    assert (
        scrub_secrets("password=\"my secret\" token='xyz'")
        == "password=[REDACTED] token=[REDACTED]"
    )
    assert scrub_secrets("password=[REDACTED] Basic [REDACTED]") == (
        "password=[REDACTED] Basic [REDACTED]"
    )
    uri_scrubbed = scrub_secrets("https://mysecret@example.com/path")
    assert "mysecret" not in uri_scrubbed
    assert "***:***@" in uri_scrubbed

    # Basic auth heuristics: short/plain English preserved, padded or user:pass base64 redacted
    assert scrub_secrets("Basic setup guide") == "Basic setup guide"
    assert scrub_secrets("Basic YWI=") == "Basic [REDACTED]"
    user_pass_b64 = base64.b64encode(b"alice:wonder").decode("ascii").rstrip("=")
    assert scrub_secrets(f"Basic {user_pass_b64}") == "Basic [REDACTED]"
    assert scrub_secrets(f"Authorization: Basic {user_pass_b64}") == "Authorization: [REDACTED]"

    # StructuredLogger with non-JSON-native msg object (e.g. RuntimeError)
    buf = io.StringIO()
    logger = StructuredLogger("obs-svc", stream=buf, rate_limit_sec=0.0)
    assert logger.error(RuntimeError("password=secret123"))  # type: ignore[arg-type]
    parsed = json.loads(buf.getvalue().splitlines()[0])
    assert "secret123" not in parsed["msg"]
    assert "password=[REDACTED]" in parsed["msg"]


def test_structured_logger_positional_args_rate_limit_and_threads() -> None:
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    buf = io.StringIO()
    # Positional compatibility with P1 (service, edge_node_id, clock, stream)
    logger = StructuredLogger("ingest-svc", "edge-01", fake_clock, buf, rate_limit_sec=10.0)

    assert logger.warning(
        "rtsp://admin:hunter2@192.168.1.2/h264",
        cam_id="cam01",
        frame_id=1,
        error_code="CV_INGEST_001",
        trace_id="tr-1",
        context={"api_key": "secret123"},
    )
    now[0] = 102.0
    assert not logger.warning(
        "rtsp://admin:hunter2@192.168.1.2/h264",
        cam_id="cam01",
        frame_id=2,
        error_code="CV_INGEST_001",
    )
    now[0] = 105.0
    assert not logger.warning(
        "rtsp://admin:hunter2@192.168.1.2/h264",
        cam_id="cam01",
        frame_id=3,
        error_code="CV_INGEST_001",
    )
    # Different cam_id is NOT suppressed
    assert logger.warning(
        "other cam",
        cam_id="cam02",
        error_code="CV_INGEST_001",
    )
    now[0] = 111.0
    assert logger.warning(
        "recovered attempt",
        cam_id="cam01",
        frame_id=4,
        error_code="CV_INGEST_001",
        latency_ms=12.5,
    )

    lines = [json.loads(line) for line in buf.getvalue().splitlines()]
    assert len(lines) == 3
    assert "hunter2" not in buf.getvalue()
    assert "secret123" not in buf.getvalue()
    assert lines[0]["edge_node_id"] == "edge-01"
    assert lines[0]["trace_id"] == "tr-1"
    assert lines[0]["suppressed_count"] == 0
    assert lines[2]["suppressed_count"] == 2
    assert lines[2]["latency_ms"] == 12.5


def test_structured_logger_multithreaded_valid_json_lines() -> None:
    buf = io.StringIO()
    logger = get_logger("mt-svc", stream=buf, rate_limit_sec=0.0)

    def worker(idx: int) -> None:
        for j in range(25):
            logger.info(f"msg {idx}-{j}", cam_id=f"cam-{idx}", frame_id=j)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    raw_lines = buf.getvalue().splitlines()
    assert len(raw_lines) == 150
    for line in raw_lines:
        parsed = json.loads(line)
        assert parsed["service"] == "mt-svc"

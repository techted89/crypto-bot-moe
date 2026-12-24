from __future__ import annotations

import io
import json
import logging
import sqlite3
import threading
from urllib.request import Request, urlopen

import pytest

import observability
from diagnostics import decision_trace, open_read_only, overfit_report, router_diagnostics
from moe_runtime import FreeMoERouter, ProviderEndpoint
from moe_sidecar import create_server
from storage import RuntimeStore


def _capture_json():
    stream = io.StringIO()
    logger = observability.get_logger("test-redaction")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(observability.JsonFormatter())
    logger.addHandler(handler)
    return logger, stream


def test_json_logs_are_valid_and_redact_secrets():
    logger, stream = _capture_json()
    observability.emit(logger, "provider_error", trace_id="trace", api_key="leaked")
    payload = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert payload["event"] == "provider_error"
    assert payload["data"]["api_key"] == "<redacted>"
    assert "leaked" not in stream.getvalue()


def test_metrics_prometheus_format_and_breaker_backoff():
    metrics = observability.MetricsRegistry()
    metrics.increment("provider_429", 2, {"provider": "x"})
    metrics.observe("fill_slippage_bps", 1.5)
    metrics.set_gauge("equity_usd", 101)
    text = metrics.text()
    assert 'crypto_bot_provider_429{provider="x"} 2' in text
    assert "crypto_bot_fill_slippage_bps_count 1" in text

    clock = [0.0]
    breaker = observability.CircuitBreaker(failure_threshold=2, base_delay_s=1, clock=lambda: clock[0])
    breaker.record_failure()
    assert breaker.allow()
    breaker.record_failure()
    assert not breaker.allow()
    clock[0] = 2.0
    assert breaker.allow()
    assert breaker.health()["state"] == "half_open"


def test_diagnostics_are_read_only_and_audit_ordered(tmp_path):
    db = tmp_path / "audit.sqlite"
    store = RuntimeStore(db)
    store.record_stat_packet("t1", {"schema_version": 2, "symbol": "BTC/USDT", "candle_ts": "2026-01-01T00:00:00Z"})
    store.record_decision("t1", "risk", {"allowed": True})
    store.close()

    conn = open_read_only(db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE SHOULD_NOT_EXIST (x int)")
    conn.close()

    trace = decision_trace(db, "t1")
    assert [row["stage"] for row in trace] == ["stat_packet", "risk"]
    assert trace[1]["allowed"] is True

    router = FreeMoERouter([ProviderEndpoint("x", "")], clock=lambda: 1.0)
    diagnostics = router_diagnostics(router)
    assert diagnostics["mode"] == "read_only"
    assert diagnostics["health"]["providers"]["x"]["requests"] == 0


def test_sidecar_answers_health_and_intent_without_network():
    async def transport(endpoint, stats):
        return {"action": "BUY", "confidence": 0.9, "stop_bps": 30}

    router = FreeMoERouter([ProviderEndpoint("mock", "")], transport=transport, clock=lambda: 1.0)

    server = create_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        health = json.load(urlopen(f"http://{host}:{port}/healthz", timeout=2))
        assert health["status"] == "ok"
        request = Request(
            f"http://{host}:{port}/v1/intent",
            data=json.dumps({"symbol": "BTC/USDT"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        intent = json.load(urlopen(request, timeout=2))
        assert intent["action"] == "BUY"
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_sidecar_owned_http_client_is_loop_affine_and_closed():
    class Response:
        def raise_for_status(self): return None
        def json(self): return {"choices": [{"message": {"content": '{"action":"BUY","confidence":0.9,"stop_bps":30}'}}]}

    class Client:
        def __init__(self): self.posts = 0; self.closes = 0
        async def post(self, url, headers, json): self.posts += 1; return Response()
        async def aclose(self): self.closes += 1

    clients = []
    router = FreeMoERouter(
        [ProviderEndpoint("owned", "https://provider.invalid/v1", "", "model")],
        client_factory=lambda: clients.append(Client()) or clients[-1],
        clock=lambda: 1.0,
    )
    server = create_server(router, port=0, startup=router.__aenter__,
                          cleanup=lambda: router.__aexit__(None, None, None))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        request = Request(f"http://{host}:{port}/v1/intent",
                         data=b'{"symbol":"BTC/USDT"}', headers={"Content-Type": "application/json"},
                         method="POST")
        intent = json.load(urlopen(request, timeout=3))
        assert intent["_provider"] == "owned"
        assert clients[0].posts == 1
    finally:
        server.close()
        thread.join(timeout=2)
    assert clients[0].closes == 1


def test_overfit_report_flags_large_train_to_test_degradation():
    report = overfit_report([
        {"train_net_usd": 1000, "test_net_usd": -500, "parameters": {"score": 0.9}},
        {"train_net_usd": 1100, "test_net_usd": -400, "parameters": {"score": 0.8}},
    ])
    assert report["verdict"] == "overfit_risk"
    assert report["worst_test_minus_train_usd"] == -1_500

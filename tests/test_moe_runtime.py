import unittest

from moe_runtime import FreeMoERouter, ProviderEndpoint


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_owned_http_client_is_reused_and_closed(self):
        import json
        import os
        from unittest.mock import patch

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{
                        "message": {"content": json.dumps({
                            "action": "BUY", "confidence": 0.9, "stop_bps": 30
                        })}
                    }]
                }

        class Client:
            def __init__(self):
                self.posts = 0
                self.closes = 0

            async def post(self, url, headers, json):
                self.posts += 1
                return Response()

            async def aclose(self):
                self.closes += 1

        clients = []

        def factory():
            client = Client()
            clients.append(client)
            return client

        router = FreeMoERouter(
            [ProviderEndpoint("http", "https://provider.invalid/v1", "TEST_MOE_KEY", "model")],
            client_factory=factory,
        )
        with patch.dict(os.environ, {"TEST_MOE_KEY": "not-for-output"}):
            async with router:
                first = await router.decide_intent({"symbol": "BTC/USDT"})
                second = await router.decide_intent({"symbol": "BTC/USDT"})

        self.assertEqual(first["_provider"], "http")
        self.assertEqual(second["_provider"], "http")
        self.assertEqual(len(clients), 1)
        self.assertEqual(clients[0].posts, 2)
        self.assertEqual(clients[0].closes, 1)

    async def test_external_timeout_falls_back_within_total_budget(self):
        import asyncio

        async def transport(endpoint, summary):
            await asyncio.sleep(10)

        router = FreeMoERouter(
            [ProviderEndpoint("slow", "")],
            transport=transport,
            request_timeout_s=0.01,
            total_budget_s=0.02,
        )
        intent = await asyncio.wait_for(
            router.decide_intent({"symbol": "BTC/USDT"}), timeout=0.2
        )

        self.assertEqual(intent["action"], "HOLD")
        self.assertEqual(router.health_state()["providers"]["slow"]["last_error"], "timeout")

    async def test_schema_failure_tracks_backoff_without_secrets(self):
        endpoint = ProviderEndpoint(
            "expert", "https://provider.invalid", "SECRET_TOKEN", "private-model"
        )

        async def transport(endpoint, summary):
            return {"action": "NOT_A_TRADE"}

        router = FreeMoERouter(
            [endpoint], transport=transport, clock=lambda: 100.0, cooldown_s=60
        )
        intent = await router.decide_intent({"symbol": "BTC/USDT"})
        health = router.health_state()

        self.assertEqual(intent["_provider"], "local")
        provider = health["providers"]["expert"]
        self.assertEqual(provider["requests"], 1)
        self.assertEqual(provider["failures"], 1)
        self.assertEqual(provider["reliability"], 0.0)
        self.assertEqual(provider["cooldown_remaining_s"], 60.0)
        self.assertFalse(provider["healthy"])
        self.assertEqual(provider["last_error"], "schema")
        self.assertNotIn("SECRET_TOKEN", str(health))
        self.assertNotIn("private-model", str(health))

    def test_record_outcome_exposes_rolling_accuracy_and_brier_score(self):
        router = FreeMoERouter([ProviderEndpoint("expert", "")])
        router.record_outcome("expert", confidence=0.8, correct=1)
        router.record_outcome("expert", confidence=1.0, correct=0)

        state = router.calibration_state()["expert"]
        self.assertEqual(state["outcomes"], 2)
        self.assertEqual(state["accuracy"], 0.5)
        self.assertAlmostEqual(state["brier_score"], 0.52)
        self.assertGreaterEqual(state["weight"], 0.1)
        self.assertLessEqual(state["weight"], 2.0)
        with self.assertRaises(ValueError):
            router.record_outcome("expert", confidence=0.8, correct=2)

    async def test_rejects_low_confidence_and_expired_intents(self):
        names = ("low", "expired", "valid")
        endpoints = [ProviderEndpoint(name, "", "", name) for name in names]

        async def transport(endpoint, summary):
            if endpoint.name == "low":
                return {"action": "BUY", "confidence": 0.2, "stop_bps": 30}
            if endpoint.name == "expired":
                return {
                    "action": "SELL",
                    "confidence": 0.9,
                    "stop_bps": 30,
                    "expires_at": 1.0,
                }
            return {"action": "HOLD", "confidence": 0.9, "stop_bps": 30, "ttl_s": 20}

        router = FreeMoERouter(endpoints, transport=transport, clock=lambda: 100.0)
        intent = await router.decide_intent({"symbol": "BTC/USDT"})

        self.assertEqual(intent["_provider"], "valid")
        self.assertEqual(intent["action"], "HOLD")
        self.assertEqual(intent["_expires_at"], 120.0)

    async def test_high_volatility_hedged_consensus_includes_hold(self):
        endpoints = [
            ProviderEndpoint(name, "https://provider.invalid", "", name)
            for name in ("buyer", "holder-one", "holder-two")
        ]

        async def transport(endpoint, summary):
            action = "BUY" if endpoint.name == "buyer" else "HOLD"
            return {
                "action": action,
                "confidence": 0.8,
                "stop_bps": 40,
                "reason": "risk vote",
            }

        router = FreeMoERouter(
            endpoints,
            transport=transport,
            parallel_count=3,
            hedge_delay_s=0,
        )
        intent = await router.decide_intent(
            {"symbol": "BTC/USDT", "high_volatility": True}
        )

        self.assertEqual(intent["action"], "HOLD")
        self.assertEqual(intent["_strategy"], "hedged_consensus")
        self.assertCountEqual(
            intent["_contributing_providers"],
            ["buyer", "holder-one", "holder-two"],
        )

    async def test_normal_mode_uses_sequential_fallback(self):
        endpoints = [
            ProviderEndpoint("first", "https://first.invalid", "", "one"),
            ProviderEndpoint("second", "https://second.invalid", "", "two"),
        ]
        calls = []

        async def transport(endpoint, summary):
            calls.append(endpoint.name)
            if endpoint.name == "first":
                raise TimeoutError("slow")
            return {
                "action": "BUY",
                "confidence": 0.8,
                "stop_bps": 40,
                "reason": "EMA trend",
            }

        router = FreeMoERouter(endpoints, transport=transport)
        intent = await router.decide_intent({"symbol": "BTC/USDT", "bid": 99, "ask": 101})

        self.assertEqual(calls, ["first", "second"])
        self.assertEqual(intent["action"], "BUY")
        self.assertEqual(intent["_provider"], "second")


if __name__ == "__main__":
    unittest.main()

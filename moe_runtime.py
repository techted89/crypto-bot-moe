"""Hedged, calibrated provider routing for crypto trade intents."""
from __future__ import annotations

import inspect
import asyncio
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping

import httpx


@dataclass
class ProviderEndpoint:
    name: str
    base_url: str
    api_key_env: str = ""
    model: str = ""
    cooldown_until: float = 0.0


Transport = Callable[[ProviderEndpoint, Mapping[str, Any]], Awaitable[Any]]
LocalFallback = Callable[[Any], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]


class FreeMoERouter:
    def __init__(
        self,
        endpoints: list[ProviderEndpoint],
        *,
        transport: Transport | None = None,
        deterministic_local: LocalFallback | None = None,
        parallel_count: int = 2,
        hedge_delay_s: float = 0.05,
        confidence_floor: float = 0.55,
        intent_ttl_s: float = 60.0,
        cooldown_s: float = 60.0,
        request_timeout_s: float = 2.0,
        total_budget_s: float = 4.0,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        max_concurrency: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.endpoints = endpoints
        self.transport = transport
        self.deterministic_local = deterministic_local
        self.parallel_count = min(3, max(2, int(parallel_count)))
        self.hedge_delay_s = max(0.0, float(hedge_delay_s))
        self.confidence_floor = max(0.0, min(1.0, float(confidence_floor)))
        self.intent_ttl_s = max(0.001, float(intent_ttl_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.request_timeout_s = max(0.001, float(request_timeout_s))
        self.total_budget_s = max(0.001, float(total_budget_s))
        self._client = client
        self._client_factory = client_factory
        self._owns_client = client is None and client_factory is not None
        self._semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self.clock = clock
        self._outcomes = {
            endpoint.name: deque(maxlen=100) for endpoint in self.endpoints
        }
        self._health = {
            endpoint.name: {
                "requests": 0,
                "failures": 0,
                "consecutive_failures": 0,
                "last_error": None,
            }
            for endpoint in self.endpoints
        }

    def _record_success(self, endpoint: ProviderEndpoint) -> None:
        state = self._health[endpoint.name]
        state["requests"] += 1
        state["consecutive_failures"] = 0
        state["last_error"] = None

    def _record_failure(self, endpoint: ProviderEndpoint, error: Exception) -> None:
        state = self._health[endpoint.name]
        state["requests"] += 1
        state["failures"] += 1
        state["consecutive_failures"] += 1
        if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
            kind = "timeout"
        elif getattr(getattr(error, "response", None), "status_code", None) == 429:
            kind = "rate_limit"
        elif isinstance(error, (ValueError, TypeError, KeyError)):
            kind = "schema"
        else:
            kind = "transport"
        state["last_error"] = kind
        endpoint.cooldown_until = self.clock() + self.cooldown_s

    def health_state(self) -> dict[str, Any]:
        now = self.clock()
        providers = {}
        for endpoint in self.endpoints:
            state = self._health[endpoint.name]
            requests = state["requests"]
            cooldown = max(0.0, endpoint.cooldown_until - now)
            providers[endpoint.name] = {
                "healthy": cooldown <= 0,
                "requests": requests,
                "failures": state["failures"],
                "reliability": (requests - state["failures"]) / requests if requests else 1.0,
                "consecutive_failures": state["consecutive_failures"],
                "cooldown_remaining_s": cooldown,
                "last_error": state["last_error"],
            }
        return {
            "status": "ok" if all(item["healthy"] for item in providers.values()) else "degraded",
            "providers": providers,
        }

    def record_outcome(self, provider: str, *, confidence: float, correct: int) -> None:
        if provider not in self._outcomes:
            raise ValueError("unknown provider")
        if correct not in {0, 1} or isinstance(correct, bool):
            raise ValueError("correct must be 0 or 1")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        self._outcomes[provider].append((float(confidence), int(correct)))

    def calibration_state(self) -> dict[str, dict[str, Any]]:
        state = {}
        for provider, outcomes in self._outcomes.items():
            values = list(outcomes)
            if values:
                accuracy = sum(correct for _, correct in values) / len(values)
                brier = sum((confidence - correct) ** 2 for confidence, correct in values) / len(values)
                weight = max(0.1, min(2.0, 0.5 + accuracy * (1.0 - brier)))
            else:
                accuracy = 0.0
                brier = 0.0
                weight = 1.0
            state[provider] = {
                "outcomes": len(values),
                "accuracy": accuracy,
                "brier_score": brier,
                "weight": weight,
            }
        return state

    async def __aenter__(self) -> "FreeMoERouter":
        if self._owns_client and self._client is None:
            if self._client_factory is None:
                raise RuntimeError("router owns no HTTP client factory")
            self._client = self._client_factory()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _call_provider(self, endpoint: ProviderEndpoint, summary: Mapping[str, Any]) -> Any:
        if self.transport is not None:
            return await self.transport(endpoint, summary)
        if self._client is None:
            raise RuntimeError("router entered without an HTTP client")
        payload = {
            "model": endpoint.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": "Return strict JSON only: {\"action\":\"BUY|SELL|HOLD\",\"confidence\":0.0,\"stop_bps\":50,\"reason\":\"short\"}"},
                {"role": "user", "content": json.dumps(summary, separators=(",", ":"))},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if endpoint.api_key_env and (key := os.environ.get(endpoint.api_key_env)):
            headers["Authorization"] = f"Bearer {key}"
        response = await asyncio.wait_for(
            self._client.post(
                endpoint.base_url.rstrip("/") + "/chat/completions",
                headers,
                json=payload,
            ),
            timeout=min(self.request_timeout_s, self.total_budget_s),
        )
        response.raise_for_status()
        body = response.json()
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("provider response has no chat choice") from error
        return json.loads(content)

    async def decide_intent(self, stats: Any, **kwargs: Any) -> dict[str, Any]:
        if self._high_volatility(stats, kwargs):
            intent = await self._hedged_decide(stats)
            if intent is not None:
                return intent
            return await self._local(stats)
        deadline = self.clock() + self.total_budget_s
        for endpoint in self.endpoints:
            remaining = deadline - self.clock()
            if remaining <= 0:
                break
            if endpoint.cooldown_until > self.clock():
                continue
            try:
                response = await asyncio.wait_for(
                    self._call_provider(endpoint, self._summary(stats)),
                    timeout=min(self.request_timeout_s, remaining),
                )
                intent = self._validate_intent(response, endpoint)
                self._record_success(endpoint)
                return intent
            except Exception as error:
                self._record_failure(endpoint, error)
        return await self._local(stats)

    def _validate_intent(self, response: Any, endpoint: ProviderEndpoint) -> dict[str, Any]:
        if not isinstance(response, Mapping):
            raise ValueError("intent must be an object")
        intent = dict(response)
        if intent.get("action") not in {"BUY", "SELL", "HOLD"}:
            raise ValueError("invalid action")
        confidence = intent.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("invalid confidence")
        if not math.isfinite(confidence) or not self.confidence_floor <= confidence <= 1.0:
            raise ValueError("confidence below floor")
        stop_bps = intent.get("stop_bps", 50)
        if isinstance(stop_bps, bool) or not isinstance(stop_bps, (int, float)):
            raise ValueError("invalid stop")
        if not math.isfinite(stop_bps) or not 0 < stop_bps <= 10_000:
            raise ValueError("invalid stop")
        now = self.clock()
        ttl_s = intent.get("ttl_s", self.intent_ttl_s)
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not 0 < ttl_s <= self.intent_ttl_s:
            raise ValueError("invalid ttl")
        expires_at = intent.get("expires_at", now + ttl_s)
        if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)) or expires_at <= now:
            raise ValueError("expired intent")
        intent["confidence"] = float(confidence)
        intent["stop_bps"] = float(stop_bps)
        intent["reason"] = str(intent.get("reason", "provider_intent"))[:256]
        intent["_provider"] = endpoint.name
        intent["_model"] = endpoint.model
        intent["_expires_at"] = min(float(expires_at), now + float(ttl_s))
        return intent

    @staticmethod
    def _high_volatility(stats: Any, params: Mapping[str, Any]) -> bool:
        if params.get("high_volatility") is not None:
            return bool(params["high_volatility"])
        if isinstance(stats, Mapping) and stats.get("high_volatility") is not None:
            return bool(stats["high_volatility"])
        return False

    async def _hedged_decide(self, stats: Any) -> dict[str, Any] | None:
        if self.transport is None:
            return None
        selected = self.endpoints[: self.parallel_count]
        summary = self._summary(stats)

        async def request(position: int, endpoint: ProviderEndpoint) -> dict[str, Any]:
            await asyncio.sleep(position * self.hedge_delay_s)
            timeout = min(self.request_timeout_s, max(0.001, self.total_budget_s - self.clock()))
            response = await asyncio.wait_for(self._call_provider(endpoint, summary), timeout)
            intent = self._validate_intent(response, endpoint)
            return intent

        results = await asyncio.gather(
            *(request(index, ep) for index, ep in enumerate(selected)),
            return_exceptions=True,
        )
        valid = [item for item in results if isinstance(item, dict)]
        if len(valid) < 2:
            return None
        calibration = self.calibration_state()
        weights = {
            endpoint.name: max(
                0.0,
                calibration.get(endpoint.name, {}).get("weight", 1.0)
                * (1.0 if endpoint.cooldown_until <= self.clock() else 0.0),
            )
            for endpoint in self.endpoints
        }
        scores = {
            action: sum(
                float(item.get("confidence", 0.0)) * weights[item["_provider"]]
                for item in valid if item["action"] == action
            )
            for action in ("BUY", "SELL", "HOLD")
        }
        ranked = sorted(scores, key=scores.get, reverse=True)
        if scores[ranked[0]] <= scores[ranked[1]]:
            return None
        action = ranked[0]
        winning = [item for item in valid if item["action"] == action]
        confidence = sum(
            float(item["confidence"]) * weights[item["_provider"]] for item in winning
        ) / sum(weights[item["_provider"]] for item in winning)
        return {
            "action": action,
            "confidence": confidence,
            "stop_bps": int(sum(int(item.get("stop_bps", 50)) for item in winning) / len(winning)),
            "reason": "calibrated_weighted_consensus",
            "_provider": "consensus",
            "_strategy": "hedged_consensus",
            "_contributing_providers": [item["_provider"] for item in valid],
            "_weights": {name: weights[name] for name in sorted(weights)},
            "_expires_at": min(item["_expires_at"] for item in valid),
        }

    async def _local(self, stats: Any) -> dict[str, Any]:
        if self.deterministic_local is not None:
            result = self.deterministic_local(stats)
            if inspect.isawaitable(result):
                result = await result
            result = dict(result)
            result.setdefault("_provider", "local")
            return result
        return {
            "action": "HOLD",
            "confidence": 0.0,
            "stop_bps": 50,
            "reason": "no_remote_intent",
            "_provider": "local",
        }

    @staticmethod
    def _summary(stats: Any) -> dict[str, Any]:
        if isinstance(stats, Mapping):
            return dict(stats)
        return {
            key: value
            for key, value in vars(stats).items()
            if not key.startswith("_")
        }

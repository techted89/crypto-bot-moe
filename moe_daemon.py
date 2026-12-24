"""Long-lived localhost MoE router daemon (for external consumers, not Hermes cold starts)."""
from __future__ import annotations

import argparse
import signal
import sys

import httpx

from moe_runtime import FreeMoERouter, ProviderEndpoint
from moe_sidecar import create_server


def default_endpoints() -> list[ProviderEndpoint]:
    return [
        ProviderEndpoint("nim_lightning", "https://integrate.api.nvidia.com/v1",
                         "NVIDIA_API_KEY", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ProviderEndpoint("openrouter_free_router", "https://openrouter.ai/api/v1",
                         "OPENROUTER_API_KEY", "openrouter/free"),
        ProviderEndpoint("openrouter_glm", "https://openrouter.ai/api/v1",
                         "OPENROUTER_API_KEY", "z-ai/glm-5.3:free"),
        ProviderEndpoint("opencode_flash", "https://opencode.ai/zen/v1",
                         "OPENCODE_API_KEY", "deepseek-v4.1-flash-free"),
    ]


async def serve(args: argparse.Namespace) -> int:
    async def client_factory():
        return httpx.AsyncClient(timeout=args.request_timeout, http2=False)

    router = FreeMoERouter(
        default_endpoints(),
        client_factory=client_factory,
        request_timeout_s=args.request_timeout,
        total_budget_s=args.total_budget,
    )
    async def cleanup() -> None:
        await router.__aexit__(None, None, None)

    server = create_server(
        router, host=args.host, port=args.port,
        startup=router.__aenter__, cleanup=cleanup,
    )
    stop = False

    def handle_stop(_signum, _frame) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)
    print(f"MoE sidecar listening on http://{args.host}:{server.server_port}/healthz", file=sys.stderr)
    try:
        while not stop:
            server.timeout = 1
            server.handle_request()
    finally:
        server.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--request-timeout", type=float, default=2.0)
    parser.add_argument("--total-budget", type=float, default=4.0)
    args = parser.parse_args(argv)
    import asyncio
    return asyncio.run(serve(args))


if __name__ == "__main__":
    raise SystemExit(main())

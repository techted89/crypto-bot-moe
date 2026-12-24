#!/usr/bin/env bash
# Complete local setup for the real-data paper bot.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON_BIN not found. Install Python 3.10+ and ensure it is on PATH." >&2
  exit 1
fi

PYTHON_VERSION="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [ "$PYTHON_VERSION" != "3.10" ] && [ "$PYTHON_VERSION" != "3.11" ] && [ "$PYTHON_VERSION" != "3.12" ] && [ "$PYTHON_VERSION" != "3.13" ] && [ "$PYTHON_VERSION" != "3.14" ]; then
  echo "ERROR: Python $PYTHON_VERSION is not supported. Use Python 3.10+." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import venv, ensurepip' >/dev/null 2>&1; then
  echo "ERROR: Python venv/ensurepip is unavailable." >&2
  echo "Install it with your package manager (e.g. sudo apt install python3-venv) and re-run." >&2
  exit 1
fi

echo "==> Using Python $PYTHON_VERSION"
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p data
chmod +x bot_cli.py bot_tui.py setup.sh 2>/dev/null || true

python - <<'PY'
import ccxt  # noqa: F401
import pydantic  # noqa: F401
import yaml  # noqa: F401
print("==> Dependencies import OK")
PY

if [[ "${1:-}" == "--test" ]]; then
  echo "==> Running test suite"
  python -m pytest -q
fi

cat <<EOF

Setup complete.

Start the TUI with component controls (press x to start/stop the engine):
  python3 bot_cli.py start --exchange kraken --timeframe 1m

Or open the dashboard attached to the ledger and press x:
  python3 bot_cli.py tui --db data/bot_ledger.sqlite

Headless smoke/start:
  python3 bot_cli.py start --no-tui --exchange kraken --timeframe 1m --max-bars 20 --interval 2

Status / controls:
  python3 bot_cli.py status --db data/bot_ledger.sqlite --json
  python3 bot_cli.py topup --db data/bot_ledger.sqlite --amount 1000
  python3 bot_cli.py pause --db data/bot_ledger.sqlite
  python3 bot_cli.py resume --db data/bot_ledger.sqlite
  python3 bot_cli.py stop --db data/bot_ledger.sqlite

Notes:
- Market data is public real exchange data via CCXT. Fills/PnL are simulated paper trades.
- No exchange credentials or live-trading arm are required or used.
- If your region blocks the default exchange, try --exchange binance, bybit, or okx.
EOF

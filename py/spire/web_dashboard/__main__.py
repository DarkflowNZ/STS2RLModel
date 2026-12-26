"""CLI entry point for the SpireNet training web dashboard.

Usage (from STS2RLModel/py):
    python -B -m spire.web_dashboard [--host 127.0.0.1] [--port 8765] [--repo ..] [--open]
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from .server import create_server

DEFAULT_REPO = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Start the SpireNet training web dashboard")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="STS2RLModel repository root")
    ap.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")
    args = ap.parse_args(argv)

    server = create_server(args.repo, host=args.host, port=args.port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"SpireNet Training Dashboard running at {url} (repo: {server.repo})", flush=True)
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

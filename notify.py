"""1-line helper & CLI for long-running Python/Jupyter scripts to notify Sidekick locally."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from typing import Any


def notify_sidekick(
    title: str,
    body: str = "",
    *,
    severity: str = "info",
    source: str = "script",
    channel: str = "",
    url: str = "http://127.0.0.1:8765/api/notifications",
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Send a local alert to Sidekick's POST /api/notifications webhook (pure stdlib)."""
    payload = {
        "source": source,
        "title": title,
        "body": body,
        "channel": channel,
        "severity": severity,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send a local alert to Sidekick's AFK Digest.")
    parser.add_argument("title", help="Alert headline (e.g. 'ResNet Training Done')")
    parser.add_argument("body", nargs="?", default="", help="Optional details or metrics")
    parser.add_argument("--severity", choices=["info", "success", "warning", "error", "critical"], default="info")
    parser.add_argument("--source", default="script")
    parser.add_argument("--url", default="http://127.0.0.1:8765/api/notifications")
    args = parser.parse_args(argv)
    try:
        res = notify_sidekick(args.title, args.body, severity=args.severity, source=args.source, url=args.url)
        print(json.dumps(res, indent=2))
        return 0
    except Exception as exc:
        print(f"Could not reach Sidekick webhook at {args.url}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

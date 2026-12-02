#!/usr/bin/env python3
"""Standalone client for context-gate (no framework required)."""
import json, os, time, urllib.request, urllib.error

GATE = os.environ.get("GATE_URL", "http://127.0.0.1:8101")

def compress(text: str, rate: float = 0.4, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{GATE}/compress", data=json.dumps({"text": text, "rate": rate}).encode(),
        headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as e:
            if e.code == 429:           # another compression in flight: serialized by design
                time.sleep(5)
                continue
            raise
    raise RuntimeError("gate busy")

if __name__ == "__main__":
    import sys
    body = sys.stdin.read()
    r = compress(body)
    print(f"ratio={r['ratio']} ms={r['ms']}", file=sys.stderr)
    sys.stdout.write(r["compressed"])

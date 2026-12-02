"""Daily AI token usage, appended to data/usage-YYYY-MM-DD.jsonl (survives restarts) and summed by
/v1/usage for the admin dashboard and cost tracking."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

DIR = Path(os.environ.get("AI_USAGE_DIR", "data"))
_lock = threading.Lock()


def record(model: str, input_tokens: int, output_tokens: int, audio_seconds: float = 0) -> None:
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {
                "at": datetime.now(UTC).isoformat(),
                "model": model,
                "in": input_tokens,
                "out": output_tokens,
                "audio_s": audio_seconds,
            }
        )
        with _lock, (DIR / f"usage-{date.today().isoformat()}.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass  # usage tracking must never break a request


def summary(days: int) -> list[dict]:
    """Per day: calls, input/output tokens and TTS seconds, per model."""
    out = []
    for i in range(days - 1, -1, -1):
        day = date.today() - timedelta(days=i)
        row = {
            "date": day.isoformat(),
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "audio_seconds": 0.0,
            "models": {},
        }
        path = DIR / f"usage-{day.isoformat()}.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                row["calls"] += 1
                row["input_tokens"] += e.get("in", 0)
                row["output_tokens"] += e.get("out", 0)
                row["audio_seconds"] += e.get("audio_s", 0)
                m = row["models"].setdefault(e.get("model", "?"), {"calls": 0, "input_tokens": 0, "output_tokens": 0})
                m["calls"] += 1
                m["input_tokens"] += e.get("in", 0)
                m["output_tokens"] += e.get("out", 0)
        out.append(row)
    return out

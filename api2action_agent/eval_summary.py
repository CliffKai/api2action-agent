"""Summarize API2Action trajectory.jsonl logs for offline evaluation and regression tracking."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any


def summarize_file(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    model_turns = 0
    tool_calls = 0
    tool_errors = 0
    skipped_calls = 0
    guard_events = Counter()
    verifier_verdicts = Counter()
    error_messages = Counter()
    input_tokens = 0
    output_tokens = 0
    end_reason = "incomplete"
    duration_s = 0.0
    for r in rows:
        ev = r.get("event")
        if ev == "model":
            model_turns += 1
            usage = r.get("usage")
            if isinstance(usage, dict):
                input_tokens += int(usage.get("input_tokens", 0) or 0)
                output_tokens += int(usage.get("output_tokens", 0) or 0)
        elif ev == "tool_result":
            status = r.get("status") or {}
            if status.get("skipped"):
                skipped_calls += 1
            else:
                tool_calls += 1
                if not status.get("ok"):
                    tool_errors += 1
                    err = str(status.get("error") or "unknown")
                    error_messages[err] += 1
        elif ev == "guard":
            guard_events[str(r.get("kind") or "unknown")] += 1
        elif ev == "verifier_result":
            verifier_verdicts[str(r.get("verdict") or "unknown")] += 1
            usage = r.get("usage")
            if isinstance(usage, dict):
                input_tokens += int(usage.get("input_tokens", 0) or 0)
                output_tokens += int(usage.get("output_tokens", 0) or 0)
        elif ev == "end":
            end_reason = str(r.get("reason") or "unknown")
            duration_s = float(r.get("duration_s", 0.0) or 0.0)
        elif ev == "interrupted":
            end_reason = "interrupted"
    return {
        "path": str(path),
        "end_reason": end_reason,
        "model_turns": model_turns,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "skipped_calls": skipped_calls,
        "guard_events": dict(guard_events),
        "verifier_verdicts": dict(verifier_verdicts),
        "error_messages": dict(error_messages),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "duration_s": duration_s,
    }


def aggregate(paths: list[Path]) -> dict[str, Any]:
    runs = [summarize_file(p) for p in paths]
    n = len(runs)
    if n == 0:
        return {"runs": 0}
    reasons = Counter(r["end_reason"] for r in runs)
    guards = Counter()
    verdicts = Counter()
    errors = Counter()
    for r in runs:
        guards.update(r["guard_events"])
        verdicts.update(r["verifier_verdicts"])
        errors.update(r["error_messages"])
    total_calls = sum(r["tool_calls"] for r in runs)
    total_errors = sum(r["tool_errors"] for r in runs)
    return {
        "runs": n,
        "finished_rate": round(reasons["model_finished"] / n, 3),
        "end_reasons": dict(reasons),
        "avg_model_turns": round(sum(r["model_turns"] for r in runs) / n, 2),
        "avg_tool_calls": round(total_calls / n, 2),
        "tool_error_rate": round(total_errors / total_calls, 3) if total_calls else 0.0,
        "top_errors": errors.most_common(5),
        "guard_events": dict(guards),
        "verifier_verdicts": dict(verdicts),
        "avg_duration_s": round(sum(r["duration_s"] for r in runs) / n, 2),
        "total_tokens": sum(r["total_tokens"] for r in runs),
        "avg_tokens": round(sum(r["total_tokens"] for r in runs) / n, 1),
    }


def discover_logs(targets: list[Path]) -> list[Path]:
    found: list[Path] = []
    for t in targets:
        if t.is_file():
            found.append(t)
        elif t.is_dir():
            found.extend(sorted(t.rglob("trajectory.jsonl")))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("trajectories")])
    parser.add_argument("--json", action="store_true", help="Output raw JSON summary.")
    args = parser.parse_args(argv)
    logs = discover_logs(args.paths)
    summary = aggregate(logs)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if summary["runs"] == 0:
        print("No trajectory.jsonl files found.")
        return 0
    print(f"Runs: {summary['runs']} | Finished: {summary['finished_rate']*100:.1f}% | End reasons: {summary['end_reasons']}")
    print(f"Avg turns: {summary['avg_model_turns']} | Avg tool calls: {summary['avg_tool_calls']} | Tool error rate: {summary['tool_error_rate']*100:.1f}%")
    print(f"Avg duration: {summary['avg_duration_s']}s | Total tokens: {summary['total_tokens']} (avg {summary['avg_tokens']})")
    if summary["guard_events"]:
        print(f"Guard triggers: {summary['guard_events']}")
    if summary["verifier_verdicts"]:
        print(f"Verifier verdicts: {summary['verifier_verdicts']}")
    if summary["top_errors"]:
        print("Top errors:", ", ".join(f"{e} ({c})" for e, c in summary["top_errors"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

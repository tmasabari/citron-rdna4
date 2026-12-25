#!/usr/bin/env python3
import csv
import json
import sys
from pathlib import Path

STAGES = [
    "dense_qkv_o",
    "shared_experts",
    "routed_gate_up",
    "routed_down_proj",
    "deltanet_30L",
    "flash_attn_10L",
    "host_submit_barrier",
]

def main() -> int:
    if len(sys.argv) < 2:
        print("usage: summarize_timestamps.py <input.json> [out.csv]", file=sys.stderr)
        return 2
    in_path = Path(sys.argv[1])
    data = json.loads(in_path.read_text(encoding="utf-8"))
    stages = data.get("stages", {})
    total_ms = sum(float(stages.get(k, 0.0)) for k in STAGES)

    rows = []
    for k in STAGES:
        ms = float(stages.get(k, 0.0))
        pct = (ms / total_ms * 100.0) if total_ms > 0 else 0.0
        rows.append((k, round(ms, 4), round(pct, 2)))

    rows.sort(key=lambda r: r[1], reverse=True)
    print(f"Context tokens: {data.get('tokens', 16384)} | Total ms: {total_ms:.3f}")
    for stage, ms, pct in rows:
        print(f"  {stage:22s} {ms:10.3f} ms  ({pct:5.1f}%)")

    if len(sys.argv) >= 3:
        out_csv = Path(sys.argv[2])
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["stage", "ms", "pct"])
            w.writerows(rows)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

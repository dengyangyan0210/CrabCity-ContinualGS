#!/usr/bin/env python3
"""Real-time terminal upload speed & Hugging Face progress monitor (`watch_upload_speed.py`).

Requires zero sudo and zero external packages: reads Linux `/proc/net/dev` TX bytes across
all active physical network interfaces every 1 second and displays:
  - Instantaneous upload speed (`MiB/s` and `Mbps`)
  - 30-second rolling average upload speed (`MiB/s`)
  - Session cumulative uploaded data (`GiB`)
  - Latest scene / file progress line from `hf_upload_progress.log`
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
import time

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "hf_upload_progress.log"


def read_physical_tx_bytes() -> tuple[int, str]:
    total_tx = 0
    best_iface = "-"
    best_tx = -1
    for line in Path("/proc/net/dev").read_text(encoding="utf-8").splitlines()[2:]:
        if ":" not in line:
            continue
        iface, rest = line.split(":", 1)
        iface = iface.strip()
        if iface == "lo" or iface.startswith(("docker", "br-", "veth", "virbr")):
            continue
        cols = rest.split()
        if len(cols) >= 9:
            tx = int(cols[8])
            total_tx += tx
            if tx > best_tx:
                best_tx = tx
                best_iface = iface
    return total_tx, best_iface


def latest_log_status(log_path: Path) -> str:
    if not log_path.is_file():
        return "log not found"
    lines = [
        ln.strip()
        for ln in log_path.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n").splitlines()
        if ln.strip()
    ]
    if not lines:
        return "starting..."
    scene_ln = ""
    for ln in reversed(lines):
        if "[HF-Dataset]" in ln or "[HF-Checkpoints]" in ln:
            scene_ln = ln
            break
    tail = lines[-1]
    if len(tail) > 58:
        tail = tail[:55] + "..."
    if scene_ln and scene_ln != lines[-1]:
        short_sc = scene_ln.split("->")[0].strip()
        return f"{short_sc} | {tail}"
    return tail


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log-file", type=Path, default=DEFAULT_LOG)
    p.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0)")
    args = p.parse_args()

    t_start = time.monotonic()
    tx_start, iface = read_physical_tx_bytes()
    prev_t, prev_tx = t_start, tx_start
    window: deque[tuple[float, int]] = deque(maxlen=30)
    window.append((t_start, tx_start))

    print(f"Monitoring live upload speed on interface `{iface}` (Press Ctrl+C to quit)")
    print(f"Progress log: {args.log_file}")
    print("-" * 110)

    try:
        while True:
            time.sleep(max(0.2, float(args.interval)))
            now_t = time.monotonic()
            now_tx, iface = read_physical_tx_bytes()
            dt = max(now_t - prev_t, 1e-6)
            inst_mib = max(0, now_tx - prev_tx) / dt / (1024 * 1024)

            window.append((now_t, now_tx))
            w_dt = max(window[-1][0] - window[0][0], 1e-6)
            avg_mib = max(0, window[-1][1] - window[0][1]) / w_dt / (1024 * 1024)
            cum_gib = max(0, now_tx - tx_start) / (1024 ** 3)

            status = latest_log_status(args.log_file)
            ts = datetime.now().strftime("%H:%M:%S")
            line = (
                f"\r[{ts}] 实时上传: {inst_mib:6.2f} MiB/s ({inst_mib * 8:6.2f} Mbps) | "
                f"30s均值: {avg_mib:6.2f} MiB/s | 本次观测累计: {cum_gib:6.3f} GiB | {status:<58s}"
            )
            print(line, end="", flush=True)
            prev_t, prev_tx = now_t, now_tx
    except KeyboardInterrupt:
        print("\nStopped monitor.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

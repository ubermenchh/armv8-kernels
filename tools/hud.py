#!/usr/bin/env python3
"""Live Exynos 9611 telemetry HUD: per-core load, MHz, RAM, Watts, and temp."""

import os
import time
from pathlib import Path

def read_int(path: str, default: int = 0) -> int:
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return default

def read_cpu_times() -> list[tuple[int, int]]:
    out = []
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
            parts = [int(x) for x in line.split()[1:]]
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            out.append((sum(parts), idle))
    return out

def read_mem_gib() -> tuple[float, float]:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        info[k] = int(v.strip().split()[0])  # KiB
    total = info["MemTotal"] / (1024 * 1024)
    used = (info["MemTotal"] - info["MemAvailable"]) / (1024 * 1024)
    return used, total

def read_power_temp() -> tuple[float, float, str]:
    batt = "/sys/class/power_supply/battery"
    temp_c = read_int(f"{batt}/temp") / 10.0
    v_v = read_int(f"{batt}/voltage_now") / 1e6
    # Samsung Exynos exposes µA on batt_current_ua_now (current_now is coarse mA)
    i_a = read_int(f"{batt}/batt_current_ua_now") / 1e6
    status = Path(f"{batt}/status").read_text().strip()
    return v_v * abs(i_a), temp_c, status

def bar(pct: float, width: int = 20) -> str:
    filled = max(0, min(width, int(round(pct / 100.0 * width))))
    return "#" * filled + "-" * (width - filled)

def main() -> None:
    prev = read_cpu_times()
    try:
        while True:
            time.sleep(0.5)
            curr = read_cpu_times()
            used_g, tot_g = read_mem_gib()
            watts, temp_c, status = read_power_temp()

            lines = [
                "\033[2J\033[H",  # clear screen + cursor home
                f"argus (Exynos 9611) | RAM {used_g:.2f}/{tot_g:.2f} GiB | "
                f"{watts:.2f} W ({status}) | {temp_c:.1f} C",
                "-" * 66,
            ]
            for i, ((t0, id0), (t1, id1)) in enumerate(zip(prev, curr)):
                dt = max(1, t1 - t0)
                busy = 100.0 * (1.0 - (id1 - id0) / dt)
                mhz = read_int(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq") // 1000
                kind = "A53" if i < 4 else "A73"
                lines.append(f"cpu{i} ({kind})  {mhz:4d} MHz  [{bar(busy)}]  {busy:5.1f}%")
            print("\n".join(lines), flush=True)
            prev = curr
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
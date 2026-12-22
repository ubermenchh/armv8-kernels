#!/usr/bin/env python3
"""Zero-dependency SVG chart generator for armv8-kernels benchmarks.

Reads results.csv and writes:
  - assets/progression.svg  (single-core compute + multi-core DRAM ceiling bars)
  - assets/roofline.svg     (Exynos 9611 ARMv8.0 Roofline plot)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results.csv"
ASSETS = ROOT / "assets"


def load_results() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def find_gibs(rows: list[dict[str, str]], config: str, sched: str, kernel: str) -> float:
    for r in rows:
        if r["config"] == config and r["sched"] == sched and r["kernel"] == kernel:
            return float(r["gibs"])
    raise KeyError(f"Missing row in results.csv: {config}/{sched}/{kernel}")


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_progression_svg(rows: list[dict[str, str]]) -> str:
    # Two panels stacked cleanly: Top = 1x A73 pure compute, Bottom = Multi-core DRAM wall
    top_items = [
        ("q4k_scalar (GCC auto-vec)",     find_gibs(rows, "1xA73", "static", "q4k_scalar"),     "#64748b"),
        ("q4k_ggml_ref (llama.cpp)",      find_gibs(rows, "1xA73", "static", "q4k_ggml_ref"),   "#f59e0b"),
        ("q4k_neon_v1 (int16 + lane)",    find_gibs(rows, "1xA73", "static", "q4k_neon_v1"),    "#38bdf8"),
        ("q4k_neon_v2_1r (ldp + fused)",  find_gibs(rows, "1xA73", "static", "q4k_neon_v2_1r"), "#22c55e"),
    ]
    bot_items = [
        ("4x A73  | q4k_scalar",                 find_gibs(rows, "4xA73",       "static",  "q4k_scalar"),     "#64748b"),
        ("4x A73  | q4k_ggml_ref (llama.cpp)",   find_gibs(rows, "4xA73",       "static",  "q4k_ggml_ref"),   "#f59e0b"),
        ("4x A73  | q4k_neon_v2_1r",             find_gibs(rows, "4xA73",       "static",  "q4k_neon_v2_1r"), "#38bdf8"),
        ("4xA73+2xA53 (dyn) | q4k_neon_v2_1r",   find_gibs(rows, "4xA73+2xA53", "dynamic", "q4k_neon_v2_1r"), "#10b981"),
        ("4xA73+4xA53 (dyn) | q4k_neon_v2_1r",   find_gibs(rows, "4xA73+4xA53", "dynamic", "q4k_neon_v2_1r"), "#22c55e"),
    ]

    w, h = 860, 560
    lx, rx = 275, 760
    bar_w = rx - lx

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>',
        '  .bg { fill: #0f172a; }',
        '  .card { fill: #1e293b; rx: 10; }',
        '  .title { fill: #f8fafc; font: 700 18px system-ui, -apple-system, sans-serif; }',
        '  .sub { fill: #94a3b8; font: 400 12px system-ui, -apple-system, sans-serif; }',
        '  .sec { fill: #e2e8f0; font: 700 13px system-ui, -apple-system, sans-serif; }',
        '  .lbl { fill: #cbd5e1; font: 500 12px ui-monospace, SFMono-Regular, monospace; }',
        '  .val { fill: #f8fafc; font: 700 12px ui-monospace, SFMono-Regular, monospace; }',
        '  .ceil { fill: #fb7185; font: 600 11px ui-monospace, SFMono-Regular, monospace; }',
        '  .grid { stroke: #334155; stroke-width: 1; }',
        '</style></defs>',
        f'<rect class="bg" width="{w}" height="{h}" rx="12"/>',
        '<text x="28" y="36" class="title">ARMv8.0 NEON Q4_K x Q8_K Kernel Progression (Exynos 9611)</text>',
        '<text x="28" y="55" class="sub">72.00 MiB GEMV (M=65536, K=2048) | Measured on Galaxy M31s (Cortex-A73 @ 2.31 GHz + Cortex-A53 @ 1.74 GHz, no dotprod)</text>',
    ]

    # Top panel: 1x A73 pure compute (max axis = 4.5 GiB/s)
    out.append('<rect class="card" x="20" y="72" width="820" height="190"/>')
    out.append('<text x="36" y="96" class="sec">1. Single-Core Compute Throughput (1x Cortex-A73 — Pure Pipeline Speed, 1.83x vs llama.cpp)</text>')
    top_max = 4.5
    ref_1t = top_items[1][1]
    for g in [0, 1, 2, 3, 4]:
        gx = lx + (g / top_max) * bar_w
        out.append(f'<line x1="{gx:.1f}" y1="108" x2="{gx:.1f}" y2="246" class="grid" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{gx:.1f}" y="258" text-anchor="middle" class="sub">{g}.0</text>')

    y = 114
    for name, val, col in top_items:
        bw = max(2.0, (val / top_max) * bar_w)
        ratio = val / ref_1t
        out.append(f'<text x="{lx - 10}" y="{y + 16}" text-anchor="end" class="lbl">{esc(name)}</text>')
        out.append(f'<rect x="{lx}" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        out.append(f'<text x="{lx + bw + 8:.1f}" y="{y + 15}" class="val">{val:.2f} GiB/s ({ratio:.2f}x)</text>')
        y += 32

    # Bottom panel: Multi-core vs DRAM ceilings (max axis = 12.5 GiB/s)
    out.append('<rect class="card" x="20" y="278" width="820" height="262"/>')
    out.append('<text x="36" y="302" class="sec">2. Multi-Core GEMV vs Measured LPDDR4X Read Ceilings (bw_bench 128 MiB)</text>')
    bot_max = 12.5
    for g in [0, 2, 4, 6, 8, 10, 12]:
        gx = lx + (g / bot_max) * bar_w
        out.append(f'<line x1="{gx:.1f}" y1="316" x2="{gx:.1f}" y2="508" class="grid" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{gx:.1f}" y="524" text-anchor="middle" class="sub">{g} GiB/s</text>')

    # Ceiling markers: 10.19 (4xA73) and 11.47 (8-core)
    for ceil_v, ceil_lbl, dy in [(10.19, "4xA73 wall (10.19)", 313), (11.47, "8-core wall (11.47)", 535)]:
        cx = lx + (ceil_v / bot_max) * bar_w
        out.append(f'<line x1="{cx:.1f}" y1="316" x2="{cx:.1f}" y2="510" stroke="#fb7185" stroke-width="2" stroke-dasharray="5,4"/>')
        out.append(f'<text x="{cx:.1f}" y="{dy}" text-anchor="middle" class="ceil">{ceil_lbl}</text>')

    y = 326
    for name, val, col in bot_items:
        bw = max(2.0, (val / bot_max) * bar_w)
        out.append(f'<text x="{lx - 10}" y="{y + 16}" text-anchor="end" class="lbl">{esc(name)}</text>')
        out.append(f'<rect x="{lx}" y="{y}" width="{bw:.1f}" height="24" rx="4" fill="{col}"/>')
        out.append(f'<text x="{lx + bw + 8:.1f}" y="{y + 16}" class="val">{val:.2f} GiB/s</text>')
        y += 36

    out.append('</svg>')
    return "\n".join(out)


def build_roofline_svg(rows: list[dict[str, str]]) -> str:
    # Q4_K x Q8_K arithmetic intensity: 256 weights -> 512 ops (256 mul + 256 add) / 144 bytes = 3.556 Ops/Byte
    ai_q4k = 512.0 / 144.0
    bw_4a73 = 10.19 * 1.073741824  # GB/s = 10.94
    bw_8core = 11.47 * 1.073741824  # GB/s = 12.32
    # Cortex-A73 ASIMD smull/smlal peak: 4 cores * 2.314 GHz * 8 MACs / 2 cycles * 2 ops = 74.05 GOps/s
    peak_gops = 74.05

    w, h = 860, 480
    x0, y0, x1, y1 = 88, 76, 810, 410
    min_x, max_x = 0.5, 64.0
    min_y, max_y = 2.0, 128.0

    def tx(v: float) -> float:
        return x0 + (math.log2(v) - math.log2(min_x)) / (math.log2(max_x) - math.log2(min_x)) * (x1 - x0)

    def ty(v: float) -> float:
        return y1 - (math.log2(v) - math.log2(min_y)) / (math.log2(max_y) - math.log2(min_y)) * (y1 - y0)

    def gops(gibs: float) -> float:
        return gibs * 1.073741824 * ai_q4k

    pts = [
        ("q4k_scalar (4x A73)",           find_gibs(rows, "4xA73",       "static",  "q4k_scalar"),     "#64748b", 12,  14),
        ("q4k_ggml_ref (4x A73)",         find_gibs(rows, "4xA73",       "static",  "q4k_ggml_ref"),   "#f59e0b", 12,  10),
        ("q4k_neon_v2_1r (4x A73)",       find_gibs(rows, "4xA73",       "static",  "q4k_neon_v2_1r"), "#38bdf8", 12,   4),
        ("q4k_neon_v2_1r (8-core dyn)",   find_gibs(rows, "4xA73+4xA53", "dynamic", "q4k_neon_v2_1r"), "#22c55e", 12, -10),
    ]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs><style>',
        '  .bg { fill: #0f172a; }',
        '  .plot { fill: #1e293b; }',
        '  .title { fill: #f8fafc; font: 700 18px system-ui, -apple-system, sans-serif; }',
        '  .sub { fill: #94a3b8; font: 400 12px system-ui, -apple-system, sans-serif; }',
        '  .axis { fill: #cbd5e1; font: 600 12px system-ui, -apple-system, sans-serif; }',
        '  .tick { fill: #94a3b8; font: 500 11px ui-monospace, SFMono-Regular, monospace; }',
        '  .lbl { fill: #f8fafc; font: 600 12px ui-monospace, SFMono-Regular, monospace; }',
        '  .grid { stroke: #334155; stroke-width: 1; }',
        '</style></defs>',
        f'<rect class="bg" width="{w}" height="{h}" rx="12"/>',
        '<text x="28" y="36" class="title">Exynos 9611 ARMv8.0 Roofline Model (Q4_K GEMV Decode)</text>',
        '<text x="28" y="55" class="sub">Arithmetic Intensity = 512 int8 Ops / 144 B = 3.56 Ops/Byte | Climbing from compute trough to LPDDR4X wall</text>',
        f'<rect class="plot" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="6"/>',
    ]

    # Grid lines
    for xv in [0.5, 1, 2, 4, 8, 16, 32, 64]:
        px = tx(xv)
        out.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" class="grid" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{px:.1f}" y="{y1 + 18}" text-anchor="middle" class="tick">{xv:g}</text>')
    for yv in [2, 4, 8, 16, 32, 64, 128]:
        py = ty(yv)
        out.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" class="grid" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{x0 - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{yv}</text>')

    # Roofline curves: 4x A73 (10.94 GB/s) and 8-core (12.32 GB/s)
    ridge_4 = peak_gops / bw_4a73
    ridge_8 = peak_gops / bw_8core

    # 8-core roof
    p8_start = (tx(min_x), ty(min_x * bw_8core))
    p8_ridge = (tx(ridge_8), ty(peak_gops))
    p8_end   = (tx(max_x), ty(peak_gops))
    out.append(
        f'<polyline fill="none" stroke="#22c55e" stroke-width="2.5" stroke-dasharray="6,4" '
        f'points="{p8_start[0]:.1f},{p8_start[1]:.1f} {p8_ridge[0]:.1f},{p8_ridge[1]:.1f} {p8_end[0]:.1f},{p8_end[1]:.1f}"/>'
    )

    # 4x A73 roof
    p4_start = (tx(min_x), ty(min_x * bw_4a73))
    p4_ridge = (tx(ridge_4), ty(peak_gops))
    p4_end   = (tx(max_x), ty(peak_gops))
    out.append(
        f'<polyline fill="none" stroke="#fb7185" stroke-width="3" '
        f'points="{p4_start[0]:.1f},{p4_start[1]:.1f} {p4_ridge[0]:.1f},{p4_ridge[1]:.1f} {p4_end[0]:.1f},{p4_end[1]:.1f}"/>'
    )

    # Roofline labels
    out.append(f'<text x="{tx(16):.1f}" y="{ty(peak_gops) - 10:.1f}" class="lbl" fill="#f8fafc">4x A73 ASIMD int8 Peak (~74 GOps/s)</text>')
    out.append(f'<text x="{tx(1.15):.1f}" y="{ty(1.15 * bw_8core) - 12:.1f}" class="tick" fill="#22c55e" transform="rotate(-27 {tx(1.15):.1f},{ty(1.15 * bw_8core) - 12:.1f})">8-core LPDDR4X (11.47 GiB/s)</text>')
    out.append(f'<text x="{tx(1.35):.1f}" y="{ty(1.35 * bw_4a73) + 18:.1f}" class="tick" fill="#fb7185" transform="rotate(-27 {tx(1.35):.1f},{ty(1.35 * bw_4a73) + 18:.1f})">4x A73 LPDDR4X (10.19 GiB/s)</text>')

    # Vertical AI line for Q4_K GEMV
    ax = tx(ai_q4k)
    out.append(f'<line x1="{ax:.1f}" y1="{y0}" x2="{ax:.1f}" y2="{y1}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="3,4"/>')
    out.append(f'<text x="{ax:.1f}" y="{y0 + 18}" text-anchor="middle" class="tick" fill="#e2e8f0">Q4_K AI = 3.56 Ops/B</text>')

    # Operating points
    for name, gibs, col, dx, dy in pts:
        go = gops(gibs)
        px, py = ax, ty(go)
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{col}" stroke="#0f172a" stroke-width="2"/>')
        out.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" class="lbl" fill="{col}">{esc(name)} — {go:.1f} GOps/s ({gibs:.2f} GiB/s)</text>')

    # Axis titles
    out.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 20}" text-anchor="middle" class="axis">Arithmetic Intensity (int8 Ops / Byte, log2)</text>')
    out.append(f'<text x="26" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" class="axis" transform="rotate(-90 26,{(y0 + y1) / 2:.1f})">Achieved Throughput (GOps/s, log2)</text>')
    out.append('</svg>')
    return "\n".join(out)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    rows = load_results()
    (ASSETS / "progression.svg").write_text(build_progression_svg(rows))
    (ASSETS / "roofline.svg").write_text(build_roofline_svg(rows))
    print(f"Wrote {ASSETS / 'progression.svg'} and {ASSETS / 'roofline.svg'}")


if __name__ == "__main__":
    main()

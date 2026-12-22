#!/usr/bin/env python3
"""Zero-dependency SVG chart generator for armv8-kernels benchmarks.

Reads results.csv and writes publication-grade SVGs:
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

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"


def load_results() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as f:
        return list(csv.DictReader(f))


def find_gibs(rows: list[dict[str, str]], config: str, sched: str, kernel: str) -> float:
    for r in rows:
        if r["config"] == config and r["sched"] == sched and r["kernel"] == kernel:
            return float(r["gibs"])
    raise KeyError(f"Missing row in results.csv: {config}/{sched}/{kernel}")


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_progression_svg(rows: list[dict[str, str]]) -> str:
    top_items = [
        ("q4k_scalar (GCC auto-vec)",   find_gibs(rows, "1xA73", "static", "q4k_scalar"),     "#64748b"),
        ("q4k_ggml_ref (llama.cpp)",    find_gibs(rows, "1xA73", "static", "q4k_ggml_ref"),   "#f59e0b"),
        ("q4k_neon_v1 (int16 + lane)",  find_gibs(rows, "1xA73", "static", "q4k_neon_v1"),    "#38bdf8"),
        ("q4k_neon_v2_1r (ldp + fused)", find_gibs(rows, "1xA73", "static", "q4k_neon_v2_1r"), "#10b981"),
    ]
    bot_items = [
        ("4x A73 | q4k_scalar",               find_gibs(rows, "4xA73",       "static",  "q4k_scalar"),     10.19, "#64748b"),
        ("4x A73 | q4k_ggml_ref (llama.cpp)", find_gibs(rows, "4xA73",       "static",  "q4k_ggml_ref"),   10.19, "#f59e0b"),
        ("4x A73 | q4k_neon_v2_1r",           find_gibs(rows, "4xA73",       "static",  "q4k_neon_v2_1r"), 10.19, "#38bdf8"),
        ("4x A73 + 2x A53 (dyn) | v2_1r",     find_gibs(rows, "4xA73+2xA53", "dynamic", "q4k_neon_v2_1r"), 10.19, "#34d399"),
        ("4x A73 + 4x A53 (dyn) | v2_1r",     find_gibs(rows, "4xA73+4xA53", "dynamic", "q4k_neon_v2_1r"), 11.47, "#10b981"),
    ]

    w, h = 960, 620
    card_x, card_w = 24, 912
    lx, rx = 304, 768       # Bar plot track (464px wide)
    val_x = 918             # Dedicated right-aligned metric column (zero collision with walls)
    bar_w = rx - lx

    ref_1t = top_items[1][1]
    best_1t = top_items[-1][1]
    speedup_1t = best_1t / ref_1t

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<defs>",
        '  <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#0d1117"/>',
        '    <stop offset="100%" stop-color="#090d14"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="14" fill="url(#bgGrad)"/>',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="none" stroke="#1e293b" stroke-width="1"/>',

        # Title block
        f'<text x="32" y="42" fill="#f8fafc" font-family="{FONT_SANS}" font-size="20" font-weight="700" letter-spacing="-0.3">'
        f"ARMv8.0 NEON Q4_K x Q8_K Kernel Progression (Exynos 9611)</text>",
        f'<text x="32" y="64" fill="#94a3b8" font-family="{FONT_SANS}" font-size="12.5" font-weight="400">'
        f"72.00 MiB GEMV (M=65536, K=2048)  |  Galaxy M31s: 4x Cortex-A73 @ 2.31 GHz + 4x Cortex-A53 @ 1.74 GHz (no dotprod)</text>",
    ]

    # ---- Panel 1: Single-core compute ----
    p1_y, p1_h = 84, 212
    out.append(f'<rect x="{card_x}" y="{p1_y}" width="{card_w}" height="{p1_h}" rx="10" fill="#131a26" stroke="#1f2a3c" stroke-width="1"/>')
    out.append(
        f'<text x="42" y="{p1_y + 28}" fill="#e2e8f0" font-family="{FONT_SANS}" font-size="13.5" font-weight="700">'
        f"1. Single-Core Compute Throughput (1x Cortex-A73)</text>"
    )
    # Speedup badge on top-right of panel 1
    out.append(f'<rect x="748" y="{p1_y + 11}" width="170" height="24" rx="12" fill="#064e3b" stroke="#10b981" stroke-width="1"/>')
    out.append(
        f'<text x="833" y="{p1_y + 27}" text-anchor="middle" fill="#6ee7b7" font-family="{FONT_MONO}" font-size="11.5" font-weight="700">'
        f"{speedup_1t:.2f}x vs llama.cpp</text>"
    )

    top_max = 4.5
    grid_top, grid_bot = p1_y + 46, p1_y + 182
    for g in [0, 1, 2, 3, 4]:
        gx = lx + (g / top_max) * bar_w
        out.append(f'<line x1="{gx:.1f}" y1="{grid_top}" x2="{gx:.1f}" y2="{grid_bot}" stroke="#233044" stroke-width="1" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{gx:.1f}" y="{grid_bot + 16}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="10.5">{g}.0 GiB/s</text>')
    # Baseline axis
    out.append(f'<line x1="{lx}" y1="{grid_top}" x2="{lx}" y2="{grid_bot}" stroke="#334155" stroke-width="1"/>')

    y = p1_y + 52
    for name, val, col in top_items:
        bw = max(4.0, (val / top_max) * bar_w)
        ratio = val / ref_1t
        # Subtle full track
        out.append(f'<rect x="{lx}" y="{y}" width="{bar_w}" height="22" rx="5" fill="#0d131d"/>')
        out.append(f'<rect x="{lx}" y="{y}" width="{bw:.1f}" height="22" rx="5" fill="{col}"/>')
        out.append(
            f'<text x="{lx - 14}" y="{y + 15}" text-anchor="end" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="12" font-weight="500">{esc(name)}</text>'
        )
        out.append(
            f'<text x="{val_x}" y="{y + 15}" text-anchor="end" fill="#f8fafc" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
            f'{val:.2f} GiB/s <tspan fill="#94a3b8" font-weight="500">({ratio:.2f}x)</tspan></text>'
        )
        y += 33

    # ---- Panel 2: Multi-core vs DRAM ceilings ----
    p2_y, p2_h = 312, 284
    out.append(f'<rect x="{card_x}" y="{p2_y}" width="{card_w}" height="{p2_h}" rx="10" fill="#131a26" stroke="#1f2a3c" stroke-width="1"/>')
    out.append(
        f'<text x="42" y="{p2_y + 28}" fill="#e2e8f0" font-family="{FONT_SANS}" font-size="13.5" font-weight="700">'
        f"2. Multi-Core GEMV vs Measured LPDDR4X Read Ceilings (128 MiB bw_bench)</text>"
    )

    # Clean legend for the two vertical DRAM wall lines in top-right of Panel 2
    out.append(f'<line x1="654" y1="{p2_y + 23}" x2="674" y2="{p2_y + 23}" stroke="#fb7185" stroke-width="2" stroke-dasharray="4,3"/>')
    out.append(f'<text x="680" y="{p2_y + 27}" fill="#fda4af" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">4xA73 (10.19)</text>')
    out.append(f'<line x1="794" y1="{p2_y + 23}" x2="814" y2="{p2_y + 23}" stroke="#f43f5e" stroke-width="2" stroke-dasharray="2,2"/>')
    out.append(f'<text x="820" y="{p2_y + 27}" fill="#fb7185" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">8-core (11.47)</text>')

    bot_max = 12.0
    g2_top, g2_bot = p2_y + 52, p2_y + 242
    for g in [0, 2, 4, 6, 8, 10, 12]:
        gx = lx + (g / bot_max) * bar_w
        out.append(f'<line x1="{gx:.1f}" y1="{g2_top}" x2="{gx:.1f}" y2="{g2_bot}" stroke="#233044" stroke-width="1" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{gx:.1f}" y="{g2_bot + 18}" text-anchor="middle" fill="#64748b" font-family="{FONT_MONO}" font-size="10.5">{g} GiB/s</text>')
    out.append(f'<line x1="{lx}" y1="{g2_top}" x2="{lx}" y2="{g2_bot}" stroke="#334155" stroke-width="1"/>')

    # Draw bars first so the dashed DRAM walls sit crisply over the bar track (never touching text!)
    y = p2_y + 60
    for name, val, ceil_v, col in bot_items:
        bw = max(4.0, (val / bot_max) * bar_w)
        pct = 100.0 * val / ceil_v
        out.append(f'<rect x="{lx}" y="{y}" width="{bar_w}" height="24" rx="5" fill="#0d131d"/>')
        out.append(f'<rect x="{lx}" y="{y}" width="{bw:.1f}" height="24" rx="5" fill="{col}"/>')
        out.append(
            f'<text x="{lx - 14}" y="{y + 16}" text-anchor="end" fill="#cbd5e1" font-family="{FONT_MONO}" font-size="12" font-weight="500">{esc(name)}</text>'
        )
        out.append(
            f'<text x="{val_x}" y="{y + 16}" text-anchor="end" fill="#f8fafc" font-family="{FONT_MONO}" font-size="12" font-weight="700">'
            f'{val:.2f} GiB/s <tspan fill="#94a3b8" font-weight="500">({pct:.0f}%)</tspan></text>'
        )
        y += 36

    # Vertical DRAM ceiling lines on top of bars (inside bar track only)
    cx4 = lx + (10.19 / bot_max) * bar_w
    cx8 = lx + (11.47 / bot_max) * bar_w
    out.append(f'<line x1="{cx4:.1f}" y1="{g2_top}" x2="{cx4:.1f}" y2="{g2_bot}" stroke="#fb7185" stroke-width="2" stroke-dasharray="5,4"/>')
    out.append(f'<line x1="{cx8:.1f}" y1="{g2_top}" x2="{cx8:.1f}" y2="{g2_bot}" stroke="#f43f5e" stroke-width="2" stroke-dasharray="2,3"/>')

    # Tiny clean tag above each ceiling line (non-overlapping)
    out.append(f'<text x="{cx4 - 4:.1f}" y="{g2_top - 6}" text-anchor="end" fill="#fda4af" font-family="{FONT_MONO}" font-size="10" font-weight="600">10.19</text>')
    out.append(f'<text x="{cx8 + 4:.1f}" y="{g2_top - 6}" text-anchor="start" fill="#fb7185" font-family="{FONT_MONO}" font-size="10" font-weight="600">11.47</text>')

    out.append("</svg>")
    return "\n".join(out)


def build_roofline_svg(rows: list[dict[str, str]]) -> str:
    # Q4_K x Q8_K arithmetic intensity: 512 int8 ops / 144 B = 3.556 Ops/Byte
    ai_q4k = 512.0 / 144.0
    bw_4a73 = 10.19 * 1.073741824   # 10.94 GB/s
    bw_8core = 11.47 * 1.073741824  # 12.32 GB/s
    peak_gops = 74.05               # 4x A73 @ 2.314 GHz ASIMD smull/smlal peak

    w, h = 960, 520
    x0, y0, x1, y1 = 84, 88, 924, 448
    min_x, max_x = 0.5, 64.0
    min_y, max_y = 2.0, 128.0

    def tx(v: float) -> float:
        return x0 + (math.log2(v) - math.log2(min_x)) / (math.log2(max_x) - math.log2(min_x)) * (x1 - x0)

    def ty(v: float) -> float:
        return y1 - (math.log2(v) - math.log2(min_y)) / (math.log2(max_y) - math.log2(min_y)) * (y1 - y0)

    def gops(gibs: float) -> float:
        return gibs * 1.073741824 * ai_q4k

    # Exact geometric slope angle of the log-log memory roof line
    slope_deg = math.degrees(math.atan2(ty(2.0 * bw_4a73) - ty(bw_4a73), tx(2.0) - tx(1.0)))

    ridge_4 = peak_gops / bw_4a73
    ridge_8 = peak_gops / bw_8core

    p8_start = (tx(min_x), ty(min_x * bw_8core))
    p8_ridge = (tx(ridge_8), ty(peak_gops))
    p8_end = (tx(max_x), ty(peak_gops))

    p4_start = (tx(min_x), ty(min_x * bw_4a73))
    p4_ridge = (tx(ridge_4), ty(peak_gops))
    p4_end = (tx(max_x), ty(peak_gops))

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<defs>",
        '  <linearGradient id="bgGradR" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#0d1117"/>',
        '    <stop offset="100%" stop-color="#090d14"/>',
        "  </linearGradient>",
        '  <linearGradient id="roofFill" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#fb7185" stop-opacity="0.12"/>',
        '    <stop offset="100%" stop-color="#fb7185" stop-opacity="0.01"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="14" fill="url(#bgGradR)"/>',
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="none" stroke="#1e293b" stroke-width="1"/>',

        # Title
        f'<text x="32" y="42" fill="#f8fafc" font-family="{FONT_SANS}" font-size="20" font-weight="700" letter-spacing="-0.3">'
        f"Exynos 9611 ARMv8.0 Roofline Model (Q4_K GEMV Decode)</text>",
        f'<text x="32" y="64" fill="#94a3b8" font-family="{FONT_SANS}" font-size="12.5" font-weight="400">'
        f"Arithmetic Intensity = 512 int8 Ops / 144 B = 3.56 Ops/Byte  |  Closing the compute gap to the LPDDR4X wall</text>",

        # Plot frame
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="8" fill="#131a26" stroke="#1f2a3c" stroke-width="1"/>',
    ]

    # Grid lines & ticks
    for xv in [0.5, 1, 2, 4, 8, 16, 32, 64]:
        px = tx(xv)
        out.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#1f2c3f" stroke-width="1" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{px:.1f}" y="{y1 + 20}" text-anchor="middle" fill="#94a3b8" font-family="{FONT_MONO}" font-size="11">{xv:g}</text>')
    for yv in [2, 4, 8, 16, 32, 64, 128]:
        py = ty(yv)
        out.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="#1f2c3f" stroke-width="1" stroke-dasharray="2,3"/>')
        out.append(f'<text x="{x0 - 12}" y="{py + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="{FONT_MONO}" font-size="11">{yv}</text>')

    # Subtle shaded feasible region under 4x A73 roofline
    out.append(
        f'<polygon fill="url(#roofFill)" points="'
        f'{p4_start[0]:.1f},{p4_start[1]:.1f} {p4_ridge[0]:.1f},{p4_ridge[1]:.1f} '
        f'{p4_end[0]:.1f},{p4_end[1]:.1f} {x1},{y1} {x0},{y1}"/>'
    )

    # 8-core roofline (dashed green)
    out.append(
        f'<polyline fill="none" stroke="#10b981" stroke-width="2.2" stroke-dasharray="6,4" '
        f'points="{p8_start[0]:.1f},{p8_start[1]:.1f} {p8_ridge[0]:.1f},{p8_ridge[1]:.1f} {p8_end[0]:.1f},{p8_end[1]:.1f}"/>'
    )
    # 4x A73 roofline (solid coral)
    out.append(
        f'<polyline fill="none" stroke="#fb7185" stroke-width="2.8" '
        f'points="{p4_start[0]:.1f},{p4_start[1]:.1f} {p4_ridge[0]:.1f},{p4_ridge[1]:.1f} {p4_end[0]:.1f},{p4_end[1]:.1f}"/>'
    )

    # Ridge marker on 4x A73
    out.append(f'<circle cx="{p4_ridge[0]:.1f}" cy="{p4_ridge[1]:.1f}" r="3.5" fill="#fb7185"/>')

    # Peak compute label safely right-aligned inside plot
    out.append(
        f'<text x="{x1 - 14}" y="{ty(peak_gops) - 10:.1f}" text-anchor="end" fill="#f8fafc" '
        f'font-family="{FONT_MONO}" font-size="11.5" font-weight="700">'
        f"4x A73 ASIMD int8 Peak (~74.1 GOps/s)</text>"
    )

    # Rotated bandwidth labels positioned cleanly on the left slope (x = 0.72, far from AI = 3.56)
    lx8, ly8 = tx(0.72), ty(0.72 * bw_8core) - 11
    lx4, ly4 = tx(0.78), ty(0.78 * bw_4a73) + 17
    out.append(
        f'<text x="{lx8:.1f}" y="{ly8:.1f}" fill="#34d399" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" '
        f'transform="rotate({slope_deg:.2f} {lx8:.1f},{ly8:.1f})">8-core LPDDR4X (11.47 GiB/s)</text>'
    )
    out.append(
        f'<text x="{lx4:.1f}" y="{ly4:.1f}" fill="#fda4af" font-family="{FONT_MONO}" font-size="10.5" font-weight="600" '
        f'transform="rotate({slope_deg:.2f} {lx4:.1f},{ly4:.1f})">4x A73 LPDDR4X (10.19 GiB/s)</text>'
    )

    # Vertical AI line for Q4_K GEMV + top pill badge
    ax = tx(ai_q4k)
    out.append(f'<line x1="{ax:.1f}" y1="{y0}" x2="{ax:.1f}" y2="{y1}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="4,4"/>')
    out.append(f'<rect x="{ax - 72:.1f}" y="{y0 + 10}" width="144" height="22" rx="11" fill="#1e293b" stroke="#475569" stroke-width="1"/>')
    out.append(
        f'<text x="{ax:.1f}" y="{y0 + 25}" text-anchor="middle" fill="#e2e8f0" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">'
        f"Q4_K AI = 3.56 Ops/B</text>"
    )

    # Operating points + clean non-overlapping right-hand callout panel connected by non-crossing elbow leader lines
    pts = [
        ("q4k_neon_v2_1r (8-core dyn)", find_gibs(rows, "4xA73+4xA53", "dynamic", "q4k_neon_v2_1r"), "#10b981", 204),
        ("q4k_neon_v2_1r (4x A73)",     find_gibs(rows, "4xA73",       "static",  "q4k_neon_v2_1r"), "#38bdf8", 258),
        ("q4k_ggml_ref (4x A73)",       find_gibs(rows, "4xA73",       "static",  "q4k_ggml_ref"),   "#f59e0b", 312),
        ("q4k_scalar (4x A73)",         find_gibs(rows, "4xA73",       "static",  "q4k_scalar"),     "#94a3b8", 366),
    ]

    # Callout card container on the right side (cleanly below the horizontal peak line)
    box_x, box_y, box_w, box_h = 548, 176, 358, 222
    out.append(f'<rect x="{box_x}" y="{box_y}" width="{box_w}" height="{box_h}" rx="8" fill="#0d131d" fill-opacity="0.92" stroke="#253449" stroke-width="1"/>')

    for idx, (name, gibs, col, card_cy) in enumerate(pts):
        go = gops(gibs)
        py = ty(go)
        # Reversed stagger: top line runs furthest right before angling down -> ZERO line crossings!
        knee_x = ax + 78 - idx * 18
        end_x = box_x - 16 - (3 - idx) * 8
        out.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="1.5" stroke-opacity="0.85" '
            f'points="{ax + 7:.1f},{py:.1f} {knee_x:.1f},{py:.1f} {end_x:.1f},{card_cy:.1f} {box_x:.1f},{card_cy:.1f}"/>'
        )
        # Operating dot on the vertical AI line
        out.append(f'<circle cx="{ax:.1f}" cy="{py:.1f}" r="5.5" fill="{col}" stroke="#0d1117" stroke-width="2"/>')

        # Row inside callout box
        out.append(f'<circle cx="{box_x + 18}" cy="{card_cy}" r="4.5" fill="{col}"/>')
        out.append(
            f'<text x="{box_x + 32}" y="{card_cy - 3}" fill="#f8fafc" font-family="{FONT_MONO}" font-size="11.5" font-weight="700">{esc(name)}</text>'
        )
        out.append(
            f'<text x="{box_x + 32}" y="{card_cy + 13}" fill="{col}" font-family="{FONT_MONO}" font-size="11" font-weight="600">'
            f"{go:.1f} GOps/s  |  {gibs:.2f} GiB/s</text>"
        )

    # Axis titles
    out.append(
        f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 20}" text-anchor="middle" fill="#cbd5e1" '
        f'font-family="{FONT_SANS}" font-size="12.5" font-weight="600">Arithmetic Intensity (int8 Ops / Byte, log2)</text>'
    )
    out.append(
        f'<text x="26" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" fill="#cbd5e1" '
        f'font-family="{FONT_SANS}" font-size="12.5" font-weight="600" '
        f'transform="rotate(-90 26,{(y0 + y1) / 2:.1f})">Achieved Throughput (GOps/s, log2)</text>'
    )

    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    rows = load_results()
    (ASSETS / "progression.svg").write_text(build_progression_svg(rows), encoding="utf-8")
    (ASSETS / "roofline.svg").write_text(build_roofline_svg(rows), encoding="utf-8")
    print(f"Wrote {ASSETS / 'progression.svg'} and {ASSETS / 'roofline.svg'}")


if __name__ == "__main__":
    main()

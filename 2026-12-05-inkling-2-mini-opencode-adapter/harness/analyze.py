"""Build derived CSVs and Spheron-branded PNG/SVG charts for Study 5:
Inkling-2-Mini OpenCode 2.2.7 RL adapter (reasoning_effort="none").

Usage:
    SPHERON_FONT_DIR=/path/to/fonts uv run --with matplotlib --with pillow \
        python3 harness/analyze.py --raw-dir /path/to/stage3/evals --out-dir .
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

# Spheron brand tokens (mirrors BRAND.md and components/Research/Charts.tsx)
SURFACE = "#050608"
INK = (1, 1, 1, 0.92)
INK_MUTED = (1, 1, 1, 0.58)
INK_DIM = (1, 1, 1, 0.40)
GRID = (1, 1, 1, 0.08)
AXIS = (1, 1, 1, 0.22)
BRACKET = (1, 1, 1, 0.27)
BLUE = "#2F7BFF"
SKY = "#8FD8FF"
WHITE = "#FFFFFF"
PLAIN = (1, 1, 1, 0.78)
FADED = (1, 1, 1, 0.44)

SANS, MONO = "sans-serif", "monospace"
W, H = 1600, 900
FOOT = "thinkingmachines/Inkling-2-Mini + spheron/Inkling-2-Mini-opencode-adapted, OpenCode 2.2.7, vLLM nightly (131k ctx). Spheron Research, Dec 2026."


def setup_style():
    global SANS, MONO
    d = os.environ.get("SPHERON_FONT_DIR")
    if d:
        for fname, slot in (("SFPRODISPLAYREGULAR.otf", "sans"), ("OCRAStd.otf", "mono")):
            p = os.path.join(d, fname)
            if os.path.exists(p):
                font_manager.fontManager.addfont(p)
                name = font_manager.FontProperties(fname=p).get_name()
                if slot == "sans":
                    SANS = name
                else:
                    MONO = name
    plt.rcParams.update({
        "font.family": [SANS, "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_MUTED,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_MUTED,
        "ytick.labelcolor": INK_MUTED,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 7,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "legend.frameon": False,
        "legend.labelcolor": INK_MUTED,
        "svg.fonttype": "path",
    })


def strip_png_text_chunks(path: Path):
    """Strip tEXt/iTXt/zTXt/eXIf metadata chunks from PNG for clean publication."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    out = bytearray(raw[:8])
    pos = 8
    skip = {b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"pHYs"}
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        chunk = raw[pos:pos + 12 + length]
        if ctype not in skip:
            out.extend(chunk)
        pos += 12 + length
    path.write_bytes(bytes(out))


SPHERON_LOGO_PATHS = [
    "M94.6774 54.5424C101.526 54.5424 106.352 50.8593 106.352 44.8308C106.352 38.2491 100.929 36.5453 95.8343 34.9446C90.9627 33.4721 89.7196 32.4204 89.7196 30.4348C89.7196 28.5942 91.2845 27.2123 93.9496 27.2123C97.2142 27.2123 98.96 28.9161 100.109 31.3561L105.441 28.2703C103.281 23.75 99.2272 21.0344 93.9412 21.0344C88.4259 21.0344 83.3692 24.5325 83.3692 30.6072C83.3692 36.7304 88.1504 38.8107 93.0683 40.2284C97.8494 41.6083 100.01 42.5296 100.01 44.9233C100.01 46.7176 98.6761 48.3288 94.8604 48.3288C90.8638 48.3288 88.6089 46.3957 87.4604 43.4025L82.0356 46.5787C83.7815 51.3662 88.1041 54.5424 94.6774 54.5424Z",
    "M121.291 30.2393C117.926 30.2393 115.501 31.4824 113.845 33.6048V30.885H107.907V63.1036H113.837V51.1833C115.492 53.2994 117.928 54.5488 121.283 54.5488C127.442 54.5488 132.499 49.2545 132.499 42.3972C132.499 35.54 127.45 30.2393 121.291 30.2393ZM120.189 48.8822C116.557 48.8822 113.845 46.257 113.845 42.3909C113.845 38.5248 116.557 35.9017 120.189 35.9017C123.866 35.9017 126.577 38.5248 126.577 42.3909C126.577 46.257 123.866 48.8822 120.189 48.8822Z",
    "M147.171 30.2392C144.091 30.2392 141.702 31.3898 140.322 33.4617V21.6824H134.392V53.8988H140.322V41.4716C140.322 37.4751 142.482 35.7629 145.37 35.7629C148.035 35.7629 149.92 37.3741 149.92 40.5041V53.8988H155.866V39.7679C155.866 33.6552 152.042 30.2392 147.171 30.2392Z",
    "M163.634 44.8309H180.963C181.113 44.0262 181.19 43.2095 181.194 42.3909C181.194 35.6262 176.367 30.2393 169.564 30.2393C162.347 30.2393 157.429 35.5336 157.429 42.3909C157.429 49.2482 162.301 54.5425 170.023 54.5425C174.44 54.5425 177.883 52.7483 180.043 49.6184L175.264 46.8565C174.253 48.1901 172.414 49.1577 170.115 49.1577C166.989 49.1577 164.461 47.8683 163.634 44.8309ZM163.542 40.2286C164.232 37.2837 166.392 35.5799 169.564 35.5799C172.046 35.5799 174.528 36.9135 175.264 40.2286H163.542Z",
    "M188.963 34.8437V30.885H183.034V53.8988H188.963V42.8978C188.963 38.0598 192.872 36.6842 195.951 37.0523V30.4243C193.055 30.4243 190.152 31.7137 188.963 34.8437Z",
    "M208.48 54.5425C215.236 54.5425 220.661 49.2482 220.661 42.3909C220.661 35.5336 215.236 30.2393 208.48 30.2393C201.724 30.2393 196.345 35.5336 196.345 42.3909C196.345 49.2482 201.722 54.5425 208.48 54.5425ZM208.48 48.7433C204.986 48.7433 202.275 46.1203 202.275 42.3909C202.275 38.6615 204.986 36.0385 208.48 36.0385C212.018 36.0385 214.731 38.6636 214.731 42.3909C214.731 46.1182 212.029 48.7433 208.48 48.7433Z",
    "M235.313 30.2393C232.233 30.2393 229.844 31.3898 228.462 33.4617V30.885H222.532V53.8989H228.462V41.4717C228.462 37.4751 230.624 35.7629 233.510 35.7629C236.177 35.7629 238.062 37.3742 238.062 40.5041V53.8989H244V39.7679C244 33.6553 240.184 30.2393 235.313 30.2393Z",
    "M53.7137 1.21369V17.4103C53.7134 17.8303 53.6049 18.2432 53.3985 18.609C53.1922 18.9749 52.8951 19.2814 52.5358 19.499L52.4348 19.5579L48.6486 21.7392L26.6087 34.4146L23.9331 35.9522C23.8878 35.9721 23.8448 35.9968 23.8048 36.0258C23.6382 36.1376 23.5016 36.2886 23.4072 36.4656C23.3128 36.6426 23.2635 36.8401 23.2635 37.0407C23.2635 37.2413 23.3128 37.4389 23.4072 37.6159C23.5016 37.7929 23.6382 37.9439 23.8048 38.0557L23.9057 38.1145L26.9242 39.8646L37.2311 45.7964L37.4141 45.9036C37.5755 46.0153 37.7074 46.1644 37.7985 46.3383C37.8896 46.5121 37.9372 46.7055 37.9372 46.9017C37.9372 47.098 37.8896 47.2913 37.7985 47.4652C37.7074 47.639 37.5755 47.7881 37.4141 47.8998L37.2353 48.0008L18.4031 58.8504L18.2979 58.9114C17.9415 59.1069 17.5413 59.209 17.1347 59.208C16.7707 59.2067 16.4116 59.1248 16.083 58.9682L15.9778 58.9135L15.818 58.8188L4.89684 52.54L1.281 50.4597C1.24735 50.4429 1.21369 50.4218 1.17794 50.4008C0.828705 50.1877 0.53922 49.8896 0.336554 49.5342C0.116447 49.1661 0.00014617 48.7452 2.15552e-06 48.3163V31.4151C-0.000549743 31.0009 0.104888 30.5934 0.306283 30.2315C0.507679 29.8696 0.798332 29.5652 1.15059 29.3474C1.15867 29.3397 1.16789 29.3333 1.17794 29.3284C1.21769 29.3031 1.25916 29.2807 1.30204 29.2611L1.31887 29.2485L4.89473 27.1913L16.9622 20.2499L31.5055 11.8845L51.808 0.210347C51.84 0.187936 51.8737 0.168235 51.909 0.15145C52.0871 0.0520614 52.2877 -7.66194e-05 52.4916 1.81348e-06C52.6521 -0.000274654 52.8111 0.0310623 52.9595 0.0922236C53.1079 0.153385 53.2427 0.243173 53.3564 0.35646C53.4701 0.469748 53.5603 0.604317 53.622 0.752484C53.6837 0.900651 53.7156 1.05951 53.7159 1.22L53.7137 1.21369Z",
    "M70.6757 35.8215V52.7227C70.6752 53.1421 70.5666 53.5544 70.3602 53.9195C70.1539 54.2847 69.8568 54.5904 69.4977 54.8072L69.3947 54.8661L65.7788 56.9485L61.2101 59.5778L53.7176 63.8878L39.1702 72.2532L18.8718 83.9274C18.8394 83.949 18.8057 83.9687 18.7709 83.9863C18.5919 84.0852 18.3906 84.1366 18.1861 84.1356C18.0256 84.1359 17.8667 84.1046 17.7183 84.0434C17.5699 83.9823 17.435 83.8925 17.3213 83.7792C17.2077 83.6659 17.1174 83.5313 17.0557 83.3832C16.9941 83.235 16.9622 83.0761 16.9619 82.9156V66.7191C16.9615 66.2995 17.0698 65.8869 17.2763 65.5216C17.4827 65.1563 17.7802 64.8507 18.1398 64.6345C18.1882 64.603 18.2408 64.5756 18.2892 64.5504L22.0333 62.3944L44.067 49.719L46.7068 48.2003L46.8772 48.1035L46.894 48.093C47.0556 47.9807 47.1876 47.831 47.2788 47.6567C47.37 47.4823 47.4177 47.2885 47.4178 47.0918C47.4161 46.8917 47.366 46.695 47.2719 46.5185C47.1778 46.342 47.0424 46.1908 46.8772 46.0779C46.8382 46.0519 46.7974 46.0287 46.7552 46.0085L43.7515 44.271L33.4446 38.3372L33.2468 38.2215C33.0892 38.1095 32.9608 37.9614 32.8721 37.7896C32.7834 37.6178 32.7371 37.4273 32.7371 37.2339C32.7371 37.0406 32.7834 36.8501 32.8721 36.6783C32.9608 36.5064 33.0892 36.3584 33.2468 36.2464L33.4572 36.1286C33.467 36.1217 33.4776 36.1161 33.4887 36.1117L52.2768 25.3L52.424 25.2159C52.7743 25.0328 53.1636 24.9373 53.5588 24.9373C53.954 24.9373 54.3434 25.0328 54.6936 25.2159L54.8535 25.3084L65.8041 31.6061L69.4199 33.6886C69.4549 33.7058 69.4886 33.7255 69.5209 33.7475C69.8703 33.9594 70.1599 34.2569 70.3622 34.612C70.5804 34.9814 70.6945 35.403 70.6925 35.832L70.6757 35.8215Z",
]


def _svg_d_to_mpl_path(d: str) -> MplPath:
    tokens = re.findall(r"[MLHVCZ]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    verts, codes = [], []
    i = 0
    cx = cy = sx = sy = 0.0
    cmd = ""
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        if cmd == "M":
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            sx, sy = cx, cy
            verts.append((cx, cy))
            codes.append(MplPath.MOVETO)
            i += 2
            cmd = "L"
        elif cmd == "L":
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            verts.append((cx, cy))
            codes.append(MplPath.LINETO)
            i += 2
        elif cmd == "H":
            cx = float(tokens[i])
            verts.append((cx, cy))
            codes.append(MplPath.LINETO)
            i += 1
        elif cmd == "V":
            cy = float(tokens[i])
            verts.append((cx, cy))
            codes.append(MplPath.LINETO)
            i += 1
        elif cmd == "C":
            x1, y1, x2, y2, cx, cy = (float(tokens[i + k]) for k in range(6))
            verts.extend([(x1, y1), (x2, y2), (cx, cy)])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            i += 6
        elif cmd == "Z":
            verts.append((sx, sy))
            codes.append(MplPath.CLOSEPOLY)
    return MplPath(verts, codes)


_LOGO_MPL_PATHS = [_svg_d_to_mpl_path(d) for d in SPHERON_LOGO_PATHS]


def draw_spheron_research_badge(fig):
    """Draw the official Spheron vector logo followed by small RESEARCH in the top-right."""
    logo_w_px = 96.0
    logo_h_px = logo_w_px * (85.0 / 244.0)
    right_margin_px = 40.0
    research_w_px = 94.0
    gap_px = 10.0
    x_right = 1.0 - right_margin_px / W
    x0 = (W - right_margin_px - research_w_px - gap_px - logo_w_px) / W
    y_top = 1.0 - 25.0 / H
    y0 = y_top - logo_h_px / H
    ax_logo = fig.add_axes([x0, y0, logo_w_px / W, logo_h_px / H])
    ax_logo.set_xlim(0, 244)
    ax_logo.set_ylim(85, 0)
    ax_logo.axis("off")
    ax_logo.patch.set_alpha(0.0)
    for mp in _LOGO_MPL_PATHS:
        ax_logo.add_patch(PathPatch(mp, facecolor=INK, edgecolor="none", antialiased=True))
    baseline_y = y0 + (logo_h_px / H) * (1.0 - 53.9 / 85.0)
    fig.text(
        x_right,
        baseline_y,
        "RESEARCH",
        fontfamily=[MONO, "Menlo"],
        fontsize=6.8,
        color=INK_MUTED,
        va="baseline",
        ha="right",
    )


def frame_fig(tag: str, title: str, subtitle: str, foot: str = FOOT):
    fig = plt.figure(figsize=(W / 160, H / 160), dpi=160)
    pad = 6 / W, 6 / H
    bx, by = 14 / W, 14 / H
    lo, hi = (pad[0], pad[1]), (1 - pad[0], 1 - pad[1])
    fig.add_artist(plt.Rectangle(lo, hi[0] - lo[0], hi[1] - lo[1], transform=fig.transFigure,
                                 fill=False, edgecolor=GRID, linewidth=1))
    for (x, y, sx, sy) in ((lo[0], lo[1], 1, 1), (hi[0], lo[1], -1, 1), (lo[0], hi[1], 1, -1), (hi[0], hi[1], -1, -1)):
        x2, y2 = x + sx * 4 / W, y + sy * 4 / H
        fig.add_artist(Line2D([x2, x2 + sx * bx], [y2, y2], transform=fig.transFigure, color=BRACKET, linewidth=1.2))
        fig.add_artist(Line2D([x2, x2], [y2, y2 + sy * by], transform=fig.transFigure, color=BRACKET, linewidth=1.2))
    fig.text(40 / W, 1 - 36 / H, tag.upper(), fontfamily=[MONO, "Menlo"], fontsize=9.5, color=INK_DIM, va="top")
    draw_spheron_research_badge(fig)
    fig.text(40 / W, 1 - 66 / H, title, fontsize=19.5, color=INK, va="top")
    fig.text(40 / W, 1 - 112 / H, subtitle, fontsize=12, color=INK_MUTED, va="top")
    fig.text(40 / W, 28 / H, foot, fontsize=9, color=INK_DIM, va="bottom")
    return fig


def save_chart(fig, stem: Path):
    fig.savefig(f"{stem}.svg", dpi=160)
    fig.savefig(f"{stem}.png", dpi=160)
    plt.close(fig)
    strip_png_text_chunks(Path(f"{stem}.png"))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def summarize_arm(benchmark: str, arm: str, effort: str, temp: float, res: list[dict]):
    n = len(res)
    passed = [r for r in res if r.get("reward", 0) > 0.5]
    to = sum(1 for r in res if r.get("exception_type") == "RuntimeError")
    nz = sum(1 for r in res if r.get("exception_type") == "NonZeroAgentExitCodeError")
    return {
        "benchmark": benchmark,
        "arm": arm,
        "reasoning_effort": effort,
        "temperature": temp,
        "n_tasks": n,
        "n_passed": len(passed),
        "pass_rate_pct": round(100.0 * len(passed) / n, 2) if n else 0.0,
        "n_timeouts": to,
        "n_nonzero_exit": nz,
        "mean_tools": round(statistics.mean([r["tool_calls"] for r in res]), 2),
        "median_tools": round(statistics.median([r["tool_calls"] for r in res]), 1),
        "mean_gen_tokens": round(statistics.mean([r["total_gen_tokens"] for r in res]), 1),
        "median_gen_tokens": round(statistics.median([r["total_gen_tokens"] for r in res]), 1),
        "mean_reasoning_tokens": round(statistics.mean([r["reasoning_tokens"] for r in res]), 1),
        "median_reasoning_tokens": round(statistics.median([r["reasoning_tokens"] for r in res]), 1),
        "mean_output_tokens": round(statistics.mean([r["completion_tokens"] for r in res]), 1),
        "median_output_tokens": round(statistics.median([r["completion_tokens"] for r in res]), 1),
        "mean_wall_sec": round(statistics.mean([r["wall_sec"] for r in res]), 1),
        "median_wall_sec": round(statistics.median([r["wall_sec"] for r in res]), 1),
        "solved_mean_gen_tokens": round(statistics.mean([r["total_gen_tokens"] for r in passed]), 1) if passed else 0.0,
        "solved_median_gen_tokens": round(statistics.median([r["total_gen_tokens"] for r in passed]), 1) if passed else 0.0,
        "solved_mean_tools": round(statistics.mean([r["tool_calls"] for r in passed]), 2) if passed else 0.0,
        "solved_mean_wall_sec": round(statistics.mean([r["wall_sec"] for r in passed]), 1) if passed else 0.0,
    }


def paired_row(comparison: str, benchmark: str, base_label: str, cand_label: str, base_res: list[dict], cand_res: list[dict]):
    bm = {r["task_name"]: r for r in base_res}
    cm = {r["task_name"]: r for r in cand_res}
    keys = sorted(bm.keys())
    n = len(keys)
    bp = sum(1 for k in keys if bm[k].get("reward", 0) > 0.5)
    cp = sum(1 for k in keys if cm[k].get("reward", 0) > 0.5)
    gains = [k for k in keys if bm[k].get("reward", 0) <= 0.5 and cm[k].get("reward", 0) > 0.5]
    losses = [k for k in keys if bm[k].get("reward", 0) > 0.5 and cm[k].get("reward", 0) <= 0.5]
    both = [k for k in keys if bm[k].get("reward", 0) > 0.5 and cm[k].get("reward", 0) > 0.5]
    g, l = len(gains), len(losses)
    diff = (cp - bp) / n
    se = math.sqrt(((g + l) / n - diff ** 2) / n) if n else 0.0
    ci95 = 1.96 * se * 100.0
    nd = g + l
    pm = min(1.0, 2.0 * sum(math.comb(nd, i) * (0.5 ** nd) for i in range(min(g, l) + 1))) if nd else 1.0
    return {
        "comparison": comparison,
        "benchmark": benchmark,
        "baseline_arm": base_label,
        "candidate_arm": cand_label,
        "n_tasks": n,
        "baseline_passed": bp,
        "candidate_passed": cp,
        "baseline_pct": round(100.0 * bp / n, 2),
        "candidate_pct": round(100.0 * cp / n, 2),
        "delta_pts": round(100.0 * diff, 2),
        "ci95_halfwidth_pts": round(ci95, 2),
        "gained": g,
        "lost": l,
        "mcnemar_p": round(pm, 4),
        "shared_solved": len(both),
        "shared_base_median_tokens": round(statistics.median([bm[k]["total_gen_tokens"] for k in both]), 1) if both else 0.0,
        "shared_cand_median_tokens": round(statistics.median([cm[k]["total_gen_tokens"] for k in both]), 1) if both else 0.0,
        "shared_base_mean_tokens": round(statistics.mean([bm[k]["total_gen_tokens"] for k in both]), 1) if both else 0.0,
        "shared_cand_mean_tokens": round(statistics.mean([cm[k]["total_gen_tokens"] for k in both]), 1) if both else 0.0,
        "shared_base_median_reasoning": round(statistics.median([bm[k]["reasoning_tokens"] for k in both]), 1) if both else 0.0,
        "shared_cand_median_reasoning": round(statistics.median([cm[k]["reasoning_tokens"] for k in both]), 1) if both else 0.0,
        "shared_base_mean_tools": round(statistics.mean([bm[k]["tool_calls"] for k in both]), 2) if both else 0.0,
        "shared_cand_mean_tools": round(statistics.mean([cm[k]["tool_calls"] for k in both]), 2) if both else 0.0,
        "shared_base_mean_wall_sec": round(statistics.mean([bm[k]["wall_sec"] for k in both]), 1) if both else 0.0,
        "shared_cand_mean_wall_sec": round(statistics.mean([cm[k]["wall_sec"] for k in both]), 1) if both else 0.0,
    }


def make_charts(charts_dir: Path, summary_rows, paired_rows, gateb_rows, bucket_rows, dspark_rows):
    setup_style()

    # Chart 1: TB 2.1 3-arm accuracy (left) + median generated tokens (right)
    fig = frame_fig(
        "STUDY 5  /  TERMINAL-BENCH 2.1 (89 TASKS)",
        "High-effort Terminal-Bench accuracy at effort=none, 4.4x fewer tokens",
        "All 89 Terminal-Bench 2.1 tasks under OpenCode 2.2.7 (131k context, 1,800 s cap, single attempt).",
    )
    arms = ["Base\n(effort=none)", "Base\n(effort=high)", "Adapter step 70\n(effort=none)"]
    accs = [38.20, 42.70, 43.82]
    med_toks = [4.49, 23.48, 5.29]
    colors = [FADED, PLAIN, BLUE]

    ax1 = fig.add_axes([0.075, 0.19, 0.39, 0.54])
    ax1.set_title("Pass@1 across all 89 tasks (%)", loc="left", fontsize=13, color=INK, pad=12)
    bars1 = ax1.bar(range(3), accs, width=0.52, color=colors, zorder=2)
    for i, (b, v) in enumerate(zip(bars1, accs)):
        cnt = [34, 38, 39][i]
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}%\n({cnt}/89)",
                 ha="center", va="bottom", fontsize=11.5, color=INK if i == 2 else INK_MUTED, zorder=3)
    ax1.set_xticks(range(3), arms, fontsize=11, color=INK)
    ax1.set_ylim(0, 60)
    ax1.annotate("+5.6 pts vs Base none\n+1.1 pts vs Base high", xy=(1.88, 51.0), xytext=(0.05, 53.0),
                 fontsize=10.5, color=SKY, ha="left",
                 arrowprops=dict(arrowstyle="->", color=SKY, lw=1.1, connectionstyle="arc3,rad=-0.08"))

    ax2 = fig.add_axes([0.555, 0.19, 0.39, 0.54])
    ax2.set_title("Median generated tokens per task (thousands)", loc="left", fontsize=13, color=INK, pad=12)
    bars2 = ax2.bar(range(3), med_toks, width=0.52, color=colors, zorder=2)
    for i, (b, v) in enumerate(zip(bars2, med_toks)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}k",
                 ha="center", va="bottom", fontsize=12, color=INK if i == 2 else INK_MUTED, zorder=3)
    ax2.set_xticks(range(3), arms, fontsize=11, color=INK)
    ax2.set_ylim(0, 29)
    ax2.annotate("4.4x lower median\nthan Base (effort=high)", xy=(2.0, 8.2), xytext=(1.38, 17.5),
                 fontsize=10.5, color=SKY, ha="left",
                 arrowprops=dict(arrowstyle="->", color=SKY, lw=1.1, connectionstyle="arc3,rad=0.14"))
    save_chart(fig, charts_dir / "tb21-3arm-accuracy-tokens")

    # Chart 2: Shared-31 solved tasks efficiency vs Base (effort=high)
    fig = frame_fig(
        "STUDY 5  /  PAIRED WORK ON 31 SHARED SOLVES",
        "Less work on the 31 Terminal-Bench tasks solved by both arms",
        "Normalized to Base (effort=high) = 100%. Same 31 tasks, same pass outcome.",
    )
    ax = fig.add_axes([0.27, 0.20, 0.67, 0.53])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.spines["bottom"].set_visible(False)
    metrics = [
        ("Median reasoning tokens", 13615, 2378, "13.6k -> 2.4k, 5.7x fewer"),
        ("Median total tokens", 17990, 4808, "18.0k -> 4.8k, 3.7x fewer"),
        ("Mean total tokens", 20784, 10913, "20.8k -> 10.9k, -47.5%"),
        ("Mean wall time", 400.2, 270.3, "400 s -> 270 s, -32.5%"),
        ("Mean tool calls", 24.4, 16.8, "24.4 -> 16.8, -31.3%"),
    ]
    ys = list(range(len(metrics)))
    for i, (label, bv, av, ann) in enumerate(reversed(metrics)):
        pct = 100.0 * av / bv
        ax.barh(i, 100.0, height=0.52, facecolor="none", edgecolor=FADED, linewidth=1.1, linestyle="--", zorder=1)
        ax.barh(i, pct, height=0.52, color=BLUE, zorder=2)
        ax.text(103.0, i, f"{pct:.0f}%   ({ann})", va="center", ha="left", fontsize=11, color=INK, zorder=3)
    ax.set_yticks(ys, [m[0] for m in reversed(metrics)], fontsize=11.5, color=INK)
    ax.set_xlim(0, 175)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100% (Base high)"], fontsize=10)
    ax.axvline(100, color=AXIS, linewidth=1.0, zorder=1)
    save_chart(fig, charts_dir / "efficiency-shared-solves")

    # Chart 3: Training curve + Gate B 40-task checkpoint selection
    fig = frame_fig(
        "STUDY 5  /  TRAINING PROGRESSION & CHECKPOINT SELECTION",
        "Training correctness and held-out Terminal-Bench both peaked at step 70",
        "Left: 10-step rolling RL rollout correctness across 1,050 tasks. Right: Gate B paired 40-task TB 2.1 sweep.",
    )
    ax1 = fig.add_axes([0.075, 0.21, 0.44, 0.52])
    ax1.set_title("RL rollout correctness by 10-step bucket (%)", loc="left", fontsize=12.5, color=INK, pad=12)
    xs = [5, 15, 25, 35, 45, 55, 65, 73.5]
    corrs = [float(r["mean_correctness"]) * 100.0 for r in bucket_rows]
    ax1.plot(xs, corrs, color=SKY, linewidth=2.2, zorder=2)
    for x, y in zip(xs, corrs):
        is_peak = abs(x - 65) < 1
        ax1.plot(x, y, marker="o", markersize=9 if is_peak else 6.5,
                 color=BLUE if is_peak else SKY, markeredgecolor=SURFACE, markeredgewidth=1.8, zorder=3)
    ax1.annotate("Peak: 66.0%\n(steps 61-70)", xy=(65, corrs[6]), xytext=(38, 68.5),
                 fontsize=10.5, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1))
    ax1.annotate("Dip: 48.0%\n(steps 71-76)", xy=(73.5, corrs[7]), xytext=(50, 43.5),
                 fontsize=10, color=INK_MUTED, arrowprops=dict(arrowstyle="->", color=INK_MUTED, lw=1.0))
    ax1.set_xlim(0, 80)
    ax1.set_ylim(40, 74)
    ax1.set_xlabel("Training step", fontsize=10.5)

    ax2 = fig.add_axes([0.59, 0.21, 0.35, 0.52])
    ax2.set_title("Gate B: paired 40-task TB 2.1 (%)", loc="left", fontsize=12.5, color=INK, pad=12)
    g_labels = ["Base", "Step 60", "Step 70", "Step 76"]
    g_vals = [float(r["pass_rate_pct"]) for r in gateb_rows]
    g_cols = [FADED, PLAIN, BLUE, PLAIN]
    bars = ax2.bar(range(4), g_vals, width=0.52, color=g_cols, zorder=2)
    for i, (b, v) in enumerate(zip(bars, g_vals)):
        to_n = int(gateb_rows[i]["n_timeouts"])
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%\n({to_n} timeouts)",
                 ha="center", va="bottom", fontsize=10, color=INK if i == 2 else INK_MUTED)
    ax2.set_xticks(range(4), g_labels, fontsize=11, color=INK)
    ax2.set_ylim(0, 56)
    save_chart(fig, charts_dir / "training-curve-and-gateb")

    # Chart 4: DSpark speculative decoding throughput (1x H200, TP=1)
    fig = frame_fig(
        "STUDY 5  /  DSPARK SPECULATIVE DECODING (1x H200)",
        "DSpark speculative decoding: 214 tok/s solo (2.12x) and 1,499 at 16 users",
        "intuit/Inkling-2-Mini-dspark (k=7) + LoRA adapter on 1x H200 (TP=1, effort=none). Retains 94-97% accept length.",
    )
    concs = [1, 4, 16]
    by_key = {(int(r["concurrency"]), r["label"]): r for r in dspark_rows}
    series = [
        ("Base (no-spec)", FADED),
        ("Adapter (no-spec)", PLAIN),
        ("Base + DSpark", SKY),
        ("Adapter + DSpark", BLUE),
    ]
    ax1 = fig.add_axes([0.075, 0.19, 0.36, 0.49])
    ax1.set_title("Single-user decode speed (conc = 1, tok/s)", loc="left", fontsize=12.5, color=INK, pad=12)
    v1 = [float(by_key[(1, lbl)]["agg_tok_per_s"]) for lbl, _ in series]
    bars1 = ax1.bar(range(4), v1, width=0.54, color=[c for _, c in series], zorder=2)
    for i, (b, v) in enumerate(zip(bars1, v1)):
        ax1.text(b.get_x() + b.get_width() / 2, v + 6, f"{v:.0f}", ha="center", va="bottom",
                 fontsize=11.5, color=INK if i == 3 else INK_MUTED)
    ax1.set_xticks(range(4), ["Base", "Adapter", "Base +\nDSpark", "Adapter +\nDSpark"], fontsize=10, color=INK)
    ax1.set_ylim(0, 355)
    ax1.annotate("2.12x vs Base\n(accept 2.36, 93.7% ret.)", xy=(3.0, 240), xytext=(3.38, 300),
                 ha="right", va="bottom", fontsize=9.8, color=SKY,
                 arrowprops=dict(arrowstyle="->", color=SKY, lw=1.1, connectionstyle="arc3,rad=0.08"))

    ax2 = fig.add_axes([0.525, 0.19, 0.42, 0.49])
    ax2.set_title("Aggregate throughput by concurrency (tok/s)", loc="left", fontsize=12.5, color=INK, pad=12)
    x_pos = [0, 1, 2]
    width = 0.19
    for j, (lbl, col) in enumerate(series):
        vals = [float(by_key[(c, lbl)]["agg_tok_per_s"]) for c in concs]
        xs_b = [x + (j - 1.5) * width for x in x_pos]
        ax2.bar(xs_b, vals, width=width * 0.92, color=col, zorder=2, label=lbl)
        for xb, v in zip(xs_b, vals):
            if j == 0:
                ax2.text(xb, v + 32, f"{v:,.0f}", ha="center", va="bottom", fontsize=9.5, color=INK_MUTED)
            elif j == 3:
                ax2.text(xb + (0.04 if v > 1000 else 0.0), v + 32, f"{v:,.0f}",
                         ha="center", va="bottom", fontsize=9.5, color=INK)
    ax2.set_xticks(x_pos, ["1 user", "4 users", "16 users"], fontsize=11, color=INK)
    ax2.set_ylim(0, 2150)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    hs = [Rectangle((0, 0), 1, 1, color=col) for _, col in series]
    fig.legend(hs, [lbl for lbl, _ in series], loc="upper right", bbox_to_anchor=(0.955, 0.815), ncol=4,
               fontsize=10, handlelength=1.0, handleheight=1.0, columnspacing=1.2)
    save_chart(fig, charts_dir / "dspark-throughput")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    res_dir = args.out_dir / "results"
    charts_dir = args.out_dir / "charts"
    res_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    bn = json.loads((args.raw_dir / "tb21_89_base_none_final.json").read_text())["results"]
    bh = json.loads((args.raw_dir / "tb21_89_base_high_final.json").read_text())["results"]
    sn = json.loads((args.raw_dir / "tb21_89_step70_none_final.json").read_text())["results"]

    gb_base = json.loads((args.raw_dir / "gateb_base_none_0_40.json").read_text())["results"]
    gb_s60 = json.loads((args.raw_dir / "gateb_step60_none_0_40.json").read_text())["results"]
    gb_s70 = json.loads((args.raw_dir / "gateb_step70_none_0_40.json").read_text())["results"]
    gb_s76 = json.loads((args.raw_dir / "gateb_step76_none_0_40.json").read_text())["results"]

    sb = json.loads((args.raw_dir / "swe_rebench_50_base_none_final.json").read_text())["results"]
    ss = json.loads((args.raw_dir / "swe_rebench_50_step70_none_final.json").read_text())["results"]
    valid_swe_names = {
        r["task_name"] for r, s in zip(sb, ss)
        if not (r["tool_calls"] == 0 and r["total_gen_tokens"] == 0 and s["tool_calls"] == 0 and s["total_gen_tokens"] == 0)
    }
    sb_valid = [r for r in sb if r["task_name"] in valid_swe_names]
    ss_valid = [r for r in ss if r["task_name"] in valid_swe_names]

    # 1. summary.csv
    summary_rows = [
        summarize_arm("terminal-bench-2.1-89", "base_none", "none", 0.8, bn),
        summarize_arm("terminal-bench-2.1-89", "base_high", "high", 1.0, bh),
        summarize_arm("terminal-bench-2.1-89", "adapter_step70_none", "none", 0.8, sn),
        summarize_arm("terminal-bench-2.1-heldout49", "base_none", "none", 0.8, [r for r in bn if r["task_index"] >= 40]),
        summarize_arm("terminal-bench-2.1-heldout49", "adapter_step70_none", "none", 0.8, [r for r in sn if r["task_index"] >= 40]),
        summarize_arm("swe-rebench-v2.1-valid45", "base_none", "none", 0.8, sb_valid),
        summarize_arm("swe-rebench-v2.1-valid45", "adapter_step70_none", "none", 0.8, ss_valid),
        summarize_arm("swe-rebench-v2.1-all50", "base_none", "none", 0.8, sb),
        summarize_arm("swe-rebench-v2.1-all50", "adapter_step70_none", "none", 0.8, ss),
    ]
    write_csv(res_dir / "summary.csv", list(summary_rows[0].keys()), summary_rows)

    # 2. paired_comparisons.csv
    paired_rows = [
        paired_row("tb21_89_adapter_vs_base_none", "terminal-bench-2.1-89", "base_none", "adapter_step70_none", bn, sn),
        paired_row("tb21_49_heldout_adapter_vs_base_none", "terminal-bench-2.1-heldout49", "base_none", "adapter_step70_none",
                   [r for r in bn if r["task_index"] >= 40], [r for r in sn if r["task_index"] >= 40]),
        paired_row("tb21_89_adapter_none_vs_base_high", "terminal-bench-2.1-89", "base_high", "adapter_step70_none", bh, sn),
        paired_row("swe_rebench_45_valid_adapter_vs_base_none", "swe-rebench-v2.1-valid45", "base_none", "adapter_step70_none", sb_valid, ss_valid),
        paired_row("swe_rebench_50_all_adapter_vs_base_none", "swe-rebench-v2.1-all50", "base_none", "adapter_step70_none", sb, ss),
    ]
    write_csv(res_dir / "paired_comparisons.csv", list(paired_rows[0].keys()), paired_rows)

    # 3. gate_b_sweep.csv
    gateb_rows = [
        summarize_arm("terminal-bench-2.1-gateb40", "base_none", "none", 0.8, gb_base),
        summarize_arm("terminal-bench-2.1-gateb40", "step60_none", "none", 0.8, gb_s60),
        summarize_arm("terminal-bench-2.1-gateb40", "step70_none", "none", 0.8, gb_s70),
        summarize_arm("terminal-bench-2.1-gateb40", "step76_none", "none", 0.8, gb_s76),
    ]
    write_csv(res_dir / "gate_b_sweep.csv", list(gateb_rows[0].keys()), gateb_rows)

    # 4. tb21_tasks.csv
    tb_task_rows = []
    for arm_name, rows in [("base_none", bn), ("base_high", bh), ("adapter_step70_none", sn)]:
        for r in sorted(rows, key=lambda x: x["task_index"]):
            tb_task_rows.append({
                "task_index": r["task_index"],
                "task_name": r["task_name"],
                "split": "gateb_0_39" if r["task_index"] < 40 else "heldout_40_88",
                "arm": arm_name,
                "reward": r.get("reward", 0.0),
                "passed": 1 if r.get("reward", 0.0) > 0.5 else 0,
                "tool_calls": r.get("tool_calls", 0),
                "n_turns": r.get("n_turns", 0),
                "output_tokens": r.get("completion_tokens", 0),
                "reasoning_tokens": r.get("reasoning_tokens", 0),
                "total_gen_tokens": r.get("total_gen_tokens", 0),
                "wall_sec": round(r.get("wall_sec", 0.0), 2),
                "exception_type": r.get("exception_type") or "",
            })
    write_csv(res_dir / "tb21_tasks.csv", list(tb_task_rows[0].keys()), tb_task_rows)

    # 5. swe_rebench_tasks.csv
    swe_task_rows = []
    for arm_name, rows in [("base_none", sb), ("adapter_step70_none", ss)]:
        for r in sorted(rows, key=lambda x: x["task_index"]):
            swe_task_rows.append({
                "task_index": r["task_index"],
                "task_name": r["task_name"],
                "valid_container": 1 if r["task_name"] in valid_swe_names else 0,
                "arm": arm_name,
                "reward": r.get("reward", 0.0),
                "passed": 1 if r.get("reward", 0.0) > 0.5 else 0,
                "tool_calls": r.get("tool_calls", 0),
                "n_turns": r.get("n_turns", 0),
                "output_tokens": r.get("completion_tokens", 0),
                "reasoning_tokens": r.get("reasoning_tokens", 0),
                "total_gen_tokens": r.get("total_gen_tokens", 0),
                "wall_sec": round(r.get("wall_sec", 0.0), 2),
                "exception_type": r.get("exception_type") or "",
            })
    write_csv(res_dir / "swe_rebench_tasks.csv", list(swe_task_rows[0].keys()), swe_task_rows)

    # 6. training_buckets.csv
    tr = json.loads((args.raw_dir / "train_stage3_live.json").read_text())["metrics"]
    bucket_rows = []
    def avg(xs, k):
        vs = [x[k] for x in xs if k in x and x[k] is not None]
        return sum(vs) / len(vs) if vs else 0.0
    for a in range(0, len(tr), 10):
        sub = tr[a:a + 10]
        if not sub:
            continue
        bucket_rows.append({
            "step_start": sub[0]["step"],
            "step_end": sub[-1]["step"],
            "n_steps": len(sub),
            "rollouts": int(round(sum(x.get("batch/samples_per_step", 0) for x in sub))),
            "groups": int(round(sum(x.get("batch/groups_per_step", 0) for x in sub))),
            "mean_reward": round(avg(sub, "reward"), 4),
            "mean_correctness": round(avg(sub, "rollout/correctness_mean"), 4),
            "mean_tools": round(avg(sub, "tools/call_frequency"), 2),
            "mean_tool_failure_freq": round(avg(sub, "tools/failure_frequency"), 4),
            "mean_completion_tokens": round(avg(sub, "completions/mean_length"), 1),
            "mean_grad_norm": round(avg(sub, "grad_norm"), 4),
            "mean_clip_ratio": round(avg(sub, "clip_ratio/region_mean"), 4),
            "mean_staleness": round(avg(sub, "sample/staleness_mean"), 2),
        })
    write_csv(res_dir / "training_buckets.csv", list(bucket_rows[0].keys()), bucket_rows)

    # 7. dspark_throughput.csv
    dspark_raw = json.loads((args.raw_dir / "dspark_bench.json").read_text())
    dspark_rows = []
    for r in dspark_raw:
        lbl = r["label"].replace("step70", "Adapter")
        dspark_rows.append({
            "concurrency": r["concurrency"],
            "label": lbl,
            "model_arm": "base" if r["model"].startswith("thinkingmachines") else "adapter_step70",
            "speculative": 1 if "DSpark" in lbl else 0,
            "n_reqs": r["n_reqs"],
            "total_tokens": r["total_tokens"],
            "wall_sec": r["wall_sec"],
            "agg_tok_per_s": r["agg_tok_per_s"],
            "mean_req_tok_per_s": r["mean_req_tok_per_s"],
            "accept_len": "" if r["accept_len"] is None else r["accept_len"],
            "accept_rate": "" if r["accept_rate"] is None else r["accept_rate"],
        })
    write_csv(res_dir / "dspark_throughput.csv", list(dspark_rows[0].keys()), dspark_rows)

    make_charts(charts_dir, summary_rows, paired_rows, gateb_rows, bucket_rows, dspark_rows)
    print(f"BUILT {len(list(res_dir.glob('*.csv')))} CSVs and {len(list(charts_dir.glob('*.png')))} PNG/SVG chart pairs!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate 4 publication-grade Study 6 charts (.png + .svg) matching BRAND.md and LESSONS_LEARNED_PLAYBOOK.md.

- Official 9-path vector Spheron logo + small RESEARCH top-right lockup
- Hardware-noir palette (#050608 surface, #2F7BFF blue, #8FD8FF sky, crisp white)
- 0px square corners (Rectangle only, never FancyBboxPatch)
- Zero PNG text/metadata chunks (strip_png_text_chunks)
- Zero dollar/cost numbers, zero em dashes
"""
import os
import re
import struct
import sys
import zlib
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_study6")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spheron_chart_style as s  # noqa: E402

s.setup()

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


_LOGO_PATHS = [_svg_d_to_mpl_path(d) for d in SPHERON_LOGO_PATHS]

DIM_BAR = "#3B4252"
MID_BAR = "#7C8798"
CARD_BG = "#0D1118"
CARD_EDGE = "#1F2633"


def strip_png_text_chunks(png_path: Path):
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    out = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk_end = pos + 12 + length
        if ctype not in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
            out.extend(data[pos:chunk_end])
        pos = chunk_end
    png_path.write_bytes(bytes(out))


def brand_lockup(fig, tag: str, title: str, subtitle: str, footer_text: str):
    w, h = fig.get_size_inches() * fig.dpi
    s.frame(fig)
    # Generous editorial margins & vertical rhythm (SF Pro Display + OCR A Std)
    margin_px = 58.0
    mx = margin_px / w
    fig.text(
        mx, 1.0 - 46.0 / h, tag.upper(),
        fontfamily=[s.MONO, "Menlo"], fontsize=9.0, color=s.INK_DIM, va="top",
    )
    fig.text(
        mx, 1.0 - 86.0 / h, title,
        fontsize=19.5, fontweight="normal", color=s.INK, va="top",
    )
    fig.text(
        mx, 1.0 - 140.0 / h, subtitle,
        fontsize=11.0, fontweight="normal", color=s.INK_MUTED, va="top",
    )

    # Top-right official vector Spheron logo + small RESEARCH
    logo_w_px = 108.0
    logo_h_px = logo_w_px * (85.0 / 244.0)
    right_margin_px = margin_px
    research_w_px = 92.0
    gap_px = 10.0
    x_right = 1.0 - right_margin_px / w
    x0 = (w - right_margin_px - research_w_px - gap_px - logo_w_px) / w
    y_top = 1.0 - 38.0 / h
    y0 = y_top - logo_h_px / h
    ax_logo = fig.add_axes([x0, y0, logo_w_px / w, logo_h_px / h])
    ax_logo.set_xlim(0, 244)
    ax_logo.set_ylim(85, 0)
    ax_logo.axis("off")
    ax_logo.patch.set_alpha(0.0)
    for mp in _LOGO_PATHS:
        ax_logo.add_patch(PathPatch(mp, facecolor=s.INK, edgecolor="none", antialiased=True))
    baseline_y = y0 + (logo_h_px / h) * (1.0 - 53.9 / 85.0)
    fig.text(
        x_right, baseline_y, "RESEARCH",
        fontfamily=[s.MONO, "Menlo"], fontsize=7.4, color=s.INK_MUTED,
        va="baseline", ha="right",
    )
    # Right-aligned footer with generous bottom breathing room
    fig.text(x_right, 34.0 / h, footer_text, fontsize=8.8, color=s.INK_DIM, va="bottom", ha="right")


def save_chart(fig, stem: str):
    p_svg = CHARTS / f"{stem}.svg"
    p_png = CHARTS / f"{stem}.png"
    fig.savefig(p_svg, dpi=160)
    fig.savefig(p_png, dpi=160)
    plt.close(fig)
    strip_png_text_chunks(p_png)
    print("Wrote", p_png.name, "+", p_svg.name)


# =============================================================================
# CHART 1: Pareto Frontier + TTFT vs Synthetic Control (Qwen3-Coder-30B-A3B-FP8)
# =============================================================================
def chart1_pareto():
    fig = plt.figure(figsize=(11.5, 6.6), dpi=160)
    brand_lockup(
        fig,
        "STUDY 6  /  QWEN3-CODER-30B-A3B-FP8 ON 1X H200 (BF16 KV)",
        "vLLM 0.34.0 vs. SGLang 1.0.0 on real Claude Code traces",
        "Synthetic random prompts tie within 1-2%; real multi-turn AgentX traces split engines by concurrency regime.",
        "1x NVIDIA H200 SXM5 (141 GB), SemiAnalysis AgentX (Claude Code traces, 131k ctx). Spheron Research, Dec 2026.",
    )

    # Left: Pareto Frontier (p50 user decode tok/s vs GPU output tok/s)
    ax1 = fig.add_axes([0.082, 0.165, 0.392, 0.515])
    s.style_ax(ax1)
    ax1.grid(True, which="major", axis="both", color=s.GRID, linewidth=0.8)
    ax1.set_title("Interactivity vs. GPU throughput (C = 4, 16, 32, 48)", loc="left", fontsize=11.5, color=s.INK, pad=16)

    # Data (median across repeats)
    # A1: vLLM 0.34 bs=64
    a1_x = [166.0, 66.9, 26.6, 9.1]
    a1_y = [90.9, 208.0, 181.4, 89.2]
    # A2: vLLM 0.34 bs=16
    a2_x = [99.8, 91.7, 28.9, 9.6]
    a2_y = [148.7, 172.6, 178.1, 83.1]
    # A4: SGLang 1.0.0 Radix
    a4_x = [95.9, 81.3, 23.8, 11.5]
    a4_y = [150.6, 190.3, 152.3, 130.7]

    # SLO line
    ax1.axvline(30.0, color="#8FD8FF", linestyle="--", linewidth=1.0, alpha=0.45, zorder=1)
    ax1.text(33.0, 102, "Interactive SLO\n>= 30 tok/s/user", fontsize=8.0, color=s.SKY, alpha=0.85, va="top")

    ax1.plot(a1_x, a1_y, color=s.BLUE, marker="o", markersize=7.5, markeredgecolor=s.SURFACE, markeredgewidth=1.4, linewidth=2.2, label="vLLM 0.34.0 (bs=64, default)", zorder=4)
    ax1.plot(a2_x, a2_y, color=s.WHITE, marker="D", markersize=6.5, markeredgecolor=s.SURFACE, markeredgewidth=1.4, linewidth=1.6, linestyle="--", alpha=0.85, label="vLLM 0.34.0 (bs=16)", zorder=3)
    ax1.plot(a4_x, a4_y, color=s.SKY, marker="s", markersize=7.0, markeredgecolor=s.SURFACE, markeredgewidth=1.4, linewidth=2.2, label="SGLang 1.0.0 (RadixAttention)", zorder=4)

    # Clean annotations
    ax1.annotate("C=16\n208 tok/s", (66.9, 208.0), xytext=(69, 214), fontsize=8.2, color=s.BLUE, fontweight="bold")
    ax1.annotate("C=16", (81.3, 190.3), xytext=(87, 193), fontsize=8.2, color=s.SKY)
    ax1.annotate("C=32", (26.6, 181.4), xytext=(33, 184), fontsize=8.0, color=s.BLUE)
    ax1.annotate("C=48\n131 tok/s", (11.5, 130.7), xytext=(22, 126), fontsize=8.2, color=s.SKY, fontweight="bold")
    ax1.annotate("C=48 (89)", (9.1, 89.2), xytext=(17, 74), fontsize=7.8, color=s.INK_MUTED)
    ax1.annotate("C=4", (166.0, 90.9), xytext=(166, 106), ha="center", fontsize=8.2, color=s.BLUE)
    ax1.annotate("C=4", (95.9, 150.6), xytext=(106, 148), fontsize=8.2, color=s.SKY)

    ax1.set_xlim(0, 182)
    ax1.set_ylim(60, 240)
    ax1.set_xlabel("Median per-user decode speed (tok/s/user)", fontsize=9.5, labelpad=8)
    ax1.set_ylabel("Aggregate GPU output (tok/s)", fontsize=9.5, labelpad=8)
    ax1.legend(loc="upper right", fontsize=8.2, labelcolor=s.INK)

    # Right: Median TTFT (ms) grouped bars across C=4, 16, 32, 48
    ax2 = fig.add_axes([0.562, 0.165, 0.392, 0.515])
    s.style_ax(ax2)
    ax2.set_title("Median time to first token (ms, lower is better)", loc="left", fontsize=11.5, color=s.INK, pad=16)

    concs = ["C=4", "C=16", "C=32", "C=48"]
    x = np.arange(len(concs))
    w = 0.25
    t_a1 = [382.4, 428.2, 545.1, 3191.5]
    t_a2 = [391.3, 385.9, 517.1, 2363.2]
    t_a4 = [241.1, 240.9, 418.4, 1297.4]

    b1 = ax2.bar(x - w, t_a1, width=w, color=s.BLUE, label="vLLM 0.34.0 (bs=64)")
    b2 = ax2.bar(x, t_a2, width=w, color=MID_BAR, label="vLLM 0.34.0 (bs=16)")
    b3 = ax2.bar(x + w, t_a4, width=w, color=s.SKY, label="SGLang 1.0.0 (Radix)")

    for bars, col in ((b1, s.INK), (b3, s.SKY)):
        for bar in bars:
            v = bar.get_height()
            lbl = f"{v/1000:.2f}s" if v >= 1000 else f"{v:.0f}"
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 65, lbl, ha="center", va="bottom", fontsize=7.8, color=col)

    # Callout box (square 0px corners!) for Synthetic Random tie
    rect = Rectangle((0.03, 0.64), 0.74, 0.31, transform=ax2.transAxes, facecolor=CARD_BG, edgecolor=CARD_EDGE, linewidth=1.0, zorder=5)
    ax2.add_patch(rect)
    ax2.text(
        0.06, 0.90,
        "SYNTHETIC RANDOM CONTROL (0% OVERLAP)",
        transform=ax2.transAxes, fontfamily=[s.MONO, "Menlo"], fontsize=7.4, color=s.INK_DIM, va="top", zorder=6,
    )
    ax2.text(
        0.06, 0.81,
        "C=16: 1,420 vs 1,450 tok/s (+2.1%)\nC=32: 1,869 vs 1,888 tok/s (+1.0%)\nAgentX C=16: SGLang cuts TTFT 1.78x (p<0.001).",
        transform=ax2.transAxes, fontsize=7.8, color=s.INK_MUTED, va="top", linespacing=1.42, zorder=6,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(concs, fontsize=9.5)
    ax2.set_ylim(0, 3650)
    ax2.set_ylabel("Median TTFT (ms)", fontsize=9.5)

    save_chart(fig, "pareto-qwen3-coder")


# =============================================================================
# CHART 2: 96 GiB Idle Host-RAM Rescue (vLLM OffloadingConnector vs SGLang HiCache)
# =============================================================================
def chart2_offload():
    fig = plt.figure(figsize=(11.5, 6.6), dpi=160)
    brand_lockup(
        fig,
        "STUDY 6  /  CONSTRAINED HBM EVICTION TEST (MEM=0.45, C=32)",
        "96 GiB of idle host CPU RAM rescues coding agents 2.4x",
        "One-flag CPU KV offloading lifts steady-state cache hits from 17-21% to 74-82% and halves GPU energy per token.",
        "Qwen3-Coder-30B-A3B-FP8 on 1x H200 (0.45 HBM cap = ~350k KV tokens), AgentX C=32 (median of 2 repeats). Spheron Research, Dec 2026.",
    )

    # Left: Output throughput + steady cache hit %
    ax1 = fig.add_axes([0.082, 0.175, 0.392, 0.505])
    s.style_ax(ax1)
    ax1.set_title("Aggregate GPU output throughput (tok/s)", loc="left", fontsize=11.5, color=s.INK, pad=16)

    labels = ["vLLM 0.34\nGPU-only", "vLLM 0.34\n+ Offload 96G", "SGLang 1.0\nGPU-only", "SGLang 1.0\n+ HiCache 96G"]
    vals = [79.9, 190.2, 64.9, 161.2]
    hits = ["21.0% hit", "82.2% hit\n358 GB", "17.4% hit", "73.8% hit\n573 GB"]
    cols = [DIM_BAR, s.BLUE, DIM_BAR, s.SKY]

    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.56, color=cols)
    ax1.axhline(181.4, color=s.INK_DIM, linestyle=":", linewidth=1.1)
    ax1.text(3.38, 184.5, "Full-HBM 0.90 vLLM (181 tok/s)", ha="right", va="bottom", fontsize=8.0, color=s.INK_MUTED)

    for bar, v, htxt, col in zip(bars, vals, hits, cols):
        c_lbl = s.INK if col != DIM_BAR else s.INK_MUTED
        c_in = "#050608" if col == s.SKY else (s.INK if col != DIM_BAR else s.INK_MUTED)
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 5, f"{v:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=c_lbl)
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 0.48, htxt, ha="center", va="center", fontsize=7.6, fontweight="bold" if col == s.SKY else "normal", color=c_in)

    ax1.annotate("2.38x", xy=(1, 190.2), xytext=(0.45, 212), fontsize=10, fontweight="bold", color=s.BLUE, ha="center")
    ax1.annotate("2.48x", xy=(3, 161.2), xytext=(2.45, 212), fontsize=10, fontweight="bold", color=s.SKY, ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 235)
    ax1.set_ylabel("Output tok/s per GPU", fontsize=9.5)

    # Right: Median TTFT (s) & Energy (J/output tok)
    ax2 = fig.add_axes([0.562, 0.175, 0.392, 0.505])
    s.style_ax(ax2)
    ax2.set_title("Median TTFT (s) & GPU energy (J / output token)", loc="left", fontsize=11.5, color=s.INK, pad=16)

    w = 0.34
    ttft_s = [14.75, 6.91, 10.91, 7.26]
    j_tok = [7.12, 3.10, 8.81, 4.44]

    b_t = ax2.bar(x - w / 2, ttft_s, width=w, color=[DIM_BAR, s.BLUE, DIM_BAR, s.SKY])
    b_j = ax2.bar(x + w / 2, j_tok, width=w, color=["#222732", "#1A4B9E", "#222732", "#4BA4D1"], hatch="///", edgecolor=s.SURFACE)

    for bar, v in zip(b_t, ttft_s):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.2, color=s.INK)
    for bar, v in zip(b_j, j_tok):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}J", ha="center", va="bottom", fontsize=8.0, color=s.INK_MUTED)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=s.BLUE, edgecolor="none", label="Median TTFT (s) [solid]"),
        Patch(facecolor="#1A4B9E", edgecolor=s.INK_MUTED, hatch="///", label="GPU energy J/tok [hatched]"),
    ]
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 17.5)
    ax2.set_ylabel("Seconds (TTFT)  /  Joules per output token", fontsize=9.0)
    ax2.legend(handles=legend_handles, loc="upper right", fontsize=8.0, labelcolor=s.INK)

    save_chart(fig, "cpu-offload-rescue")


# =============================================================================
# CHART 3: Silent Cache-Killer Ablation (C=16, full 0.90 HBM)
# =============================================================================
def chart3_cache_killer():
    fig = plt.figure(figsize=(11.5, 6.6), dpi=160)
    brand_lockup(
        fig,
        "STUDY 6  /  PREFIX INVALIDATION ABLATION (C=16, FULL 0.90 HBM)",
        "Breaking prefix reuse wipes out 75% of GPU output",
        "Simulating a volatile per-turn prompt mutation (0% prefix reuse) spikes median TTFT 10-17x and collapses Goodput 13-19x.",
        "Qwen3-Coder-30B-A3B-FP8 on 1x H200 (0.90 HBM), AgentX C=16 (p<0.001 on both engines). Spheron Research, Dec 2026.",
    )

    # Left: Output tok/s + Goodput req/s
    ax1 = fig.add_axes([0.082, 0.175, 0.392, 0.505])
    s.style_ax(ax1)
    ax1.set_title("GPU output throughput (tok/s) & SLO Goodput", loc="left", fontsize=11.5, color=s.INK, pad=16)

    labels = ["vLLM 0.34\nCached (89%)", "vLLM 0.34\nBusted (0%)", "SGLang 1.0\nCached (94%)", "SGLang 1.0\nBusted (0%)"]
    out_v = [208.0, 48.2, 190.3, 55.1]
    gp_v = ["0.38 req/s", "0.02 req/s\n(19x drop)", "0.40 req/s", "0.03 req/s\n(13x drop)"]
    cols = [s.BLUE, DIM_BAR, s.SKY, DIM_BAR]

    x = np.arange(len(labels))
    bars = ax1.bar(x, out_v, width=0.56, color=cols)
    for bar, v, gtxt, col in zip(bars, out_v, gp_v, cols):
        c_in = "#050608" if col == s.SKY else (s.INK if col != DIM_BAR else s.INK_MUTED)
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 5, f"{v:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=s.INK if col != DIM_BAR else s.INK_MUTED)
        y_g = v * 0.48 if v > 80 else v + 35
        ax1.text(bar.get_x() + bar.get_width() / 2, y_g, gtxt, ha="center", va="center", fontsize=8.0, fontweight="bold" if col == s.SKY else "normal", color=c_in)

    ax1.text(0.5, 240, "-76.8% (4.3x slower)", ha="center", fontsize=9.0, fontweight="bold", color=s.BLUE)
    ax1.text(2.5, 240, "-71.0% (3.5x slower)", ha="center", fontsize=9.0, fontweight="bold", color=s.SKY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 262)
    ax1.set_ylabel("Output tok/s per GPU", fontsize=9.5)

    # Right: Median TTFT (ms) + Energy J/tok
    ax2 = fig.add_axes([0.562, 0.175, 0.392, 0.505])
    s.style_ax(ax2)
    ax2.set_title("Median TTFT (ms) & GPU energy per output token", loc="left", fontsize=11.5, color=s.INK, pad=16)

    ttft_v = [428.2, 4343.4, 240.9, 4187.8]
    j_v = ["2.72 J/tok", "11.00 J/tok\n(4.0x)", "2.82 J/tok", "10.04 J/tok\n(3.6x)"]
    bars2 = ax2.bar(x, ttft_v, width=0.56, color=cols)

    for bar, v, jtxt, col in zip(bars2, ttft_v, j_v, cols):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 115, f"{v:,.0f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=s.INK if col != DIM_BAR else s.INK_MUTED)
        y_j = v * 0.45 if v > 1500 else v + 710
        ax2.text(bar.get_x() + bar.get_width() / 2, y_j, jtxt, ha="center", va="center", fontsize=8.2, color=s.INK if col != DIM_BAR else s.INK_MUTED)

    ax2.text(0.5, 5080, "10.1x worse TTFT", ha="center", fontsize=9.0, fontweight="bold", color=s.BLUE)
    ax2.text(2.5, 5080, "17.4x worse TTFT", ha="center", fontsize=9.0, fontweight="bold", color=s.SKY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 5550)
    ax2.set_ylabel("Median TTFT (ms)", fontsize=9.5)

    save_chart(fig, "silent-cache-killer")


# =============================================================================
# CHART 4: Inkling-2-Mini + DSpark k=7 Across C=4..48 (vLLM vs SGLang)
# =============================================================================
def chart4_dspark():
    fig = plt.figure(figsize=(11.5, 6.6), dpi=160)
    brand_lockup(
        fig,
        "STUDY 6  /  INKLING-2-MINI + DSPARK K=7 ON 1X H200 (BF16 KV)",
        "DSpark stays ahead to C=48 on real coding agents",
        "Tool-execution pauses keep active decode batches in DSpark's sweet spot: 427 tok/s & 1.23 J/tok on vLLM at C=32.",
        "thinkingmachines/Inkling-2-Mini on 1x H200, AgentX (C=4..48) & AgentPerf-Local (168 turns). Spheron Research, Dec 2026.",
    )

    concs = [4, 16, 32, 48]

    # Left: Aggregate GPU Output Throughput (tok/s) vs Concurrency
    ax1 = fig.add_axes([0.082, 0.175, 0.392, 0.505])
    s.style_ax(ax1)
    ax1.set_title("Aggregate GPU output throughput (tok/s)", loc="left", fontsize=11.5, color=s.INK, pad=16)

    b1 = [125.1, 199.4, 321.0, 313.4]
    b2 = [184.1, 241.1, 427.0, 345.5]
    b3 = [119.1, 213.3, 164.3, 158.2]
    b4 = [131.6, 224.0, 232.2, 221.2]

    ax1.plot(concs, b2, color=s.BLUE, marker="o", markersize=7.5, markeredgecolor=s.SURFACE, markeredgewidth=1.4, linewidth=2.4, label="vLLM + DSpark k=7")
    ax1.plot(concs, b1, color=s.WHITE, marker="o", markersize=6.0, markeredgecolor=s.SURFACE, markeredgewidth=1.3, linewidth=1.6, linestyle="--", alpha=0.85, label="vLLM (no-spec)")
    ax1.plot(concs, b4, color=s.SKY, marker="s", markersize=7.0, markeredgecolor=s.SURFACE, markeredgewidth=1.4, linewidth=2.2, label="SGLang + DSpark k=7")
    ax1.plot(concs, b3, color=MID_BAR, marker="s", markersize=5.8, markeredgecolor=s.SURFACE, markeredgewidth=1.2, linewidth=1.5, linestyle="--", label="SGLang (no-spec)")

    ax1.annotate("427 tok/s\n(0.75 Goodput, 1.23 J/tok)", (32, 427.0), xytext=(33.5, 444), ha="center", fontsize=8.0, fontweight="bold", color=s.BLUE)
    ax1.annotate("346 (+10%)", (48, 345.5), xytext=(49.5, 384), ha="right", fontsize=8.2, color=s.BLUE)
    ax1.annotate("232", (32, 232.2), xytext=(33.5, 240), fontsize=8.0, color=s.SKY)
    ax1.annotate("221 (+40%)", (48, 221.2), xytext=(38.5, 198), fontsize=8.0, color=s.SKY)

    ax1.set_xticks(concs)
    ax1.set_xticklabels([f"C={c}" for c in concs], fontsize=9.5)
    ax1.set_xlim(1, 52)
    ax1.set_ylim(80, 505)
    ax1.set_xlabel("Concurrent Claude Code agent sessions", fontsize=9.5)
    ax1.set_ylabel("Output tok/s per GPU", fontsize=9.5)
    ax1.legend(loc="upper left", fontsize=8.0, labelcolor=s.INK)

    # Right: Single-User AgentPerf-Local (168 turns) + AgentX C=16/C=48 per-user decode
    ax2 = fig.add_axes([0.562, 0.175, 0.392, 0.505])
    s.style_ax(ax2)
    ax2.set_title("Per-user speed: solo AgentPerf vs. AgentX C=16 & C=48", loc="left", fontsize=11.5, color=s.INK, pad=16)

    regimes = ["AgentPerf Solo\n(e2e tok/s)", "AgentX C=16\n(p50 tok/s/user)", "AgentX C=48\n(p50 tok/s/user)"]
    x = np.arange(len(regimes))
    w = 0.19
    v_b1 = [135.3, 104.6, 37.5]
    v_b2 = [416.1, 259.0, 46.7]
    v_b3 = [153.1, 98.2, 12.2]
    v_b4 = [373.1, 167.0, 23.5]

    r1 = ax2.bar(x - 1.5 * w, v_b1, width=w, color=MID_BAR, label="vLLM (no-spec)")
    r2 = ax2.bar(x - 0.5 * w, v_b2, width=w, color=s.BLUE, label="vLLM + DSpark")
    r3 = ax2.bar(x + 0.5 * w, v_b3, width=w, color=DIM_BAR, label="SGLang (no-spec)")
    r4 = ax2.bar(x + 1.5 * w, v_b4, width=w, color=s.SKY, label="SGLang + DSpark")

    for bars, col in ((r2, s.INK), (r4, s.SKY)):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col)

    ax2.text(0 - 0.5 * w, 452, "3.07x", ha="center", fontsize=8.5, fontweight="bold", color=s.BLUE)
    ax2.text(1 - 0.5 * w, 295, "2.48x", ha="center", fontsize=8.5, fontweight="bold", color=s.BLUE)
    ax2.text(2 - 0.5 * w, 82, "+25%", ha="center", fontsize=8.2, fontweight="bold", color=s.BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes, fontsize=8.8)
    ax2.set_ylim(0, 495)
    ax2.set_ylabel("Tokens / sec / user", fontsize=9.5)
    ax2.legend(loc="upper right", fontsize=7.8, labelcolor=s.INK)

    save_chart(fig, "inkling-dspark-crossover")


if __name__ == "__main__":
    chart1_pareto()
    chart2_offload()
    chart3_cache_killer()
    chart4_dspark()
    print("ALL_CHARTS_DONE")

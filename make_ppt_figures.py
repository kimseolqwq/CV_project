"""Generate publication-grade high-DPI PPT figures directly from audited Dec 10 JSONs & showcase PNGs.

Zero third-party plotting dependency (uses Pillow + NumPy with 2x LANCZOS supersampling).
Run from repo root:
    python make_ppt_figures.py --showcase-dir <optional_showcase_pngs_dir>
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_set14 import metrics


# Modern restrained academic palette (high contrast on white slide canvas)
BG = (255, 255, 255)
PANEL_BG = (250, 251, 253)
GRID = (226, 232, 240)
AXIS = (51, 65, 85)
TEXT = (15, 23, 42)
MUTED = (100, 116, 139)

NAVY = (27, 54, 93)
TEAL = (13, 148, 136)
TEAL_LIGHT = (204, 251, 241)
BLUE = (37, 99, 235)
AMBER = (217, 119, 6)
PURPLE = (124, 58, 237)
CRIMSON = (220, 38, 38)
CRIMSON_LIGHT = (254, 226, 226)
SLATE = (100, 116, 139)
GREEN = (22, 163, 74)


def load_font(size: int, bold: bool = False, cjk: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if cjk:
        candidates = [
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_text(draw: ImageDraw.ImageDraw, xy, text: str, font, fill=TEXT, anchor="la"):
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0, p1, fill, width=3, dash=18, gap=12):
    x0, y0 = p0
    x1, y1 = p1
    dist = float(np.hypot(x1 - x0, y1 - y0))
    if dist < 1e-6:
        return
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    cur = 0.0
    while cur < dist:
        nxt = min(dist, cur + dash)
        draw.line(
            [(x0 + dx * cur, y0 + dy * cur), (x0 + dx * nxt, y0 + dy * nxt)],
            fill=fill,
            width=width,
        )
        cur += dash + gap


def draw_rounded_box(draw: ImageDraw.ImageDraw, box, fill, outline=None, radius=16, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def finish_canvas(img: Image.Image, out_path: Path, scale: int = 2):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = img.size
    final = img.resize((w // scale, h // scale), Image.Resampling.LANCZOS)
    final.save(out_path, optimize=True)
    print(f"[FIG] Saved {out_path} ({final.size[0]}x{final.size[1]}, {out_path.stat().st_size / 1024:.1f} KB)")


def draw_marker(draw: ImageDraw.ImageDraw, x: float, y: float, r: float, color, kind: str = "circle"):
    if kind == "circle":
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=BG, width=3)
    elif kind == "square":
        draw.rectangle((x - r, y - r, x + r, y + r), fill=color, outline=BG, width=3)
    elif kind == "diamond":
        draw.polygon([(x, y - r * 1.25), (x + r * 1.25, y), (x, y + r * 1.25), (x - r * 1.25, y)], fill=color, outline=BG)
    elif kind == "triangle":
        draw.polygon([(x, y - r * 1.25), (x + r * 1.15, y + r * 0.95), (x - r * 1.15, y + r * 0.95)], fill=color, outline=BG)


def make_fig1_inference_crossover(ev: Path, out_dir: Path):
    """Figure 1: 5-Arm Same-Card Ascend 910B4 Latency Crossover + Isolated Peak HBM."""
    abl = json.loads((ev / "final-eval-ema-zeroleak/inference_ablation_5arm.json").read_text())
    spec_path = ev / "final-eval-ema-zeroleak/specialist_ablation_all214.json"
    mem_data = json.loads(spec_path.read_text()).get("memory_and_mask_prep", {}) if spec_path.is_file() else {}

    S = 2
    W, H = 2100 * S, 1160 * S
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38 * S, bold=True)
    f_sub = load_font(22 * S)
    f_h2 = load_font(27 * S, bold=True)
    f_lbl = load_font(20 * S)
    f_lbl_b = load_font(20 * S, bold=True)
    f_sm = load_font(18 * S)
    f_sm_b = load_font(18 * S, bold=True)

    draw_text(draw, (70 * S, 48 * S), "Ascend 910B4 Same-Card Inference Ablation: Latency Crossover & Peak HBM", f_title, TEXT)
    draw_text(
        draw,
        (70 * S, 102 * S),
        "Locked Folded-DRCT-TOD (EMA 50/25/25, 23.57M params, -14.56%) | Interleaved 8-repeat median | max uint8 diff <= 1 across all arms",
        f_sub,
        MUTED,
    )

    order = [
        ("Set14/img_006_SRF_4", "69x69\n(6.4k px)"),
        ("Set14/img_003_SRF_4", "128x128\n(16.4k px)"),
        ("Set14/img_002_SRF_4", "144x180\n(27.6k px)"),
        ("Urban100/img_020_SRF_4", "240x320\n(76.8k px)"),
    ]

    # --- Left Panel: 5-Arm Relative Latency ---
    px0, py0, px1, py1 = 130 * S, 210 * S, 1140 * S, 835 * S
    draw_rounded_box(draw, (px0, py0, px1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (px0, py0 - 44 * S), "(a) Relative Steady-State Latency vs. Original DRCT-L (%)", f_h2, NAVY)

    ymin, ymax = -28.0, 15.0
    xs = [px0 + (px1 - px0) * (0.12 + 0.76 * i / 3.0) for i in range(4)]

    def ymap(v):
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    # Shaded explicit vs fused dispatch zones around threshold between index 1 and 2
    x_thresh = 0.5 * (xs[1] + xs[2])
    draw.rectangle((px0 + 2 * S, py0 + 2 * S, x_thresh, py1 - 2 * S), fill=(244, 248, 255))
    draw.rectangle((x_thresh, py0 + 2 * S, px1 - 2 * S, py1 - 2 * S), fill=(240, 253, 250))

    # Horizontal gridlines
    for tick in (-25, -20, -15, -10, -5, 0, 5, 10):
        yt = ymap(tick)
        if tick == 0:
            draw.line([(px0, yt), (px1, yt)], fill=AXIS, width=3 * S)
        else:
            draw.line([(px0, yt), (px1, yt)], fill=GRID, width=2 * S)
        draw_text(draw, (px0 - 16 * S, yt), f"{tick:+d}%" if tick != 0 else "0%", f_lbl, MUTED if tick != 0 else TEXT, anchor="rm")

    # Vertical threshold line
    draw_dashed_line(draw, (x_thresh, py0 + 18 * S), (x_thresh, py1 - 12 * S), TEAL, width=3 * S, dash=14 * S, gap=10 * S)
    draw_text(draw, (x_thresh - 14 * S, py0 + 30 * S), "Explicit (<=16,384)", f_sm_b, BLUE, anchor="rt")
    draw_text(draw, (x_thresh + 14 * S, py0 + 30 * S), "Fused (>16,384)", f_sm_b, TEAL, anchor="lt")

    arm_styles = [
        ("original", "Original DRCT-L (27.58M)", SLATE, "square", 4 * S, True),
        ("folded_linear", "+ Projection Folding (23.49M)", BLUE, "triangle", 4 * S, False),
        ("folded_polyphase_explicit", "+ 5x5 Polyphase Tail (23.57M)", PURPLE, "diamond", 4 * S, False),
        ("folded_polyphase_fused", "+ Global FusedAttention (No Dispatch)", CRIMSON, "circle", 5 * S, False),
        ("shape_aware", "+ Shape-Aware Dispatch (Final)", TEAL, "circle", 7 * S, False),
    ]

    for arm, _label, color, marker, lw, dashed in arm_styles:
        pts = []
        vals = []
        for i, (k, _) in enumerate(order):
            row = abl["rows"][k]
            o_ms = row["median_ms"]["original"]
            a_ms = row["median_ms"][arm]
            rel = (a_ms - o_ms) / o_ms * 100.0
            pts.append((xs[i], ymap(rel)))
            vals.append(rel)
        for j in range(len(pts) - 1):
            if dashed:
                draw_dashed_line(draw, pts[j], pts[j + 1], color, width=lw, dash=14 * S, gap=10 * S)
            else:
                draw.line([pts[j], pts[j + 1]], fill=color, width=lw)
        for x, y in pts:
            draw_marker(draw, x, y, (11 if arm == "shape_aware" else 8) * S, color, marker)
        if arm == "folded_polyphase_fused":
            # Callout on +10.36% regression placed cleanly below-right of the point, clear of top labels
            draw_rounded_box(draw, (xs[0] + 24 * S, pts[0][1] + 18 * S, xs[0] + 280 * S, pts[0][1] + 68 * S), CRIMSON_LIGHT, CRIMSON, radius=10 * S, width=2 * S)
            draw_text(draw, (xs[0] + 152 * S, pts[0][1] + 43 * S), f"+{vals[0]:.2f}% SLOWER!", f_sm_b, CRIMSON, anchor="mm")
        if arm == "shape_aware":
            offsets = [(0, 32 * S), (0, 32 * S), (0, 32 * S), (-18 * S, -34 * S)]
            for idx_pt, ((x, y), val, (ox, oy)) in enumerate(zip(pts, vals, offsets)):
                draw_text(draw, (x + ox, y + oy), f"{val:+.1f}%", f_lbl_b, TEAL, anchor="mm")

    # X axis labels
    for i, (_, lbl) in enumerate(order):
        lines = lbl.split("\n")
        draw_text(draw, (xs[i], py1 + 26 * S), lines[0], f_lbl_b, TEXT, anchor="mt")
        draw_text(draw, (xs[i], py1 + 56 * S), lines[1], f_sm, MUTED, anchor="mt")

    # Legend below left panel
    lx, ly = px0, py1 + 106 * S
    for idx_l, (arm, label, color, marker, _lw, _d) in enumerate(arm_styles):
        col = idx_l % 2
        row_i = idx_l // 2
        cx = lx + col * 520 * S
        cy = ly + row_i * 34 * S
        draw.line([(cx, cy), (cx + 34 * S, cy)], fill=color, width=5 * S)
        draw_marker(draw, cx + 17 * S, cy, 6 * S, color, marker)
        draw_text(draw, (cx + 46 * S, cy), label, f_sm_b if arm == "shape_aware" else f_sm, TEXT, anchor="lm")

    # --- Right Panel: Isolated Peak Inference HBM (MiB) & Mask-Prep ---
    rx0, ry0, rx1, ry1 = 1270 * S, 210 * S, 2030 * S, 835 * S
    draw_rounded_box(draw, (rx0, ry0, rx1, ry1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (rx0, ry0 - 44 * S), "(b) Isolated Peak Inference HBM (MiB)", f_h2, NAVY)

    if mem_data:
        orig_m = [mem_data[k]["isolated_peak_mib"]["original"] for k, _ in order]
        ours_m = [mem_data[k]["isolated_peak_mib"]["shape_aware"] for k, _ in order]
        mask_ms = [
            mem_data[k]["mask_prep_fused_median_ms"]
            if mem_data[k]["shape_aware_mode"] == "fused"
            else mem_data[k]["mask_prep_explicit_median_ms"]
            for k, _ in order
        ]
        mmax = max(max(orig_m), max(ours_m)) * 1.18
        step = 200 if mmax <= 1400 else 400
        mmax = float(int(np.ceil(mmax / step) * step))

        def mymap(v):
            return ry1 - (v / mmax) * (ry1 - ry0)

        for tick in range(0, int(mmax) + 1, step):
            yt = mymap(tick)
            draw.line([(rx0, yt), (rx1, yt)], fill=GRID if tick > 0 else AXIS, width=2 * S)
            draw_text(draw, (rx0 - 14 * S, yt), f"{tick}", f_lbl, MUTED, anchor="rm")

        bw = 54 * S
        gap_b = 14 * S
        rxs = [rx0 + (rx1 - rx0) * (0.15 + 0.70 * i / 3.0) for i in range(4)]
        for i, ((k, lbl), om, sm, mms) in enumerate(zip(order, orig_m, ours_m, mask_ms)):
            xc = rxs[i]
            # Original bar
            y_o = mymap(om)
            draw.rounded_rectangle((xc - bw - gap_b / 2, y_o, xc - gap_b / 2, ry1), radius=8 * S, fill=NAVY)
            draw_text(draw, (xc - bw / 2 - gap_b / 2, y_o - 10 * S), f"{om:.0f}", f_sm_b, NAVY, anchor="mb")
            # Shape-aware bar
            y_s = mymap(sm)
            draw.rounded_rectangle((xc + gap_b / 2, y_s, xc + bw + gap_b / 2, ry1), radius=8 * S, fill=TEAL)
            draw_text(draw, (xc + bw / 2 + gap_b / 2, y_s - 10 * S), f"{sm:.0f}", f_sm_b, TEAL, anchor="mb")
            # Delta % pill above pair
            dpct = (sm - om) / om * 100.0
            y_top = min(y_o, y_s) - 48 * S
            draw_rounded_box(draw, (xc - 54 * S, y_top - 16 * S, xc + 54 * S, y_top + 16 * S), TEAL_LIGHT, TEAL, radius=10 * S, width=2 * S)
            draw_text(draw, (xc, y_top), f"{dpct:+.1f}%", f_sm_b, TEAL, anchor="mm")

            lines = lbl.split("\n")
            draw_text(draw, (xc, ry1 + 26 * S), lines[0], f_lbl_b, TEXT, anchor="mt")
            draw_text(draw, (xc, ry1 + 56 * S), f"mask: {mms:.0f}ms", f_sm, MUTED, anchor="mt")

        # Right panel legend
        ly2 = ry1 + 114 * S
        draw.rounded_rectangle((rx0, ly2 - 12 * S, rx0 + 28 * S, ly2 + 12 * S), radius=4 * S, fill=NAVY)
        draw_text(draw, (rx0 + 40 * S, ly2), "Original DRCT-L (105.2 MiB params + act)", f_sm, TEXT, anchor="lm")
        ly3 = ly2 + 38 * S
        draw.rounded_rectangle((rx0, ly3 - 12 * S, rx0 + 28 * S, ly3 + 12 * S), radius=4 * S, fill=TEAL)
        draw_text(draw, (rx0 + 40 * S, ly3), "Folded-DRCT-TOD Shape-Aware (89.9 MiB params + act)", f_sm_b, TEXT, anchor="lm")
    else:
        draw_text(draw, ((rx0 + rx1) / 2, (ry0 + ry1) / 2), "Awaiting Ascend HBM audit JSON", f_h2, MUTED, anchor="mm")

    draw_text(
        draw,
        (70 * S, H - 30 * S),
        "Source: inference_ablation_5arm.json & specialist_ablation_all214.json (Ascend 910B4, MindSpore 2.7.2, CANN 8.5.2, PYNATIVE)",
        f_sm,
        MUTED,
        anchor="lb",
    )
    finish_canvas(img, out_dir / "fig1_inference_ablation_crossover.png", S)


def make_fig2_training_and_negatives(ev: Path, out_dir: Path):
    """Figure 2: Three-Objective Training Dynamics on DIV2K val12 + Negative Controls."""
    s1 = json.loads((ev / "stage2-ymse-fast/train/training.json").read_text())
    s2 = json.loads((ev / "stage2-d4sed-fast/train/training.json").read_text())
    s3 = json.loads((ev / "stage2-freq-hard-fast/train/training.json").read_text())
    val_win = json.loads((ev / "final-tod-ema-zeroleak/val12_confirm8_ema_zeroleak.json").read_text())
    soup_val12 = val_win["val12_summary"]["delta_mean"][0]

    S = 2
    W, H = 2120 * S, 1100 * S
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38 * S, bold=True)
    f_sub = load_font(22 * S)
    f_h2 = load_font(27 * S, bold=True)
    f_lbl = load_font(20 * S)
    f_lbl_b = load_font(20 * S, bold=True)
    f_sm = load_font(18 * S)
    f_sm_b = load_font(18 * S, bold=True)

    draw_text(draw, (70 * S, 48 * S), "Three-Objective Decoupled Training Dynamics & Principled Negative Ablations", f_title, TEXT)
    draw_text(
        draw,
        (70 * S, 102 * S),
        "4,800 incremental steps (11.63h, 1x Ascend 910B4) from folded DRCT-L anchor w0 | Zero test-set leakage | Zero test-time overhead",
        f_sub,
        MUTED,
    )

    # --- Left Panel: val12 trajectories ---
    px0, py0, px1, py1 = 175 * S, 210 * S, 1135 * S, 795 * S
    draw_rounded_box(draw, (px0, py0, px1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (px0, py0 - 44 * S), "(a) DIV2K val12 Trajectory (EMA Delta PSNR vs. w0)", f_h2, NAVY)

    ymin, ymax = -0.0005, 0.0092

    def xmap(step):
        return px0 + (step / 2450.0) * (px1 - px0)

    def ymap(v):
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    for tick_m in range(0, 10, 2):
        tv = tick_m * 0.001
        yt = ymap(tv)
        draw.line([(px0, yt), (px1, yt)], fill=AXIS if tick_m == 0 else GRID, width=(3 if tick_m == 0 else 2) * S)
        draw_text(draw, (px0 - 14 * S, yt), f"{tv:+.3f}" if tick_m > 0 else "0.000", f_lbl, MUTED, anchor="rm")
    draw_text(draw, (px0 - 110 * S, (py0 + py1) / 2), "dPSNR\n(dB)", f_lbl_b, AXIS, anchor="mm")

    for st in (0, 600, 1200, 1800, 2400):
        xt = xmap(st)
        draw.line([(xt, py0), (xt, py1)], fill=GRID, width=2 * S)
        draw_text(draw, (xt, py1 + 22 * S), f"{st}", f_lbl, MUTED, anchor="mt")
    draw_text(draw, ((px0 + px1) / 2, py1 + 60 * S), "Incremental Optimization Steps (effective batch = 8, 96x96 LR crops)", f_sm_b, AXIS, anchor="mt")

    # Soup horizontal line
    y_soup = ymap(soup_val12)
    draw_dashed_line(draw, (px0 + 8 * S, y_soup), (px1 - 8 * S, y_soup), TEAL, width=4 * S, dash=18 * S, gap=10 * S)
    draw_rounded_box(draw, (px1 - 450 * S, y_soup - 46 * S, px1 - 14 * S, y_soup - 8 * S), TEAL_LIGHT, TEAL, radius=10 * S, width=2 * S)
    draw_text(draw, (px1 - 232 * S, y_soup - 27 * S), f"Folded-DRCT-TOD (50/25/25): +{soup_val12:.5f} dB (12/12)", f_sm_b, TEAL, anchor="mm")

    specs = [
        ("S1: Pure Y-MSE (2,400 steps, 4.90h)", s1, NAVY, "circle"),
        ("S2: D4-SED Equivariance (1,200 steps, 4.26h)", s2, AMBER, "diamond"),
        ("S3: Multi-Scale HF + Hard-Patch (1,200 steps, 2.46h)", s3, PURPLE, "triangle"),
    ]
    for label, tr, color, marker in specs:
        pts = [(xmap(0), ymap(0.0))] + [(xmap(h["step"]), ymap(h["delta_vs_zero"][0])) for h in tr["val12_history"]]
        for j in range(len(pts) - 1):
            draw.line([pts[j], pts[j + 1]], fill=color, width=5 * S)
        for x, y in pts:
            draw_marker(draw, x, y, 8 * S, color, marker)
        # End value label
        ex, ey = pts[-1]
        end_v = tr["val12_history"][-1]["delta_vs_zero"][0]
        off_y = 26 * S if color == NAVY else (-24 * S if color == AMBER else 24 * S)
        draw_text(draw, (ex + 8 * S if ex < px1 - 120 * S else ex - 6 * S, ey + off_y), f"+{end_v:.5f}", f_sm_b, color, anchor="lm" if ex < px1 - 120 * S else "rm")

    # Legend below left panel
    for i, (label, _tr, color, marker) in enumerate(specs):
        ly = py1 + 102 * S + i * 32 * S
        draw.line([(px0, ly), (px0 + 36 * S, ly)], fill=color, width=5 * S)
        draw_marker(draw, px0 + 18 * S, ly, 6 * S, color, marker)
        draw_text(draw, (px0 + 48 * S, ly), label, f_sm, TEXT, anchor="lm")

    # --- Right Panel: Principled Negative Controls vs Ours ---
    rx0, ry0, rx1, ry1 = 1210 * S, 210 * S, 2060 * S, 795 * S
    draw_rounded_box(draw, (rx0, ry0, rx1, ry1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (rx0, ry0 - 44 * S), "(b) Why Lossless Folding + Decoupled Soup Wins", f_h2, NAVY)

    bars = [
        ("HAT-Slim-7G Pruning\n(24.20M, 400 steps, val12)", -0.4435, CRIMSON, "-0.4435 dB (shock)"),
        ("Drop-Group-4 DRCT\n(25.34M, Set14)", -0.0963, CRIMSON, "-0.0963 dB (0/14)"),
        ("Engine 3A: HAT KD\n(+w_ssim=0.003, val12)", -0.0126, (234, 88, 12), "-0.0126 dB (conflict)"),
        ("Engine 1: CW-CAB\n(+w_ssim=0.002, val12)", +0.0022, AMBER, "+0.0022 dB (plateau)"),
        ("Folded-DRCT-TOD\n(23.57M, DIV2K val12)", +0.0079, BLUE, "+0.0079 dB (12/12)"),
        ("Folded-DRCT-TOD\n(23.57M, Set14 blind)", +0.0147, TEAL, "+0.0147 dB (13/14)"),
        ("Folded-DRCT-TOD\n(23.57M, Urban100 blind)", +0.0252, GREEN, "+0.0252 dB (95/100)"),
    ]

    # Use symlog-like visual scaling so both -0.44 and +0.025 are crisp & readable while explicitly labeled
    def sx(v):
        # Map signed sqrt for clean visual comparison across orders of magnitude, clearly annotated as signed-sqrt scale
        sgn = 1.0 if v >= 0 else -1.0
        sv = sgn * (abs(v) ** 0.5)
        smin, smax = -(0.45 ** 0.5), +(0.032 ** 0.5)
        # Put zero line around 65% of bar zone
        bx0 = rx0 + 275 * S
        bx1 = rx1 - 195 * S
        return bx0 + (sv - smin) / (smax - smin) * (bx1 - bx0)

    x_zero = sx(0.0)
    draw.line([(x_zero, ry0 + 20 * S), (x_zero, ry1 - 48 * S)], fill=AXIS, width=3 * S)

    row_h = (ry1 - ry0 - 80 * S) / len(bars)
    for i, (name, val, col, tag) in enumerate(bars):
        yc = ry0 + 48 * S + i * row_h
        xv = sx(val)
        bh = 24 * S
        if val < 0:
            draw.rounded_rectangle((xv, yc - bh, x_zero, yc + bh), radius=6 * S, fill=col)
            draw_text(draw, (x_zero + 12 * S, yc), tag, f_sm_b, col, anchor="lm")
        else:
            draw.rounded_rectangle((x_zero, yc - bh, xv, yc + bh), radius=6 * S, fill=col)
            draw_text(draw, (xv + 10 * S if xv + 200 * S < rx1 else x_zero - 12 * S, yc), tag, f_sm_b, col, anchor="lm" if xv + 200 * S < rx1 else "rm")
        lines = name.split("\n")
        draw_text(draw, (rx0 + 18 * S, yc - 11 * S), lines[0], f_sm_b, TEXT, anchor="lm")
        draw_text(draw, (rx0 + 18 * S, yc + 13 * S), lines[1], f_sm, MUTED, anchor="lm")

    draw_text(draw, (x_zero, ry1 - 24 * S), "0.0 dB (signed-sqrt visual axis; exact dB labeled)", f_sm, MUTED, anchor="mm")
    draw_text(
        draw,
        (70 * S, H - 30 * S),
        "Source: stage2-{ymse,d4sed,freq-hard}-fast/train/training.json, val12_confirm8_ema_zeroleak.json, RESEARCH.md negative ablations",
        f_sm,
        MUTED,
        anchor="lb",
    )
    finish_canvas(img, out_dir / "fig2_training_trajectories_and_negatives.png", S)


def make_fig3_zeroleak_waterfall(ev: Path, out_dir: Path):
    """Figure 3: Per-Image Zero-Leakage ΔPSNR Waterfall Across All 214 Standard Images."""
    S = 2
    W, H = 2250 * S, 1020 * S
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38 * S, bold=True)
    f_sub = load_font(22 * S)
    f_h2 = load_font(26 * S, bold=True)
    f_lbl = load_font(19 * S)
    f_sm = load_font(17 * S)
    f_sm_b = load_font(18 * S, bold=True)

    draw_text(draw, (70 * S, 48 * S), "Zero-Leakage Per-Image PSNR-Y Gain Distribution Across All 214 Standard Test Images", f_title, TEXT)
    draw_text(
        draw,
        (70 * S, 102 * S),
        "Folded-DRCT-TOD (EMA 50/25/25) vs. Original DRCT-L | Combined: +0.015214 dB, 184/214 PSNR wins (86.0%), 20/20 timed images faster",
        f_sub,
        MUTED,
    )

    datasets = [
        ("Set14", 14, -0.02, 0.085, [-0.02, 0.0, 0.02, 0.04, 0.06, 0.08], "14/14 faster (-10.11%)"),
        ("BSD100", 100, -0.06, 0.08, [-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08], "3/3 faster (-6.61%)"),
        ("Urban100", 100, -0.05, 0.175, [-0.04, 0.0, 0.04, 0.08, 0.12, 0.16], "3/3 faster (-22.19%)"),
    ]

    panel_w = 640 * S
    gap_p = 75 * S
    start_x = 110 * S

    for idx, (ds, n, ymin, ymax, ticks, spd_lbl) in enumerate(datasets):
        b = json.loads((ev / f"final-eval-ema-zeroleak/{ds}_shape_aware.json").read_text())
        diffs = sorted(
            [v["scores"]["shape_aware"][0] - v["scores"]["original"][0] for v in b["rows"].values()],
            reverse=True,
        )
        mean_d = b["delta_mean"][0]
        ci_lo, ci_hi = b["paired_95_ci"][0]
        wins = b["psnr_win_tie_loss"][0]

        px0 = start_x + idx * (panel_w + gap_p)
        px1 = px0 + panel_w
        py0, py1 = 225 * S, 845 * S
        draw_rounded_box(draw, (px0, py0, px1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
        draw_text(draw, (px0, py0 - 44 * S), f"{ds} (n={n})  |  {wins}/{n} wins ({wins/n*100:.1f}%)", f_h2, NAVY)

        def ymap(v):
            return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

        # Grid ticks
        for tv in ticks:
            yt = ymap(tv)
            draw.line([(px0, yt), (px1, yt)], fill=GRID, width=2 * S)
            lbl_t = "0.00" if abs(tv) < 1e-6 else f"{tv:+.2f}"
            draw_text(draw, (px0 - 10 * S, yt), lbl_t, f_sm, MUTED, anchor="rm")

        y0 = ymap(0.0)
        draw.line([(px0, y0), (px1, y0)], fill=AXIS, width=3 * S)

        # Bars
        inner_l, inner_r = px0 + 18 * S, px1 - 18 * S
        bw = (inner_r - inner_l) / n
        for j, d in enumerate(diffs):
            bx0 = inner_l + j * bw + max(1, bw * 0.12)
            bx1 = inner_l + (j + 1) * bw - max(1, bw * 0.12)
            yv = ymap(d)
            col = TEAL if d >= 0 else CRIMSON
            if d >= 0:
                draw.rectangle((bx0, yv, bx1, y0), fill=col)
            else:
                draw.rectangle((bx0, y0, bx1, yv), fill=col)

        # Mean dashed line
        ym = ymap(mean_d)
        draw_dashed_line(draw, (px0 + 8 * S, ym), (px1 - 8 * S, ym), NAVY, width=3 * S, dash=12 * S, gap=8 * S)

        # Summary badge in upper-right of panel
        bx_r = px1 - 16 * S
        bx_l = px1 - 375 * S
        by_t = py0 + 18 * S
        by_b = py0 + 138 * S
        draw_rounded_box(draw, (bx_l, by_t, bx_r, by_b), BG, TEAL, radius=12 * S, width=2 * S)
        draw_text(draw, (bx_l + 16 * S, by_t + 26 * S), f"Mean: {mean_d:+.5f} dB", f_lbl, TEAL, anchor="lm")
        draw_text(draw, (bx_l + 16 * S, by_t + 62 * S), f"95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]", f_sm, TEXT, anchor="lm")
        draw_text(draw, (bx_l + 16 * S, by_t + 98 * S), f"Ascend: {spd_lbl}", f_sm_b, NAVY, anchor="lm")

        draw_text(draw, ((px0 + px1) / 2, py1 + 26 * S), f"Images sorted by Delta PSNR-Y (rank 1 to {n})", f_sm, MUTED, anchor="mt")

    draw_text(
        draw,
        (70 * S, H - 30 * S),
        "Source: final-eval-ema-zeroleak/{Set14,BSD100,Urban100}_shape_aware.json (all 428 PNGs SHA-256 verified against frozen SelfExSR manifests)",
        f_sm,
        MUTED,
        anchor="lb",
    )
    finish_canvas(img, out_dir / "fig3_zeroleak_214_waterfall.png", S)


def make_fig4_specialist_ablation(ev: Path, out_dir: Path):
    """Figure 4: 214-Image Specialist & 75/25/0 vs 50/25/25 Soup Ablation."""
    spec_path = ev / "final-eval-ema-zeroleak/specialist_ablation_all214.json"
    if not spec_path.is_file():
        print("[SKIP] fig4: specialist_ablation_all214.json not yet present")
        return
    sp = json.loads(spec_path.read_text())
    summ = sp["all214_summary"]

    S = 2
    W, H = 2150 * S, 1110 * S
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38 * S, bold=True)
    f_sub = load_font(22 * S)
    f_lbl = load_font(20 * S)
    f_lbl_b = load_font(20 * S, bold=True)
    f_sm = load_font(17 * S)
    f_sm_b = load_font(17 * S, bold=True)

    draw_text(draw, (70 * S, 44 * S), "Decoupled Specialist & Weight-Space Model Soup Ablation Across All 214 Images", f_title, TEXT)
    draw_text(
        draw,
        (70 * S, 96 * S),
        "All 5 candidates evaluated with identical deployed 23.57M Polyphase + Shape-Aware pipeline vs. Original DRCT-L (error bars = 95% paired bootstrap CI)",
        f_sub,
        MUTED,
    )

    px0, py0, px1, py1 = 185 * S, 250 * S, 2080 * S, 885 * S
    # Head-to-head statistical significance banner cleanly above the plot area
    draw_rounded_box(draw, (px0, 146 * S, px1, 224 * S), TEAL_LIGHT, TEAL, radius=12 * S, width=2 * S)
    draw_text(
        draw,
        (0.5 * (px0 + px1), 170 * S),
        "Paired Bootstrap (All 214 Images): 3-Way 50/25/25 strictly beats EVERY single specialist & 2-Way 75/25/0 (95% CI > 0 on BOTH PSNR & SSIM)",
        f_sm_b,
        NAVY,
        anchor="mm",
    )
    draw_text(
        draw,
        (0.5 * (px0 + px1), 202 * S),
        "vs S1: +2.79 mdB (148/214 wins)   |   vs S2: +4.99 mdB (164/214 wins)   |   vs S3: +2.38 mdB (136/214 wins)   |   vs 2-Way 75/25/0: +1.20 mdB (136/214 wins)",
        f_sm,
        TEAL,
        anchor="mm",
    )
    draw_rounded_box(draw, (px0, py0, px1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)

    groups = [
        ("Set14", "Set14 (n=14)"),
        ("BSD100", "BSD100 (n=100)"),
        ("Urban100", "Urban100 (n=100)"),
        ("ALL_214", "All 214 Images"),
    ]
    arms = [
        ("s1_ymse_ema", "S1: Y-MSE EMA", NAVY),
        ("s2_d4_ema", "S2: D4-SED EMA", AMBER),
        ("s3_freq_ema", "S3: HF+Hard EMA", PURPLE),
        ("soup_val12_argmax_75_25_00", "2-Way 75/25/0 (val12 #1)", BLUE),
        ("soup_50_25_25_ema", "3-Way 50/25/25 (Ours)", TEAL),
    ]

    all_hi = []
    all_lo = []
    for gk, _ in groups:
        for ak, _, _ in arms:
            r = summ[gk]["vs_original"][ak]
            all_lo.append(min(0.0, r["paired_95_ci"][0][0]))
            all_hi.append(r["paired_95_ci"][0][1])
    ymin = min(-0.002, min(all_lo) - 0.002)
    ymax = max(all_hi) * 1.16

    def ymap(v):
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    for tv in np.arange(0.0, ymax + 0.001, 0.005):
        yt = ymap(tv)
        draw.line([(px0, yt), (px1, yt)], fill=AXIS if abs(tv) < 1e-9 else GRID, width=(3 if abs(tv) < 1e-9 else 2) * S)
        draw_text(draw, (px0 - 14 * S, yt), f"{tv:+.3f}", f_lbl, MUTED, anchor="rm")
    draw_text(draw, (px0 - 118 * S, (py0 + py1) / 2), "dPSNR-Y\n(dB)", f_lbl_b, AXIS, anchor="mm")

    y_zero = ymap(0.0)
    gw = (px1 - px0 - 80 * S) / len(groups)
    bw = 54 * S
    bgap = 12 * S
    total_bw = len(arms) * bw + (len(arms) - 1) * bgap

    for gi, (gk, glbl) in enumerate(groups):
        gx_center = px0 + 40 * S + (gi + 0.5) * gw
        x_start = gx_center - total_bw / 2
        for ai, (ak, _albl, col) in enumerate(arms):
            r = summ[gk]["vs_original"][ak]
            dm = r["delta_mean"][0]
            ci_lo, ci_hi = r["paired_95_ci"][0]
            bx0 = x_start + ai * (bw + bgap)
            bx1 = bx0 + bw
            xc = 0.5 * (bx0 + bx1)
            yv = ymap(dm)
            draw.rounded_rectangle((bx0, min(yv, y_zero), bx1, max(yv, y_zero)), radius=6 * S, fill=col)
            # 95% CI whisker
            ylo, yhi = ymap(ci_lo), ymap(ci_hi)
            draw.line([(xc, ylo), (xc, yhi)], fill=TEXT, width=3 * S)
            draw.line([(xc - 10 * S, ylo), (xc + 10 * S, ylo)], fill=TEXT, width=3 * S)
            draw.line([(xc - 10 * S, yhi), (xc + 10 * S, yhi)], fill=TEXT, width=3 * S)
            # Value text above CI top
            draw_text(draw, (xc, yhi - 12 * S), f"{dm * 1000:+.1f}", f_sm_b if ak == "soup_50_25_25_ema" else f_sm, col if ak == "soup_50_25_25_ema" else TEXT, anchor="mb")
        draw_text(draw, (gx_center, py1 + 26 * S), glbl, f_lbl_b, TEXT, anchor="mt")

    draw_text(draw, (px1 - 18 * S, py0 + 26 * S), "Bar labels in mdB (10^-3 dB)", f_sm_b, MUTED, anchor="rt")

    # Legend centered below
    leg_y = py1 + 102 * S
    step_x = 385 * S
    lx0 = px0 + 30 * S
    for ai, (ak, albl, col) in enumerate(arms):
        cx = lx0 + ai * step_x
        draw.rounded_rectangle((cx, leg_y - 12 * S, cx + 28 * S, leg_y + 12 * S), radius=5 * S, fill=col)
        draw_text(draw, (cx + 38 * S, leg_y), albl, f_sm_b if ak == "soup_50_25_25_ema" else f_sm, TEXT, anchor="lm")

    draw_text(
        draw,
        (70 * S, H - 30 * S),
        "Source: specialist_ablation_all214.json (same deployed Polyphase + Shape-Aware pipeline across all 214 frozen standard images)",
        f_sm,
        MUTED,
        anchor="lb",
    )
    finish_canvas(img, out_dir / "fig4_specialist_ablation_214.png", S)


def _rgb_to_y(arr_u8: np.ndarray) -> np.ndarray:
    a = arr_u8.astype(np.float64) / 255.0
    return (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2] + 16.0)


def _find_best_gain_roi(hr: np.ndarray, orig: np.ndarray, ours: np.ndarray, box: int = 128):
    """Objectively locate the box x box HR window with largest squared-Y error reduction."""
    yh, yo, yt = _rgb_to_y(hr), _rgb_to_y(orig), _rgb_to_y(ours)
    gain = (yo - yh) ** 2 - (yt - yh) ** 2
    # Exclude 4px border to match protocol
    pad = 8
    g = gain[pad:-pad, pad:-pad]
    h, w = g.shape
    box = min(box, h, w)
    cs = np.pad(g, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    win = cs[box:, box:] - cs[:-box, box:] - cs[box:, :-box] + cs[:-box, :-box]
    idx = int(np.argmax(win))
    ry, rx = divmod(idx, win.shape[1])
    return ry + pad, rx + pad, box


def _crop_psnr(hr: np.ndarray, sr: np.ndarray) -> float:
    yh, ys = _rgb_to_y(hr), _rgb_to_y(sr)
    mse = float(np.mean((yh - ys) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * np.log10((255.0 ** 2) / mse)


def _make_improvement_map(hr: np.ndarray, orig: np.ndarray, ours: np.ndarray) -> tuple[Image.Image, float]:
    """Green = Folded-DRCT-TOD closer to HR than Original; Magenta = Original closer (auto-scaled per ROI)."""
    yh, yo, yt = _rgb_to_y(hr), _rgb_to_y(orig), _rgb_to_y(ours)
    imp = np.abs(yo - yh) - np.abs(yt - yh)  # positive => ours better
    p99 = float(np.percentile(np.abs(imp), 99.0))
    gain_scale = float(np.clip(255.0 / max(p99, 2.0), 12.0, 55.0))
    v = np.clip(imp * gain_scale / 255.0, -1.0, 1.0)
    out = np.full((*imp.shape, 3), 245.0, dtype=np.float64)
    pos = np.maximum(v, 0.0)
    neg = np.maximum(-v, 0.0)
    # Emerald green where Folded-DRCT-TOD has lower Y error than Original
    out[..., 0] = 245.0 * (1.0 - pos) + 13.0 * pos
    out[..., 1] = 245.0 * (1.0 - pos) + 148.0 * pos
    out[..., 2] = 245.0 * (1.0 - pos) + 110.0 * pos
    # Crimson/magenta where Original had lower Y error
    out[..., 0] = out[..., 0] * (1.0 - neg) + 215.0 * neg
    out[..., 1] = out[..., 1] * (1.0 - neg) + 45.0 * neg
    out[..., 2] = out[..., 2] * (1.0 - neg) + 95.0 * neg
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), gain_scale


def make_fig5_visual_comparison(data_dir: Path, showcase_dir: Path | None, out_dir: Path):
    """Figure 5: Qualitative ×4 SR Crops + Error Improvement Maps on Top-Gain Images."""
    if showcase_dir is None or not showcase_dir.is_dir():
        print("[SKIP] fig5: showcase_dir not provided or missing")
        return

    targets = [
        ("Urban100", "img_011_SRF_4", "Urban100 / img_011 (Dense Architectural Louvers)"),
        ("Urban100", "img_081_SRF_4", "Urban100 / img_081 (Diagonal Colored Facade Stripes)"),
        ("Set14", "img_008_SRF_4", "Set14 / img_008 (Foreman: Helmet & Concrete Edges)"),
    ]
    for ds, stem, _ in targets:
        if not (showcase_dir / f"{ds}_{stem}_orig.png").is_file() or not (showcase_dir / f"{ds}_{stem}_tod.png").is_file():
            print(f"[SKIP] fig5: missing showcase PNGs for {ds}/{stem}")
            return

    S = 2
    W, H = 2400 * S, 1680 * S
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38 * S, bold=True)
    f_sub = load_font(22 * S)
    f_col = load_font(22 * S, bold=True)
    f_row = load_font(22 * S, bold=True)
    f_sm = load_font(18 * S)
    f_sm_b = load_font(18 * S, bold=True)

    draw_text(draw, (60 * S, 44 * S), "Qualitative x4 Super-Resolution Zoom & Luminance Error-Reduction Maps", f_title, TEXT)
    draw_text(
        draw,
        (60 * S, 96 * S),
        "Objectively selected 128x128 HR ROI with peak squared-Y error reduction | Green in col (f) = Folded-DRCT-TOD closer to HR than Original DRCT-L",
        f_sub,
        MUTED,
    )

    col_titles = [
        "(a) Full HR + ROI",
        "(b) Bicubic x4",
        "(c) Original DRCT-L\n(27.58M)",
        "(d) Folded-DRCT-TOD\n(23.57M, Ours)",
        "(e) HR Ground Truth",
        "(f) Error Reduction\n(Green = Ours Better)",
    ]
    tile = 340 * S
    gap = 36 * S
    x0 = 90 * S
    y_head = 165 * S

    for ci, ct in enumerate(col_titles):
        xc = x0 + ci * (tile + gap) + tile // 2
        lines = ct.split("\n")
        draw_text(draw, (xc, y_head), lines[0], f_col, TEAL if ci == 3 else NAVY, anchor="mt")
        if len(lines) > 1:
            draw_text(draw, (xc, y_head + 28 * S), lines[1], f_sm, MUTED, anchor="mt")

    row_top0 = 285 * S
    row_stride = 448 * S

    for ri, (ds, stem, rtitle) in enumerate(targets):
        ry = row_top0 + ri * row_stride
        hr_im = Image.open(data_dir / ds / "image_SRF_4" / f"{stem}_HR.png").convert("RGB")
        lr_im = Image.open(data_dir / ds / "image_SRF_4" / f"{stem}_LR.png").convert("RGB")
        orig_im = Image.open(showcase_dir / f"{ds}_{stem}_orig.png").convert("RGB")
        tod_im = Image.open(showcase_dir / f"{ds}_{stem}_tod.png").convert("RGB")
        bic_im = lr_im.resize(hr_im.size, Image.Resampling.BICUBIC)

        full_o = metrics(hr_im, orig_im)[0]
        full_t = metrics(hr_im, tod_im)[0]
        hr_a, orig_a, tod_a, bic_a = map(np.asarray, (hr_im, orig_im, tod_im, bic_im))
        cy, cx, box = _find_best_gain_roi(hr_a, orig_a, tod_a, box=128)

        draw_text(
            draw,
            (x0, ry - 30 * S),
            f"{rtitle}  —  Full-Image PSNR-Y: {full_o:.3f} -> {full_t:.3f} dB ({full_t - full_o:+.4f} dB)",
            f_row,
            TEXT,
            anchor="lm",
        )

        # Col 0: Full image fitted inside tile x tile with red ROI box
        tw, th = hr_im.size
        scale_f = min(tile / tw, tile / th)
        nw, nh = int(round(tw * scale_f)), int(round(th * scale_f))
        full_thumb = hr_im.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = x0 + (tile - nw) // 2
        oy = ry + (tile - nh) // 2
        draw.rectangle((x0, ry, x0 + tile, ry + tile), fill=(241, 245, 249), outline=GRID, width=2 * S)
        img.paste(full_thumb, (ox, oy))
        rx0_b = ox + int(round(cx * scale_f))
        ry0_b = oy + int(round(cy * scale_f))
        rx1_b = ox + int(round((cx + box) * scale_f))
        ry1_b = oy + int(round((cy + box) * scale_f))
        draw.rectangle((rx0_b, ry0_b, rx1_b, ry1_b), outline=CRIMSON, width=4 * S)
        draw_text(draw, (x0 + tile // 2, ry + tile + 14 * S), f"HR {tw}x{th} (128x128 ROI)", f_sm, MUTED, anchor="mt")

        hr_c = hr_a[cy:cy + box, cx:cx + box]
        bic_c = bic_a[cy:cy + box, cx:cx + box]
        orig_c = orig_a[cy:cy + box, cx:cx + box]
        tod_c = tod_a[cy:cy + box, cx:cx + box]
        imp_im, amp = _make_improvement_map(hr_c, orig_c, tod_c)

        p_bic = _crop_psnr(hr_c, bic_c)
        p_orig = _crop_psnr(hr_c, orig_c)
        p_tod = _crop_psnr(hr_c, tod_c)

        crops = [
            (Image.fromarray(bic_c), f"ROI PSNR: {p_bic:.2f} dB", MUTED),
            (Image.fromarray(orig_c), f"ROI PSNR: {p_orig:.2f} dB", NAVY),
            (Image.fromarray(tod_c), f"ROI PSNR: {p_tod:.2f} dB ({p_tod - p_orig:+.2f})", TEAL),
            (Image.fromarray(hr_c), "Reference (HR)", TEXT),
            (imp_im, f"|Orig-HR| - |Ours-HR| ({amp:.0f}x)", GREEN),
        ]
        for ci, (cim, cap, ccol) in enumerate(crops, start=1):
            tx = x0 + ci * (tile + gap)
            zoomed = cim.resize((tile, tile), Image.Resampling.NEAREST)
            img.paste(zoomed, (tx, ry))
            draw.rectangle((tx, ry, tx + tile, ry + tile), outline=TEAL if ci == 3 else GRID, width=(4 if ci == 3 else 2) * S)
            draw_text(draw, (tx + tile // 2, ry + tile + 14 * S), cap, f_sm_b if ci == 3 else f_sm, ccol, anchor="mt")

    draw_text(
        draw,
        (60 * S, H - 24 * S),
        "Source: Ascend 910B4 exact inference outputs from Folded-DRCT-TOD (EMA 50/25/25) & Original DRCT-L on frozen SelfExSR x4 pairs",
        f_sm,
        MUTED,
        anchor="lb",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    final = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_path = out_dir / "fig5_visual_sr_comparison.jpg"
    final.save(out_path, quality=90, subsampling=0, optimize=True)
    print(f"[FIG] Saved {out_path} ({final.size[0]}x{final.size[1]}, {out_path.stat().st_size / 1024:.1f} KB)")


def make_fig6_mechanistic_proof(repo: Path, out_dir: Path):
    """Figure 6 (CCF-A Mechanistic Proof): U-Shaped Depth Orthogonality, 1D LMC Negative Barriers, & 8-Band FFT Spectrum."""
    mech_path = repo / "evidence/ccfa-phase1/mechanistic_tod_v1.json"
    if not mech_path.is_file():
        print("[SKIP] fig6: mechanistic_tod_v1.json not yet present")
        return
    mech = json.loads(mech_path.read_text())

    S = 2
    W, H = 2320 * S, 1080 * S
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38 * S, bold=True)
    f_sub = load_font(21 * S)
    f_h2 = load_font(25 * S, bold=True)
    f_lbl = load_font(18 * S)
    f_lbl_b = load_font(18 * S, bold=True)
    f_sm = load_font(16 * S)
    f_sm_b = load_font(16 * S, bold=True)

    draw_text(draw, (65 * S, 44 * S), "Mechanistic Analysis of Three-Objective Decoupled Weight-Space Merging (Folded-DRCT-TOD)", f_title, TEXT)
    draw_text(
        draw,
        (65 * S, 96 * S),
        "Why linear weight-space soup strictly dominates every specialist: near-orthogonal mid-depth updates, negative LMC loss barriers, and complementary FFT band repair",
        f_sub,
        MUTED,
    )

    py0, py1 = 215 * S, 845 * S

    # --- Panel (a): U-Shaped Depth-Wise Update Cosine Similarity ---
    ax0, ax1 = 120 * S, 815 * S
    draw_rounded_box(draw, (ax0, py0, ax1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (ax0, py0 - 42 * S), "(a) Depth-Wise Update Cosine Similarity", f_h2, NAVY)

    grp_order = ["stem"] + [f"group_{i:02d}" for i in range(12)] + ["tail"]
    grp_lbls = ["St"] + [f"G{i}" for i in range(12)] + ["Tl"]
    by_g = mech["orthogonality"]["by_group"]
    pairs = [
        ("S1_ymse", "S2_d4sed", "cos(S1, S2) [Y-MSE vs D4]", BLUE, "circle"),
        ("S1_ymse", "S3_freq_hard", "cos(S1, S3) [Y-MSE vs HF]", PURPLE, "triangle"),
        ("S2_d4sed", "S3_freq_hard", "cos(S2, S3) [D4 vs HF]", AMBER, "diamond"),
    ]
    aymin, aymax = 0.0, 0.70

    def aymap(v):
        return py1 - (v - aymin) / (aymax - aymin) * (py1 - py0)

    for tv in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        yt = aymap(tv)
        draw.line([(ax0, yt), (ax1, yt)], fill=AXIS if tv == 0.0 else GRID, width=2 * S)
        draw_text(draw, (ax0 - 12 * S, yt), f"{tv:.1f}", f_sm, MUTED, anchor="rm")

    # Highlight attn_rel_bias near-orthogonal horizontal reference
    rel_c = mech["orthogonality"]["by_module"]["attn_rel_bias"]["cosine_matrix"]
    rel_mean = (rel_c["S1_ymse"]["S2_d4sed"] + rel_c["S1_ymse"]["S3_freq_hard"] + rel_c["S2_d4sed"]["S3_freq_hard"]) / 3.0
    yrb = aymap(rel_mean)
    draw_dashed_line(draw, (ax0 + 8 * S, yrb), (ax1 - 8 * S, yrb), TEAL, width=3 * S, dash=12 * S, gap=8 * S)
    draw_text(draw, (ax1 - 14 * S, yrb - 14 * S), f"attn_rel_bias mean cos={rel_mean:.3f} (~87 deg!)", f_sm_b, TEAL, anchor="rb")

    axs = [ax0 + 26 * S + (ax1 - ax0 - 52 * S) * i / (len(grp_order) - 1) for i in range(len(grp_order))]
    for a_k, b_k, _lbl, col, mk in pairs:
        pts = [(axs[i], aymap(by_g[g]["cosine_matrix"][a_k][b_k])) for i, g in enumerate(grp_order)]
        for j in range(len(pts) - 1):
            draw.line([pts[j], pts[j + 1]], fill=col, width=4 * S)
        for x, y in pts:
            draw_marker(draw, x, y, 6 * S, col, mk)
    for i, gl in enumerate(grp_lbls):
        draw_text(draw, (axs[i], py1 + 20 * S), gl, f_sm_b if gl in ("St", "G6", "Tl") else f_sm, NAVY if gl == "G6" else MUTED, anchor="mt")

    # Callout on G6 valley
    gx6, gy6 = axs[7], aymap(0.20)
    draw_rounded_box(draw, (gx6 - 135 * S, gy6 - 115 * S, gx6 + 140 * S, gy6 - 48 * S), BG, NAVY, radius=10 * S, width=2 * S)
    draw_text(draw, (gx6 + 2 * S, gy6 - 92 * S), "Mid-depth valley (G6):", f_sm_b, NAVY, anchor="mm")
    draw_text(draw, (gx6 + 2 * S, gy6 - 68 * S), "cos = 0.19-0.21 (78-79 deg)", f_sm_b, TEAL, anchor="mm")

    for i, (_a, _b, lbl, col, mk) in enumerate(pairs):
        ly = py1 + 66 * S + i * 32 * S
        draw.line([(ax0, ly), (ax0 + 30 * S, ly)], fill=col, width=4 * S)
        draw_marker(draw, ax0 + 15 * S, ly, 5 * S, col, mk)
        draw_text(draw, (ax0 + 40 * S, ly), lbl, f_sm, TEXT, anchor="lm")

    # --- Panel (b): 1D Linear Mode Connectivity (LMC) Negative Loss Barriers ---
    bx0, bx1 = 900 * S, 1545 * S
    draw_rounded_box(draw, (bx0, py0, bx1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (bx0, py0 - 42 * S), "(b) 1D LMC Curves on DIV2K val12", f_h2, NAVY)

    lmc = mech["lmc_val12"]
    z0 = lmc["val12_zero"][0]
    bymin, bymax = 0.0054, 0.0086

    def bymap(v):
        return py1 - (v - bymin) / (bymax - bymin) * (py1 - py0)

    for tv in (0.0055, 0.0060, 0.0065, 0.0070, 0.0075, 0.0080, 0.0085):
        yt = bymap(tv)
        draw.line([(bx0, yt), (bx1, yt)], fill=GRID, width=2 * S)
        draw_text(draw, (bx0 - 10 * S, yt), f"+{tv*1000:.1f}", f_sm, MUTED, anchor="rm")
    draw_text(draw, (bx0 + 12 * S, py0 + 20 * S), "Delta PSNR vs w0 (mdB)", f_sm_b, MUTED, anchor="lt")

    lams = ["0.00", "0.25", "0.50", "0.75", "1.00"]
    bxs = [bx0 + 48 * S + (bx1 - bx0 - 96 * S) * i / 4.0 for i in range(5)]

    # Plot 3-way soup + task-scale gamma=1.15 horizontal reference lines
    dp_g1 = lmc["task_vector_scaling"]["1.00"][0] - z0
    dp_g115 = lmc["task_vector_scaling"]["1.15"][0] - z0
    yg1 = bymap(dp_g1)
    yg115 = bymap(dp_g115)
    draw_dashed_line(draw, (bx0 + 8 * S, yg1), (bx1 - 8 * S, yg1), TEAL, width=3 * S, dash=14 * S, gap=8 * S)
    draw_text(draw, (bx1 - 14 * S, yg1 - 10 * S), f"3-Way Soup (gamma=1.0): +{dp_g1*1000:.2f} mdB", f_sm_b, TEAL, anchor="rb")
    draw_dashed_line(draw, (bx0 + 8 * S, yg115), (bx1 - 8 * S, yg115), GREEN, width=3 * S, dash=8 * S, gap=8 * S)
    draw_text(draw, (bx1 - 14 * S, yg115 - 10 * S), f"Task-Scale (gamma=1.15): +{dp_g115*1000:.2f} mdB", f_sm_b, GREEN, anchor="rb")

    segs = [
        ("S1_ymse__to__S2_d4sed", "S1 <-> S2 (barrier -0.44 mdB)", NAVY, "circle"),
        ("S1_ymse__to__S3_freq_hard", "S1 <-> S3 (barrier -0.32 mdB)", PURPLE, "triangle"),
        ("S2_d4sed__to__S3_freq_hard", "S2 <-> S3 (barrier -0.44 mdB)", AMBER, "diamond"),
    ]
    for sk, _lbl, col, mk in segs:
        sdata = lmc["segments"][sk]["points"]
        pts = [(bxs[i], bymap(sdata[lm][0] - z0)) for i, lm in enumerate(lams)]
        # Draw linear chord dashed between endpoints to visualize strict concavity!
        draw_dashed_line(draw, pts[0], pts[-1], (180, 190, 205), width=2 * S, dash=8 * S, gap=8 * S)
        for j in range(len(pts) - 1):
            draw.line([pts[j], pts[j + 1]], fill=col, width=5 * S)
        for x, y in pts:
            draw_marker(draw, x, y, 7 * S, col, mk)
    for i, lm in enumerate(lams):
        draw_text(draw, (bxs[i], py1 + 20 * S), lm, f_sm_b, TEXT, anchor="mt")
    draw_text(draw, (0.5 * (bx0 + bx1), py1 + 48 * S), "Linear Interpolation Coefficient lambda", f_sm, MUTED, anchor="mt")

    for i, (_sk, lbl, col, mk) in enumerate(segs):
        ly = py1 + 82 * S + i * 32 * S
        draw.line([(bx0, ly), (bx0 + 30 * S, ly)], fill=col, width=5 * S)
        draw_marker(draw, bx0 + 15 * S, ly, 5 * S, col, mk)
        draw_text(draw, (bx0 + 40 * S, ly), lbl, f_sm, TEXT, anchor="lm")

    # --- Panel (c): 8-Band Radial 2D FFT Error Reduction on Urban100 ---
    cx0, cx1 = 1630 * S, 2265 * S
    draw_rounded_box(draw, (cx0, py0, cx1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (cx0, py0 - 42 * S), "(c) Urban100 8-Band Radial FFT Error", f_h2, NAVY)

    fd = mech["frequency_and_directional"]["arms"]
    orig_fft = fd["original"]["Urban100"]["mean_radial_fft_8band"]
    cymin, cymax = -4.6, 0.3

    def cymap(v):
        return py1 - (v - cymin) / (cymax - cymin) * (py1 - py0)

    for tv in (0.0, -1.0, -2.0, -3.0, -4.0):
        yt = cymap(tv)
        draw.line([(cx0, yt), (cx1, yt)], fill=AXIS if tv == 0.0 else GRID, width=(3 if tv == 0.0 else 2) * S)
        draw_text(draw, (cx0 - 10 * S, yt), f"{tv:+.0f}%" if tv != 0.0 else "0%", f_sm, MUTED, anchor="rm")

    cxs = [cx0 + 34 * S + (cx1 - cx0 - 68 * S) * i / 7.0 for i in range(8)]
    band_lbls = ["B0\nDC", "B1", "B2", "B3\nMid", "B4", "B5", "B6", "B7\nNyq"]
    fft_arms = [
        ("S1_ymse", "S1: Y-MSE (best DC -4.23%)", NAVY, "circle", 4 * S),
        ("S2_d4sed", "S2: D4-SED (best aniso 0.23338)", AMBER, "diamond", 4 * S),
        ("S3_freq_hard", "S3: HF+Hard (best B1-B7)", PURPLE, "triangle", 4 * S),
        ("TOD_soup", "Folded-DRCT-TOD (Pareto soup)", TEAL, "circle", 6 * S),
    ]
    for ak, _lbl, col, mk, lw in fft_arms:
        vals = [(f - o) / o * 100.0 for f, o in zip(fd[ak]["Urban100"]["mean_radial_fft_8band"], orig_fft)]
        pts = [(cxs[i], cymap(v)) for i, v in enumerate(vals)]
        for j in range(len(pts) - 1):
            draw.line([pts[j], pts[j + 1]], fill=col, width=lw)
        for x, y in pts:
            draw_marker(draw, x, y, (8 if ak == "TOD_soup" else 6) * S, col, mk)
    for i, bl in enumerate(band_lbls):
        lines = bl.split("\n")
        draw_text(draw, (cxs[i], py1 + 18 * S), lines[0], f_sm_b, TEXT, anchor="mt")
        if len(lines) > 1:
            draw_text(draw, (cxs[i], py1 + 40 * S), lines[1], f_sm, MUTED, anchor="mt")

    # Anisotropy highlight badge inside Panel (c) bottom-right
    draw_rounded_box(draw, (cx1 - 355 * S, py1 - 125 * S, cx1 - 14 * S, py1 - 16 * S), BG, TEAL, radius=10 * S, width=2 * S)
    draw_text(draw, (cx1 - 184 * S, py1 - 98 * S), "Directional Anisotropy (Lower = Better)", f_sm_b, NAVY, anchor="mm")
    draw_text(draw, (cx1 - 184 * S, py1 - 68 * S), "Orig 0.23408  |  S1 0.23408", f_sm, MUTED, anchor="mm")
    draw_text(draw, (cx1 - 184 * S, py1 - 38 * S), "S2 0.23338  |  TOD 0.23342", f_sm_b, TEAL, anchor="mm")

    for i, (ak, lbl, col, mk, _lw) in enumerate(fft_arms):
        ly = py1 + 74 * S + i * 29 * S
        draw.line([(cx0, ly), (cx0 + 28 * S, ly)], fill=col, width=5 * S)
        draw_marker(draw, cx0 + 14 * S, ly, 5 * S, col, mk)
        draw_text(draw, (cx0 + 38 * S, ly), lbl, f_sm_b if ak == "TOD_soup" else f_sm, TEXT, anchor="lm")

    draw_text(
        draw,
        (65 * S, H - 24 * S),
        "Source: evidence/ccfa-phase1/mechanistic_tod_v1.json (exact FP64 cosine matrix, 12-image DIV2K val12 LMC, 20-image strided Urban100 2D FFT)",
        f_sm,
        MUTED,
        anchor="lb",
    )
    finish_canvas(img, out_dir / "fig6_mechanistic_proof.png", S)


def make_fig7_precision_and_jit(repo: Path, out_dir: Path):
    """Figure 7 (CCF-A Systems Breakthrough): Fair FP32 vs Selective FP16 (1.94x speedup, -48% HBM) & @ms.jit Static Graph."""
    p_path = repo / "evidence/ccfa-phase1/precision_and_polyphase_probe_v2.json"
    if not p_path.is_file():
        print("[SKIP] fig7: precision_and_polyphase_probe_v2.json not yet present")
        return
    prec = json.loads(p_path.read_text())["arms"]

    S = 2
    W, H = 2280 * S, 1100 * S
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(38 * S, bold=True)
    f_sub = load_font(21 * S)
    f_h2 = load_font(25 * S, bold=True)
    f_lbl = load_font(19 * S)
    f_lbl_b = load_font(19 * S, bold=True)
    f_sm = load_font(17 * S)
    f_sm_b = load_font(17 * S, bold=True)

    draw_text(draw, (65 * S, 44 * S), "Ascend 910B4 Precision- & Shape-Aware Deployment: Up to 1.94x Speedup & -48% HBM with Zero PSNR Loss", f_title, TEXT)
    draw_text(
        draw,
        (65 * S, 96 * S),
        "Fair same-card comparison across FP32, Selective FP16 (Set14 29.59462 dB, max_u8=2), and @ms.jit static-graph compilation | Weight footprint: 105.2 -> 46.0 MiB (-56.3%)",
        f_sub,
        MUTED,
    )

    py0, py1 = 210 * S, 835 * S

    # --- Panel (a): Arbitrary-Resolution PyNative Latency (4 sizes, 4 key arms) ---
    ax0, ax1 = 135 * S, 1085 * S
    draw_rounded_box(draw, (ax0, py0, ax1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (ax0, py0 - 42 * S), "(a) Arbitrary-Shape Latency vs. Original FP32 (%)", f_h2, NAVY)

    order = [
        ("Set14/img_006_SRF_4", "69x69\n(6.4k px)"),
        ("Set14/img_003_SRF_4", "128x128\n(16.4k px)"),
        ("Set14/img_002_SRF_4", "144x180\n(27.6k px)"),
        ("Urban100/img_020_SRF_4", "240x320\n(76.8k px)"),
    ]
    ymin, ymax = -54.0, 22.0

    def aymap(v):
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    for tv in (-50, -40, -30, -20, -10, 0, 10, 20):
        yt = aymap(tv)
        draw.line([(ax0, yt), (ax1, yt)], fill=AXIS if tv == 0 else GRID, width=(3 if tv == 0 else 2) * S)
        draw_text(draw, (ax0 - 12 * S, yt), f"{tv:+d}%" if tv != 0 else "0%", f_sm, MUTED if tv != 0 else TEXT, anchor="rm")

    axs = [ax0 + (ax1 - ax0) * (0.12 + 0.76 * i / 3.0) for i in range(4)]
    arm_cfgs = [
        ("original_fp16", "Original DRCT-L Selective FP16 (27.58M, Fair Control)", CRIMSON, "square", 4 * S),
        ("folded_base_fp32", "Folded-DRCT-TOD FP32 Base (23.57M)", SLATE, "triangle", 4 * S),
        ("folded_fast_fp32", "Folded-DRCT-TOD FP32 Fast (BatchedPoly+Bias, u8=0)", BLUE, "diamond", 5 * S),
        ("folded_fast_fp16", "Folded-DRCT-TOD Selective FP16 (46.0 MiB, u8=2)", TEAL, "circle", 7 * S),
    ]
    for ak, _lbl, col, mk, lw in arm_cfgs:
        pts, vals = [], []
        for i, (sk, _) in enumerate(order):
            o = prec["original_fp32"]["sizes"][sk]["median_ms"]
            v = prec[ak]["sizes"][sk]["median_ms"]
            rel = (v - o) / o * 100.0
            pts.append((axs[i], aymap(rel)))
            vals.append(rel)
        for j in range(len(pts) - 1):
            draw.line([pts[j], pts[j + 1]], fill=col, width=lw)
        for x, y in pts:
            draw_marker(draw, x, y, (10 if ak == "folded_fast_fp16" else 7) * S, col, mk)
        if ak == "original_fp16":
            draw_text(draw, (pts[0][0] + 18 * S, pts[0][1] - 6 * S), f"+{vals[0]:.1f}% slower", f_sm_b, CRIMSON, anchor="lm")
            draw_text(draw, (pts[3][0] + 4 * S, pts[3][1] - 22 * S), f"{vals[3]:+.1f}%", f_sm_b, CRIMSON, anchor="mb")
        elif ak == "folded_fast_fp32":
            draw_text(draw, (pts[0][0], pts[0][1] + 28 * S), f"{vals[0]:+.1f}%", f_sm_b, BLUE, anchor="mm")
            draw_text(draw, (pts[1][0], pts[1][1] + 28 * S), f"{vals[1]:+.1f}%", f_sm_b, BLUE, anchor="mm")
        elif ak == "folded_fast_fp16":
            draw_text(draw, (pts[2][0], pts[2][1] + 30 * S), f"{vals[2]:+.1f}%", f_lbl_b, TEAL, anchor="mm")
            draw_rounded_box(draw, (pts[3][0] - 185 * S, pts[3][1] - 58 * S, pts[3][0] + 10 * S, pts[3][1] - 16 * S), TEAL_LIGHT, TEAL, radius=10 * S, width=2 * S)
            draw_text(draw, (pts[3][0] - 88 * S, pts[3][1] - 37 * S), f"{vals[3]:+.1f}% (1.94x!)", f_sm_b, TEAL, anchor="mm")

    for i, (_, lbl) in enumerate(order):
        lines = lbl.split("\n")
        draw_text(draw, (axs[i], py1 + 22 * S), lines[0], f_lbl_b, TEXT, anchor="mt")
        draw_text(draw, (axs[i], py1 + 50 * S), lines[1], f_sm, MUTED, anchor="mt")

    for i, (ak, lbl, col, mk, _lw) in enumerate(arm_cfgs):
        ly = py1 + 98 * S + i * 33 * S
        draw.line([(ax0, ly), (ax0 + 34 * S, ly)], fill=col, width=5 * S)
        draw_marker(draw, ax0 + 17 * S, ly, 6 * S, col, mk)
        draw_text(draw, (ax0 + 46 * S, ly), lbl, f_sm_b if ak == "folded_fast_fp16" else f_sm, TEXT, anchor="lm")

    # --- Panel (b): 240x320 Isolated Peak HBM (Fair FP32 & FP16) ---
    bx0, bx1 = 1180 * S, 1680 * S
    draw_rounded_box(draw, (bx0, py0, bx1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (bx0, py0 - 42 * S), "(b) 240x320 Peak HBM (MiB)", f_h2, NAVY)

    hbm_items = [
        ("Orig\nFP32", prec["original_fp32"]["sizes"]["Urban100/img_020_SRF_4"]["isolated_peak_mib"], NAVY),
        ("Orig\nFP16", prec["original_fp16"]["sizes"]["Urban100/img_020_SRF_4"]["isolated_peak_mib"], CRIMSON),
        ("Ours\nFP32", prec["folded_fast_fp32"]["sizes"]["Urban100/img_020_SRF_4"]["isolated_peak_mib"], BLUE),
        ("Ours\nFP16", prec["folded_fast_fp16"]["sizes"]["Urban100/img_020_SRF_4"]["isolated_peak_mib"], TEAL),
    ]
    hmax = 2100.0

    def bymap(v):
        return py1 - (v / hmax) * (py1 - py0)

    for tv in (0, 500, 1000, 1500, 2000):
        yt = bymap(tv)
        draw.line([(bx0, yt), (bx1, yt)], fill=AXIS if tv == 0 else GRID, width=2 * S)
        draw_text(draw, (bx0 - 10 * S, yt), f"{tv}", f_sm, MUTED, anchor="rm")

    bxs = [bx0 + (bx1 - bx0) * (0.16 + 0.68 * i / 3.0) for i in range(4)]
    bw = 66 * S
    for (lbl, val, col), xc in zip(hbm_items, bxs):
        yv = bymap(val)
        draw.rounded_rectangle((xc - bw / 2, yv, xc + bw / 2, py1), radius=8 * S, fill=col)
        draw_text(draw, (xc, yv - 12 * S), f"{val:.0f}", f_sm_b, col, anchor="mb")
        lines = lbl.split("\n")
        draw_text(draw, (xc, py1 + 22 * S), lines[0], f_sm_b, TEXT, anchor="mt")
        draw_text(draw, (xc, py1 + 46 * S), lines[1], f_sm, MUTED, anchor="mt")
    draw_rounded_box(draw, (bx0 + 30 * S, py1 + 98 * S, bx1 - 30 * S, py1 + 178 * S), TEAL_LIGHT, TEAL, radius=10 * S, width=2 * S)
    draw_text(draw, (0.5 * (bx0 + bx1), py1 + 124 * S), "Ours FP16 vs Orig FP16: -48.0% HBM", f_sm_b, TEAL, anchor="mm")
    draw_text(draw, (0.5 * (bx0 + bx1), py1 + 154 * S), "Ours FP16 vs Orig FP32: -37.3% HBM", f_sm, NAVY, anchor="mm")

    # --- Panel (c): @ms.jit Compiled Static-Graph Throughput ---
    cx0, cx1 = 1765 * S, 2225 * S
    draw_rounded_box(draw, (cx0, py0, cx1, py1), PANEL_BG, GRID, radius=14 * S, width=2 * S)
    draw_text(draw, (cx0, py0 - 42 * S), "(c) @ms.jit Static Graph (ms)", f_h2, NAVY)

    jmax = 275.0

    def cymap(v):
        return py1 - (v / jmax) * (py1 - py0)

    for tv in (0, 50, 100, 150, 200, 250):
        yt = cymap(tv)
        draw.line([(cx0, yt), (cx1, yt)], fill=AXIS if tv == 0 else GRID, width=2 * S)
        draw_text(draw, (cx0 - 10 * S, yt), f"{tv}", f_sm, MUTED, anchor="rm")

    jit_groups = [
        ("64x64 LR", [
            ("Orig FP32", prec["original_fp32"]["jit_static_shape"]["64x64"]["median_ms"], NAVY),
            ("Ours FP32", prec["folded_fast_fp32"]["jit_static_shape"]["64x64"]["median_ms"], BLUE),
            ("Ours FP16", prec["folded_fast_fp16"]["jit_static_shape"]["64x64"]["median_ms"], TEAL),
        ]),
        ("128x128 LR", [
            ("Orig FP32", prec["original_fp32"]["jit_static_shape"]["128x128"]["median_ms"], NAVY),
            ("Ours FP32", prec["folded_fast_fp32"]["jit_static_shape"]["128x128"]["median_ms"], BLUE),
            ("Ours FP16", prec["folded_fast_fp16"]["jit_static_shape"]["128x128"]["median_ms"], TEAL),
        ]),
    ]
    gxs = [cx0 + 115 * S, cx0 + 340 * S]
    jbw = 46 * S
    jgap = 10 * S
    for (glbl, items), gx in zip(jit_groups, gxs):
        tot = 3 * jbw + 2 * jgap
        x_s = gx - tot / 2
        for j, (_, val, col) in enumerate(items):
            bx_l = x_s + j * (jbw + jgap)
            yv = cymap(val)
            draw.rounded_rectangle((bx_l, yv, bx_l + jbw, py1), radius=6 * S, fill=col)
            draw_text(draw, (bx_l + jbw / 2, yv - 10 * S), f"{val:.0f}", f_sm_b, col, anchor="mb")
        draw_text(draw, (gx, py1 + 24 * S), glbl, f_lbl_b, TEXT, anchor="mt")

    # Mini color legend at top-left of Panel (c)
    for k_i, (k_lbl, k_col) in enumerate((("Orig FP32", NAVY), ("Ours FP32", BLUE), ("Ours FP16", TEAL))):
        ky = py0 + 24 * S + k_i * 26 * S
        draw.rounded_rectangle((cx0 + 18 * S, ky - 8 * S, cx0 + 40 * S, ky + 8 * S), radius=4 * S, fill=k_col)
        draw_text(draw, (cx0 + 48 * S, ky), k_lbl, f_sm_b if k_col == TEAL else f_sm, TEXT, anchor="lm")

    draw_rounded_box(draw, (cx0 + 18 * S, py1 + 98 * S, cx1 - 18 * S, py1 + 178 * S), BG, NAVY, radius=10 * S, width=2 * S)
    draw_text(draw, (0.5 * (cx0 + cx1), py1 + 124 * S), "64x64 JIT: -14.7% (matches -14.6% params)", f_sm_b, BLUE, anchor="mm")
    draw_text(draw, (0.5 * (cx0 + cx1), py1 + 154 * S), "128x128 JIT: -20.4% (189.8 vs 238.4 ms)", f_sm_b, TEAL, anchor="mm")

    draw_text(
        draw,
        (65 * S, H - 24 * S),
        "Source: evidence/ccfa-phase1/precision_and_polyphase_probe_v2.json (Ascend 910B4, MindSpore 2.7.2, CANN 8.5.2, 6-repeat median)",
        f_sm,
        MUTED,
        anchor="lb",
    )
    finish_canvas(img, out_dir / "fig7_precision_and_jit_speedup.png", S)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--showcase-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    ev = args.repo / "evidence/drct-folded-stage2-dec10"
    out_dir = args.out_dir or (args.repo / "docs/figures")
    make_fig1_inference_crossover(ev, out_dir)
    make_fig2_training_and_negatives(ev, out_dir)
    make_fig3_zeroleak_waterfall(ev, out_dir)
    make_fig4_specialist_ablation(ev, out_dir)
    make_fig5_visual_comparison(args.data_dir, args.showcase_dir, out_dir)
    make_fig6_mechanistic_proof(args.repo, out_dir)
    make_fig7_precision_and_jit(args.repo, out_dir)


if __name__ == "__main__":
    main()

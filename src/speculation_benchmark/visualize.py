from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

ThemeName = Literal["light", "dark"]

_CAPABILITY_LABELS: dict[str, str] = {
    "coding": "Coding",
    "livecodebench": "LiveCodeBench",
    "swe_atlas_qna": "SWE-Atlas QnA",
    "swe-atlas-qna": "SWE-Atlas QnA",
    "multimodal": "Multimodal",
    "mmmu_pro": "MMMU-Pro",
    "mmmu-pro": "MMMU-Pro",
    "knowledge_work": "Knowledge Work",
    "aa_briefcase_lite": "AA-Briefcase-Lite",
    "aa-briefcase-lite": "AA-Briefcase-Lite",
    "smoke_coding": "Smoke Coding",
    "smoke_multimodal": "Smoke Multimodal",
}

_SPEC_TYPE_SHORT: dict[str, str] = {
    "draft-dflash": "dflash",
    "draft-mtp": "MTP",
    "draft-eagle3": "EAGLE-3",
    "draft-dspark": "dspark",
    "draft-simple": "draft",
    "ngram-mod": "ngram",
    "ngram-simple": "ngram",
}


@dataclass(frozen=True)
class Theme:
    name: ThemeName
    canvas_bg: str
    card_bg: str
    card_edge: str
    card_shadow: str
    text_primary: str
    text_secondary: str
    text_muted: str
    grid: str
    baseline_line: str
    pill_bg: str
    pill_edge: str
    palette: tuple[str, ...]
    heatmap_stops: tuple[str, ...]
    mem_base: str
    mem_extra: str


THEMES: dict[ThemeName, Theme] = {
    "light": Theme(
        name="light",
        canvas_bg="#F4F6FA",
        card_bg="#FFFFFF",
        card_edge="#E2E8F0",
        card_shadow="#CBD5E1",
        text_primary="#0F172A",
        text_secondary="#334155",
        text_muted="#64748B",
        grid="#EDF2F7",
        baseline_line="#94A3B8",
        pill_bg="#F1F5F9",
        pill_edge="#CBD5E1",
        palette=(
            "#2563EB",  # royal cobalt
            "#E11D48",  # crimson rose
            "#0D9488",  # deep teal
            "#D97706",  # warm amber
            "#7C3AED",  # electric violet
            "#059669",  # emerald
        ),
        heatmap_stops=("#EFF6FF", "#93C5FD", "#3B82F6", "#1D4ED8"),
        mem_base="#3B82F6",
        mem_extra="#F43F5E",
    ),
    "dark": Theme(
        name="dark",
        canvas_bg="#0B1120",
        card_bg="#111827",
        card_edge="#1F2937",
        card_shadow="#020617",
        text_primary="#F8FAFC",
        text_secondary="#CBD5E1",
        text_muted="#94A3B8",
        grid="#1E293B",
        baseline_line="#64748B",
        pill_bg="#1E293B",
        pill_edge="#334155",
        palette=(
            "#60A5FA",  # sky blue
            "#FB7185",  # coral rose
            "#2DD4BF",  # mint teal
            "#FBBF24",  # warm gold
            "#A78BFA",  # soft lavender
            "#34D399",  # emerald
        ),
        heatmap_stops=("#172554", "#0E7490", "#10B981", "#6EE7B7"),
        mem_base="#60A5FA",
        mem_extra="#FB7185",
    ),
}


def _configure_matplotlib(theme: Theme) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Cantarell", "Ubuntu", "Liberation Sans", "DejaVu Sans"],
            "axes.facecolor": theme.card_bg,
            "figure.facecolor": theme.canvas_bg,
            "savefig.facecolor": theme.canvas_bg,
            "axes.edgecolor": theme.card_edge,
            "axes.linewidth": 0.9,
            "text.color": theme.text_primary,
            "axes.labelcolor": theme.text_secondary,
            "xtick.color": theme.text_muted,
            "ytick.color": theme.text_muted,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.frameon": False,
        }
    )


def _format_capability(cap: str) -> str:
    key = cap.strip().lower()
    if key in _CAPABILITY_LABELS:
        return _CAPABILITY_LABELS[key]
    return cap.replace("_", " ").replace("-", " ").title()


def _short_spec_type(spec_type: str) -> str:
    key = spec_type.strip().lower()
    return _SPEC_TYPE_SHORT.get(key, spec_type)


def load_summary_rows(
    source: str | Path,
    *,
    model_filter: str | None = None,
    capabilities: list[str] | None = None,
    run_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load summary rows from a local run dir, summary.parquet, summary.json, or HF dataset repo."""
    source_str = str(source).strip()
    path = Path(source_str)
    rows: list[dict[str, Any]]

    if path.exists():
        if path.is_dir():
            parquet_path = path / "summary.parquet"
            json_path = path / "summary.json"
            if parquet_path.exists():
                from datasets import Dataset

                rows = [dict(r) for r in Dataset.from_parquet(str(parquet_path))]
            elif json_path.exists():
                rows = json.loads(json_path.read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(
                    f"Directory {path} does not contain summary.parquet or summary.json."
                )
        elif path.suffix.lower() == ".parquet":
            from datasets import Dataset

            rows = [dict(r) for r in Dataset.from_parquet(str(path))]
        elif path.suffix.lower() == ".json":
            loaded = json.loads(path.read_text(encoding="utf-8"))
            rows = loaded if isinstance(loaded, list) else loaded.get("summary", [])
        else:
            raise ValueError(f"Unsupported local file format: {path.suffix}")
    else:
        from datasets import load_dataset

        repo_id = source_str.removeprefix("hf:").strip()
        ds = load_dataset(repo_id, name="summary", split="train")
        rows = [dict(r) for r in ds]

    filtered: list[dict[str, Any]] = []
    cap_set = {c.strip() for c in capabilities} if capabilities else None
    run_set = {r.strip() for r in run_ids} if run_ids else None

    for row in rows:
        if model_filter:
            hay = f"{row.get('model_repo', '')} {row.get('model_quant', '')} {row.get('spec_type', '')}".lower()
            if model_filter.lower() not in hay:
                continue
        if cap_set is not None and str(row.get("capability", "")) not in cap_set:
            continue
        if run_set is not None and str(row.get("run_id", "")) not in run_set:
            continue
        filtered.append(row)

    if not filtered:
        raise ValueError(f"No summary rows matched source={source_str!r} with the given filters.")
    return filtered


def _full_model_name(row: dict[str, Any]) -> str:
    repo = str(row.get("model_repo") or "model")
    base = repo.split("/")[-1]
    quant = str(row.get("model_quant") or "").strip()
    if ":" in base:
        return base
    if quant and quant.lower() not in base.lower():
        return f"{base}:{quant}"
    return base


def _compact_model_labels(rows: list[dict[str, Any]]) -> tuple[str | None, dict[str, str]]:
    """Strip common repo prefix (e.g. `Qwen3-30B-GGUF:`) when comparing quants of the same model."""
    full_names = sorted({_full_model_name(r) for r in rows})
    if len(full_names) <= 1:
        return (full_names[0] if full_names else None), {n: n for n in full_names}

    # Check if all share `<repo_base>:<quant>` prefix
    bases = {n.split(":", 1)[0] for n in full_names if ":" in n}
    if len(bases) == 1 and all(":" in n for n in full_names):
        shared_base = next(iter(bases))
        return shared_base, {n: n.split(":", 1)[1] for n in full_names}
    return None, {n: n for n in full_names}


def _series_key_and_label(
    rows: list[dict[str, Any]],
) -> tuple[str | None, dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Group rows into concise readable chart series + compact model label lookup."""
    shared_base, compact_map = _compact_model_labels(rows)

    unique_models = {
        (_full_model_name(r), str(r.get("spec_type") or ""))
        for r in rows
        if int(r.get("draft_n_max") or 0) > 0
    }
    if not unique_models:
        unique_models = {(_full_model_name(r), "") for r in rows}
    multi_model = len(unique_models) > 1

    spec_by_group: dict[tuple[str, str], str] = {}
    for r in rows:
        if int(r.get("draft_n_max") or 0) > 0:
            spec_by_group[(_full_model_name(r), str(r.get("capability", "")))] = _short_spec_type(
                str(r.get("spec_type") or "")
            )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        full_m = _full_model_name(r)
        short_m = compact_map[full_m]
        cap = _format_capability(str(r.get("capability") or "unknown"))
        if multi_model:
            spec = spec_by_group.get((full_m, str(r.get("capability", ""))), "")
            label = f"{short_m} ({spec}) · {cap}" if spec else f"{short_m} · {cap}"
        else:
            label = cap
        grouped.setdefault(label, []).append(r)

    for label in grouped:
        grouped[label].sort(key=lambda r: int(r.get("draft_n_max") or 0))
    return shared_base, grouped, compact_map


def _create_card_panel(
    fig: Figure,
    rect: tuple[float, float, float, float],
    theme: Theme,
    *,
    title: str,
    subtitle: str | None = None,
    inner_left: float = 0.055,
    inner_right: float = 0.028,
    inner_top: float = 0.068,
    inner_bottom: float = 0.055,
) -> Axes:
    """Draw a rounded elevated card and return an Axes cleanly inset inside it."""
    x0, y0, w, h = rect

    # Soft shadow layer
    shadow = FancyBboxPatch(
        (x0 + 0.0025, y0 - 0.004),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        transform=fig.transFigure,
        facecolor=theme.card_shadow,
        edgecolor="none",
        alpha=0.22 if theme.name == "light" else 0.45,
        zorder=0,
    )
    fig.patches.append(shadow)

    # Main card surface
    card = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        transform=fig.transFigure,
        facecolor=theme.card_bg,
        edgecolor=theme.card_edge,
        linewidth=1.0,
        zorder=1,
    )
    fig.patches.append(card)

    # Panel title inside card header
    fig.text(
        x0 + 0.018,
        y0 + h - 0.026,
        title,
        fontsize=11.5,
        fontweight="bold",
        color=theme.text_primary,
        va="top",
        ha="left",
        zorder=5,
    )
    if subtitle:
        fig.text(
            x0 + 0.018,
            y0 + h - 0.050,
            subtitle,
            fontsize=8.4,
            color=theme.text_muted,
            va="top",
            ha="left",
            zorder=5,
        )

    ax = fig.add_axes(
        [
            x0 + inner_left,
            y0 + inner_bottom,
            max(0.05, w - inner_left - inner_right),
            max(0.05, h - inner_top - inner_bottom),
        ],
        zorder=3,
    )
    ax.set_facecolor(theme.card_bg)
    return ax


def _style_card_axes(ax: Axes, theme: Theme) -> None:
    ax.set_facecolor(theme.card_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme.card_edge)
    ax.spines["bottom"].set_color(theme.card_edge)
    ax.grid(axis="y", color=theme.grid, linestyle="-", linewidth=0.8, alpha=0.95, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=6)


def _repel_y_positions(
    ys: list[float],
    y_min: float,
    y_max: float,
    min_gap: float,
) -> list[float]:
    """Spread colliding y label positions cleanly while staying within [y_min, y_max]."""
    if len(ys) <= 1:
        return list(ys)
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = [ys[i] for i in order]

    for _ in range(12):
        moved = False
        for k in range(1, len(placed)):
            diff = placed[k] - placed[k - 1]
            if diff < min_gap:
                shift = (min_gap - diff) * 0.52
                placed[k - 1] -= shift
                placed[k] += shift
                moved = True
        for k in range(len(placed)):
            placed[k] = max(y_min, min(y_max, placed[k]))
        if not moved:
            break

    # Final upward/downward sweep if clamped at ceiling/floor
    for k in range(1, len(placed)):
        if placed[k] - placed[k - 1] < min_gap:
            placed[k] = placed[k - 1] + min_gap
    if placed[-1] > y_max:
        overflow = placed[-1] - y_max
        placed = [p - overflow for p in placed]
        for k in range(len(placed) - 2, -1, -1):
            if placed[k + 1] - placed[k] < min_gap:
                placed[k] = placed[k + 1] - min_gap

    out = [0.0] * len(ys)
    for idx, val in zip(order, placed):
        out[idx] = val
    return out


def _draw_acceptance_panel(
    ax: Axes,
    series_map: dict[str, list[dict[str, Any]]],
    theme: Theme,
    color_map: dict[str, str],
) -> None:
    _style_card_axes(ax, theme)
    all_x: list[int] = []
    clamped_effs: set[int] = set()
    n_series = len(series_map)
    dense = n_series >= 3

    # Collect points for collision-free labeling
    labels_by_x: dict[int, list[tuple[float, str, str]]] = {}
    end_labels: list[tuple[int, float, str, str]] = []

    for label, srows in series_map.items():
        pts = [
            r
            for r in srows
            if int(r.get("draft_n_max") or 0) > 0 and r.get("acceptance_rate") is not None
        ]
        if not pts:
            continue
        xs = [int(r["draft_n_max"]) for r in pts]
        ys = [float(r["acceptance_rate"]) * 100.0 for r in pts]
        effs = [int(r.get("effective_draft_n_max") or r["draft_n_max"]) for r in pts]
        all_x.extend(xs)
        color = color_map[label]

        if n_series <= 2:
            ax.fill_between(xs, ys, 0, color=color, alpha=0.09, zorder=1)

        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2.5,
            zorder=3,
            label=label,
        )

        for x, y, eff in zip(xs, ys, effs):
            is_clamped = eff != x
            if is_clamped:
                clamped_effs.add(eff)
            ax.scatter(
                [x],
                [y],
                s=58 if not is_clamped else 66,
                marker="D" if is_clamped else "o",
                facecolor=color,
                edgecolor=theme.card_bg,
                linewidth=1.8,
                zorder=4,
            )
            if not dense:
                txt = f"{y:.1f}%"
                labels_by_x.setdefault(x, []).append((y, txt, color))

        if dense:
            end_labels.append((xs[-1], ys[-1], f"{ys[-1]:.1f}%", color))

    ax.set_xlabel("Requested Draft Tokens (--spec-draft-n-max)", labelpad=6)
    ax.set_ylabel("Acceptance Rate (%)", labelpad=6)
    ax.set_ylim(0, 106)

    if all_x:
        uniq_x = sorted(set(all_x))
        ax.set_xticks(uniq_x)
        span = max(uniq_x) - min(uniq_x) if len(uniq_x) > 1 else 2
        right_pad = 0.24 * span if dense else 0.14 * span
        ax.set_xlim(min(uniq_x) - 0.12 * span, max(uniq_x) + right_pad)

        if dense and end_labels:
            x_end = max(uniq_x)
            y_targets = _repel_y_positions(
                [item[1] for item in end_labels],
                y_min=8.0,
                y_max=98.0,
                min_gap=7.2,
            )
            for (_, orig_y, txt, color), placed_y in zip(end_labels, y_targets):
                if abs(placed_y - orig_y) > 2.2:
                    ax.plot(
                        [x_end + 0.02 * span, x_end + 0.055 * span],
                        [orig_y, placed_y],
                        color=color,
                        linewidth=0.9,
                        alpha=0.55,
                        zorder=4,
                    )
                ax.text(
                    x_end + 0.065 * span,
                    placed_y,
                    txt,
                    va="center",
                    ha="left",
                    fontsize=8.3,
                    fontweight="bold",
                    color=color,
                    zorder=5,
                )
        else:
            for x_val, items in labels_by_x.items():
                y_targets = _repel_y_positions(
                    [it[0] + 4.5 for it in items],
                    y_min=8.0,
                    y_max=101.0,
                    min_gap=7.8,
                )
                for (_, txt, color), placed_y in zip(items, y_targets):
                    ax.text(
                        x_val,
                        placed_y,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                        color=color,
                        path_effects=[pe.withStroke(linewidth=2.4, foreground=theme.card_bg)],
                        zorder=5,
                    )

    if clamped_effs:
        eff_str = ", ".join(f"N={e}" for e in sorted(clamped_effs))
        ax.text(
            0.02,
            0.05,
            f"Diamond markers: clamped by engine to {eff_str}",
            transform=ax.transAxes,
            fontsize=8.0,
            color=theme.text_muted,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": theme.pill_bg,
                "edgecolor": theme.pill_edge,
                "linewidth": 0.7,
            },
            zorder=6,
        )


def _row_mean_tps(row: dict[str, Any]) -> float | None:
    val = row.get("mean_tps")
    if val is None:
        val = row.get("avg_predicted_per_second")
    return float(val) if isinstance(val, (int, float)) else None


def _row_pooled_tps(row: dict[str, Any]) -> float | None:
    val = row.get("pooled_tps")
    return float(val) if isinstance(val, (int, float)) else None


def _row_primary_speedup(row: dict[str, Any]) -> float | None:
    val = row.get("pooled_speedup_vs_baseline")
    if val is None:
        val = row.get("speedup_vs_baseline")
    return float(val) if isinstance(val, (int, float)) else None


def _draw_throughput_panel(
    ax: Axes,
    series_map: dict[str, list[dict[str, Any]]],
    theme: Theme,
    color_map: dict[str, str],
) -> None:
    from matplotlib.lines import Line2D

    _style_card_axes(ax, theme)
    all_x: list[int] = []
    max_y = 0.0
    n_series = len(series_map)
    dense = n_series >= 3
    has_pooled = any(
        _row_pooled_tps(r) is not None
        for srows in series_map.values()
        for r in srows
    )

    drawn_baselines: set[float] = set()
    baseline_labels: list[tuple[float, str, str]] = []
    labels_by_x: dict[int, list[tuple[float, str, str]]] = {}
    end_labels: list[tuple[int, float, str, str]] = []

    for label, srows in series_map.items():
        pts = [r for r in srows if _row_pooled_tps(r) is not None or _row_mean_tps(r) is not None]
        if not pts:
            continue
        xs = [int(r["draft_n_max"]) for r in pts]
        mean_ys = [_row_mean_tps(r) for r in pts]
        pooled_ys = [_row_pooled_tps(r) for r in pts]
        primary_ys = [
            (p if p is not None else m)
            for p, m in zip(pooled_ys, mean_ys)
        ]
        speedups = [_row_primary_speedup(r) for r in pts]

        all_x.extend(xs)
        for v in (*mean_ys, *pooled_ys):
            if v is not None:
                max_y = max(max_y, v)
        color = color_map[label]

        for x, y in zip(xs, primary_ys):
            if x == 0 and y is not None:
                rounded = round(y, 1)
                if rounded not in drawn_baselines:
                    drawn_baselines.add(rounded)
                    ax.axhline(
                        y,
                        color=theme.baseline_line,
                        linestyle="--",
                        linewidth=1.0,
                        alpha=0.55,
                        zorder=1,
                    )
                    baseline_labels.append((y, f"{y:.1f} base", theme.text_muted))

        if has_pooled:
            pooled_pairs = [(x, y) for x, y in zip(xs, pooled_ys) if y is not None]
            mean_pairs = [(x, y) for x, y in zip(xs, mean_ys) if y is not None]
            both_pairs = [
                (x, p, m)
                for x, p, m in zip(xs, pooled_ys, mean_ys)
                if p is not None and m is not None
            ]
            if both_pairs and n_series <= 3:
                ax.fill_between(
                    [t[0] for t in both_pairs],
                    [t[1] for t in both_pairs],
                    [t[2] for t in both_pairs],
                    color=color,
                    alpha=0.10,
                    zorder=1,
                )
            if mean_pairs:
                ax.plot(
                    [t[0] for t in mean_pairs],
                    [t[1] for t in mean_pairs],
                    color=color,
                    linestyle="--",
                    dashes=(4, 2.5),
                    linewidth=1.85,
                    alpha=0.80,
                    marker="s",
                    markersize=4.8,
                    markerfacecolor=theme.card_bg,
                    markeredgecolor=color,
                    markeredgewidth=1.5,
                    zorder=3,
                )
            if pooled_pairs:
                ax.plot(
                    [t[0] for t in pooled_pairs],
                    [t[1] for t in pooled_pairs],
                    color=color,
                    linestyle="-",
                    linewidth=2.5,
                    marker="o",
                    markersize=6.6,
                    markerfacecolor=color,
                    markeredgecolor=theme.card_bg,
                    markeredgewidth=1.8,
                    label=label,
                    zorder=4,
                )
        else:
            valid_mean = [(x, y) for x, y in zip(xs, mean_ys) if y is not None]
            ax.plot(
                [t[0] for t in valid_mean],
                [t[1] for t in valid_mean],
                color=color,
                linewidth=2.5,
                marker="o",
                markersize=6.8,
                markerfacecolor=color,
                markeredgecolor=theme.card_bg,
                markeredgewidth=1.8,
                label=label,
                zorder=3,
            )

        def _fmt_tps_label(p_val: float | None, m_val: float | None, spd_val: float | None) -> str:
            spd_txt = f" ({spd_val:.2f}×)" if isinstance(spd_val, (int, float)) else ""
            if p_val is not None and m_val is not None and abs(p_val - m_val) >= 0.15:
                return f"{p_val:.1f}p/{m_val:.1f}m{spd_txt}"
            val = p_val if p_val is not None else (m_val or 0.0)
            return f"{val:.1f}{spd_txt}"

        if dense:
            y_anchor = primary_ys[-1]
            if y_anchor is not None:
                txt = _fmt_tps_label(pooled_ys[-1], mean_ys[-1], speedups[-1])
                end_labels.append((xs[-1], y_anchor, txt, color))
        else:
            for x, p_val, m_val, spd in zip(xs, pooled_ys, mean_ys, speedups):
                if x == 0:
                    continue
                y_anchor = max(v for v in (p_val, m_val) if v is not None)
                txt = _fmt_tps_label(p_val, m_val, spd)
                labels_by_x.setdefault(x, []).append((y_anchor, txt, color))

    ax.set_xlabel("Draft Tokens (0 = No-Speculation Baseline)", labelpad=6)
    ax.set_ylabel("Decode Speed (tokens / sec)", labelpad=6)
    y_top = max(10.0, max_y * 1.20)
    ax.set_ylim(0, y_top)

    if has_pooled:
        style_handles = [
            Line2D(
                [0],
                [0],
                color=theme.text_secondary,
                linestyle="-",
                lw=2.2,
                marker="o",
                markersize=5.6,
                markerfacecolor=theme.text_secondary,
                markeredgecolor=theme.card_bg,
                markeredgewidth=1.2,
                label="Pooled TPS",
            ),
            Line2D(
                [0],
                [0],
                color=theme.text_secondary,
                linestyle="--",
                dashes=(3, 2),
                lw=1.7,
                alpha=0.85,
                marker="s",
                markersize=4.6,
                markerfacecolor=theme.card_bg,
                markeredgecolor=theme.text_secondary,
                markeredgewidth=1.3,
                label="Mean TPS",
            ),
        ]
        ax.legend(
            handles=style_handles,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.13),
            ncol=2,
            fontsize=8.0,
            handlelength=2.4,
            columnspacing=1.1,
            frameon=False,
        )

    if all_x:
        uniq_x = sorted(set(all_x))
        ax.set_xticks(uniq_x)
        span = max(uniq_x) - min(uniq_x) if len(uniq_x) > 1 else 2
        right_pad = (0.46 if has_pooled else 0.34) * span if dense else (0.20 if has_pooled else 0.16) * span
        ax.set_xlim(min(uniq_x) - 0.12 * span, max(uniq_x) + right_pad)

        # Baseline tags cleanly above/beside x=0
        if baseline_labels:
            b_targets = _repel_y_positions(
                [b[0] + y_top * 0.045 for b in baseline_labels],
                y_min=y_top * 0.06,
                y_max=y_top * 0.94,
                min_gap=y_top * 0.075,
            )
            for (_, txt, col), py in zip(baseline_labels, b_targets):
                ax.text(
                    0,
                    py,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color=col,
                    path_effects=[pe.withStroke(linewidth=2.4, foreground=theme.card_bg)],
                    zorder=5,
                )

        if dense and end_labels:
            x_end = max(uniq_x)
            y_targets = _repel_y_positions(
                [item[1] for item in end_labels],
                y_min=y_top * 0.08,
                y_max=y_top * 0.95,
                min_gap=y_top * 0.072,
            )
            for (_, orig_y, txt, color), placed_y in zip(end_labels, y_targets):
                if abs(placed_y - orig_y) > y_top * 0.02:
                    ax.plot(
                        [x_end + 0.02 * span, x_end + 0.055 * span],
                        [orig_y, placed_y],
                        color=color,
                        linewidth=0.9,
                        alpha=0.55,
                        zorder=4,
                    )
                ax.text(
                    x_end + 0.065 * span,
                    placed_y,
                    txt,
                    va="center",
                    ha="left",
                    fontsize=7.9,
                    fontweight="bold",
                    color=color,
                    zorder=5,
                )
        else:
            for x_val, items in labels_by_x.items():
                y_targets = _repel_y_positions(
                    [it[0] + y_top * 0.04 for it in items],
                    y_min=y_top * 0.08,
                    y_max=y_top * 0.95,
                    min_gap=y_top * 0.082,
                )
                for (_, txt, color), placed_y in zip(items, y_targets):
                    ax.text(
                        x_val,
                        placed_y,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=8.0,
                        fontweight="bold",
                        color=color,
                        path_effects=[pe.withStroke(linewidth=2.4, foreground=theme.card_bg)],
                        zorder=5,
                    )


def _draw_memory_panel(
    ax: Axes,
    rows: list[dict[str, Any]],
    theme: Theme,
    compact_map: dict[str, str],
) -> None:
    _style_card_axes(ax, theme)
    ax.grid(axis="x", color=theme.grid, linestyle="-", linewidth=0.8, alpha=0.95, zorder=0)
    ax.grid(axis="y", visible=False)

    mem_by_key: dict[tuple[str, int], tuple[float, float | None]] = {}
    for r in rows:
        peak = r.get("gpu_memory_peak_mib")
        if peak is None:
            continue
        short_m = compact_map.get(_full_model_name(r), _full_model_name(r))
        key = (short_m, int(r.get("draft_n_max") or 0))
        extra = r.get("speculator_extra_gpu_memory_mib")
        prev = mem_by_key.get(key)
        if prev is None or float(peak) > prev[0]:
            mem_by_key[key] = (float(peak), float(extra) if extra is not None else None)

    if not mem_by_key:
        ax.text(
            0.5,
            0.5,
            "No GPU memory readings recorded\n(run on NVIDIA GPU with draft_tokens including 0)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=theme.text_muted,
            fontsize=9.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    items = sorted(mem_by_key.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    unique_models = {k[0] for k, _ in items}
    labels: list[str] = []
    base_gb: list[float] = []
    extra_gb: list[float] = []
    total_gb: list[float] = []

    for (model_name, draft_n), (peak_mib, extra_mib) in items:
        prefix = f"{model_name} · " if len(unique_models) > 1 else ""
        step_lbl = "Base (0)" if draft_n == 0 else f"N={draft_n}"
        labels.append(f"{prefix}{step_lbl}")
        p_gb = peak_mib / 1024.0
        total_gb.append(p_gb)
        if extra_mib is not None and extra_mib > 0:
            e_gb = extra_mib / 1024.0
            base_gb.append(max(0.0, p_gb - e_gb))
            extra_gb.append(e_gb)
        else:
            base_gb.append(p_gb)
            extra_gb.append(0.0)

    y_pos = np.arange(len(labels))
    bar_h = 0.58

    ax.barh(
        y_pos,
        base_gb,
        height=bar_h,
        color=theme.mem_base,
        alpha=0.88,
        label="Base Model + KV",
        zorder=3,
    )
    has_extra = any(e > 0 for e in extra_gb)
    if has_extra:
        ax.barh(
            y_pos,
            extra_gb,
            left=base_gb,
            height=bar_h,
            color=theme.mem_extra,
            alpha=0.95,
            label="Extra Speculator",
            zorder=3,
        )

    max_gb = max(total_gb) if total_gb else 1.0
    for idx, (tot, ext) in enumerate(zip(total_gb, extra_gb)):
        base_txt = f"{tot:.2f} GB"
        ax.text(
            tot + max_gb * 0.02,
            idx,
            base_txt,
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
            color=theme.text_primary,
            zorder=5,
        )
        if ext > 0:
            ax.text(
                tot + max_gb * 0.21,
                idx,
                f"(+{ext:.2f} GB)",
                va="center",
                ha="left",
                fontsize=8.1,
                fontweight="bold",
                color=theme.mem_extra,
                zorder=5,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.6, color=theme.text_secondary)
    ax.invert_yaxis()
    ax.set_xlabel("GPU Memory (GiB)", labelpad=6)
    ax.set_xlim(0, max_gb * 1.46)
    # Place compact inline legend cleanly above the bars (never collides with bars!)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.13),
        ncol=2,
        fontsize=8.1,
        handlelength=1.2,
        columnspacing=1.0,
        frameon=False,
    )


def _draw_matrix_panel(
    ax: Axes,
    series_map: dict[str, list[dict[str, Any]]],
    theme: Theme,
) -> None:
    ax.set_facecolor(theme.card_bg)
    for spine in ax.spines.values():
        spine.set_visible(False)

    series_labels = list(series_map.keys())
    draft_ns = sorted(
        {
            int(r["draft_n_max"])
            for srows in series_map.values()
            for r in srows
            if int(r.get("draft_n_max") or 0) > 0
        }
    )

    if not series_labels or not draft_ns:
        ax.text(0.5, 0.5, "No speculative steps to tabulate", ha="center", va="center", color=theme.text_muted)
        ax.set_xticks([])
        ax.set_yticks([])
        return

    grid = np.full((len(series_labels), len(draft_ns)), np.nan)
    mean_tps_grid: list[list[float | None]] = [[None for _ in draft_ns] for _ in series_labels]
    pooled_tps_grid: list[list[float | None]] = [[None for _ in draft_ns] for _ in series_labels]
    spd_grid: list[list[float | None]] = [[None for _ in draft_ns] for _ in series_labels]

    for i, label in enumerate(series_labels):
        by_n = {int(r["draft_n_max"]): r for r in series_map[label]}
        for j, n in enumerate(draft_ns):
            row = by_n.get(n)
            if row and row.get("acceptance_rate") is not None:
                grid[i, j] = float(row["acceptance_rate"]) * 100.0
            if row:
                mean_tps_grid[i][j] = _row_mean_tps(row)
                pooled_tps_grid[i][j] = _row_pooled_tps(row)
                spd_grid[i][j] = _row_primary_speedup(row)

    cmap = LinearSegmentedColormap.from_list(f"specbench_{theme.name}", list(theme.heatmap_stops))
    ax.imshow(
        np.ma.masked_invalid(grid),
        cmap=cmap,
        vmin=20,
        vmax=95,
        aspect="auto",
        alpha=0.95,
    )

    for i in range(len(series_labels)):
        for j in range(len(draft_ns)):
            val = grid[i, j]
            mean_tps = mean_tps_grid[i][j]
            pooled_tps = pooled_tps_grid[i][j]
            spd = spd_grid[i][j]
            if np.isnan(val):
                cell_text = "—"
                txt_color = theme.text_muted
            else:
                if pooled_tps is not None and mean_tps is not None and abs(pooled_tps - mean_tps) >= 0.15:
                    tps_line = f"{pooled_tps:.1f}p / {mean_tps:.1f}m t/s"
                    cell_text = f"{val:.1f}%\n{tps_line}"
                    if spd is not None:
                        cell_text += f"\n{spd:.2f}×"
                else:
                    tps_val = pooled_tps if pooled_tps is not None else mean_tps
                    line2_parts = []
                    if tps_val is not None:
                        line2_parts.append(f"{tps_val:.1f} t/s")
                    if spd is not None:
                        line2_parts.append(f"{spd:.2f}×")
                    cell_text = f"{val:.1f}%"
                    if line2_parts:
                        cell_text += f"\n{' · '.join(line2_parts)}"
                if theme.name == "light":
                    txt_color = "#FFFFFF" if val >= 58.0 else "#0F172A"
                else:
                    txt_color = "#0B1120" if val >= 68.0 else "#F8FAFC"
            ax.text(
                j,
                i,
                cell_text,
                ha="center",
                va="center",
                fontsize=7.9 if "\n" in cell_text and cell_text.count("\n") >= 2 else 8.3,
                fontweight="bold",
                color=txt_color,
                linespacing=1.20,
            )

    ax.set_xticks(range(len(draft_ns)))
    ax.set_xticklabels([f"N={n}" for n in draft_ns], fontsize=9.0, fontweight="bold", color=theme.text_secondary)
    ax.set_yticks(range(len(series_labels)))
    ax.set_yticklabels(series_labels, fontsize=8.3, color=theme.text_secondary)
    ax.tick_params(axis="both", length=0, pad=6)

    # Crisp card-colored cell dividers
    ax.set_xticks(np.arange(-0.5, len(draft_ns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(series_labels), 1), minor=True)
    ax.grid(which="minor", color=theme.card_bg, linestyle="-", linewidth=3.5)
    ax.tick_params(which="minor", bottom=False, left=False)


def _build_header_strings(
    rows: list[dict[str, Any]],
    shared_base: str | None,
    compact_map: dict[str, str],
    custom_title: str | None,
) -> tuple[str, str]:
    full_models = sorted({_full_model_name(r) for r in rows})
    spec_types = sorted(
        {_short_spec_type(str(r.get("spec_type"))) for r in rows if str(r.get("spec_type") or "") not in {"", "none"}}
    )
    hardwares = sorted({str(r.get("hardware")) for r in rows if r.get("hardware")})
    versions = sorted({str(r.get("llama_version")) for r in rows if r.get("llama_version")})

    if custom_title:
        title = custom_title
    elif len(full_models) == 1:
        spec_str = f" ({', '.join(spec_types)})" if spec_types else ""
        title = f"Speculative Decoding Benchmark — {full_models[0]}{spec_str}"
    elif shared_base:
        variants = " vs ".join(compact_map[m] for m in full_models[:4])
        title = f"Speculative Decoding Benchmark — {shared_base} ({variants})"
    else:
        title = f"Speculative Decoding Benchmark — {' vs '.join(full_models[:3])}"

    meta_parts: list[str] = []
    if hardwares:
        meta_parts.append(f"Hardware: {hardwares[0]}")
    if versions:
        meta_parts.append(f"llama.cpp {versions[0]}")
    caps = sorted({_format_capability(str(r.get("capability"))) for r in rows if r.get("capability")})
    if caps:
        meta_parts.append(f"Suites: {', '.join(caps)}")
    subtitle = "   ·   ".join(meta_parts)
    return title, subtitle


def _save_single_chart(
    draw_fn: Any,
    out_path: Path,
    theme: Theme,
    header_title: str,
    subtitle: str,
    panel_title: str,
    *,
    panel_subtitle: str | None = None,
    legend_entries: list[tuple[str, str]] | None = None,
    inner_left: float = 0.095,
) -> Path:
    n_leg = len(legend_entries) if legend_entries else 0
    leg_ncols = min(max(n_leg, 1), 3)
    leg_rows = math.ceil(n_leg / leg_ncols) if n_leg else 0
    legend_h = 0.045 * leg_rows + (0.018 if leg_rows else 0.0)

    fig_h = 5.8 + 0.30 * leg_rows
    fig = plt.figure(figsize=(10.2, fig_h), dpi=240)
    fig.patch.set_facecolor(theme.canvas_bg)

    fig.text(0.035, 0.955, header_title, fontsize=14.0, fontweight="bold", color=theme.text_primary, va="top")
    if subtitle:
        fig.text(0.035, 0.905, subtitle, fontsize=9.0, color=theme.text_muted, va="top")

    card_top = 0.855 - legend_h
    if legend_entries:
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [0],
                [0],
                color=col,
                lw=2.5,
                marker="o",
                markersize=6,
                markerfacecolor=col,
                markeredgecolor=theme.card_bg,
                markeredgewidth=1.4,
            )
            for _, col in legend_entries
        ]
        labels = [lbl for lbl, _ in legend_entries]
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.032, 0.868),
            ncol=leg_ncols,
            fontsize=8.6,
            frameon=False,
            handlelength=1.8,
            columnspacing=1.4,
        )

    card_rect = (0.03, 0.04, 0.94, card_top - 0.04)
    ax = _create_card_panel(
        fig,
        card_rect,
        theme,
        title=panel_title,
        subtitle=panel_subtitle,
        inner_left=inner_left,
        inner_right=0.035,
        inner_top=0.095 if panel_subtitle else 0.075,
        inner_bottom=0.095,
    )
    draw_fn(ax)

    fig.savefig(out_path, dpi=240, facecolor=theme.canvas_bg)
    plt.close(fig)
    return out_path


def _draw_mean_vs_pooled_tps_panel(
    ax: Axes,
    series_map: dict[str, list[dict[str, Any]]],
    theme: Theme,
) -> None:
    _style_card_axes(ax, theme)
    ax.grid(axis="x", color=theme.grid, linestyle="-", linewidth=0.8, alpha=0.95, zorder=0)
    ax.grid(axis="y", visible=False)

    entries: list[tuple[str, float | None, float | None]] = []
    for label, srows in series_map.items():
        for r in srows:
            mean_val = _row_mean_tps(r)
            pooled_val = _row_pooled_tps(r)
            if mean_val is None and pooled_val is None:
                continue
            n = int(r.get("draft_n_max") or 0)
            step_lbl = "Base (0)" if n == 0 else f"N={n}"
            entries.append((f"{label} · {step_lbl}", pooled_val, mean_val))

    if not entries:
        ax.text(
            0.5,
            0.5,
            "No throughput readings recorded",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=theme.text_muted,
            fontsize=9.5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        return

    y_pos = np.arange(len(entries))
    bar_h = 0.36
    pooled_vals = [e[1] if e[1] is not None else 0.0 for e in entries]
    mean_vals = [e[2] if e[2] is not None else 0.0 for e in entries]
    has_pooled = any(e[1] is not None for e in entries)
    has_mean = any(e[2] is not None for e in entries)

    pooled_color = theme.palette[0]
    mean_color = theme.palette[2]

    if has_pooled and has_mean:
        ax.barh(
            y_pos - bar_h / 2,
            pooled_vals,
            height=bar_h,
            color=pooled_color,
            alpha=0.92,
            label="Pooled TPS (Σ tokens / Σ time)",
            zorder=3,
        )
        ax.barh(
            y_pos + bar_h / 2,
            mean_vals,
            height=bar_h,
            color=mean_color,
            alpha=0.88,
            label="Mean TPS (unweighted sample mean)",
            zorder=3,
        )
    elif has_pooled:
        ax.barh(y_pos, pooled_vals, height=0.55, color=pooled_color, alpha=0.92, label="Pooled TPS", zorder=3)
    else:
        ax.barh(y_pos, mean_vals, height=0.55, color=mean_color, alpha=0.88, label="Mean TPS", zorder=3)

    max_val = max((*pooled_vals, *mean_vals, 1.0))
    for idx, (_, p_val, m_val) in enumerate(entries):
        if has_pooled and has_mean:
            if p_val is not None:
                ax.text(
                    p_val + max_val * 0.015,
                    idx - bar_h / 2,
                    f"{p_val:.1f}",
                    va="center",
                    ha="left",
                    fontsize=7.6,
                    fontweight="bold",
                    color=theme.text_primary,
                    zorder=5,
                )
            if m_val is not None:
                delta_txt = ""
                if p_val is not None and p_val > 0 and abs(m_val - p_val) >= 0.15:
                    pct = ((m_val - p_val) / p_val) * 100.0
                    delta_txt = f" ({pct:+.1f}%)"
                ax.text(
                    m_val + max_val * 0.015,
                    idx + bar_h / 2,
                    f"{m_val:.1f}{delta_txt}",
                    va="center",
                    ha="left",
                    fontsize=7.6,
                    fontweight="bold",
                    color=theme.text_secondary,
                    zorder=5,
                )
        else:
            v = p_val if p_val is not None else (m_val or 0.0)
            ax.text(
                v + max_val * 0.015,
                idx,
                f"{v:.1f}",
                va="center",
                ha="left",
                fontsize=7.8,
                fontweight="bold",
                color=theme.text_primary,
                zorder=5,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries], fontsize=7.8, color=theme.text_secondary)
    ax.invert_yaxis()
    ax.set_xlabel("Decode Throughput (tokens / sec)", labelpad=6)
    ax.set_xlim(0, max_val * 1.28)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.11),
        ncol=2,
        fontsize=8.0,
        handlelength=1.4,
        columnspacing=1.2,
        frameon=False,
    )


def generate_visualizations(
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    theme_name: ThemeName = "dark",
    fmt: Literal["png", "svg"] = "png",
    title: str | None = None,
) -> dict[str, Path]:
    """Generate a polished 2x2 benchmark dashboard and standalone charts locally."""
    theme = THEMES[theme_name]
    _configure_matplotlib(theme)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_base, series_map, compact_map = _series_key_and_label(rows)
    color_map = {
        label: theme.palette[idx % len(theme.palette)]
        for idx, label in enumerate(series_map.keys())
    }
    header_title, subtitle = _build_header_strings(rows, shared_base, compact_map, title)
    has_pooled_tps = any(_row_pooled_tps(r) is not None for r in rows)
    tps_panel_title = (
        "Decode Throughput (Pooled vs Mean TPS)"
        if has_pooled_tps
        else "Decode Throughput & Speedup"
    )

    # Compute exact dynamic layout geometry for 2x2 dashboard (zero collisions possible)
    series_labels = list(series_map.keys())
    leg_ncols = min(max(len(series_labels), 1), 3)
    leg_rows = math.ceil(len(series_labels) / leg_ncols) if series_labels else 0
    legend_band = 0.028 * leg_rows + (0.016 if leg_rows else 0.0)

    fig_h = 10.6 + 0.32 * max(leg_rows - 1, 0)
    fig = plt.figure(figsize=(16.0, fig_h), dpi=240)
    fig.patch.set_facecolor(theme.canvas_bg)

    # Header
    fig.text(0.028, 0.968, header_title, fontsize=16.5, fontweight="bold", color=theme.text_primary, va="top")
    if subtitle:
        fig.text(0.028, 0.935, subtitle, fontsize=9.8, color=theme.text_muted, va="top")

    # Shared Legend Strip cleanly between subtitle and top row of cards
    if series_labels:
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [0],
                [0],
                color=color_map[lbl],
                lw=2.6,
                marker="o",
                markersize=6.5,
                markerfacecolor=color_map[lbl],
                markeredgecolor=theme.card_bg,
                markeredgewidth=1.4,
            )
            for lbl in series_labels
        ]
        fig.legend(
            handles,
            series_labels,
            loc="upper left",
            bbox_to_anchor=(0.025, 0.910),
            ncol=leg_ncols,
            fontsize=9.1,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.8,
        )

    # 2x2 Card Grid in figure coordinates
    margin_x = 0.026
    gap_x = 0.022
    gap_y = 0.028
    bottom_y = 0.030
    top_y = 0.895 - legend_band
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_h = (top_y - bottom_y - gap_y) / 2.0

    row1_y = bottom_y + card_h + gap_y
    row2_y = bottom_y
    col1_x = margin_x
    col2_x = margin_x + card_w + gap_x

    # Adaptive left padding for bottom panels based on longest tick label
    max_matrix_lbl = max((len(lbl) for lbl in series_labels), default=12)
    matrix_inner_left = min(0.185, max(0.095, 0.0056 * max_matrix_lbl + 0.022))

    max_mem_lbl = max((len(v) + 9 for v in compact_map.values()), default=14)
    mem_inner_left = min(0.155, max(0.088, 0.0054 * max_mem_lbl + 0.022))

    ax_acc = _create_card_panel(
        fig,
        (col1_x, row1_y, card_w, card_h),
        theme,
        title="Token Acceptance Rate vs Draft Tokens",
        inner_left=0.056,
        inner_right=0.026,
        inner_top=0.058,
        inner_bottom=0.056,
    )
    ax_tps = _create_card_panel(
        fig,
        (col2_x, row1_y, card_w, card_h),
        theme,
        title=tps_panel_title,
        inner_left=0.056,
        inner_right=0.026,
        inner_top=0.072 if has_pooled_tps else 0.058,
        inner_bottom=0.056,
    )
    ax_mem = _create_card_panel(
        fig,
        (col1_x, row2_y, card_w, card_h),
        theme,
        title="Peak GPU Memory & Speculator Overhead",
        inner_left=mem_inner_left,
        inner_right=0.026,
        inner_top=0.072,
        inner_bottom=0.056,
    )
    ax_mat = _create_card_panel(
        fig,
        (col2_x, row2_y, card_w, card_h),
        theme,
        title="Acceptance & Speedup Matrix",
        inner_left=matrix_inner_left,
        inner_right=0.024,
        inner_top=0.058,
        inner_bottom=0.048,
    )

    _draw_acceptance_panel(ax_acc, series_map, theme, color_map)
    _draw_throughput_panel(ax_tps, series_map, theme, color_map)
    _draw_memory_panel(ax_mem, rows, theme, compact_map)
    _draw_matrix_panel(ax_mat, series_map, theme)

    dashboard_path = out_dir / f"dashboard.{fmt}"
    fig.savefig(dashboard_path, dpi=240, facecolor=theme.canvas_bg)
    plt.close(fig)

    # Standalone shareable charts
    legend_entries = [(lbl, color_map[lbl]) for lbl in series_labels]
    acc_path = _save_single_chart(
        lambda ax: _draw_acceptance_panel(ax, series_map, theme, color_map),
        out_dir / f"acceptance_rate.{fmt}",
        theme,
        header_title,
        subtitle,
        "Token Acceptance Rate vs Draft Tokens",
        legend_entries=legend_entries,
        inner_left=0.088,
    )
    tps_path = _save_single_chart(
        lambda ax: _draw_throughput_panel(ax, series_map, theme, color_map),
        out_dir / f"throughput_speedup.{fmt}",
        theme,
        header_title,
        subtitle,
        tps_panel_title,
        legend_entries=legend_entries,
        inner_left=0.088,
    )
    mem_path = _save_single_chart(
        lambda ax: _draw_memory_panel(ax, rows, theme, compact_map),
        out_dir / f"memory_overhead.{fmt}",
        theme,
        header_title,
        subtitle,
        "Peak GPU Memory & Speculator Overhead",
        legend_entries=None,
        inner_left=min(0.24, max(0.14, 0.0082 * max_mem_lbl + 0.03)),
    )

    # Standalone Mean vs Pooled TPS comparison chart (scales height dynamically with entry count)
    n_entries = sum(
        1
        for srows in series_map.values()
        for r in srows
        if _row_mean_tps(r) is not None or _row_pooled_tps(r) is not None
    )
    max_entry_lbl = max(
        (len(f"{lbl} · Base (0)") for lbl in series_labels),
        default=16,
    )
    cmp_fig_h = max(5.8, min(14.0, 2.2 + 0.36 * n_entries))
    cmp_fig = plt.figure(figsize=(10.6, cmp_fig_h), dpi=240)
    cmp_fig.patch.set_facecolor(theme.canvas_bg)
    cmp_fig.text(0.035, 0.965, header_title, fontsize=13.5, fontweight="bold", color=theme.text_primary, va="top")
    if subtitle:
        cmp_fig.text(0.035, 0.922, subtitle, fontsize=8.8, color=theme.text_muted, va="top")
    ax_cmp = _create_card_panel(
        cmp_fig,
        (0.03, 0.04, 0.94, 0.84),
        theme,
        title="Mean vs Pooled Decode Throughput (TPS)",
        inner_left=min(0.32, max(0.16, 0.0078 * max_entry_lbl + 0.03)),
        inner_right=0.035,
        inner_top=0.10,
        inner_bottom=0.09,
    )
    _draw_mean_vs_pooled_tps_panel(ax_cmp, series_map, theme)
    mean_pooled_path = out_dir / f"mean_vs_pooled_tps.{fmt}"
    cmp_fig.savefig(mean_pooled_path, dpi=240, facecolor=theme.canvas_bg)
    plt.close(cmp_fig)

    return {
        "dashboard": dashboard_path,
        "acceptance_rate": acc_path,
        "throughput_speedup": tps_path,
        "mean_vs_pooled_tps": mean_pooled_path,
        "memory_overhead": mem_path,
    }

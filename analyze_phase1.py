"""
Phase 1: Baseline speed vs stealing (2023–2025 panel).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).resolve().parent / "batting_2023_2025_with_sprint.csv"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Pink theme (Table 1)
PINK_HEADER = "#C2185B"
PINK_TITLE = "#880E4F"
PINK_EDGE = "#AD1457"
PINK_ROW_A = "#F8BBD9"
PINK_ROW_B = "#FCE4EC"
# Pink family — wider value spread (Table 1 burgundy → header → rose)
SUMMARY_SEASON_COLORS = {2023: "#880E4F", 2024: "#C2185B", 2025: "#F06292"}
SEASON_COLORS = {2023: "#880E4F", 2024: "#C2185B", 2025: "#F06292"}


def corr_report(x: pd.Series, y: pd.Series, label: str) -> dict:
    mask = x.notna() & y.notna()
    x, y = x[mask].astype(float), y[mask].astype(float)
    n = len(x)
    if n < 3:
        return {"label": label, "n": n, "pearson_r": np.nan, "pearson_p": np.nan,
                "spearman_r": np.nan, "spearman_p": np.nan}
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    return {
        "label": label,
        "n": n,
        "pearson_r": pr,
        "pearson_p": pp,
        "spearman_r": sr,
        "spearman_p": sp,
    }


def print_table(rows: list[dict]) -> None:
    print("\n" + "=" * 72)
    print(f"{'Outcome vs sprint speed':<40} {'n':>5} {'Pearson r':>10} {'Spearman r':>10}")
    print("-" * 72)
    for r in rows:
        print(
            f"{r['label']:<40} {r['n']:>5} "
            f"{r['pearson_r']:>10.3f} {r['spearman_r']:>10.3f}"
        )
    print("=" * 72)
    print("(p-values in phase1_correlations.csv)\n")


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def main() -> None:
    df = pd.read_csv(DATA)
    df["sprint_speed_ft_s"] = pd.to_numeric(df["sprint_speed_ft_s"], errors="coerce")
    for c in ("SB", "CS", "PA", "G"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    spd = df["sprint_speed_ft_s"]
    df["sb_per_pa"] = df["SB"] / df["PA"].replace(0, np.nan)
    df["sb_per_g"] = df["SB"] / df["G"].replace(0, np.nan)
    df["sb_attempts"] = df["SB"] + df["CS"]
    df["sb_pct"] = np.where(df["sb_attempts"] > 0, df["SB"] / df["sb_attempts"], np.nan)

    # --- Correlations: player-season (long panel) ---
    season_rows = [
        corr_report(spd, df["SB"], "SB (raw)"),
        corr_report(spd, df["sb_per_pa"], "SB per PA"),
        corr_report(spd, df["sb_per_g"], "SB per game"),
    ]
    attempts = df[df["sb_attempts"] >= 1]
    season_rows.append(
        corr_report(attempts["sprint_speed_ft_s"], attempts["sb_pct"], "SB% (SB/(SB+CS), attempts≥1)")
    )
    attempts5 = df[df["sb_attempts"] >= 5]
    season_rows.append(
        corr_report(
            attempts5["sprint_speed_ft_s"],
            attempts5["sb_pct"],
            "SB% (attempts≥5)",
        )
    )

    print("PHASE 1 — Player-season level (561 rows, 2023–2025)")
    print_table(season_rows)

    # --- Player-level: 3-year totals / means ---
    agg = (
        df.groupby("IDfg", as_index=False)
        .agg(
            Name=("Name", "first"),
            sprint_speed_ft_s=("sprint_speed_ft_s", "mean"),
            SB=("SB", "sum"),
            CS=("CS", "sum"),
            PA=("PA", "sum"),
            G=("G", "sum"),
        )
    )
    agg["sb_per_pa"] = agg["SB"] / agg["PA"]
    agg["sb_per_g"] = agg["SB"] / agg["G"]
    agg["sb_attempts"] = agg["SB"] + agg["CS"]
    agg["sb_pct"] = np.where(agg["sb_attempts"] > 0, agg["SB"] / agg["sb_attempts"], np.nan)

    player_rows = [
        corr_report(agg["sprint_speed_ft_s"], agg["SB"], "SB (3yr total)"),
        corr_report(agg["sprint_speed_ft_s"], agg["sb_per_pa"], "SB per PA (3yr)"),
        corr_report(agg["sprint_speed_ft_s"], agg["sb_per_g"], "SB per game (3yr)"),
    ]
    pa_att = agg[agg["sb_attempts"] >= 1]
    player_rows.append(
        corr_report(pa_att["sprint_speed_ft_s"], pa_att["sb_pct"], "SB% (3yr, attempts≥1)")
    )
    pa_att5 = agg[agg["sb_attempts"] >= 5]
    player_rows.append(
        corr_report(pa_att5["sprint_speed_ft_s"], pa_att5["sb_pct"], "SB% (3yr, attempts≥5)")
    )

    print("PHASE 1 — Player level (187 players, 3-year sums / mean sprint)")
    print_table(player_rows)

    all_rows = season_rows + player_rows
    pd.DataFrame(all_rows).to_csv(
        Path(__file__).resolve().parent / "phase1_correlations.csv", index=False
    )

    # --- Results table PNG (steal volume only) ---
    plt.rcParams.update({"font.family": "Georgia", "font.size": 12})
    vol_spec = [
        ("SB (raw)", "SB"),
        ("SB per PA", "SB/PA"),
        ("SB per game", "SB/G"),
    ]
    vol_rows = []
    corr_df = pd.DataFrame(season_rows)
    for key, outcome in vol_spec:
        r = corr_df[corr_df["label"] == key].iloc[0]
        p = r["pearson_p"]
        pr = r["pearson_r"]
        vol_rows.append([
            outcome,
            f"{pr:.2f}{sig_stars(p)}",
            f"{pr * pr:.2f}",
            f"{r['spearman_r']:.2f}",
        ])
    col_labels = ["Outcome", "Pearson r", "r²", "Spearman ρ"]
    header, row_a, row_b, edge = PINK_HEADER, PINK_ROW_A, PINK_ROW_B, PINK_EDGE
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.axis("off")
    tbl = ax.table(
        cellText=vol_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=[0.22, 0.20, 0.18, 0.20],
        bbox=[0.04, 0.22, 0.92, 0.72],
    )
    tbl.auto_set_font_size(False)
    for (i, j), cell in tbl.get_celld().items():
        cell.set_edgecolor(edge)
        cell.set_linewidth(1.0)
        if i == 0:
            cell.set_facecolor(header)
            cell.set_text_props(color="white", fontweight="bold", fontsize=12)
            cell.set_height(0.14)
        else:
            cell.set_facecolor(row_a if i % 2 == 1 else row_b)
            cell.set_height(0.20)
            cell.set_text_props(fontsize=11 if j == 0 else 12, ha="center", va="center")
    fig.suptitle(
        "Table 1. Sprint Speed vs Steal Volume (player-season, 2023–2025)",
        fontsize=14,
        fontweight="bold",
        color=PINK_TITLE,
        y=0.98,
    )
    fig.text(
        0.5,
        0.06,
        "Note: *** p < 0.001.",
        ha="center",
        va="center",
        fontsize=9,
        color=PINK_TITLE,
        style="italic",
    )
    fig.savefig(OUT / "phase1_results_table.png", dpi=300, bbox_inches="tight",
                facecolor="white", pad_inches=0.4)
    plt.close(fig)

    # --- Plots (player-season; color by season lightly) ---
    seasons = sorted(df["Season"].unique())
    colors = SEASON_COLORS

    def scatter_panel(xcol, ycol, xlabel, ylabel, title, fname, min_attempts_pct=None):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        plot_df = df
        if min_attempts_pct is not None:
            plot_df = df[df["sb_attempts"] >= min_attempts_pct]
        for yr in seasons:
            sub = plot_df[plot_df["Season"] == yr]
            ax.scatter(
                sub[xcol],
                sub[ycol],
                alpha=0.55,
                s=36,
                c=colors.get(yr, "gray"),
                label=str(yr),
                edgecolors="white",
                linewidths=0.3,
            )
        sub = plot_df.dropna(subset=[xcol, ycol])
        if len(sub) >= 3:
            z = np.polyfit(sub[xcol], sub[ycol], 1)
            xs = np.linspace(sub[xcol].min(), sub[xcol].max(), 100)
            ax.plot(xs, np.poly1d(z)(xs), color="black", linewidth=1.5, linestyle="--", alpha=0.7)
        r, _ = stats.pearsonr(sub[xcol], sub[ycol])
        rs, _ = stats.spearmanr(sub[xcol], sub[ycol])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nPearson r = {r:.3f}, Spearman ρ = {rs:.3f} (n = {len(sub)})")
        ax.legend(title="Season", framealpha=0.9)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=150)
        plt.close(fig)

    scatter_panel(
        "sprint_speed_ft_s", "SB",
        "Sprint speed (ft/s)", "Stolen bases",
        "SB vs sprint speed", "phase1_sb_vs_sprint.png",
    )
    scatter_panel(
        "sprint_speed_ft_s", "sb_per_pa",
        "Sprint speed (ft/s)", "SB per plate appearance",
        "SB/PA vs sprint speed", "phase1_sb_per_pa_vs_sprint.png",
    )
    scatter_panel(
        "sprint_speed_ft_s", "sb_per_g",
        "Sprint speed (ft/s)", "SB per game",
        "SB/G vs sprint speed", "phase1_sb_per_g_vs_sprint.png",
    )
    scatter_panel(
        "sprint_speed_ft_s", "sb_pct",
        "Sprint speed (ft/s)", "Stolen-base success rate",
        "SB% vs sprint speed (≥1 attempt)", "phase1_sb_pct_vs_sprint.png",
        min_attempts_pct=1,
    )

    # Combined 2x2 summary figure (Georgia; pink chrome, distinct season markers)
    with plt.rc_context(
        {
            "font.family": "Georgia",
            "font.size": 11,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.linewidth": 1.1,
            "axes.edgecolor": PINK_EDGE,
            "axes.labelcolor": PINK_TITLE,
            "xtick.color": PINK_TITLE,
            "ytick.color": PINK_TITLE,
            "text.color": PINK_TITLE,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        panels = [
            ("SB", "Stolen Bases", "SB", axes[0, 0], False),
            ("sb_per_pa", "Stolen Bases per Plate Appearance", "SB/PA", axes[0, 1], False),
            ("sb_per_g", "Stolen Bases per Game", "SB/G", axes[1, 0], False),
            ("sb_pct", "Stolen-Base Success Rate", "SB%", axes[1, 1], True),
        ]
        for col, title, ylab, ax, show_corr in panels:
            plot_df = df if col != "sb_pct" else df[df["sb_attempts"] >= 1]
            for yr in seasons:
                sub = plot_df[plot_df["Season"] == yr]
                ax.scatter(
                    sub["sprint_speed_ft_s"],
                    sub[col],
                    alpha=0.8,
                    s=32,
                    c=SUMMARY_SEASON_COLORS.get(yr, PINK_EDGE),
                    label=str(yr),
                    edgecolors="white",
                    linewidths=0.45,
                )
            sub = plot_df.dropna(subset=["sprint_speed_ft_s", col])
            if len(sub) >= 3:
                z = np.polyfit(sub["sprint_speed_ft_s"], sub[col], 1)
                xs = np.linspace(sub["sprint_speed_ft_s"].min(), sub["sprint_speed_ft_s"].max(), 100)
                ax.plot(xs, np.poly1d(z)(xs), color=PINK_EDGE, linestyle="--", linewidth=1.6, alpha=0.9)
            if show_corr:
                pr, _ = stats.pearsonr(sub["sprint_speed_ft_s"], sub[col])
                sr, _ = stats.spearmanr(sub["sprint_speed_ft_s"], sub[col])
                ax.set_title(f"{title}: r = {pr:.2f}, ρ = {sr:.2f}", fontweight="bold")
            else:
                ax.set_title(title, fontweight="bold")
            ax.set_xlabel("Sprint Speed (ft/s)")
            ax.set_ylabel(ylab)
            ax.grid(True, alpha=0.28, color=PINK_ROW_A)
        leg = axes[0, 0].legend(
            title="Season",
            fontsize=9,
            framealpha=0.95,
            edgecolor=PINK_EDGE,
            fancybox=False,
        )
        leg.get_frame().set_linewidth(1.0)
        leg.get_title().set_color(PINK_TITLE)
        fig.suptitle(
            "Phase 1: Speed vs Stealing",
            fontsize=14,
            fontweight="bold",
            color=PINK_TITLE,
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(OUT / "phase1_summary_2x2.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Plots saved to {OUT}/")


if __name__ == "__main__":
    main()

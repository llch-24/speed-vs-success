"""
Phase 2: Attempts vs success (player-level, 2023–2025).

Going:  SB attempts (SB + CS), attempts per PA/G
Finishing: SB% = SB / (SB + CS), only when attempts >= 1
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

# Pink theme (matches Phase 1)
PINK_HEADER = "#C2185B"
PINK_TITLE = "#880E4F"
PINK_EDGE = "#AD1457"
PINK_ROW_A = "#F8BBD9"
PINK_ROW_B = "#FCE4EC"
SEASON_COLORS = {2023: "#880E4F", 2024: "#C2185B", 2025: "#F06292"}


def corr_report(x: pd.Series, y: pd.Series, label: str) -> dict:
    mask = x.notna() & y.notna()
    x, y = x[mask].astype(float), y[mask].astype(float)
    n = len(x)
    if n < 3:
        return {
            "label": label,
            "n": n,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_r": np.nan,
            "spearman_p": np.nan,
        }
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


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print("=" * 80)
    print(f"{'Outcome vs sprint speed':<44} {'n':>5} {'r':>8} {'p':>10} {'rho':>8}")
    print("-" * 80)
    for r in rows:
        pstr = f"{r['pearson_p']:.3f}" if r["pearson_p"] >= 0.001 else "<0.001"
        print(
            f"{r['label']:<44} {r['n']:>5} {r['pearson_r']:>8.3f} {pstr:>10} "
            f"{r['spearman_r']:>8.3f}"
        )
    print("=" * 80)


def scatter_panel(
    plot_df: pd.DataFrame,
    xcol: str,
    ycol: str,
    xlabel: str,
    ylabel: str,
    title: str,
    fname: str,
    seasons: list,
    colors: dict,
) -> tuple[float, float, float]:
    fig, ax = plt.subplots(figsize=(7, 5.5))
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
        r, p = stats.pearsonr(sub[xcol], sub[ycol])
        rs, _ = stats.spearmanr(sub[xcol], sub[ycol])
    else:
        r, rs, p = np.nan, np.nan, 1.0
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\nPearson r = {r:.3f}, Spearman ρ = {rs:.3f} (n = {len(sub)})")
    ax.legend(title="Season", framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=150)
    plt.close(fig)
    return r, rs, p


def main() -> None:
    df = pd.read_csv(DATA)
    for c in ("SB", "CS", "PA", "G", "sprint_speed_ft_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["sb_attempts"] = df["SB"] + df["CS"]
    df["attempts_per_pa"] = df["sb_attempts"] / df["PA"].replace(0, np.nan)
    df["attempts_per_g"] = df["sb_attempts"] / df["G"].replace(0, np.nan)
    df["sb_pct"] = np.where(df["sb_attempts"] > 0, df["SB"] / df["sb_attempts"], np.nan)

    spd = df["sprint_speed_ft_s"]
    seasons = sorted(df["Season"].unique())
    colors = SEASON_COLORS

    # --- Correlations: going vs finishing ---
    going = [
        corr_report(spd, df["sb_attempts"], "Attempts (SB + CS)"),
        corr_report(spd, df["attempts_per_pa"], "Attempts per PA"),
        corr_report(spd, df["attempts_per_g"], "Attempts per game"),
        corr_report(spd, df["SB"], "SB (successful steals only)"),
    ]
    att1 = df[df["sb_attempts"] >= 1]
    finishing = [
        corr_report(att1["sprint_speed_ft_s"], att1["sb_pct"], "SB% (attempts ≥ 1)"),
    ]
    att5 = df[df["sb_attempts"] >= 5]
    finishing.append(
        corr_report(att5["sprint_speed_ft_s"], att5["sb_pct"], "SB% (attempts ≥ 5)")
    )

    print("PHASE 2 — Player-season (561 rows)")
    print_table("GOING (how often they run)", going)
    print_table("FINISHING (success when they run)", finishing)

    all_rows = going + finishing
    pd.DataFrame(all_rows).to_csv(
        Path(__file__).resolve().parent / "phase2_correlations.csv", index=False
    )

    # --- Results table PNG (going vs finishing) ---
    plt.rcParams.update({"font.family": "Georgia", "font.size": 12})
    table_spec = [
        ("Attempts (SB + CS)", "Attempts (SB + CS)"),
        ("Attempts per PA", "Attempts/PA"),
        ("Attempts per game", "Attempts/G"),
        ("SB% (attempts ≥ 1)", "SB% (≥1 attempt)"),
        ("SB% (attempts ≥ 5)", "SB% (≥5 attempts)"),
    ]
    corr_df = pd.DataFrame(all_rows)
    table_rows = []
    for key, outcome in table_spec:
        r = corr_df[corr_df["label"] == key].iloc[0]
        p = r["pearson_p"]
        pr = r["pearson_r"]
        table_rows.append([
            outcome,
            f"{pr:.2f}{sig_stars(p)}",
            f"{pr * pr:.2f}",
            f"{r['spearman_r']:.2f}",
        ])
    col_labels = ["Outcome", "Pearson r", "r²", "Spearman ρ"]
    header, row_a, row_b, edge = PINK_HEADER, PINK_ROW_A, PINK_ROW_B, PINK_EDGE
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.axis("off")
    tbl = ax.table(
        cellText=table_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colLoc="center",
        colWidths=[0.28, 0.20, 0.18, 0.20],
        bbox=[0.04, 0.20, 0.92, 0.74],
    )
    tbl.auto_set_font_size(False)
    for (i, j), cell in tbl.get_celld().items():
        cell.set_edgecolor(edge)
        cell.set_linewidth(1.0)
        if i == 0:
            cell.set_facecolor(header)
            cell.set_text_props(color="white", fontweight="bold", fontsize=12)
            cell.set_height(0.12)
        else:
            cell.set_facecolor(row_a if i % 2 == 1 else row_b)
            cell.set_height(0.16)
            cell.set_text_props(fontsize=11 if j == 0 else 12, ha="center", va="center")
    fig.suptitle(
        "Table 2. Sprint Speed vs Going and Finishing",
        fontsize=14,
        fontweight="bold",
        color=PINK_TITLE,
        y=0.98,
    )
    fig.text(
        0.5,
        0.05,
        "Note: Going = attempt volume (SB + CS); Finishing = SB/(SB+CS). *** p < 0.001.",
        ha="center",
        va="center",
        fontsize=9,
        color=PINK_TITLE,
        style="italic",
    )
    fig.savefig(
        OUT / "phase2_results_table.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.4,
    )
    plt.close(fig)

    # Player-level (3-year)
    agg = df.groupby("IDfg", as_index=False).agg(
        sprint_speed_ft_s=("sprint_speed_ft_s", "mean"),
        SB=("SB", "sum"),
        CS=("CS", "sum"),
        PA=("PA", "sum"),
        G=("G", "sum"),
    )
    agg["sb_attempts"] = agg["SB"] + agg["CS"]
    agg["attempts_per_pa"] = agg["sb_attempts"] / agg["PA"]
    agg["attempts_per_g"] = agg["sb_attempts"] / agg["G"]
    agg["sb_pct"] = np.where(agg["sb_attempts"] > 0, agg["SB"] / agg["sb_attempts"], np.nan)

    s = agg["sprint_speed_ft_s"]
    going_p = [
        corr_report(s, agg["sb_attempts"], "Attempts (3yr total)"),
        corr_report(s, agg["attempts_per_pa"], "Attempts per PA (3yr)"),
        corr_report(s, agg["attempts_per_g"], "Attempts per game (3yr)"),
    ]
    ap = agg[agg["sb_attempts"] >= 1]
    finishing_p = [corr_report(ap["sprint_speed_ft_s"], ap["sb_pct"], "SB% (3yr, attempts≥1)")]

    print("\nPHASE 2 — Player level (187 players, 3-year totals)")
    print_table("GOING", going_p)
    print_table("FINISHING", finishing_p)

    # --- Plots ---
    scatter_panel(
        df, "sprint_speed_ft_s", "sb_attempts",
        "Sprint speed (ft/s)", "Steal attempts (SB + CS)",
        "Phase 2: Attempts vs sprint speed", "phase2_attempts_vs_sprint.png",
        seasons, colors,
    )
    scatter_panel(
        df, "sprint_speed_ft_s", "attempts_per_pa",
        "Sprint speed (ft/s)", "Attempts per PA",
        "Phase 2: Attempts/PA vs sprint speed", "phase2_attempts_per_pa_vs_sprint.png",
        seasons, colors,
    )
    att_df = df[df["sb_attempts"] >= 1]
    scatter_panel(
        att_df, "sprint_speed_ft_s", "sb_pct",
        "Sprint speed (ft/s)", "SB% = SB / (SB + CS)",
        "Phase 2: SB% vs sprint speed (≥1 attempt)", "phase2_sb_pct_vs_sprint.png",
        seasons, colors,
    )

    # Going vs finishing side-by-side (pink chrome, matches Phase 1)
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
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
        for ax, ycol, ylab, title, pdf in [
            (axes[0], "sb_attempts", "Steal attempts (SB + CS)", "Going: how often", df),
            (axes[1], "sb_pct", "SB%", "Finishing: success rate", att_df),
        ]:
            for yr in seasons:
                sub = pdf[pdf["Season"] == yr]
                ax.scatter(
                    sub["sprint_speed_ft_s"],
                    sub[ycol],
                    alpha=0.8,
                    s=32,
                    c=colors.get(yr, PINK_EDGE),
                    label=str(yr),
                    edgecolors="white",
                    linewidths=0.45,
                )
            sub = pdf.dropna(subset=["sprint_speed_ft_s", ycol])
            if len(sub) >= 3:
                z = np.polyfit(sub["sprint_speed_ft_s"], sub[ycol], 1)
                xs = np.linspace(
                    sub["sprint_speed_ft_s"].min(), sub["sprint_speed_ft_s"].max(), 100
                )
                ax.plot(
                    xs,
                    np.poly1d(z)(xs),
                    linestyle="--",
                    color=PINK_EDGE,
                    alpha=0.9,
                    linewidth=1.6,
                )
                pr, _ = stats.pearsonr(sub["sprint_speed_ft_s"], sub[ycol])
                sr, _ = stats.spearmanr(sub["sprint_speed_ft_s"], sub[ycol])
            else:
                pr, sr = np.nan, np.nan
            ax.set_xlabel("Sprint speed (ft/s)")
            ax.set_ylabel(ylab)
            ax.set_title(f"{title}\nr = {pr:.3f}, ρ = {sr:.3f} (n = {len(sub)})")
            ax.grid(True, alpha=0.28, color=PINK_ROW_A)
        leg = axes[0].legend(
            title="Season",
            fontsize=9,
            framealpha=0.95,
            edgecolor=PINK_EDGE,
            fancybox=False,
        )
        leg.get_frame().set_linewidth(1.0)
        leg.get_title().set_color(PINK_TITLE)
        fig.suptitle(
            "Phase 2: Speed predicts going (attempts) more than finishing (SB%)",
            fontsize=13,
            fontweight="bold",
            color=PINK_TITLE,
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(
            OUT / "phase2_going_vs_finishing.png",
            dpi=150,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)

    # Bar chart: |r| comparison
    compare = pd.DataFrame([
        {"metric": "Attempts", "r": going[0]["pearson_r"], "kind": "Going"},
        {"metric": "Attempts/PA", "r": going[1]["pearson_r"], "kind": "Going"},
        {"metric": "SB%", "r": finishing[0]["pearson_r"], "kind": "Finishing"},
    ])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bar_colors = ["#2E86AB", "#2E86AB", "#A23B72"]
    ax.bar(compare["metric"], compare["r"], color=bar_colors, edgecolor="white")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("Pearson r vs sprint speed")
    ax.set_title("Phase 2: Correlation strength — going vs finishing")
    ax.set_ylim(0, max(0.65, compare["r"].max() * 1.15))
    for i, row in compare.iterrows():
        ax.text(i, row["r"] + 0.02, f"r={row['r']:.2f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "phase2_correlation_comparison.png", dpi=150)
    plt.close(fig)

    # One-slide summary: scatters + correlation bars (pink chrome)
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
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.9], hspace=0.35, wspace=0.28)
        ax_go = fig.add_subplot(gs[0, 0])
        ax_fin = fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[1, :])

        for ax, ycol, ylab, subtitle, pdf in [
            (ax_go, "attempts_per_pa", "Attempts per PA", "Going: how often they run", df),
            (ax_fin, "sb_pct", "SB% (SB / (SB+CS))", "Finishing: success when they run", att_df),
        ]:
            for yr in seasons:
                sub = pdf[pdf["Season"] == yr]
                ax.scatter(
                    sub["sprint_speed_ft_s"],
                    sub[ycol],
                    alpha=0.8,
                    s=30,
                    c=colors.get(yr, PINK_EDGE),
                    label=str(yr),
                    edgecolors="white",
                    linewidths=0.45,
                )
            sub = pdf.dropna(subset=["sprint_speed_ft_s", ycol])
            z = np.polyfit(sub["sprint_speed_ft_s"], sub[ycol], 1)
            xs = np.linspace(
                sub["sprint_speed_ft_s"].min(), sub["sprint_speed_ft_s"].max(), 100
            )
            ax.plot(
                xs,
                np.poly1d(z)(xs),
                linestyle="--",
                color=PINK_EDGE,
                alpha=0.9,
                linewidth=1.6,
            )
            pr, _ = stats.pearsonr(sub["sprint_speed_ft_s"], sub[ycol])
            sr, _ = stats.spearmanr(sub["sprint_speed_ft_s"], sub[ycol])
            ax.set_xlabel("Sprint speed (ft/s)")
            ax.set_ylabel(ylab)
            ax.set_title(
                f"{subtitle}\nr = {pr:.2f}, ρ = {sr:.2f} (n = {len(sub)})", fontsize=10
            )
            ax.grid(True, alpha=0.28, color=PINK_ROW_A)
        leg = ax_go.legend(
            title="Season",
            fontsize=8,
            loc="upper left",
            framealpha=0.95,
            edgecolor=PINK_EDGE,
            fancybox=False,
        )
        leg.get_frame().set_linewidth(1.0)
        leg.get_title().set_color(PINK_TITLE)

        metrics = ["Attempts/PA\n(going)", "Attempts\n(going)", "SB%\n(finishing)"]
        rs = [going[1]["pearson_r"], going[0]["pearson_r"], finishing[0]["pearson_r"]]
        bar_colors = [PINK_TITLE, PINK_HEADER, "#F06292"]
        bars = ax_bar.bar(metrics, rs, color=bar_colors, edgecolor="white", width=0.55)
        ax_bar.axhline(0, color=PINK_EDGE, linewidth=0.8)
        ax_bar.set_ylim(0, 0.72)
        ax_bar.set_ylabel("Pearson r vs sprint speed")
        ax_bar.set_title("Correlation strength: going >> finishing", fontsize=11)
        for bar, r in zip(bars, rs):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"r = {r:.2f}",
                ha="center",
                fontsize=11,
                fontweight="bold",
                color=PINK_TITLE,
            )
        ax_bar.axvspan(-0.5, 1.5, alpha=0.12, color=PINK_ROW_A, zorder=0)
        ax_bar.axvspan(1.5, 2.5, alpha=0.18, color="#F8BBD9", zorder=0)
        ax_bar.grid(True, axis="y", alpha=0.28, color=PINK_ROW_A)

        fig.suptitle(
            "Phase 2: Speed and stealing — attempts vs success (2023–2025, player-season)",
            fontsize=13,
            fontweight="bold",
            color=PINK_TITLE,
            y=0.98,
        )
        fig.savefig(
            OUT / "phase2_summary.png",
            dpi=150,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)

    print(f"\nPlots saved to {OUT}/")
    print("Note: BsR/wSB not in current CSV (trimmed columns); use SB/CS/attempts/SB% only.")


if __name__ == "__main__":
    main()

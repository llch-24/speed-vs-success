"""
Merge Baseball Savant sprint speed (via pybaseball) into a FanGraphs export.

Join path: 2025Stats.csv IDfg (FanGraphs) -> Chadwick key_mlbam -> Savant player_id
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from pybaseball import chadwick_register, statcast_sprint_speed


def _sprint_id_column(sprint: pd.DataFrame) -> str:
    for c in ("player_id", "mlbam", "id"):
        if c in sprint.columns:
            return c
    raise ValueError(
        f"Could not find player id column in sprint data. Columns: {list(sprint.columns)}"
    )


def _sprint_value_column(sprint: pd.DataFrame) -> str:
    for c in sprint.columns:
        cl = c.lower().replace(" ", "_")
        if "sprint" in cl and "speed" in cl and "percentile" not in cl:
            return c
    raise ValueError(
        f"Could not find sprint speed column. Columns: {list(sprint.columns)}"
    )


def _optional_opp_column(sprint: pd.DataFrame) -> str | None:
    for c in sprint.columns:
        cl = c.lower()
        if "competitive" in cl and "opp" in cl:
            return c
    for c in sprint.columns:
        if c.lower() in ("opp", "opportunities"):
            return c
    return None


def _normalize_fg_id(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def main() -> None:
    p = argparse.ArgumentParser(description="Add Savant sprint speed to FanGraphs stats CSV")
    p.add_argument(
        "--input",
        type=Path,
        default=Path("2025Stats.csv"),
        help="Input CSV (FanGraphs export with IDfg, Season)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("2025Stats_with_sprint.csv"),
        help="Output path",
    )
    p.add_argument("--year", type=int, default=2025, help="Sprint speed leaderboard season")
    p.add_argument(
        "--min-opp",
        type=int,
        default=10,
        help="Min competitive runs for Savant leaderboard (default 10; lower = more players, noisier)",
    )
    args = p.parse_args()

    if not args.input.exists():
        print(f"Missing {args.input}", file=sys.stderr)
        sys.exit(1)

    stats = pd.read_csv(args.input, low_memory=False)
    if "IDfg" not in stats.columns:
        print("Input CSV must include column IDfg (FanGraphs).", file=sys.stderr)
        sys.exit(1)
    if "Season" in stats.columns:
        seasons = stats["Season"].dropna().unique()
        if len(seasons) and int(seasons[0]) != args.year:
            print(
                f"Warning: Season in file is {list(seasons)[:3]}; fetching sprint for {args.year}.",
                file=sys.stderr,
            )

    print("Loading Chadwick register (ID map)...")
    reg = chadwick_register()
    reg = reg.loc[reg["key_fangraphs"] > 0].copy()
    reg = reg.loc[reg["key_mlbam"] > 0].copy()
    reg = reg.drop_duplicates(subset=["key_fangraphs"], keep="first")[
        ["key_fangraphs", "key_mlbam"]
    ].rename(columns={"key_mlbam": "mlbam"})

    stats = stats.copy()
    stats["IDfg"] = _normalize_fg_id(stats["IDfg"])
    stats = stats.merge(reg, how="left", left_on="IDfg", right_on="key_fangraphs", validate="m:1")
    stats = stats.drop(columns=["key_fangraphs"], errors="ignore")

    n_mapped = stats["mlbam"].notna().sum()
    print(f"Rows with MLBAM from Chadwick: {n_mapped} / {len(stats)}")

    print(f"Fetching Statcast sprint speed ({args.year}, min_opp={args.min_opp})...")
    sprint = statcast_sprint_speed(args.year, min_opp=args.min_opp)
    pid_col = _sprint_id_column(sprint)
    spd_col = _sprint_value_column(sprint)
    opp_col = _optional_opp_column(sprint)

    sprint = sprint[[pid_col] + [spd_col] + ([opp_col] if opp_col else [])].copy()
    sprint = sprint.rename(
        columns={pid_col: "mlbam", spd_col: "sprint_speed_ft_s", **({opp_col: "sprint_opportunities"} if opp_col else {})}
    )
    sprint["mlbam"] = pd.to_numeric(sprint["mlbam"], errors="coerce").astype("Int64")
    sprint = sprint.dropna(subset=["mlbam", "sprint_speed_ft_s"])
    sprint = sprint.drop_duplicates(subset=["mlbam"], keep="first")

    out = stats.merge(
        sprint,
        how="left",
        on="mlbam",
        validate="m:1",
    )

    n_sprint = out["sprint_speed_ft_s"].notna().sum()
    print(f"Rows with sprint speed: {n_sprint} / {len(out)}")

    # Useful summary columns first (do not drop existing)
    if "sprint_speed_ft_s" in out.columns and "sprint_opportunities" not in out.columns:
        pass  # already only renamed if present

    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

"""
Build 2023–2025 batting + Savant sprint speed for players in 2025Stats.csv.

- 2025: FanGraphs columns from 2025Stats.csv (your export).
- 2023–2024: FanGraphs is blocked here; fills core batting via MLB Stats API
  with the same column names where possible (advanced FG-only cols are NaN).
- Sprint speed: Baseball Savant via pybaseball for each season.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from pybaseball import chadwick_register, statcast_sprint_speed

SEASONS = (2023, 2024, 2025)

MLB_STAT_MAP = {
    "age": "Age",
    "gamesPlayed": "G",
    "atBats": "AB",
    "plateAppearances": "PA",
    "hits": "H",
    "doubles": "2B",
    "triples": "3B",
    "homeRuns": "HR",
    "runs": "R",
    "rbi": "RBI",
    "baseOnBalls": "BB",
    "intentionalWalks": "IBB",
    "strikeOuts": "SO",
    "hitByPitch": "HBP",
    "sacFlies": "SF",
    "sacBunts": "SH",
    "groundIntoDoublePlay": "GDP",
    "stolenBases": "SB",
    "caughtStealing": "CS",
    "avg": "AVG",
    "obp": "OBP",
    "slg": "SLG",
    "ops": "OPS",
    "babip": "BABIP",
}


def _sprint_id_column(sprint: pd.DataFrame) -> str:
    for c in ("player_id", "mlbam", "id"):
        if c in sprint.columns:
            return c
    raise ValueError(f"No player id in sprint data: {list(sprint.columns)}")


def _sprint_value_column(sprint: pd.DataFrame) -> str:
    for c in sprint.columns:
        cl = c.lower().replace(" ", "_")
        if "sprint" in cl and "speed" in cl and "percentile" not in cl:
            return c
    raise ValueError(f"No sprint speed column: {list(sprint.columns)}")


def _optional_opp_column(sprint: pd.DataFrame) -> str | None:
    for c in sprint.columns:
        cl = c.lower()
        if "competitive" in cl and "opp" in cl:
            return c
    for c in sprint.columns:
        if c.lower() in ("opp", "opportunities"):
            return c
    return None


def fetch_team_abbrev(season: int) -> dict[int, str]:
    url = f"https://statsapi.mlb.com/api/v1/teams?season={season}&sportId=1"
    with urllib.request.urlopen(url, timeout=60) as r:
        teams = json.load(r)["teams"]
    return {t["id"]: t["abbreviation"] for t in teams}


def fetch_mlb_season_row(mlbam: int, season: int, team_abbrev: dict[int, str]) -> dict | None:
    url = (
        f"https://statsapi.mlb.com/api/v1/people/{mlbam}/stats"
        f"?stats=season&group=hitting&season={season}"
    )
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.load(r)
    except urllib.error.HTTPError:
        return None

    for block in data.get("stats", []):
        for split in block.get("splits", []):
            if str(split.get("season")) != str(season):
                continue
            stat = split.get("stat", {})
            row: dict = {"Season": season, "mlbam": mlbam}
            row["Name"] = split.get("player", {}).get("fullName")
            tid = split.get("team", {}).get("id")
            row["Team"] = team_abbrev.get(tid, "") if tid else ""
            for mlb_key, fg_col in MLB_STAT_MAP.items():
                val = stat.get(mlb_key)
                if fg_col in ("AVG", "OBP", "SLG", "OPS", "BABIP") and isinstance(val, str):
                    val = float(val) if val else None
                row[fg_col] = val
            return row
    return None


def fetch_sprint(year: int, min_opp: int) -> pd.DataFrame:
    sprint = statcast_sprint_speed(year, min_opp=min_opp)
    pid_col = _sprint_id_column(sprint)
    spd_col = _sprint_value_column(sprint)
    opp_col = _optional_opp_column(sprint)
    cols = [pid_col, spd_col] + ([opp_col] if opp_col else [])
    sprint = sprint[cols].copy()
    rename = {pid_col: "mlbam", spd_col: "sprint_speed_ft_s"}
    if opp_col:
        rename[opp_col] = "sprint_opportunities"
    sprint = sprint.rename(columns=rename)
    sprint["mlbam"] = pd.to_numeric(sprint["mlbam"], errors="coerce").astype("Int64")
    sprint["Season"] = year
    return sprint.dropna(subset=["mlbam", "sprint_speed_ft_s"]).drop_duplicates(
        subset=["mlbam", "Season"], keep="first"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--active-roster", type=Path, default=Path("2025Stats.csv"))
    p.add_argument("--output", type=Path, default=Path("batting_2023_2025_with_sprint.csv"))
    p.add_argument("--min-opp", type=int, default=10)
    p.add_argument("--sleep", type=float, default=0.05, help="Delay between MLB API calls")
    args = p.parse_args()

    if not args.active_roster.exists():
        print(f"Missing {args.active_roster}", file=sys.stderr)
        sys.exit(1)

    fg_2025 = pd.read_csv(args.active_roster, low_memory=False)
    if "IDfg" not in fg_2025.columns:
        print("2025Stats.csv must include IDfg", file=sys.stderr)
        sys.exit(1)
    active_ids = set(pd.to_numeric(fg_2025["IDfg"], errors="coerce").dropna().astype(int))
    print(f"Active 2025 players: {len(active_ids)}")

    print("Loading Chadwick register...")
    reg = chadwick_register()
    reg = reg.loc[(reg["key_fangraphs"] > 0) & (reg["key_mlbam"] > 0)].copy()
    reg = reg.drop_duplicates(subset=["key_fangraphs"], keep="first")
    reg["key_fangraphs"] = reg["key_fangraphs"].astype(int)
    reg["key_mlbam"] = reg["key_mlbam"].astype(int)

    id_map = reg.set_index("key_fangraphs")["key_mlbam"].to_dict()
    mlbams = [int(id_map[i]) for i in active_ids if i in id_map]
    print(f"Mapped to MLBAM: {len(mlbams)} / {len(active_ids)}")

    # 2025 FanGraphs export
    fg_2025 = fg_2025.copy()
    fg_2025["IDfg"] = pd.to_numeric(fg_2025["IDfg"], errors="coerce").astype("Int64")
    fg_2025["Season"] = 2025
    fg_2025["mlbam"] = fg_2025["IDfg"].map(id_map)
    fg_2025["mlbam"] = pd.to_numeric(fg_2025["mlbam"], errors="coerce").astype("Int64")

    # 2023–2024 via MLB API
    mlb_rows: list[dict] = []
    for year in (2023, 2024):
        print(f"Fetching MLB batting {year}...")
        team_abbrev = fetch_team_abbrev(year)
        for i, mlbam in enumerate(mlbams, 1):
            row = fetch_mlb_season_row(mlbam, year, team_abbrev)
            if row:
                row["IDfg"] = next((fg for fg, m in id_map.items() if m == mlbam), None)
                mlb_rows.append(row)
            if args.sleep:
                time.sleep(args.sleep)
            if i % 50 == 0:
                print(f"  {i}/{len(mlbams)}")
        print(f"  Got {sum(1 for r in mlb_rows if r['Season']==year)} rows for {year}")

    mlb_df = pd.DataFrame(mlb_rows)
    if not mlb_df.empty:
        mlb_df["IDfg"] = pd.to_numeric(mlb_df["IDfg"], errors="coerce").astype("Int64")

    # Align columns: union of 2025 FG cols + mlb cols
    all_cols = list(dict.fromkeys(list(fg_2025.columns) + list(mlb_df.columns)))
    fg_2025 = fg_2025.reindex(columns=all_cols)
    mlb_df = mlb_df.reindex(columns=all_cols)
    batting = pd.concat([mlb_df, fg_2025], ignore_index=True)
    batting = batting[batting["Season"].isin(SEASONS)]

    print("Fetching Savant sprint speed...")
    sprint_parts = [fetch_sprint(y, args.min_opp) for y in SEASONS]
    sprint = pd.concat(sprint_parts, ignore_index=True)

    out = batting.merge(sprint, how="left", on=["mlbam", "Season"], validate="m:1")

    front = [
        c
        for c in (
            "IDfg",
            "Season",
            "Name",
            "Team",
            "Age",
            "mlbam",
            "sprint_speed_ft_s",
            "sprint_opportunities",
            "SB",
            "CS",
            "PA",
            "G",
        )
        if c in out.columns
    ]
    rest = [c for c in out.columns if c not in front]
    out = out[front + rest].sort_values(["Name", "Season"]).reset_index(drop=True)

    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")
    print(f"  Rows: {len(out)} ({out['IDfg'].nunique()} players)")
    print(f"  By season:\n{out.groupby('Season').size().to_string()}")
    print(f"  Sprint speed present: {out['sprint_speed_ft_s'].notna().sum()} / {len(out)}")


if __name__ == "__main__":
    main()

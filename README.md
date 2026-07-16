# Sprint speed and stolen bases

Looks at how Baseball Savant sprint speed relates to stolen-base outcomes for MLB batters (2023–2025).

## Main finding

Sprint speed lines up closely with how often players steal (and how often they try). It does not line up much with steal success rate (SB%). Faster players run more; they are not clearly better at converting attempts once they go.

## Data

| File | What it is |
|------|------------|
| `2025Stats.csv` | FanGraphs batting export (2025 roster seed) |
| `batting_2023_2025_with_sprint.csv` | Built panel: batting + sprint speed by season |
| `batting_stats_with_salary_2025.csv` | 2025 batting with sprint speed merged in |
| `phase1_correlations.csv` / `phase2_correlations.csv` | Correlation tables from the analyses |

Sprint speed comes from Baseball Savant (via pybaseball). Batting for 2025 is from FanGraphs; 2023–2024 batting is filled from the MLB Stats API when FanGraphs is unavailable.

## Scripts

1. **`build_three_season_dataset.py`** — Builds the 2023–2025 panel with sprint speed.
2. **`add_sprint_speed.py`** — Merges Savant sprint speed into a single FanGraphs export.
3. **`analyze_phase1.py`** — Speed vs SB volume and SB% (baseline).
4. **`analyze_phase2.py`** — Speed vs attempts (“going”) vs success (“finishing”).

Figures are written to `figures/`.

## Run

```bash
pip install pandas numpy matplotlib scipy pybaseball
python build_three_season_dataset.py
python analyze_phase1.py
python analyze_phase2.py
```

Phase 1 and 2 only need `batting_2023_2025_with_sprint.csv` (already in the repo), so you can skip the build step if you just want to regenerate plots and correlation CSVs.

"""Central configuration: paths, season constants, and modeling conventions.

Keeping these in one place (rather than scattered through notebooks) is what makes
the analysis reproducible -- every module and notebook derives its paths and season
boundaries from here.
"""

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

for _d in (RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED_CSV = DATA_DIR / "k_2026.csv"

# --- Seasons ---------------------------------------------------------------
# The seed file spans 2021-2025.
FIRST_SEASON = 2021
LAST_SEASON = 2025

# Core deliverable: predict 2025 trained only on data through 2024.
# 2025 is the target because it is a completed season, so predictions can be
# graded against known results rather than merely inspected.
TARGET_SEASON = 2025

# Extension: retrain through 2025 and project 2026.
EXTENSION_SEASON = 2026

# Rolling-origin backtest folds: (train_seasons, test_season).
# Each fold trains only on seasons strictly before its test season.
BACKTEST_FOLDS = [
    (list(range(2021, 2023)), 2023),
    (list(range(2021, 2024)), 2024),
    (list(range(2021, 2025)), 2025),  # <- doubles as the core deliverable
]

# --- Player filtering ------------------------------------------------------
# MLB StatsAPI primaryPosition codes we keep. "1" = Pitcher, "Y" = Two-Way Player.
# Everything else is a position player who only pitched in blowouts. Those rows are
# not noisy pitcher observations -- they are a different data-generating process, so
# shrinkage cannot rescue them and they are dropped outright.
PITCHER_POSITION_CODES = {"1", "Y"}

# --- Statcast pitch-level event vocabularies -------------------------------
# CSW% = (called strikes + whiffs) / total pitches.
# Reference for the CSW% definition (Alex Chamberlain, FanGraphs):
# https://blogs.fangraphs.com/introducing-csw-a-new-plate-discipline-metric/
CALLED_STRIKE_DESCRIPTIONS = {"called_strike"}

WHIFF_DESCRIPTIONS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul_tip",
    "missed_bunt",
}

SWING_DESCRIPTIONS = WHIFF_DESCRIPTIONS | {
    "foul",
    "foul_bunt",
    "hit_into_play",
}

FOUL_DESCRIPTIONS = {"foul", "foul_bunt"}

IN_PLAY_DESCRIPTIONS = {"hit_into_play"}

# Anything that advances the strike count (or ends the PA in contact). Used for
# first-pitch-strike rate; balls, HBP and pitchouts are the complement.
STRIKE_DESCRIPTIONS = (
    CALLED_STRIKE_DESCRIPTIONS
    | WHIFF_DESCRIPTIONS
    | FOUL_DESCRIPTIONS
    | IN_PLAY_DESCRIPTIONS
    | {"automatic_strike"}
)

STRIKEOUT_EVENTS = {"strikeout", "strikeout_double_play"}

# Statcast `zone` 1-9 are inside the strike zone; 11-14 are outside.
IN_ZONE_MAX = 9

# --- Published expected-K% formula -----------------------------------------
# Mike Podhorzer's "definitive pitcher expected K% formula" (FanGraphs), fit on
# 1,629 pitcher-seasons from 2008-2012 with >=50 IP, R^2 = 0.892:
#     xK% = -0.61 + 1.1538*(L/Str) + 1.4696*(S/Str) + 0.9417*(F/Str)
# where the denominator Str is total strikes = called + swinging + foul + in-play
# (Baseball-Reference "Pitch Summary" convention, so L/Str + S/Str + F/Str + I/Str
# = 1). Reproducing it on our Statcast aggregation returns a 2023 league xK% of
# 0.2326 against an actual 0.2273, which confirms the denominator convention.
# Source: https://fantasy.fangraphs.com/the-definitive-pitcher-expected-k-formula/
XK_PUBLISHED_COEFS = {
    "intercept": -0.61,
    "l_str": 1.1538,
    "s_str": 1.4696,
    "f_str": 0.9417,
}

# --- Pitch classification --------------------------------------------------
FASTBALL_TYPES = {"FF", "SI", "FC", "FT"}
BREAKING_TYPES = {"SL", "CU", "KC", "SV", "ST", "SC", "CS"}
OFFSPEED_TYPES = {"CH", "FS", "FO", "KN"}

# --- Modeling conventions --------------------------------------------------
RANDOM_SEED = 20260829

# Recency weights applied to a pitcher's prior seasons when building lagged
# features (most recent season first). Mirrors the Marcel convention of weighting
# recent performance more heavily.
# Reference: https://www.tangotiger.net/marcel/
RECENCY_WEIGHTS = [5.0, 4.0, 3.0, 2.0]

"""Data acquisition: pulls external pre-target-season data and caches it locally.

Two external sources are used beyond the provided `k_2026.csv`:

1. Baseball Savant pitch-level Statcast data, fetched directly from Savant's CSV
   export endpoint with `requests` (see `_fetch_savant_chunk`), then aggregated to
   pitcher-seasons to derive plate-discipline and pitch-quality features. Pitch-level
   data is used rather than a Savant leaderboard because the custom leaderboard
   exposes `whiff_percent` but never populates `called_strike_percent`, so the
   called-strike and swinging-strike split cannot be derived from it.
   Source: https://baseballsavant.mlb.com/statcast_search

2. MLB StatsAPI player metadata, used only for each player's `primaryPosition`, so
   position players who pitched in blowouts can be filtered out (see
   `cfg.PITCHER_POSITION_CODES`).
   Source: https://statsapi.mlb.com/api/v1/people


Every pull is cached to `data/raw/` as parquet. Re-running is cheap and produces
identical inputs, which is what keeps the downstream analysis reproducible.

Run as a script to materialize the full cache:
    python -m src.acquire
"""

from __future__ import annotations

import time

import pandas as pd
import requests

try:  # pragma: no cover - import shim so this works as script or module
    from . import config as cfg
except ImportError:  # pragma: no cover
    import config as cfg


# Only these pitch-level columns are retained; the full Statcast feed is ~90
# columns wide and most are irrelevant here.
PITCH_COLUMNS = [
    "game_pk",
    "game_date",
    "game_year",
    "game_type",
    "pitcher",
    "description",
    "events",
    "pitch_type",
    "release_speed",
    "release_spin_rate",
    "release_extension",
    "zone",
    "balls",
    "strikes",
    "inning",
    "inning_topbot",
    "at_bat_number",
    "pitch_number",
]

STATSAPI_PEOPLE_URL = "https://statsapi.mlb.com/api/v1/people"


# --------------------------------------------------------------------------
# Seed data
# --------------------------------------------------------------------------
def load_seed() -> pd.DataFrame:
    """Load the provided k_2026.csv (utf-8-sig strips the BOM on `Season`)."""
    df = pd.read_csv(cfg.SEED_CSV, encoding="utf-8-sig")
    df = df.rename(
        columns={
            "Season": "season",
            "Name": "name",
            "PlayerId": "player_id",
            "Team": "team",
            "K%": "k_pct",
            "TBF": "tbf",
            "Stuff+": "stuff_plus",
            "Age": "age",
        }
    )
    # K% arrives as a 0-1 proportion. Recover the integer strikeout count implied by
    # the rate and TBF -- the binomial model needs successes/trials, not a rate.
    df["strikeouts"] = (df["k_pct"] * df["tbf"]).round().astype(int)
    return df


# --------------------------------------------------------------------------
# Statcast pitch-level data
# --------------------------------------------------------------------------
SAVANT_CSV_URL = "https://baseballsavant.mlb.com/statcast_search/csv"

# Savant truncates any single response at 25k rows, so pull in short date chunks and
# assert we stayed under the cap.
SAVANT_ROW_CAP = 25_000
CHUNK_DAYS = 3


def _savant_params(start: str, end: str) -> dict:
    """Query params for Savant's pitch-level export, regular season only (hfGT=R|)."""
    return {
        "all": "true", "hfGT": "R|", "player_type": "pitcher",
        "game_date_gt": start, "game_date_lt": end,
        "min_pitches": "0", "min_results": "0", "group_by": "name",
        "sort_col": "pitches", "player_event_sort": "h_launch_speed",
        "sort_order": "desc", "min_abs": "0", "type": "details",
    }


def _fetch_savant_chunk(start: str, end: str, retries: int = 5) -> pd.DataFrame:
    """Fetch one date range, retrying transient non-CSV responses.

    Savant intermittently returns an HTML error page under sustained request load;
    parsing that as CSV is what breaks a naive sequential pull, so validate the
    payload looks like the expected CSV before handing it to pandas.
    """
    import io

    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(
                SAVANT_CSV_URL,
                params=_savant_params(start, end),
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=180,
            )
            text = resp.text
            if resp.status_code != 200 or "pitch_type" not in text[:200]:
                raise ValueError(f"unexpected payload (status {resp.status_code})")
            df = pd.read_csv(io.StringIO(text), low_memory=False)
            if len(df) >= SAVANT_ROW_CAP:
                raise ValueError(f"hit {SAVANT_ROW_CAP}-row cap for {start}..{end}")
            return df
        except Exception as exc:  # noqa: BLE001 - retry any transport/parse failure
            last_err = exc
            time.sleep(2.0 * (attempt + 1))  # linear backoff
    raise RuntimeError(f"Savant fetch failed for {start}..{end}: {last_err}")


def fetch_season_pitches(season: int, force: bool = False) -> pd.DataFrame:
    """Download (or load from cache) one regular season of pitch-level Statcast data."""
    path = cfg.RAW_DIR / f"statcast_pitches_{season}.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)

    # Wide date window so shifting schedules (e.g. the 2022 lockout-delayed start)
    # don't truncate a season; hfGT=R| keeps it to regular-season games.
    days = pd.date_range(f"{season}-03-01", f"{season}-11-15", freq=f"{CHUNK_DAYS}D")
    frames = []
    for start in days:
        end = min(start + pd.Timedelta(days=CHUNK_DAYS - 1), pd.Timestamp(f"{season}-11-15"))
        chunk = _fetch_savant_chunk(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        if len(chunk):
            keep = [c for c in PITCH_COLUMNS if c in chunk.columns]
            frames.append(chunk[keep])
        time.sleep(0.4)  # be polite to a public endpoint

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PITCH_COLUMNS)
    if "game_type" in out.columns:
        out = out[out["game_type"] == "R"]
    out.to_parquet(path, index=False)
    return out


def fetch_all_pitches(force: bool = False) -> pd.DataFrame:
    """Fetch every season in the configured range and concatenate."""
    frames = []
    for season in range(cfg.FIRST_SEASON, cfg.LAST_SEASON + 1):
        t0 = time.time()
        df = fetch_season_pitches(season, force=force)
        print(f"  {season}: {len(df):,} pitches ({time.time() - t0:.1f}s)", flush=True)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Primary positions (MLB StatsAPI)
# --------------------------------------------------------------------------
def fetch_primary_positions(player_ids, force: bool = False) -> pd.DataFrame:
    """Look up each player's primary position.

    Returns one row per player with the StatsAPI position code -- "1" for Pitcher
    and "Y" for Two-Way Player are the codes we keep downstream.
    """
    path = cfg.RAW_DIR / "primary_positions.parquet"
    if path.exists() and not force:
        cached = pd.read_parquet(path)
        missing = sorted(set(player_ids) - set(cached["player_id"]))
        if not missing:
            return cached
    else:
        cached = pd.DataFrame(columns=["player_id", "full_name", "position_code",
                                       "position_abbr", "position_type"])
        missing = sorted(set(player_ids))

    rows = []
    # StatsAPI accepts batched personIds; chunk to keep URLs a sane length.
    for i in range(0, len(missing), 200):
        chunk = missing[i : i + 200]
        resp = requests.get(
            STATSAPI_PEOPLE_URL,
            params={"personIds": ",".join(str(x) for x in chunk)},
            timeout=60,
        )
        resp.raise_for_status()
        for person in resp.json().get("people", []):
            pos = person.get("primaryPosition", {}) or {}
            rows.append(
                {
                    "player_id": person["id"],
                    "full_name": person.get("fullName"),
                    "position_code": pos.get("code"),
                    "position_abbr": pos.get("abbreviation"),
                    "position_type": pos.get("type"),
                }
            )
        time.sleep(0.2)  # be polite to the public API

    out = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
    out = out.drop_duplicates(subset="player_id", keep="last")
    out.to_parquet(path, index=False)
    return out


# --------------------------------------------------------------------------
# Pitcher-season aggregation
# --------------------------------------------------------------------------
def _starter_flags(pitches: pd.DataFrame) -> pd.DataFrame:
    """Identify each game's starting pitcher for each side.

    The pitcher who faced the first batter of a half-inning side started that game
    for their team, so the row with the minimum at_bat_number per
    (game_pk, inning_topbot) identifies the starter.
    """
    firsts = (
        pitches.sort_values("at_bat_number")
        .groupby(["game_pk", "inning_topbot"], as_index=False, observed=True)
        .first()[["game_pk", "inning_topbot", "pitcher"]]
        .rename(columns={"pitcher": "starter"})
    )
    merged = pitches.merge(firsts, on=["game_pk", "inning_topbot"], how="left")
    merged["is_start"] = merged["pitcher"] == merged["starter"]
    return merged


def aggregate_pitcher_seasons(pitches: pd.DataFrame) -> pd.DataFrame:
    """Collapse pitch-level Statcast rows into one row per pitcher-season."""
    df = pitches.copy()

    desc = df["description"]
    df["is_called_strike"] = desc.isin(cfg.CALLED_STRIKE_DESCRIPTIONS)
    df["is_whiff"] = desc.isin(cfg.WHIFF_DESCRIPTIONS)
    df["is_swing"] = desc.isin(cfg.SWING_DESCRIPTIONS)
    df["in_zone"] = df["zone"].le(cfg.IN_ZONE_MAX)
    df["is_pa_end"] = df["events"].notna() & (df["events"] != "")
    df["is_strikeout"] = df["events"].isin(cfg.STRIKEOUT_EVENTS)

    # Strike-outcome decomposition behind the published xK% formula (see
    # cfg.XK_PUBLISHED_COEFS): every strike is looking, swinging, foul, or in-play.
    df["is_foul"] = desc.isin(cfg.FOUL_DESCRIPTIONS)
    df["is_in_play"] = desc.isin(cfg.IN_PLAY_DESCRIPTIONS)
    df["is_strike"] = desc.isin(cfg.STRIKE_DESCRIPTIONS)

    # First pitch of a plate appearance -> first-pitch-strike rate (F-Strike%).
    df["is_first_pitch"] = df["balls"].eq(0) & df["strikes"].eq(0)
    df["is_first_pitch_strike"] = df["is_first_pitch"] & df["is_strike"]

    df["is_fastball"] = df["pitch_type"].isin(cfg.FASTBALL_TYPES)
    df["is_breaking"] = df["pitch_type"].isin(cfg.BREAKING_TYPES)
    df["is_offspeed"] = df["pitch_type"].isin(cfg.OFFSPEED_TYPES)

    df = _starter_flags(df)

    g = df.groupby(["pitcher", "game_year"], observed=True)
    agg = g.agg(
        pitches=("description", "size"),
        called_strikes=("is_called_strike", "sum"),
        whiffs=("is_whiff", "sum"),
        swings=("is_swing", "sum"),
        in_zone_pitches=("in_zone", "sum"),
        fouls=("is_foul", "sum"),
        in_play=("is_in_play", "sum"),
        first_pitches=("is_first_pitch", "sum"),
        first_pitch_strikes=("is_first_pitch_strike", "sum"),
        sc_tbf=("is_pa_end", "sum"),
        sc_strikeouts=("is_strikeout", "sum"),
        avg_extension=("release_extension", "mean"),
        fastball_pitches=("is_fastball", "sum"),
        breaking_pitches=("is_breaking", "sum"),
        offspeed_pitches=("is_offspeed", "sum"),
    ).reset_index()

    # Zone-split swing behaviour (chase / in-zone aggression).
    zone_g = df[df["in_zone"]].groupby(["pitcher", "game_year"], observed=True)
    z = zone_g.agg(z_swings=("is_swing", "sum"), z_whiffs=("is_whiff", "sum")).reset_index()

    oz_g = df[~df["in_zone"]].groupby(["pitcher", "game_year"], observed=True)
    oz = oz_g.agg(
        oz_pitches=("is_swing", "size"), oz_swings=("is_swing", "sum")
    ).reset_index()

    # Fastball velocity / spin, measured only on fastballs so a pitcher's arsenal
    # mix doesn't contaminate the reading.
    fb = (
        df[df["is_fastball"]]
        .groupby(["pitcher", "game_year"], observed=True)
        .agg(fb_velo=("release_speed", "mean"), fb_spin=("release_spin_rate", "mean"))
        .reset_index()
    )

    # Arsenal breadth: pitch types thrown at least 5% of the time.
    mix = (
        df.dropna(subset=["pitch_type"])
        .groupby(["pitcher", "game_year", "pitch_type"], observed=True)
        .size()
        .rename("n")
        .reset_index()
    )
    mix["share"] = mix["n"] / mix.groupby(["pitcher", "game_year"], observed=True)["n"].transform("sum")
    arsenal = (
        mix[mix["share"] >= 0.05]
        .groupby(["pitcher", "game_year"], observed=True)
        .size()
        .rename("n_pitch_types")
        .reset_index()
    )

    # Role: share of a pitcher's appearances that were starts.
    games = (
        df.groupby(["pitcher", "game_year"], observed=True)
        .agg(games=("game_pk", "nunique"))
        .reset_index()
    )
    starts = (
        df[df["is_start"]]
        .groupby(["pitcher", "game_year"], observed=True)
        .agg(games_started=("game_pk", "nunique"))
        .reset_index()
    )

    for extra in (z, oz, fb, arsenal, games, starts):
        agg = agg.merge(extra, on=["pitcher", "game_year"], how="left")

    agg["games_started"] = agg["games_started"].fillna(0)
    agg["n_pitch_types"] = agg["n_pitch_types"].fillna(1)

    # --- Rates ---
    p = agg["pitches"].replace(0, pd.NA)
    agg["csw_pct"] = (agg["called_strikes"] + agg["whiffs"]) / p
    agg["cstr_pct"] = agg["called_strikes"] / p
    agg["swstr_pct"] = agg["whiffs"] / p
    agg["zone_pct"] = agg["in_zone_pitches"] / p
    agg["swing_pct"] = agg["swings"] / p
    agg["whiff_per_swing"] = agg["whiffs"] / agg["swings"].replace(0, pd.NA)
    agg["z_contact_pct"] = 1 - (agg["z_whiffs"] / agg["z_swings"].replace(0, pd.NA))
    agg["o_swing_pct"] = agg["oz_swings"] / agg["oz_pitches"].replace(0, pd.NA)
    agg["fastball_pct"] = agg["fastball_pitches"] / p
    agg["breaking_pct"] = agg["breaking_pitches"] / p
    agg["offspeed_pct"] = agg["offspeed_pitches"] / p
    agg["gs_share"] = agg["games_started"] / agg["games"].replace(0, pd.NA)
    agg["sc_k_pct"] = agg["sc_strikeouts"] / agg["sc_tbf"].replace(0, pd.NA)

    # --- Strike-outcome decomposition (per-strike normalisation) -------------
    # Rates on a per-strike rather than per-pitch basis, following the published
    # xK% formula. Normalising by strikes rather than pitches removes a pitcher's
    # overall ball/strike ratio from the comparison, isolating *what kind* of
    # strike they generate. l_str + s_str + f_str + i_str == 1 by construction.
    agg["foul_pct"] = agg["fouls"] / p
    agg["total_strikes"] = (
        agg["called_strikes"] + agg["whiffs"] + agg["fouls"] + agg["in_play"]
    )
    s = agg["total_strikes"].replace(0, pd.NA)
    agg["l_str"] = agg["called_strikes"] / s
    agg["s_str"] = agg["whiffs"] / s
    agg["f_str"] = agg["fouls"] / s
    agg["i_str"] = agg["in_play"] / s
    agg["strike_pct"] = agg["total_strikes"] / p

    # First-pitch strike rate (F-Strike%), the second input Mastersball names in
    # its K% projection formula alongside swinging-strike rate.
    # Source: https://mastersball.com/index.php?option=com_content&view=article&id=5573
    agg["f_strike_pct"] = agg["first_pitch_strikes"] / agg["first_pitches"].replace(0, pd.NA)

    # The published formula evaluated as-is, carried as a single composite feature.
    c = cfg.XK_PUBLISHED_COEFS
    agg["xk_pub"] = (
        c["intercept"]
        + c["l_str"] * agg["l_str"]
        + c["s_str"] * agg["s_str"]
        + c["f_str"] * agg["f_str"]
    )

    agg = agg.rename(columns={"pitcher": "player_id", "game_year": "season"})
    return agg.astype({"player_id": "int64", "season": "int64"})


def build_statcast_features(force: bool = False, refetch: bool = False) -> pd.DataFrame:
    """Full Statcast path: fetch pitches -> aggregate -> cache pitcher-season table.

    The two flags are deliberately separate. `force` re-runs only the aggregation
    from the pitch-level parquet already in `data/raw/` -- seconds, and what you
    want after adding a derived column. `refetch` additionally re-downloads every
    season from Savant, which takes hours and is only needed if the raw cache is
    missing or suspect.
    """
    path = cfg.PROCESSED_DIR / "statcast_pitcher_seasons.parquet"
    if path.exists() and not (force or refetch):
        return pd.read_parquet(path)

    print("Building Statcast pitcher-season features...", flush=True)
    # Aggregate one season at a time: every derived feature is defined within a
    # (pitcher, season), so there is nothing to gain from holding all ~3.5M pitches
    # in memory at once.
    frames = []
    for season in range(cfg.FIRST_SEASON, cfg.LAST_SEASON + 1):
        t0 = time.time()
        pitches = fetch_season_pitches(season, force=refetch)
        frames.append(aggregate_pitcher_seasons(pitches))
        print(
            f"  {season}: {len(pitches):,} pitches -> "
            f"{len(frames[-1]):,} pitcher-seasons ({time.time() - t0:.1f}s)",
            flush=True,
        )
        del pitches

    agg = pd.concat(frames, ignore_index=True)
    agg.to_parquet(path, index=False)
    print(f"Wrote {path} ({len(agg):,} pitcher-seasons)", flush=True)
    return agg


def main() -> None:
    seed = load_seed()
    print(f"Seed: {len(seed):,} player-seasons, {seed.player_id.nunique():,} players")

    statcast = build_statcast_features()

    ids = sorted(set(seed["player_id"]) | set(statcast["player_id"]))
    print(f"Fetching primary positions for {len(ids):,} players...", flush=True)
    pos = fetch_primary_positions(ids)
    print(pos["position_type"].value_counts().to_string())
    print("Acquisition complete.")


if __name__ == "__main__":
    main()

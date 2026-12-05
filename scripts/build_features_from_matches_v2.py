import re
from pathlib import Path
from collections import deque, defaultdict

import pandas as pd


# ============================================================
# Configuration
# ============================================================

INPUT_PATH = "botola_matches_all_seasons_clean.csv"
OUTPUT_PATH = "botola_model_dataset_v2.csv"


# ============================================================
# Basic utils
# ============================================================

def normalize_team_name(name):
    name = str(name).strip()
    name = re.sub(r"\s+", " ", name)
    return name


def result_to_points(result_for_team):
    if result_for_team == "W":
        return 3
    elif result_for_team == "D":
        return 1
    else:
        return 0


def match_result_for_team(goals_for, goals_against):
    if goals_for > goals_against:
        return "W"
    elif goals_for == goals_against:
        return "D"
    else:
        return "L"


def fix_result(home_goals, away_goals):
    if home_goals > away_goals:
        return "H"
    elif home_goals < away_goals:
        return "A"
    else:
        return "D"


def safe_div(a, b):
    if b == 0:
        return 0
    return a / b


def form_to_score(form_list):
    return sum(result_to_points(r) for r in form_list)


def last_n_points(matches):
    return sum(m["points"] for m in matches)


def last_n_goals_for(matches):
    return sum(m["goals_for"] for m in matches)


def last_n_goals_against(matches):
    return sum(m["goals_against"] for m in matches)


def compute_streak(form_list, target_results):
    """
    Calcule une série depuis le match le plus récent vers le plus ancien.
    Exemple :
    form = [W, D, W, W]
    win_streak = 2 si les deux derniers sont W W.
    unbeaten_streak = 4 si W/D uniquement.
    """
    streak = 0

    for r in reversed(form_list):
        if r in target_results:
            streak += 1
        else:
            break

    return streak


# ============================================================
# Team stats
# ============================================================

def empty_team_stats():
    return {
        # Global season stats
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "points": 0,
        "goals_for": 0,
        "goals_against": 0,

        # Home stats
        "home_played": 0,
        "home_wins": 0,
        "home_draws": 0,
        "home_losses": 0,
        "home_points": 0,
        "home_goals_for": 0,
        "home_goals_against": 0,

        # Away stats
        "away_played": 0,
        "away_wins": 0,
        "away_draws": 0,
        "away_losses": 0,
        "away_points": 0,
        "away_goals_for": 0,
        "away_goals_against": 0,

        # Recent form
        "form": deque(maxlen=10),
        "home_form": deque(maxlen=5),
        "away_form": deque(maxlen=5),

        # Recent match details
        "recent10": deque(maxlen=10),
        "recent_home5": deque(maxlen=5),
        "recent_away5": deque(maxlen=5),

        # Fatigue
        "last_match_date": None
    }


def compute_current_ranks(stats):
    ranking_data = []

    for team, s in stats.items():
        ranking_data.append({
            "team": team,
            "points": s["points"],
            "goal_diff": s["goals_for"] - s["goals_against"],
            "goals_for": s["goals_for"],
            "wins": s["wins"]
        })

    if not ranking_data:
        return {}

    ranking_df = pd.DataFrame(ranking_data)

    ranking_df = ranking_df.sort_values(
        by=["points", "goal_diff", "goals_for", "wins"],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    ranking_df["rank"] = ranking_df.index + 1

    return dict(zip(ranking_df["team"], ranking_df["rank"]))


def get_team_snapshot(stats, team, current_date):
    if team not in stats:
        stats[team] = empty_team_stats()

    s = stats[team]

    goal_diff = s["goals_for"] - s["goals_against"]
    home_goal_diff = s["home_goals_for"] - s["home_goals_against"]
    away_goal_diff = s["away_goals_for"] - s["away_goals_against"]

    form_all = list(s["form"])
    form_home = list(s["home_form"])
    form_away = list(s["away_form"])

    recent10 = list(s["recent10"])
    recent_home5 = list(s["recent_home5"])
    recent_away5 = list(s["recent_away5"])

    if s["last_match_date"] is None or pd.isna(s["last_match_date"]):
        days_since_last_match = 30
    else:
        days_since_last_match = (current_date - s["last_match_date"]).days
        if days_since_last_match < 0:
            days_since_last_match = 0

    return {
        # Global
        "played_before": s["played"],
        "wins_before": s["wins"],
        "draws_before": s["draws"],
        "losses_before": s["losses"],
        "points_before": s["points"],
        "goals_for_before": s["goals_for"],
        "goals_against_before": s["goals_against"],
        "goal_diff_before": goal_diff,

        "points_per_match_before": safe_div(s["points"], s["played"]),
        "goals_for_per_match_before": safe_div(s["goals_for"], s["played"]),
        "goals_against_per_match_before": safe_div(s["goals_against"], s["played"]),

        # Home
        "home_played_before": s["home_played"],
        "home_wins_before": s["home_wins"],
        "home_draws_before": s["home_draws"],
        "home_losses_before": s["home_losses"],
        "home_points_before": s["home_points"],
        "home_goals_for_before": s["home_goals_for"],
        "home_goals_against_before": s["home_goals_against"],
        "home_goal_diff_before": home_goal_diff,
        "home_points_per_match_before": safe_div(s["home_points"], s["home_played"]),
        "home_goals_for_per_match_before": safe_div(s["home_goals_for"], s["home_played"]),
        "home_goals_against_per_match_before": safe_div(s["home_goals_against"], s["home_played"]),

        # Away
        "away_played_before": s["away_played"],
        "away_wins_before": s["away_wins"],
        "away_draws_before": s["away_draws"],
        "away_losses_before": s["away_losses"],
        "away_points_before": s["away_points"],
        "away_goals_for_before": s["away_goals_for"],
        "away_goals_against_before": s["away_goals_against"],
        "away_goal_diff_before": away_goal_diff,
        "away_points_per_match_before": safe_div(s["away_points"], s["away_played"]),
        "away_goals_for_per_match_before": safe_div(s["away_goals_for"], s["away_played"]),
        "away_goals_against_per_match_before": safe_div(s["away_goals_against"], s["away_played"]),

        # Form last 5 / last 10
        "form_last5_score": form_to_score(form_all[-5:]),
        "form_last5_count": len(form_all[-5:]),

        "form_last10_score": form_to_score(form_all[-10:]),
        "form_last10_count": len(form_all[-10:]),

        "home_form_last5_score": form_to_score(form_home[-5:]),
        "home_form_last5_count": len(form_home[-5:]),

        "away_form_last5_score": form_to_score(form_away[-5:]),
        "away_form_last5_count": len(form_away[-5:]),

        # Recent numerical stats
        "points_last10": last_n_points(recent10),
        "goals_for_last10": last_n_goals_for(recent10),
        "goals_against_last10": last_n_goals_against(recent10),
        "goal_diff_last10": last_n_goals_for(recent10) - last_n_goals_against(recent10),

        "home_points_last5_at_home": last_n_points(recent_home5),
        "home_goals_for_last5_at_home": last_n_goals_for(recent_home5),
        "home_goals_against_last5_at_home": last_n_goals_against(recent_home5),

        "away_points_last5_away": last_n_points(recent_away5),
        "away_goals_for_last5_away": last_n_goals_for(recent_away5),
        "away_goals_against_last5_away": last_n_goals_against(recent_away5),

        # Streaks
        "win_streak": compute_streak(form_all, {"W"}),
        "unbeaten_streak": compute_streak(form_all, {"W", "D"}),
        "loss_streak": compute_streak(form_all, {"L"}),

        # Fatigue
        "days_since_last_match": days_since_last_match
    }


def update_team_stats(stats, home_team, away_team, home_goals, away_goals, match_date):
    if home_team not in stats:
        stats[home_team] = empty_team_stats()

    if away_team not in stats:
        stats[away_team] = empty_team_stats()

    home_result = match_result_for_team(home_goals, away_goals)
    away_result = match_result_for_team(away_goals, home_goals)

    home_points = result_to_points(home_result)
    away_points = result_to_points(away_result)

    # Home team update
    hs = stats[home_team]
    hs["played"] += 1
    hs["points"] += home_points
    hs["goals_for"] += home_goals
    hs["goals_against"] += away_goals

    if home_result == "W":
        hs["wins"] += 1
    elif home_result == "D":
        hs["draws"] += 1
    else:
        hs["losses"] += 1

    hs["home_played"] += 1
    hs["home_points"] += home_points
    hs["home_goals_for"] += home_goals
    hs["home_goals_against"] += away_goals

    if home_result == "W":
        hs["home_wins"] += 1
    elif home_result == "D":
        hs["home_draws"] += 1
    else:
        hs["home_losses"] += 1

    hs["form"].append(home_result)
    hs["home_form"].append(home_result)

    hs["recent10"].append({
        "points": home_points,
        "goals_for": home_goals,
        "goals_against": away_goals
    })

    hs["recent_home5"].append({
        "points": home_points,
        "goals_for": home_goals,
        "goals_against": away_goals
    })

    hs["last_match_date"] = match_date

    # Away team update
    as_ = stats[away_team]
    as_["played"] += 1
    as_["points"] += away_points
    as_["goals_for"] += away_goals
    as_["goals_against"] += home_goals

    if away_result == "W":
        as_["wins"] += 1
    elif away_result == "D":
        as_["draws"] += 1
    else:
        as_["losses"] += 1

    as_["away_played"] += 1
    as_["away_points"] += away_points
    as_["away_goals_for"] += away_goals
    as_["away_goals_against"] += home_goals

    if away_result == "W":
        as_["away_wins"] += 1
    elif away_result == "D":
        as_["away_draws"] += 1
    else:
        as_["away_losses"] += 1

    as_["form"].append(away_result)
    as_["away_form"].append(away_result)

    as_["recent10"].append({
        "points": away_points,
        "goals_for": away_goals,
        "goals_against": home_goals
    })

    as_["recent_away5"].append({
        "points": away_points,
        "goals_for": away_goals,
        "goals_against": home_goals
    })

    as_["last_match_date"] = match_date


# ============================================================
# H2H features
# ============================================================

def pair_key(team_a, team_b):
    """
    Clé non orientée pour retrouver l'historique entre deux équipes.
    """
    return tuple(sorted([team_a, team_b]))


def empty_h2h_features():
    return {
        "h2h_matches_before": 0,
        "h2h_current_home_wins_before": 0,
        "h2h_draws_before": 0,
        "h2h_current_away_wins_before": 0,

        "h2h_current_home_goals_for_before": 0,
        "h2h_current_away_goals_for_before": 0,
        "h2h_goal_diff_before": 0,

        "h2h_current_home_win_rate_before": 0,
        "h2h_draw_rate_before": 0,
        "h2h_current_away_win_rate_before": 0,

        "h2h_last5_matches_count": 0,
        "h2h_last5_current_home_wins": 0,
        "h2h_last5_draws": 0,
        "h2h_last5_current_away_wins": 0,
        "h2h_last5_current_home_points": 0,
        "h2h_last5_current_away_points": 0,
        "h2h_last5_current_home_goals_for": 0,
        "h2h_last5_current_away_goals_for": 0,
        "h2h_last5_goal_diff": 0
    }


def get_h2h_features(h2h_history, current_home, current_away):
    """
    Calcule l'historique des confrontations directes AVANT le match actuel.

    Les stats sont orientées selon le match actuel :
    - current_home = équipe domicile du match actuel
    - current_away = équipe extérieure du match actuel
    """
    key = pair_key(current_home, current_away)
    history = h2h_history.get(key, [])

    if not history:
        return empty_h2h_features()

    current_home_wins = 0
    current_away_wins = 0
    draws = 0

    current_home_goals = 0
    current_away_goals = 0

    oriented_results = []

    for match in history:
        past_home = match["home_team"]
        past_away = match["away_team"]
        past_home_goals = match["home_goals"]
        past_away_goals = match["away_goals"]

        if past_home == current_home and past_away == current_away:
            ch_goals = past_home_goals
            ca_goals = past_away_goals
        elif past_home == current_away and past_away == current_home:
            ch_goals = past_away_goals
            ca_goals = past_home_goals
        else:
            continue

        current_home_goals += ch_goals
        current_away_goals += ca_goals

        if ch_goals > ca_goals:
            current_home_wins += 1
            result_home = "W"
            result_away = "L"
        elif ch_goals < ca_goals:
            current_away_wins += 1
            result_home = "L"
            result_away = "W"
        else:
            draws += 1
            result_home = "D"
            result_away = "D"

        oriented_results.append({
            "home_result": result_home,
            "away_result": result_away,
            "home_points": result_to_points(result_home),
            "away_points": result_to_points(result_away),
            "home_goals": ch_goals,
            "away_goals": ca_goals
        })

    total = len(oriented_results)

    if total == 0:
        return empty_h2h_features()

    last5 = oriented_results[-5:]

    last5_home_wins = sum(1 for m in last5 if m["home_result"] == "W")
    last5_away_wins = sum(1 for m in last5 if m["away_result"] == "W")
    last5_draws = sum(1 for m in last5 if m["home_result"] == "D")

    last5_home_points = sum(m["home_points"] for m in last5)
    last5_away_points = sum(m["away_points"] for m in last5)

    last5_home_goals = sum(m["home_goals"] for m in last5)
    last5_away_goals = sum(m["away_goals"] for m in last5)

    return {
        "h2h_matches_before": total,
        "h2h_current_home_wins_before": current_home_wins,
        "h2h_draws_before": draws,
        "h2h_current_away_wins_before": current_away_wins,

        "h2h_current_home_goals_for_before": current_home_goals,
        "h2h_current_away_goals_for_before": current_away_goals,
        "h2h_goal_diff_before": current_home_goals - current_away_goals,

        "h2h_current_home_win_rate_before": safe_div(current_home_wins, total),
        "h2h_draw_rate_before": safe_div(draws, total),
        "h2h_current_away_win_rate_before": safe_div(current_away_wins, total),

        "h2h_last5_matches_count": len(last5),
        "h2h_last5_current_home_wins": last5_home_wins,
        "h2h_last5_draws": last5_draws,
        "h2h_last5_current_away_wins": last5_away_wins,
        "h2h_last5_current_home_points": last5_home_points,
        "h2h_last5_current_away_points": last5_away_points,
        "h2h_last5_current_home_goals_for": last5_home_goals,
        "h2h_last5_current_away_goals_for": last5_away_goals,
        "h2h_last5_goal_diff": last5_home_goals - last5_away_goals
    }


def update_h2h_history(h2h_history, home_team, away_team, home_goals, away_goals, match_date):
    key = pair_key(home_team, away_team)

    h2h_history[key].append({
        "date": match_date,
        "home_team": home_team,
        "away_team": away_team,
        "home_goals": home_goals,
        "away_goals": away_goals
    })


# ============================================================
# Feature construction
# ============================================================

def build_features(df):
    """
    Important :
    - Les stats de championnat sont remises à zéro au début de chaque saison.
    - Les H2H restent disponibles à travers toutes les saisons passées.
    - Toutes les features sont calculées AVANT le match.
    """
    all_rows = []

    h2h_history = defaultdict(list)

    seasons = sorted(df["season"].unique())

    for season in seasons:
        season_df = df[df["season"] == season].copy()

        season_df = season_df.sort_values(
            by=["round", "date_dt", "home_team", "away_team"],
            ascending=[True, True, True, True]
        ).reset_index(drop=True)

        print(f"- Saison {season} : {len(season_df)} matchs")

        season_stats = {}

        for _, match in season_df.iterrows():
            round_num = int(match["round"])
            match_date = match["date_dt"]

            home_team = match["home_team"]
            away_team = match["away_team"]

            home_goals = int(match["home_goals"])
            away_goals = int(match["away_goals"])

            target = match["result"]

            ranks_before = compute_current_ranks(season_stats)

            home_stats = get_team_snapshot(season_stats, home_team, match_date)
            away_stats = get_team_snapshot(season_stats, away_team, match_date)

            home_rank_before = ranks_before.get(home_team, 16)
            away_rank_before = ranks_before.get(away_team, 16)

            h2h_features = get_h2h_features(h2h_history, home_team, away_team)

            row = {
                "season": season,
                "round": round_num,
                "date": match["date"],
                "home_team": home_team,
                "away_team": away_team,

                "home_goals": home_goals,
                "away_goals": away_goals,

                "home_rank_before": home_rank_before,
                "away_rank_before": away_rank_before,

                # Global home team before
                "home_played_before": home_stats["played_before"],
                "home_points_before": home_stats["points_before"],
                "home_wins_before": home_stats["wins_before"],
                "home_draws_before": home_stats["draws_before"],
                "home_losses_before": home_stats["losses_before"],
                "home_goals_for_before": home_stats["goals_for_before"],
                "home_goals_against_before": home_stats["goals_against_before"],
                "home_goal_diff_before": home_stats["goal_diff_before"],
                "home_points_per_match_before": home_stats["points_per_match_before"],
                "home_goals_for_per_match_before": home_stats["goals_for_per_match_before"],
                "home_goals_against_per_match_before": home_stats["goals_against_per_match_before"],

                # Global away team before
                "away_played_before": away_stats["played_before"],
                "away_points_before": away_stats["points_before"],
                "away_wins_before": away_stats["wins_before"],
                "away_draws_before": away_stats["draws_before"],
                "away_losses_before": away_stats["losses_before"],
                "away_goals_for_before": away_stats["goals_for_before"],
                "away_goals_against_before": away_stats["goals_against_before"],
                "away_goal_diff_before": away_stats["goal_diff_before"],
                "away_points_per_match_before": away_stats["points_per_match_before"],
                "away_goals_for_per_match_before": away_stats["goals_for_per_match_before"],
                "away_goals_against_per_match_before": away_stats["goals_against_per_match_before"],

                # Home-specific stats for home team
                "home_home_played_before": home_stats["home_played_before"],
                "home_home_points_before": home_stats["home_points_before"],
                "home_home_wins_before": home_stats["home_wins_before"],
                "home_home_draws_before": home_stats["home_draws_before"],
                "home_home_losses_before": home_stats["home_losses_before"],
                "home_home_goals_for_before": home_stats["home_goals_for_before"],
                "home_home_goals_against_before": home_stats["home_goals_against_before"],
                "home_home_goal_diff_before": home_stats["home_goal_diff_before"],
                "home_home_points_per_match_before": home_stats["home_points_per_match_before"],
                "home_home_goals_for_per_match_before": home_stats["home_goals_for_per_match_before"],
                "home_home_goals_against_per_match_before": home_stats["home_goals_against_per_match_before"],

                # Away-specific stats for away team
                "away_away_played_before": away_stats["away_played_before"],
                "away_away_points_before": away_stats["away_points_before"],
                "away_away_wins_before": away_stats["away_wins_before"],
                "away_away_draws_before": away_stats["away_draws_before"],
                "away_away_losses_before": away_stats["away_losses_before"],
                "away_away_goals_for_before": away_stats["away_goals_for_before"],
                "away_away_goals_against_before": away_stats["away_goals_against_before"],
                "away_away_goal_diff_before": away_stats["away_goal_diff_before"],
                "away_away_points_per_match_before": away_stats["away_points_per_match_before"],
                "away_away_goals_for_per_match_before": away_stats["away_goals_for_per_match_before"],
                "away_away_goals_against_per_match_before": away_stats["away_goals_against_per_match_before"],

                # Form all matches
                "home_form_last5_score": home_stats["form_last5_score"],
                "away_form_last5_score": away_stats["form_last5_score"],
                "home_form_last5_count": home_stats["form_last5_count"],
                "away_form_last5_count": away_stats["form_last5_count"],

                "home_form_last10_score": home_stats["form_last10_score"],
                "away_form_last10_score": away_stats["form_last10_score"],
                "home_form_last10_count": home_stats["form_last10_count"],
                "away_form_last10_count": away_stats["form_last10_count"],

                # Home/away specific recent form
                "home_form_last5_at_home_score": home_stats["home_form_last5_score"],
                "away_form_last5_away_score": away_stats["away_form_last5_score"],
                "home_form_last5_at_home_count": home_stats["home_form_last5_count"],
                "away_form_last5_away_count": away_stats["away_form_last5_count"],

                # Last 10 stats
                "home_points_last10": home_stats["points_last10"],
                "away_points_last10": away_stats["points_last10"],
                "home_goals_for_last10": home_stats["goals_for_last10"],
                "away_goals_for_last10": away_stats["goals_for_last10"],
                "home_goals_against_last10": home_stats["goals_against_last10"],
                "away_goals_against_last10": away_stats["goals_against_last10"],
                "home_goal_diff_last10": home_stats["goal_diff_last10"],
                "away_goal_diff_last10": away_stats["goal_diff_last10"],

                # Home at home / away away recent stats
                "home_points_last5_at_home": home_stats["home_points_last5_at_home"],
                "away_points_last5_away": away_stats["away_points_last5_away"],
                "home_goals_for_last5_at_home": home_stats["home_goals_for_last5_at_home"],
                "away_goals_for_last5_away": away_stats["away_goals_for_last5_away"],
                "home_goals_against_last5_at_home": home_stats["home_goals_against_last5_at_home"],
                "away_goals_against_last5_away": away_stats["away_goals_against_last5_away"],

                # Streaks
                "home_win_streak": home_stats["win_streak"],
                "away_win_streak": away_stats["win_streak"],
                "home_unbeaten_streak": home_stats["unbeaten_streak"],
                "away_unbeaten_streak": away_stats["unbeaten_streak"],
                "home_loss_streak": home_stats["loss_streak"],
                "away_loss_streak": away_stats["loss_streak"],

                # Fatigue
                "home_days_since_last_match": home_stats["days_since_last_match"],
                "away_days_since_last_match": away_stats["days_since_last_match"],

                # Differences
                "points_diff": home_stats["points_before"] - away_stats["points_before"],
                "rank_diff": away_rank_before - home_rank_before,
                "goal_diff_diff": home_stats["goal_diff_before"] - away_stats["goal_diff_before"],
                "attack_diff": home_stats["goals_for_per_match_before"] - away_stats["goals_for_per_match_before"],
                "defense_diff": home_stats["goals_against_per_match_before"] - away_stats["goals_against_per_match_before"],
                "form_diff": home_stats["form_last5_score"] - away_stats["form_last5_score"],
                "form_last10_diff": home_stats["form_last10_score"] - away_stats["form_last10_score"],
                "home_away_points_diff": home_stats["home_points_before"] - away_stats["away_points_before"],
                "days_rest_diff": home_stats["days_since_last_match"] - away_stats["days_since_last_match"],

                "target": target
            }

            row.update(h2h_features)

            all_rows.append(row)

            # Update season stats after match
            update_team_stats(
                season_stats,
                home_team,
                away_team,
                home_goals,
                away_goals,
                match_date
            )

            # Update cross-season H2H after match
            update_h2h_history(
                h2h_history,
                home_team,
                away_team,
                home_goals,
                away_goals,
                match_date
            )

    return pd.DataFrame(all_rows)


# ============================================================
# Main
# ============================================================

def main():
    input_path = Path(INPUT_PATH)

    if not input_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_PATH}")

    df = pd.read_csv(input_path, encoding="utf-8-sig")

    required_cols = [
        "season",
        "round",
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "result"
    ]

    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    # Cleaning
    df["season"] = df["season"].astype(str).str.strip()
    df["round"] = df["round"].astype(int)
    df["date"] = df["date"].astype(str).str.strip()
    df["date_dt"] = pd.to_datetime(df["date"], format="%d.%m.%Y", errors="coerce")
    df["home_team"] = df["home_team"].apply(normalize_team_name)
    df["away_team"] = df["away_team"].apply(normalize_team_name)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    df["result"] = df.apply(
        lambda x: fix_result(x["home_goals"], x["away_goals"]),
        axis=1
    )

    if df["date_dt"].isna().any():
        print("Attention : certaines dates sont invalides :")
        print(df[df["date_dt"].isna()][["season", "date", "home_team", "away_team"]].head(20))
        raise ValueError("Corrige les dates invalides avant de continuer.")

    df = df.sort_values(
        by=["season", "round", "date_dt", "home_team", "away_team"],
        ascending=[True, True, True, True, True]
    ).reset_index(drop=True)

    print("Construction du dataset V2 avec H2H, last10, streaks et fatigue...")

    model_df = build_features(df)

    print("\n===== VALIDATION FEATURES V2 =====")
    print("Nombre total de lignes :", len(model_df))

    print("\nNombre de lignes par saison :")
    print(model_df.groupby("season").size())

    print("\nDistribution target :")
    print(model_df["target"].value_counts())

    print("\nNombre de colonnes :", len(model_df.columns))

    h2h_cols = [c for c in model_df.columns if c.startswith("h2h_")]
    print("Nombre de colonnes H2H :", len(h2h_cols))
    print("Colonnes H2H :", h2h_cols)

    print("\nAperçu :")
    print(model_df.head(10))

    model_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\n✅ Fichier sauvegardé : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
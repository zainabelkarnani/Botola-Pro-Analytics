
import pandas as pd
from pathlib import Path
from collections import deque


# ============================================================
# Configuration
# ============================================================

INPUT_PATH = "botola_matches_all_seasons_clean.csv"
OUTPUT_PATH = "botola_model_dataset.csv"


# ============================================================
# Utils
# ============================================================

def result_to_points(result_for_team):
    """
    W = win  -> 3 points
    D = draw -> 1 point
    L = loss -> 0 point
    """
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


def form_to_score(form_list):
    """
    Transforme les 5 derniers résultats en score numérique.
    Exemple:
    W W D L W = 3+3+1+0+3 = 10
    """
    return sum(result_to_points(r) for r in form_list)


def safe_div(a, b):
    if b == 0:
        return 0
    return a / b


def empty_team_stats():
    return {
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "points": 0,
        "goals_for": 0,
        "goals_against": 0,

        "home_played": 0,
        "home_wins": 0,
        "home_draws": 0,
        "home_losses": 0,
        "home_points": 0,
        "home_goals_for": 0,
        "home_goals_against": 0,

        "away_played": 0,
        "away_wins": 0,
        "away_draws": 0,
        "away_losses": 0,
        "away_points": 0,
        "away_goals_for": 0,
        "away_goals_against": 0,

        "form": deque(maxlen=5)
    }


def get_team_snapshot(stats, team):
    """
    Récupère les stats d'une équipe avant le match.
    Si l'équipe n'existe pas encore dans la saison, retourne des zéros.
    """
    if team not in stats:
        stats[team] = empty_team_stats()

    s = stats[team]

    goal_diff = s["goals_for"] - s["goals_against"]
    home_goal_diff = s["home_goals_for"] - s["home_goals_against"]
    away_goal_diff = s["away_goals_for"] - s["away_goals_against"]

    form_score = form_to_score(list(s["form"]))

    return {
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

        "home_played_before": s["home_played"],
        "home_wins_before": s["home_wins"],
        "home_draws_before": s["home_draws"],
        "home_losses_before": s["home_losses"],
        "home_points_before": s["home_points"],
        "home_goals_for_before": s["home_goals_for"],
        "home_goals_against_before": s["home_goals_against"],
        "home_goal_diff_before": home_goal_diff,
        "home_points_per_match_before": safe_div(s["home_points"], s["home_played"]),

        "away_played_before": s["away_played"],
        "away_wins_before": s["away_wins"],
        "away_draws_before": s["away_draws"],
        "away_losses_before": s["away_losses"],
        "away_points_before": s["away_points"],
        "away_goals_for_before": s["away_goals_for"],
        "away_goals_against_before": s["away_goals_against"],
        "away_goal_diff_before": away_goal_diff,
        "away_points_per_match_before": safe_div(s["away_points"], s["away_played"]),

        "form_last5_score": form_score,
        "form_last5_count": len(s["form"])
    }


def compute_current_ranks(stats):
    """
    Calcule le classement actuel avant un match.
    Critères simples :
    1. points
    2. goal difference
    3. goals for
    """
    ranking_data = []

    for team, s in stats.items():
        ranking_data.append({
            "team": team,
            "points": s["points"],
            "goal_diff": s["goals_for"] - s["goals_against"],
            "goals_for": s["goals_for"]
        })

    if not ranking_data:
        return {}

    ranking_df = pd.DataFrame(ranking_data)

    ranking_df = ranking_df.sort_values(
        by=["points", "goal_diff", "goals_for"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    ranking_df["rank"] = ranking_df.index + 1

    return dict(zip(ranking_df["team"], ranking_df["rank"]))


def update_team_stats(stats, home_team, away_team, home_goals, away_goals):
    """
    Met à jour les stats APRÈS le match.
    """
    if home_team not in stats:
        stats[home_team] = empty_team_stats()

    if away_team not in stats:
        stats[away_team] = empty_team_stats()

    home_result = match_result_for_team(home_goals, away_goals)
    away_result = match_result_for_team(away_goals, home_goals)

    home_points = result_to_points(home_result)
    away_points = result_to_points(away_result)

    # ----------------------------
    # Home team global stats
    # ----------------------------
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

    # ----------------------------
    # Away team global stats
    # ----------------------------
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


def build_features_for_season(season_df):
    """
    Construit les features pour une seule saison.
    Important : pour chaque match, les features sont prises AVANT update_team_stats.
    """
    rows = []
    stats = {}

    season_df = season_df.sort_values(
        by=["round", "date_dt", "home_team", "away_team"]
    ).reset_index(drop=True)

    for _, match in season_df.iterrows():
        season = match["season"]
        round_num = int(match["round"])
        date = match["date"]
        home_team = match["home_team"]
        away_team = match["away_team"]
        home_goals = int(match["home_goals"])
        away_goals = int(match["away_goals"])
        target = match["result"]

        # Classement actuel avant le match
        ranks_before = compute_current_ranks(stats)

        # Stats avant match
        home_stats = get_team_snapshot(stats, home_team)
        away_stats = get_team_snapshot(stats, away_team)

        home_rank_before = ranks_before.get(home_team, 16)
        away_rank_before = ranks_before.get(away_team, 16)

        row = {
            "season": season,
            "round": round_num,
            "date": date,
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

            # Form
            "home_form_last5_score": home_stats["form_last5_score"],
            "away_form_last5_score": away_stats["form_last5_score"],
            "home_form_last5_count": home_stats["form_last5_count"],
            "away_form_last5_count": away_stats["form_last5_count"],

            # Difference features
            "points_diff": home_stats["points_before"] - away_stats["points_before"],
            "rank_diff": away_rank_before - home_rank_before,
            "goal_diff_diff": home_stats["goal_diff_before"] - away_stats["goal_diff_before"],
            "attack_diff": home_stats["goals_for_per_match_before"] - away_stats["goals_for_per_match_before"],
            "defense_diff": home_stats["goals_against_per_match_before"] - away_stats["goals_against_per_match_before"],
            "form_diff": home_stats["form_last5_score"] - away_stats["form_last5_score"],
            "home_away_points_diff": home_stats["home_points_before"] - away_stats["away_points_before"],

            "target": target
        }

        rows.append(row)

        # Mise à jour APRÈS avoir créé la ligne
        update_team_stats(
            stats,
            home_team,
            away_team,
            home_goals,
            away_goals
        )

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================

def main():
    input_path = Path(INPUT_PATH)

    if not input_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_PATH}")

    df = pd.read_csv(input_path, encoding="utf-8-sig")

    required_cols = [
        "season", "round", "date", "home_team", "away_team",
        "home_goals", "away_goals", "result"
    ]

    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    # Nettoyage
    df["season"] = df["season"].astype(str).str.strip()
    df["round"] = df["round"].astype(int)
    df["date"] = df["date"].astype(str).str.strip()
    df["date_dt"] = pd.to_datetime(df["date"], format="%d.%m.%Y", errors="coerce")
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    if df["date_dt"].isna().any():
        print("Attention : dates non converties :")
        print(df[df["date_dt"].isna()][["season", "date", "home_team", "away_team"]].head(20))

    all_features = []

    print("Construction des features par saison...")

    for season, season_df in df.groupby("season"):
        print(f"- Saison {season} : {len(season_df)} matchs")
        season_features = build_features_for_season(season_df)
        all_features.append(season_features)

    model_df = pd.concat(all_features, ignore_index=True)

    print("\n===== VALIDATION FEATURES =====")
    print("Nombre total de lignes :", len(model_df))
    print("\nNombre de lignes par saison :")
    print(model_df.groupby("season").size())

    print("\nDistribution target :")
    print(model_df["target"].value_counts())

    # Sauvegarde
    model_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\n✅ Fichier sauvegardé : {OUTPUT_PATH}")
    print("\nAperçu :")
    print(model_df.head(10))


if __name__ == "__main__":
    main()


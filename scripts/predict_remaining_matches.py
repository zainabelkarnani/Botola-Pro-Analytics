import pandas as pd
import joblib
from pathlib import Path
from collections import deque


# ============================================================
# Configuration
# ============================================================

PLAYED_MATCHES_PATH = "botola_matches_2025_2026.csv"
REMAINING_FIXTURES_PATH = "botola_remaining_fixtures_2025_2026.csv"

MODEL_PATH = "models/best_botola_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
FEATURES_PATH = "models/feature_columns.pkl"

OUTPUT_PATH = "botola_remaining_predictions_2025_2026.csv"


# ============================================================
# Utils
# ============================================================

def result_to_points(result_for_team):
    if result_for_team == "W":
        return 3
    elif result_for_team == "D":
        return 1
    return 0


def match_result_for_team(goals_for, goals_against):
    if goals_for > goals_against:
        return "W"
    elif goals_for == goals_against:
        return "D"
    return "L"


def form_to_score(form_list):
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


def get_team_snapshot(stats, team):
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


def update_team_stats(stats, home_team, away_team, home_goals, away_goals):
    if home_team not in stats:
        stats[home_team] = empty_team_stats()

    if away_team not in stats:
        stats[away_team] = empty_team_stats()

    home_result = match_result_for_team(home_goals, away_goals)
    away_result = match_result_for_team(away_goals, home_goals)

    home_points = result_to_points(home_result)
    away_points = result_to_points(away_result)

    # Home team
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

    # Away team
    aw = stats[away_team]
    aw["played"] += 1
    aw["points"] += away_points
    aw["goals_for"] += away_goals
    aw["goals_against"] += home_goals

    if away_result == "W":
        aw["wins"] += 1
    elif away_result == "D":
        aw["draws"] += 1
    else:
        aw["losses"] += 1

    aw["away_played"] += 1
    aw["away_points"] += away_points
    aw["away_goals_for"] += away_goals
    aw["away_goals_against"] += home_goals

    if away_result == "W":
        aw["away_wins"] += 1
    elif away_result == "D":
        aw["away_draws"] += 1
    else:
        aw["away_losses"] += 1

    aw["form"].append(away_result)


def predicted_result_to_score(pred):
    """
    Score proxy pour avancer dans les fixtures.
    H -> 1-0
    D -> 1-1
    A -> 0-1
    """
    if pred == "H":
        return 1, 0
    elif pred == "A":
        return 0, 1
    return 1, 1


def build_stats_from_played_matches(played_df):
    stats = {}

    played_df = played_df.sort_values(
        by=["round", "date", "home_team", "away_team"]
    )

    for _, row in played_df.iterrows():
        update_team_stats(
            stats,
            row["home_team"],
            row["away_team"],
            int(row["home_goals"]),
            int(row["away_goals"])
        )

    return stats


def build_feature_row(fixture, stats):
    round_num = int(fixture["round"])
    home_team = fixture["home_team"]
    away_team = fixture["away_team"]

    ranks_before = compute_current_ranks(stats)

    home_stats = get_team_snapshot(stats, home_team)
    away_stats = get_team_snapshot(stats, away_team)

    home_rank_before = ranks_before.get(home_team, 16)
    away_rank_before = ranks_before.get(away_team, 16)

    row = {
        "round": round_num,

        "home_rank_before": home_rank_before,
        "away_rank_before": away_rank_before,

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

        "home_home_played_before": home_stats["home_played_before"],
        "home_home_points_before": home_stats["home_points_before"],
        "home_home_wins_before": home_stats["home_wins_before"],
        "home_home_draws_before": home_stats["home_draws_before"],
        "home_home_losses_before": home_stats["home_losses_before"],
        "home_home_goals_for_before": home_stats["home_goals_for_before"],
        "home_home_goals_against_before": home_stats["home_goals_against_before"],
        "home_home_goal_diff_before": home_stats["home_goal_diff_before"],
        "home_home_points_per_match_before": home_stats["home_points_per_match_before"],

        "away_away_played_before": away_stats["away_played_before"],
        "away_away_points_before": away_stats["away_points_before"],
        "away_away_wins_before": away_stats["away_wins_before"],
        "away_away_draws_before": away_stats["away_draws_before"],
        "away_away_losses_before": away_stats["away_losses_before"],
        "away_away_goals_for_before": away_stats["away_goals_for_before"],
        "away_away_goals_against_before": away_stats["away_goals_against_before"],
        "away_away_goal_diff_before": away_stats["away_goal_diff_before"],
        "away_away_points_per_match_before": away_stats["away_points_per_match_before"],

        "home_form_last5_score": home_stats["form_last5_score"],
        "away_form_last5_score": away_stats["form_last5_score"],
        "home_form_last5_count": home_stats["form_last5_count"],
        "away_form_last5_count": away_stats["form_last5_count"],

        "points_diff": home_stats["points_before"] - away_stats["points_before"],
        "rank_diff": away_rank_before - home_rank_before,
        "goal_diff_diff": home_stats["goal_diff_before"] - away_stats["goal_diff_before"],
        "attack_diff": home_stats["goals_for_per_match_before"] - away_stats["goals_for_per_match_before"],
        "defense_diff": home_stats["goals_against_per_match_before"] - away_stats["goals_against_per_match_before"],
        "form_diff": home_stats["form_last5_score"] - away_stats["form_last5_score"],
        "home_away_points_diff": home_stats["home_points_before"] - away_stats["away_points_before"],
    }

    return row


# ============================================================
# Main
# ============================================================

def main():
    for path in [MODEL_PATH, ENCODER_PATH, FEATURES_PATH, PLAYED_MATCHES_PATH, REMAINING_FIXTURES_PATH]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Fichier introuvable : {path}")

    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    feature_cols = joblib.load(FEATURES_PATH)

    played_df = pd.read_csv(PLAYED_MATCHES_PATH, encoding="utf-8-sig")
    fixtures_df = pd.read_csv(REMAINING_FIXTURES_PATH, encoding="utf-8-sig")

    played_df["round"] = played_df["round"].astype(int)
    fixtures_df["round"] = fixtures_df["round"].astype(int)

    played_df["home_team"] = played_df["home_team"].astype(str).str.strip()
    played_df["away_team"] = played_df["away_team"].astype(str).str.strip()
    fixtures_df["home_team"] = fixtures_df["home_team"].astype(str).str.strip()
    fixtures_df["away_team"] = fixtures_df["away_team"].astype(str).str.strip()

    played_df["home_goals"] = played_df["home_goals"].astype(int)
    played_df["away_goals"] = played_df["away_goals"].astype(int)

    print("Matchs joués chargés :", len(played_df))
    print("Matchs restants chargés :", len(fixtures_df))
    print("Features attendues par le modèle :", len(feature_cols))
    print("Classes :", list(label_encoder.classes_))

    stats = build_stats_from_played_matches(played_df)

    predictions = []

    fixtures_df = fixtures_df.sort_values(
        by=["round", "home_team", "away_team"]
    ).reset_index(drop=True)

    for _, fixture in fixtures_df.iterrows():
        feature_row = build_feature_row(fixture, stats)

        X = pd.DataFrame([feature_row])

        # Ajouter les colonnes manquantes à 0
        for col in feature_cols:
            if col not in X.columns:
                X[col] = 0

        # Garder exactement les features utilisées à l'entraînement
        X = X[feature_cols]

        probs = model.predict_proba(X)[0]

        pred_encoded = probs.argmax()
        pred_label = label_encoder.inverse_transform([pred_encoded])[0]

        prob_map = {
            label: float(probs[i])
            for i, label in enumerate(label_encoder.classes_)
        }

        proxy_home_goals, proxy_away_goals = predicted_result_to_score(pred_label)

        predictions.append({
            "season": fixture["season"],
            "round": int(fixture["round"]),
            "date": fixture.get("date", ""),
            "home_team": fixture["home_team"],
            "away_team": fixture["away_team"],

            "prob_H": prob_map.get("H", 0),
            "prob_D": prob_map.get("D", 0),
            "prob_A": prob_map.get("A", 0),

            "predicted_result": pred_label,
            "proxy_home_goals": proxy_home_goals,
            "proxy_away_goals": proxy_away_goals
        })

        print(
            f"J{int(fixture['round'])} | "
            f"{fixture['home_team']} vs {fixture['away_team']} | "
            f"Pred={pred_label} | "
            f"H={prob_map.get('H', 0):.2f} "
            f"D={prob_map.get('D', 0):.2f} "
            f"A={prob_map.get('A', 0):.2f}"
        )

        # Mise à jour avec le score proxy prédit
        update_team_stats(
            stats,
            fixture["home_team"],
            fixture["away_team"],
            proxy_home_goals,
            proxy_away_goals
        )

    pred_df = pd.DataFrame(predictions)

    pred_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\n✅ Fichier sauvegardé : {OUTPUT_PATH}")
    print("\nAperçu :")
    print(pred_df.head(20))


if __name__ == "__main__":
    main()
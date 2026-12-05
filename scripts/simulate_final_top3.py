import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

PLAYED_MATCHES_PATH = "botola_matches_2025_2026.csv"
PREDICTIONS_PATH = "botola_remaining_predictions_2025_2026.csv"

OUTPUT_SIMULATION_SUMMARY = "botola_top3_probabilities_2025_2026.csv"
OUTPUT_AVERAGE_STANDINGS = "botola_average_final_standings_2025_2026.csv"

N_SIMULATIONS = 10000
RANDOM_SEED = 42


# ============================================================
# Utils
# ============================================================

def init_team():
    return {
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "goals_for": 0,
        "goals_against": 0,
        "goal_diff": 0,
        "points": 0
    }


def update_table(table, home_team, away_team, home_goals, away_goals):
    if home_team not in table:
        table[home_team] = init_team()

    if away_team not in table:
        table[away_team] = init_team()

    table[home_team]["played"] += 1
    table[away_team]["played"] += 1

    table[home_team]["goals_for"] += home_goals
    table[home_team]["goals_against"] += away_goals

    table[away_team]["goals_for"] += away_goals
    table[away_team]["goals_against"] += home_goals

    if home_goals > away_goals:
        table[home_team]["wins"] += 1
        table[away_team]["losses"] += 1
        table[home_team]["points"] += 3

    elif home_goals < away_goals:
        table[away_team]["wins"] += 1
        table[home_team]["losses"] += 1
        table[away_team]["points"] += 3

    else:
        table[home_team]["draws"] += 1
        table[away_team]["draws"] += 1
        table[home_team]["points"] += 1
        table[away_team]["points"] += 1

    table[home_team]["goal_diff"] = (
        table[home_team]["goals_for"] - table[home_team]["goals_against"]
    )

    table[away_team]["goal_diff"] = (
        table[away_team]["goals_for"] - table[away_team]["goals_against"]
    )


def table_to_dataframe(table):
    rows = []

    for team, stats in table.items():
        row = {"team": team}
        row.update(stats)
        rows.append(row)

    df = pd.DataFrame(rows)

    df = df.sort_values(
        by=["points", "goal_diff", "goals_for", "wins"],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    df.insert(0, "rank", df.index + 1)

    return df


def build_current_table(played_df):
    table = {}

    for _, row in played_df.iterrows():
        update_table(
            table,
            row["home_team"],
            row["away_team"],
            int(row["home_goals"]),
            int(row["away_goals"])
        )

    return table


def copy_table(table):
    return {
        team: stats.copy()
        for team, stats in table.items()
    }


def sampled_result_to_score(result):
    """
    Score proxy pour la simulation.
    On ne prédit pas le score exact, seulement le résultat.
    H -> 1-0
    D -> 1-1
    A -> 0-1
    """
    if result == "H":
        return 1, 0
    elif result == "A":
        return 0, 1
    else:
        return 1, 1


def normalize_probabilities(prob_h, prob_d, prob_a):
    probs = np.array([prob_h, prob_d, prob_a], dtype=float)

    # éviter NaN ou valeurs négatives
    probs = np.nan_to_num(probs, nan=0.0)
    probs = np.maximum(probs, 0)

    total = probs.sum()

    if total == 0:
        return np.array([1/3, 1/3, 1/3])

    return probs / total


# ============================================================
# Main
# ============================================================

def main():
    np.random.seed(RANDOM_SEED)

    if not Path(PLAYED_MATCHES_PATH).exists():
        raise FileNotFoundError(f"Fichier introuvable : {PLAYED_MATCHES_PATH}")

    if not Path(PREDICTIONS_PATH).exists():
        raise FileNotFoundError(f"Fichier introuvable : {PREDICTIONS_PATH}")

    played_df = pd.read_csv(PLAYED_MATCHES_PATH, encoding="utf-8-sig")
    pred_df = pd.read_csv(PREDICTIONS_PATH, encoding="utf-8-sig")

    # Nettoyage
    played_df["home_team"] = played_df["home_team"].astype(str).str.strip()
    played_df["away_team"] = played_df["away_team"].astype(str).str.strip()
    played_df["home_goals"] = played_df["home_goals"].astype(int)
    played_df["away_goals"] = played_df["away_goals"].astype(int)

    pred_df["home_team"] = pred_df["home_team"].astype(str).str.strip()
    pred_df["away_team"] = pred_df["away_team"].astype(str).str.strip()

    required_prob_cols = ["prob_H", "prob_D", "prob_A"]
    missing = [col for col in required_prob_cols if col not in pred_df.columns]

    if missing:
        raise ValueError(f"Colonnes de probabilités manquantes : {missing}")

    # Table actuelle après matchs joués
    base_table = build_current_table(played_df)
    current_df = table_to_dataframe(base_table)

    teams = sorted(current_df["team"].unique())

    print("\n===== CLASSEMENT ACTUEL =====")
    print(current_df)

    print("\nNombre de matchs joués :", len(played_df))
    print("Nombre de matchs à simuler :", len(pred_df))
    print("Nombre de simulations :", N_SIMULATIONS)

    # Compteurs de probabilités
    champion_count = {team: 0 for team in teams}
    top2_count = {team: 0 for team in teams}
    top3_count = {team: 0 for team in teams}
    top5_count = {team: 0 for team in teams}

    # Pour moyennes
    final_points_sum = {team: 0 for team in teams}
    final_goal_diff_sum = {team: 0 for team in teams}
    final_rank_sum = {team: 0 for team in teams}

    # ========================================================
    # Simulations Monte Carlo
    # ========================================================

    for sim in range(N_SIMULATIONS):
        table = copy_table(base_table)

        for _, match in pred_df.iterrows():
            probs = normalize_probabilities(
                match["prob_H"],
                match["prob_D"],
                match["prob_A"]
            )

            sampled_result = np.random.choice(
                ["H", "D", "A"],
                p=probs
            )

            home_goals, away_goals = sampled_result_to_score(sampled_result)

            update_table(
                table,
                match["home_team"],
                match["away_team"],
                home_goals,
                away_goals
            )

        final_df = table_to_dataframe(table)

        for _, row in final_df.iterrows():
            team = row["team"]
            rank = int(row["rank"])

            final_points_sum[team] += row["points"]
            final_goal_diff_sum[team] += row["goal_diff"]
            final_rank_sum[team] += rank

            if rank == 1:
                champion_count[team] += 1

            if rank <= 2:
                top2_count[team] += 1

            if rank <= 3:
                top3_count[team] += 1

            if rank <= 5:
                top5_count[team] += 1

        if (sim + 1) % 1000 == 0:
            print(f"Simulation {sim + 1}/{N_SIMULATIONS} terminée")

    # ========================================================
    # Résultats probabilités
    # ========================================================

    summary_rows = []

    for team in teams:
        summary_rows.append({
            "team": team,
            "champion_probability": champion_count[team] / N_SIMULATIONS,
            "top2_probability": top2_count[team] / N_SIMULATIONS,
            "top3_probability": top3_count[team] / N_SIMULATIONS,
            "top5_probability": top5_count[team] / N_SIMULATIONS,
            "avg_final_points": final_points_sum[team] / N_SIMULATIONS,
            "avg_final_goal_diff": final_goal_diff_sum[team] / N_SIMULATIONS,
            "avg_final_rank": final_rank_sum[team] / N_SIMULATIONS
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        by=[
            "champion_probability",
            "top3_probability",
            "avg_final_points",
            "avg_final_goal_diff"
        ],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    summary_df.insert(0, "expected_rank", summary_df.index + 1)

    # ========================================================
    # Classement moyen attendu
    # ========================================================

    average_standings = summary_df.sort_values(
        by=["avg_final_points", "avg_final_goal_diff", "top3_probability"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    average_standings.insert(0, "avg_rank_by_points", average_standings.index + 1)

    # ========================================================
    # Affichage
    # ========================================================

    print("\n===== PROBABILITÉS TOP 3 / CHAMPION =====")
    display_cols = [
        "expected_rank",
        "team",
        "champion_probability",
        "top2_probability",
        "top3_probability",
        "top5_probability",
        "avg_final_points",
        "avg_final_goal_diff",
        "avg_final_rank"
    ]

    print(summary_df[display_cols])

    print("\n===== TOP 3 LE PLUS PROBABLE =====")
    print(summary_df.head(3)[[
        "expected_rank",
        "team",
        "champion_probability",
        "top3_probability",
        "avg_final_points"
    ]])

    # Sauvegarde
    summary_df.to_csv(
        OUTPUT_SIMULATION_SUMMARY,
        index=False,
        encoding="utf-8-sig"
    )

    average_standings.to_csv(
        OUTPUT_AVERAGE_STANDINGS,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n✅ Fichier sauvegardé : {OUTPUT_SIMULATION_SUMMARY}")
    print(f"✅ Fichier sauvegardé : {OUTPUT_AVERAGE_STANDINGS}")


if __name__ == "__main__":
    main()
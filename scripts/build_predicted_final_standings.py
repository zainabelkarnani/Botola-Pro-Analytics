import pandas as pd
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

PLAYED_MATCHES_PATH = "botola_matches_2025_2026.csv"
PREDICTIONS_PATH = "botola_remaining_predictions_2025_2026.csv"

OUTPUT_FINAL_STANDINGS = "botola_final_standings_predicted_2025_2026.csv"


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

    # Played
    table[home_team]["played"] += 1
    table[away_team]["played"] += 1

    # Goals
    table[home_team]["goals_for"] += home_goals
    table[home_team]["goals_against"] += away_goals

    table[away_team]["goals_for"] += away_goals
    table[away_team]["goals_against"] += home_goals

    # Result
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

    # Goal diff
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


# ============================================================
# Main
# ============================================================

def main():
    if not Path(PLAYED_MATCHES_PATH).exists():
        raise FileNotFoundError(f"Fichier introuvable : {PLAYED_MATCHES_PATH}")

    if not Path(PREDICTIONS_PATH).exists():
        raise FileNotFoundError(f"Fichier introuvable : {PREDICTIONS_PATH}")

    played_df = pd.read_csv(PLAYED_MATCHES_PATH, encoding="utf-8-sig")
    pred_df = pd.read_csv(PREDICTIONS_PATH, encoding="utf-8-sig")

    table = {}

    # ========================================================
    # 1. Ajouter les matchs déjà joués
    # ========================================================

    played_df["home_goals"] = played_df["home_goals"].astype(int)
    played_df["away_goals"] = played_df["away_goals"].astype(int)

    for _, row in played_df.iterrows():
        update_table(
            table,
            row["home_team"],
            row["away_team"],
            int(row["home_goals"]),
            int(row["away_goals"])
        )

    current_table = table_to_dataframe(table)

    print("\n===== CLASSEMENT ACTUEL APRÈS MATCHS JOUÉS =====")
    print(current_table)

    # ========================================================
    # 2. Ajouter les matchs prédits
    # ========================================================

    pred_df["proxy_home_goals"] = pred_df["proxy_home_goals"].astype(int)
    pred_df["proxy_away_goals"] = pred_df["proxy_away_goals"].astype(int)

    for _, row in pred_df.iterrows():
        update_table(
            table,
            row["home_team"],
            row["away_team"],
            int(row["proxy_home_goals"]),
            int(row["proxy_away_goals"])
        )

    final_table = table_to_dataframe(table)

    print("\n===== CLASSEMENT FINAL PRÉDIT =====")
    print(final_table)

    print("\n===== TOP 3 PRÉDIT =====")
    print(final_table.head(3)[["rank", "team", "points", "goal_diff", "goals_for"]])

    # Validation
    print("\n===== VALIDATION =====")
    print("Nombre d'équipes :", len(final_table))
    print("Matchs joués utilisés :", len(played_df))
    print("Matchs prédits utilisés :", len(pred_df))
    print("Total matchs :", len(played_df) + len(pred_df))

    if len(played_df) + len(pred_df) == 240:
        print("OK : saison complète = 240 matchs.")
    else:
        print("Attention : total différent de 240 matchs.")

    if (final_table["played"] == 30).all():
        print("OK : chaque équipe a 30 matchs.")
    else:
        print("Attention : certaines équipes n'ont pas 30 matchs.")
        print(final_table[final_table["played"] != 30][["team", "played"]])

    final_table.to_csv(OUTPUT_FINAL_STANDINGS, index=False, encoding="utf-8-sig")

    print(f"\n✅ Fichier sauvegardé : {OUTPUT_FINAL_STANDINGS}")


if __name__ == "__main__":
    main()
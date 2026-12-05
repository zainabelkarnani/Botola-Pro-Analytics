import math
import copy
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd

from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


# ============================================================
# Configuration
# ============================================================

ALL_MATCHES_PATH = "botola_matches_all_seasons_clean.csv"
PLAYED_2025_PATH = "botola_matches_2025_2026.csv"
REMAINING_FIXTURES_PATH = "botola_remaining_fixtures_2025_2026.csv"

CURRENT_SEASON = "2025-2026"
TEST_SEASONS = ["2023-2024", "2024-2025"]

N_SIMULATIONS = 10000
RANDOM_SEED = 42

OUTPUT_TOP3 = "botola_poisson_elo_top3_probabilities_2025_2026.csv"
OUTPUT_AVG_STANDINGS = "botola_poisson_elo_average_standings_2025_2026.csv"
OUTPUT_MATCH_EXPECTED_GOALS = "botola_poisson_elo_remaining_expected_goals.csv"

# Elo parameters
BASE_ELO = 1500
HOME_ADVANTAGE = 60
K_FACTOR = 20
SEASON_REVERSION = 0.75


# ============================================================
# Basic utils
# ============================================================

def normalize_team(name):
    return str(name).strip()


def result_from_goals(home_goals, away_goals):
    if home_goals > away_goals:
        return "H"
    elif home_goals < away_goals:
        return "A"
    return "D"


def team_result_points(goals_for, goals_against):
    if goals_for > goals_against:
        return 3
    elif goals_for == goals_against:
        return 1
    return 0


def safe_div(a, b):
    return 0 if b == 0 else a / b


def parse_date(date_str):
    return pd.to_datetime(str(date_str), format="%d.%m.%Y", errors="coerce")


# ============================================================
# Elo
# ============================================================

def get_elo(elos, team):
    if team not in elos:
        elos[team] = BASE_ELO
    return elos[team]


def expected_home_score(home_elo, away_elo):
    diff = home_elo + HOME_ADVANTAGE - away_elo
    return 1 / (1 + 10 ** (-diff / 400))


def actual_home_score(home_goals, away_goals):
    if home_goals > away_goals:
        return 1.0
    elif home_goals == away_goals:
        return 0.5
    return 0.0


def update_elo(elos, home_team, away_team, home_goals, away_goals):
    home_elo = get_elo(elos, home_team)
    away_elo = get_elo(elos, away_team)

    expected_home = expected_home_score(home_elo, away_elo)
    actual_home = actual_home_score(home_goals, away_goals)

    change = K_FACTOR * (actual_home - expected_home)

    elos[home_team] = home_elo + change
    elos[away_team] = away_elo - change


def apply_season_reversion(elos):
    for team in list(elos.keys()):
        elos[team] = BASE_ELO + SEASON_REVERSION * (elos[team] - BASE_ELO)


# ============================================================
# Season stats
# ============================================================

def empty_stats():
    return {
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "points": 0,
        "goals_for": 0,
        "goals_against": 0,

        "home_played": 0,
        "home_points": 0,
        "home_goals_for": 0,
        "home_goals_against": 0,

        "away_played": 0,
        "away_points": 0,
        "away_goals_for": 0,
        "away_goals_against": 0,

        "form": deque(maxlen=5)
    }


def ensure_team(stats, team):
    if team not in stats:
        stats[team] = empty_stats()


def update_season_stats(stats, home_team, away_team, home_goals, away_goals):
    ensure_team(stats, home_team)
    ensure_team(stats, away_team)

    home_points = team_result_points(home_goals, away_goals)
    away_points = team_result_points(away_goals, home_goals)

    # Home team
    hs = stats[home_team]
    hs["played"] += 1
    hs["points"] += home_points
    hs["goals_for"] += home_goals
    hs["goals_against"] += away_goals

    hs["home_played"] += 1
    hs["home_points"] += home_points
    hs["home_goals_for"] += home_goals
    hs["home_goals_against"] += away_goals

    if home_goals > away_goals:
        hs["wins"] += 1
        hs["form"].append("W")
    elif home_goals == away_goals:
        hs["draws"] += 1
        hs["form"].append("D")
    else:
        hs["losses"] += 1
        hs["form"].append("L")

    # Away team
    ats = stats[away_team]
    ats["played"] += 1
    ats["points"] += away_points
    ats["goals_for"] += away_goals
    ats["goals_against"] += home_goals

    ats["away_played"] += 1
    ats["away_points"] += away_points
    ats["away_goals_for"] += away_goals
    ats["away_goals_against"] += home_goals

    if away_goals > home_goals:
        ats["wins"] += 1
        ats["form"].append("W")
    elif away_goals == home_goals:
        ats["draws"] += 1
        ats["form"].append("D")
    else:
        ats["losses"] += 1
        ats["form"].append("L")


def form_score(form):
    score = 0
    for r in form:
        if r == "W":
            score += 3
        elif r == "D":
            score += 1
    return score


def compute_ranks(stats):
    rows = []

    for team, s in stats.items():
        rows.append({
            "team": team,
            "points": s["points"],
            "goal_diff": s["goals_for"] - s["goals_against"],
            "goals_for": s["goals_for"],
            "wins": s["wins"]
        })

    if not rows:
        return {}

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["points", "goal_diff", "goals_for", "wins"],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    df["rank"] = df.index + 1

    return dict(zip(df["team"], df["rank"]))


def snapshot(stats, team):
    ensure_team(stats, team)
    s = stats[team]

    return {
        "played": s["played"],
        "points": s["points"],
        "goal_diff": s["goals_for"] - s["goals_against"],
        "goals_for": s["goals_for"],
        "goals_against": s["goals_against"],
        "ppg": safe_div(s["points"], s["played"]),
        "gf_per_match": safe_div(s["goals_for"], s["played"]),
        "ga_per_match": safe_div(s["goals_against"], s["played"]),

        "home_played": s["home_played"],
        "home_ppg": safe_div(s["home_points"], s["home_played"]),
        "home_gf_per_match": safe_div(s["home_goals_for"], s["home_played"]),
        "home_ga_per_match": safe_div(s["home_goals_against"], s["home_played"]),

        "away_played": s["away_played"],
        "away_ppg": safe_div(s["away_points"], s["away_played"]),
        "away_gf_per_match": safe_div(s["away_goals_for"], s["away_played"]),
        "away_ga_per_match": safe_div(s["away_goals_against"], s["away_played"]),

        "form_score": form_score(list(s["form"])),
        "form_count": len(s["form"])
    }


# ============================================================
# Feature row for Poisson goal model
# ============================================================

FEATURE_COLS = [
    "round",
    "home_rank_before",
    "away_rank_before",
    "rank_diff",

    "home_elo",
    "away_elo",
    "elo_diff",

    "home_played",
    "away_played",
    "home_points",
    "away_points",
    "points_diff",

    "home_goal_diff",
    "away_goal_diff",
    "goal_diff_diff",

    "home_ppg",
    "away_ppg",
    "ppg_diff",

    "home_gf_per_match",
    "away_gf_per_match",
    "attack_diff",

    "home_ga_per_match",
    "away_ga_per_match",
    "defense_diff",

    "home_home_ppg",
    "away_away_ppg",
    "home_away_ppg_diff",

    "home_home_gf_per_match",
    "away_away_gf_per_match",
    "home_home_ga_per_match",
    "away_away_ga_per_match",

    "home_form_score",
    "away_form_score",
    "form_diff",
    "home_form_count",
    "away_form_count"
]


def build_feature_row(stats, elos, home_team, away_team, round_num):
    ranks = compute_ranks(stats)

    hs = snapshot(stats, home_team)
    ats = snapshot(stats, away_team)

    home_rank = ranks.get(home_team, 16)
    away_rank = ranks.get(away_team, 16)

    home_elo = get_elo(elos, home_team)
    away_elo = get_elo(elos, away_team)

    row = {
        "round": int(round_num),

        "home_rank_before": home_rank,
        "away_rank_before": away_rank,
        "rank_diff": away_rank - home_rank,

        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": home_elo + HOME_ADVANTAGE - away_elo,

        "home_played": hs["played"],
        "away_played": ats["played"],
        "home_points": hs["points"],
        "away_points": ats["points"],
        "points_diff": hs["points"] - ats["points"],

        "home_goal_diff": hs["goal_diff"],
        "away_goal_diff": ats["goal_diff"],
        "goal_diff_diff": hs["goal_diff"] - ats["goal_diff"],

        "home_ppg": hs["ppg"],
        "away_ppg": ats["ppg"],
        "ppg_diff": hs["ppg"] - ats["ppg"],

        "home_gf_per_match": hs["gf_per_match"],
        "away_gf_per_match": ats["gf_per_match"],
        "attack_diff": hs["gf_per_match"] - ats["gf_per_match"],

        "home_ga_per_match": hs["ga_per_match"],
        "away_ga_per_match": ats["ga_per_match"],
        "defense_diff": hs["ga_per_match"] - ats["ga_per_match"],

        "home_home_ppg": hs["home_ppg"],
        "away_away_ppg": ats["away_ppg"],
        "home_away_ppg_diff": hs["home_ppg"] - ats["away_ppg"],

        "home_home_gf_per_match": hs["home_gf_per_match"],
        "away_away_gf_per_match": ats["away_gf_per_match"],
        "home_home_ga_per_match": hs["home_ga_per_match"],
        "away_away_ga_per_match": ats["away_ga_per_match"],

        "home_form_score": hs["form_score"],
        "away_form_score": ats["form_score"],
        "form_diff": hs["form_score"] - ats["form_score"],
        "home_form_count": hs["form_count"],
        "away_form_count": ats["form_count"]
    }

    return row


# ============================================================
# Poisson probabilities
# ============================================================

def poisson_pmf(k, lam):
    lam = max(float(lam), 0.001)
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def result_probs_from_lambdas(lambda_home, lambda_away, max_goals=8):
    prob_h = 0
    prob_d = 0
    prob_a = 0

    for hg in range(max_goals + 1):
        p_hg = poisson_pmf(hg, lambda_home)

        for ag in range(max_goals + 1):
            p_ag = poisson_pmf(ag, lambda_away)
            p = p_hg * p_ag

            if hg > ag:
                prob_h += p
            elif hg == ag:
                prob_d += p
            else:
                prob_a += p

    total = prob_h + prob_d + prob_a

    if total == 0:
        return 1 / 3, 1 / 3, 1 / 3

    return prob_h / total, prob_d / total, prob_a / total


# ============================================================
# Build training dataset
# ============================================================

def build_poisson_training_dataset(all_df):
    rows = []
    elos = {}

    historical_df = all_df[all_df["season"] != CURRENT_SEASON].copy()
    historical_df = historical_df.sort_values(
        by=["season", "round", "date_dt", "home_team", "away_team"]
    ).reset_index(drop=True)

    season_stats = {}
    previous_season = None

    for _, match in historical_df.iterrows():
        season = match["season"]

        if previous_season is None:
            previous_season = season

        if season != previous_season:
            apply_season_reversion(elos)
            season_stats = {}
            previous_season = season

        home_team = match["home_team"]
        away_team = match["away_team"]
        home_goals = int(match["home_goals"])
        away_goals = int(match["away_goals"])

        feature_row = build_feature_row(
            season_stats,
            elos,
            home_team,
            away_team,
            int(match["round"])
        )

        feature_row["season"] = season
        feature_row["home_goals"] = home_goals
        feature_row["away_goals"] = away_goals
        feature_row["result"] = result_from_goals(home_goals, away_goals)

        rows.append(feature_row)

        update_season_stats(
            season_stats,
            home_team,
            away_team,
            home_goals,
            away_goals
        )

        update_elo(
            elos,
            home_team,
            away_team,
            home_goals,
            away_goals
        )

    return pd.DataFrame(rows)


# ============================================================
# Evaluation
# ============================================================

def evaluate_poisson_models(train_df, home_model, away_model):
    test_df = train_df[train_df["season"].isin(TEST_SEASONS)].copy()

    if test_df.empty:
        print("Pas de test_df pour évaluation.")
        return

    X_test = test_df[FEATURE_COLS]

    lambda_home = home_model.predict(X_test)
    lambda_away = away_model.predict(X_test)

    preds = []

    for lh, la in zip(lambda_home, lambda_away):
        p_h, p_d, p_a = result_probs_from_lambdas(lh, la)
        pred = ["H", "D", "A"][np.argmax([p_h, p_d, p_a])]
        preds.append(pred)

    y_true = test_df["result"].values

    print("\n===== ÉVALUATION POISSON SUR TEST SEASONS =====")
    print("Test seasons :", TEST_SEASONS)
    print("Accuracy :", round(accuracy_score(y_true, preds), 4))
    print("Macro-F1 :", round(f1_score(y_true, preds, average="macro"), 4))

    print("\nClassification report :")
    print(classification_report(y_true, preds, zero_division=0))

    print("Confusion matrix :")
    print(confusion_matrix(y_true, preds, labels=["A", "D", "H"]))


# ============================================================
# Build current state for 2025-2026
# ============================================================

def build_current_state(all_df, played_2025_df):
    # Elo from all matches already played, including 2025-2026 played
    elos = {}
    previous_season = None

    all_df_sorted = all_df.sort_values(
        by=["season", "round", "date_dt", "home_team", "away_team"]
    ).reset_index(drop=True)

    for _, match in all_df_sorted.iterrows():
        season = match["season"]

        if previous_season is None:
            previous_season = season

        if season != previous_season:
            apply_season_reversion(elos)
            previous_season = season

        update_elo(
            elos,
            match["home_team"],
            match["away_team"],
            int(match["home_goals"]),
            int(match["away_goals"])
        )

    # Current season stats from 2025-2026 played matches only
    stats = {}

    played_2025_df = played_2025_df.sort_values(
        by=["round", "date_dt", "home_team", "away_team"]
    ).reset_index(drop=True)

    for _, match in played_2025_df.iterrows():
        update_season_stats(
            stats,
            match["home_team"],
            match["away_team"],
            int(match["home_goals"]),
            int(match["away_goals"])
        )

    return stats, elos


# ============================================================
# Table utils for simulation
# ============================================================

def table_to_dataframe(stats):
    rows = []

    for team, s in stats.items():
        rows.append({
            "team": team,
            "played": s["played"],
            "wins": s["wins"],
            "draws": s["draws"],
            "losses": s["losses"],
            "goals_for": s["goals_for"],
            "goals_against": s["goals_against"],
            "goal_diff": s["goals_for"] - s["goals_against"],
            "points": s["points"]
        })

    df = pd.DataFrame(rows)

    df = df.sort_values(
        by=["points", "goal_diff", "goals_for", "wins"],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    df.insert(0, "rank", df.index + 1)
    return df


# ============================================================
# Monte Carlo simulation with Poisson scores
# ============================================================

def run_monte_carlo(home_model, away_model, base_stats, base_elos, fixtures_df):
    rng = np.random.default_rng(RANDOM_SEED)

    current_table = table_to_dataframe(base_stats)

    teams = sorted(current_table["team"].unique())

    champion_count = {team: 0 for team in teams}
    top2_count = {team: 0 for team in teams}
    top3_count = {team: 0 for team in teams}
    top5_count = {team: 0 for team in teams}

    points_sum = {team: 0 for team in teams}
    gd_sum = {team: 0 for team in teams}
    rank_sum = {team: 0 for team in teams}

    fixtures_df = fixtures_df.sort_values(
        by=["round", "home_team", "away_team"]
    ).reset_index(drop=True)

    expected_goal_rows = []

    # Save expected goals once from base state, for report
    temp_stats = copy.deepcopy(base_stats)
    temp_elos = copy.deepcopy(base_elos)

    for _, fixture in fixtures_df.iterrows():
        home_team = fixture["home_team"]
        away_team = fixture["away_team"]

        x_row = build_feature_row(
            temp_stats,
            temp_elos,
            home_team,
            away_team,
            int(fixture["round"])
        )

        X = pd.DataFrame([x_row])[FEATURE_COLS]

        lambda_home = max(0.05, float(home_model.predict(X)[0]))
        lambda_away = max(0.05, float(away_model.predict(X)[0]))

        p_h, p_d, p_a = result_probs_from_lambdas(lambda_home, lambda_away)

        expected_goal_rows.append({
            "season": fixture["season"],
            "round": int(fixture["round"]),
            "home_team": home_team,
            "away_team": away_team,
            "expected_home_goals": lambda_home,
            "expected_away_goals": lambda_away,
            "prob_H": p_h,
            "prob_D": p_d,
            "prob_A": p_a
        })

        # For sequential expected report, update with most likely score proxy
        sampled_result = ["H", "D", "A"][np.argmax([p_h, p_d, p_a])]
        if sampled_result == "H":
            hg, ag = 1, 0
        elif sampled_result == "A":
            hg, ag = 0, 1
        else:
            hg, ag = 1, 1

        update_season_stats(temp_stats, home_team, away_team, hg, ag)
        update_elo(temp_elos, home_team, away_team, hg, ag)

    pd.DataFrame(expected_goal_rows).to_csv(
        OUTPUT_MATCH_EXPECTED_GOALS,
        index=False,
        encoding="utf-8-sig"
    )

    for sim in range(N_SIMULATIONS):
        stats = copy.deepcopy(base_stats)
        elos = copy.deepcopy(base_elos)

        for _, fixture in fixtures_df.iterrows():
            home_team = fixture["home_team"]
            away_team = fixture["away_team"]

            x_row = build_feature_row(
                stats,
                elos,
                home_team,
                away_team,
                int(fixture["round"])
            )

            X = pd.DataFrame([x_row])[FEATURE_COLS]

            lambda_home = max(0.05, float(home_model.predict(X)[0]))
            lambda_away = max(0.05, float(away_model.predict(X)[0]))

            home_goals = int(rng.poisson(lambda_home))
            away_goals = int(rng.poisson(lambda_away))

            # Optional cap to avoid extremely unrealistic scores
            home_goals = min(home_goals, 8)
            away_goals = min(away_goals, 8)

            update_season_stats(stats, home_team, away_team, home_goals, away_goals)
            update_elo(elos, home_team, away_team, home_goals, away_goals)

        final_df = table_to_dataframe(stats)

        for _, row in final_df.iterrows():
            team = row["team"]
            rank = int(row["rank"])

            points_sum[team] += row["points"]
            gd_sum[team] += row["goal_diff"]
            rank_sum[team] += rank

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

    summary_rows = []

    for team in teams:
        summary_rows.append({
            "team": team,
            "champion_probability": champion_count[team] / N_SIMULATIONS,
            "top2_probability": top2_count[team] / N_SIMULATIONS,
            "top3_probability": top3_count[team] / N_SIMULATIONS,
            "top5_probability": top5_count[team] / N_SIMULATIONS,
            "avg_final_points": points_sum[team] / N_SIMULATIONS,
            "avg_final_goal_diff": gd_sum[team] / N_SIMULATIONS,
            "avg_final_rank": rank_sum[team] / N_SIMULATIONS
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_df = summary_df.sort_values(
        by=["champion_probability", "top3_probability", "avg_final_points"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    summary_df.insert(0, "expected_rank", summary_df.index + 1)

    avg_df = summary_df.sort_values(
        by=["avg_final_points", "avg_final_goal_diff", "top3_probability"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    avg_df.insert(0, "avg_rank_by_points", avg_df.index + 1)

    summary_df.to_csv(OUTPUT_TOP3, index=False, encoding="utf-8-sig")
    avg_df.to_csv(OUTPUT_AVG_STANDINGS, index=False, encoding="utf-8-sig")

    print("\n===== PROBABILITÉS POISSON + ELO =====")
    print(summary_df[[
        "expected_rank",
        "team",
        "champion_probability",
        "top2_probability",
        "top3_probability",
        "top5_probability",
        "avg_final_points",
        "avg_final_goal_diff",
        "avg_final_rank"
    ]])

    print("\n===== TOP 3 LE PLUS PROBABLE =====")
    print(summary_df.head(3)[[
        "expected_rank",
        "team",
        "champion_probability",
        "top3_probability",
        "avg_final_points"
    ]])

    print(f"\n✅ Fichier sauvegardé : {OUTPUT_TOP3}")
    print(f"✅ Fichier sauvegardé : {OUTPUT_AVG_STANDINGS}")
    print(f"✅ Fichier sauvegardé : {OUTPUT_MATCH_EXPECTED_GOALS}")


# ============================================================
# Main
# ============================================================

def main():
    np.random.seed(RANDOM_SEED)

    for path in [ALL_MATCHES_PATH, PLAYED_2025_PATH, REMAINING_FIXTURES_PATH]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Fichier introuvable : {path}")

    all_df = pd.read_csv(ALL_MATCHES_PATH, encoding="utf-8-sig")
    played_2025_df = pd.read_csv(PLAYED_2025_PATH, encoding="utf-8-sig")
    fixtures_df = pd.read_csv(REMAINING_FIXTURES_PATH, encoding="utf-8-sig")

    for df in [all_df, played_2025_df, fixtures_df]:
        df["home_team"] = df["home_team"].apply(normalize_team)
        df["away_team"] = df["away_team"].apply(normalize_team)
        df["round"] = df["round"].astype(int)

    all_df["date_dt"] = all_df["date"].apply(parse_date)
    played_2025_df["date_dt"] = played_2025_df["date"].apply(parse_date)

    all_df["home_goals"] = all_df["home_goals"].astype(int)
    all_df["away_goals"] = all_df["away_goals"].astype(int)
    played_2025_df["home_goals"] = played_2025_df["home_goals"].astype(int)
    played_2025_df["away_goals"] = played_2025_df["away_goals"].astype(int)

    if all_df["date_dt"].isna().any():
        raise ValueError("Il y a des dates invalides dans ALL_MATCHES_PATH.")

    if played_2025_df["date_dt"].isna().any():
        raise ValueError("Il y a des dates invalides dans PLAYED_2025_PATH.")

    print("Construction du dataset Poisson + Elo...")
    poisson_df = build_poisson_training_dataset(all_df)

    # Remove J1/J2 because many features are zero
    poisson_df = poisson_df[poisson_df["round"] >= 3].copy()

    train_df = poisson_df[~poisson_df["season"].isin(TEST_SEASONS)].copy()
    test_df = poisson_df[poisson_df["season"].isin(TEST_SEASONS)].copy()

    print("\nDataset Poisson :", poisson_df.shape)
    print("Train :", train_df.shape)
    print("Test :", test_df.shape)

    X_train = train_df[FEATURE_COLS]
    y_home = train_df["home_goals"]
    y_away = train_df["away_goals"]

    home_model = PoissonRegressor(
        alpha=0.5,
        max_iter=1000
    )

    away_model = PoissonRegressor(
        alpha=0.5,
        max_iter=1000
    )

    print("\nEntraînement modèle Poisson home_goals...")
    home_model.fit(X_train, y_home)

    print("Entraînement modèle Poisson away_goals...")
    away_model.fit(X_train, y_away)

    evaluate_poisson_models(poisson_df, home_model, away_model)

    print("\nConstruction état actuel 2025-2026...")
    base_stats, base_elos = build_current_state(all_df, played_2025_df)

    print("\nClassement actuel reconstruit :")
    print(table_to_dataframe(base_stats))

    print("\nSimulation Monte Carlo Poisson + Elo...")
    run_monte_carlo(
        home_model,
        away_model,
        base_stats,
        base_elos,
        fixtures_df
    )


if __name__ == "__main__":
    main()
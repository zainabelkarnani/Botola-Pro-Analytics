from pathlib import Path
import pandas as pd
import re


INPUT_PATH = "botola_matches_all_seasons.csv"
OUTPUT_PATH = "botola_matches_all_seasons_clean.csv"


def parse_date_fr(date_str):
    """
    Convertit une date format dd.mm.yyyy en datetime.
    """
    return pd.to_datetime(date_str, format="%d.%m.%Y", errors="coerce")


def fix_result(home_goals, away_goals):
    if home_goals > away_goals:
        return "H"
    elif home_goals < away_goals:
        return "A"
    else:
        return "D"


def normalize_team_name(name):
    name = str(name).strip()
    name = re.sub(r"\s+", " ", name)
    return name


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
    df["round_original"] = df["round"].astype(int)
    df["date"] = df["date"].astype(str).str.strip()
    df["date_dt"] = df["date"].apply(parse_date_fr)

    df["home_team"] = df["home_team"].apply(normalize_team_name)
    df["away_team"] = df["away_team"].apply(normalize_team_name)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    # Recalcul result
    df["result"] = df.apply(
        lambda x: fix_result(x["home_goals"], x["away_goals"]),
        axis=1
    )

    if df["date_dt"].isna().any():
        print("Attention : certaines dates n'ont pas été converties.")
        print(df[df["date_dt"].isna()][["season", "date", "home_team", "away_team"]].head(20))

    cleaned_seasons = []

    for season, season_df in df.groupby("season"):
        season_df = season_df.copy()

        # Tri chronologique réel
        season_df = season_df.sort_values(
            by=["date_dt", "home_team", "away_team"],
            ascending=[True, True, True]
        ).reset_index(drop=True)

        # Ordre du match dans la saison
        season_df["match_order"] = season_df.index + 1

        # Journée reconstruite : chaque bloc de 8 matchs = 1 journée
        season_df["round"] = ((season_df["match_order"] - 1) // 8) + 1

        cleaned_seasons.append(season_df)

    clean_df = pd.concat(cleaned_seasons, ignore_index=True)

    # Réorganiser colonnes
    final_cols = [
        "season",
        "round",
        "round_original",
        "match_order",
        "date",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "result"
    ]

    clean_df = clean_df[final_cols]

    # Validation
    print("\n===== VALIDATION APRÈS CORRECTION =====")
    print("Nombre total de matchs :", len(clean_df))

    print("\nNombre de matchs par saison :")
    print(clean_df.groupby("season").size())

    print("\nNombre de matchs par saison et journée :")
    counts = clean_df.groupby(["season", "round"]).size()
    anomalies = counts[counts != 8]

    if anomalies.empty:
        print("OK : toutes les journées reconstruites contiennent 8 matchs.")
    else:
        print("Journées incomplètes ou anormales :")
        print(anomalies)

    print("\nVérification saison 2010-2011 :")
    print(clean_df[clean_df["season"] == "2010-2011"].groupby("round").size())

    clean_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nFichier sauvegardé : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
from pathlib import Path
import pandas as pd
import re


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(".")
OUTPUT_PATH = "botola_matches_all_seasons.csv"

REQUIRED_COLUMNS = [
    "season",
    "round",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result"
]


# ============================================================
# Utils
# ============================================================

def normalize_team_name(name):
    name = str(name).strip()
    name = re.sub(r"\s+", " ", name)
    return name


def fix_result(home_goals, away_goals):
    if home_goals > away_goals:
        return "H"
    elif home_goals < away_goals:
        return "A"
    else:
        return "D"


def find_match_files():
    """
    Cherche les fichiers botola_matches_YYYY_YYYY.csv
    et ignore les fichiers all_seasons / model / remaining.
    """
    files = sorted(BASE_DIR.glob("botola_matches_*.csv"))

    clean_files = []

    for file in files:
        name = file.name.lower()

        if "all_seasons" in name:
            continue
        if "model" in name:
            continue
        if "remaining" in name:
            continue
        if "fixtures" in name:
            continue

        clean_files.append(file)

    return clean_files


def validate_file(df, file_name):
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing:
        print(f"\n⚠️ Fichier ignoré : {file_name}")
        print("Colonnes manquantes :", missing)
        return False

    return True


# ============================================================
# Main
# ============================================================

def main():
    files = find_match_files()

    if not files:
        raise FileNotFoundError(
            "Aucun fichier botola_matches_*.csv trouvé dans le dossier courant."
        )

    print("Fichiers trouvés :")
    for file in files:
        print("-", file.name)

    all_dfs = []

    for file in files:
        print(f"\nLecture : {file.name}")

        df = pd.read_csv(file, encoding="utf-8-sig")

        if not validate_file(df, file.name):
            continue

        df = df[REQUIRED_COLUMNS].copy()

        # Nettoyage
        df["season"] = df["season"].astype(str).str.strip()
        df["round"] = df["round"].astype(int)
        df["date"] = df["date"].astype(str).str.strip()
        df["home_team"] = df["home_team"].apply(normalize_team_name)
        df["away_team"] = df["away_team"].apply(normalize_team_name)
        df["home_goals"] = df["home_goals"].astype(int)
        df["away_goals"] = df["away_goals"].astype(int)

        # Recalculer result pour éviter les erreurs
        df["result"] = df.apply(
            lambda x: fix_result(x["home_goals"], x["away_goals"]),
            axis=1
        )

        print(f"Nombre de matchs : {len(df)}")
        print("Saison détectée :", df["season"].iloc[0])

        all_dfs.append(df)

    if not all_dfs:
        raise ValueError("Aucun fichier valide à fusionner.")

    merged = pd.concat(all_dfs, ignore_index=True)

    # Supprimer les doublons exacts
    before = len(merged)
    merged = merged.drop_duplicates()
    after = len(merged)

    print(f"\nDoublons supprimés : {before - after}")

    # Trier
    merged = merged.sort_values(
        by=["season", "round", "date", "home_team", "away_team"],
        ascending=[True, True, True, True, True]
    )

    # ========================================================
    # Validation globale
    # ========================================================

    print("\n===== VALIDATION GLOBALE =====")
    print("Nombre total de matchs :", len(merged))

    print("\nNombre de matchs par saison :")
    matches_per_season = merged.groupby("season").size()
    print(matches_per_season)

    print("\nVérification des journées par saison :")
    counts = merged.groupby(["season", "round"]).size()

    anomalies = counts[counts != 8]

    if anomalies.empty:
        print("OK : toutes les journées contiennent 8 matchs.")
    else:
        print("⚠️ Journées anormales détectées :")
        print(anomalies)

    print("\nNombre de saisons :", merged["season"].nunique())

    # Sauvegarde
    merged.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\n✅ Fichier sauvegardé : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
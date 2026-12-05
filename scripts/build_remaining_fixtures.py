import pandas as pd
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

INPUT_MATCHES = "botola_matches_2025_2026.csv"
OUTPUT_FIXTURES = "botola_remaining_fixtures_2025_2026.csv"

SEASON = "2025-2026"


# ============================================================
# Utils
# ============================================================

def normalize_team_name(name):
    return str(name).strip()


def make_match_key(home_team, away_team):
    """
    Clé exacte d'un match avec sens domicile/extérieur.
    Exemple :
    Wydad AC vs Raja Casablanca
    """
    return f"{normalize_team_name(home_team)}__VS__{normalize_team_name(away_team)}"


def main():
    input_path = Path(INPUT_MATCHES)

    if not input_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_MATCHES}")

    df = pd.read_csv(input_path)

    required_cols = [
        "season", "round", "date", "home_team", "away_team",
        "home_goals", "away_goals", "result"
    ]

    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Colonnes manquantes dans {INPUT_MATCHES} : {missing}")

    # Nettoyage
    df["home_team"] = df["home_team"].apply(normalize_team_name)
    df["away_team"] = df["away_team"].apply(normalize_team_name)
    df["round"] = df["round"].astype(int)

    # ========================================================
    # 1. Extraire la phase aller : J1 à J15
    # ========================================================

    first_leg = df[df["round"].between(1, 15)].copy()

    print("Matchs phase aller trouvés :", len(first_leg))

    expected_first_leg = 15 * 8

    if len(first_leg) != expected_first_leg:
        print(f"Attention : phase aller incomplète. Trouvé {len(first_leg)} au lieu de {expected_first_leg}.")
        print("Nombre de matchs par journée aller :")
        print(first_leg.groupby("round").size())

    # ========================================================
    # 2. Générer les matchs retour : J16 à J30
    # ========================================================

    generated_return = []

    for _, row in first_leg.iterrows():
        first_round = int(row["round"])
        return_round = first_round + 15

        generated_return.append({
            "season": SEASON,
            "round": return_round,
            "date": "",
            "home_team": row["away_team"],
            "away_team": row["home_team"],
            "status": "scheduled_from_first_leg"
        })

    fixtures_df = pd.DataFrame(generated_return)

    print("Matchs retour théoriques générés :", len(fixtures_df))

    # ========================================================
    # 3. Identifier les matchs déjà joués
    # ========================================================

    played_return = df[df["round"].between(16, 30)].copy()

    played_keys = set(
        played_return.apply(
            lambda x: make_match_key(x["home_team"], x["away_team"]),
            axis=1
        )
    )

    fixtures_df["match_key"] = fixtures_df.apply(
        lambda x: make_match_key(x["home_team"], x["away_team"]),
        axis=1
    )

    # ========================================================
    # 4. Garder uniquement les matchs non joués
    # ========================================================

    remaining_df = fixtures_df[~fixtures_df["match_key"].isin(played_keys)].copy()

    remaining_df = remaining_df.drop(columns=["match_key"])

    remaining_df = remaining_df.sort_values(
        by=["round", "home_team", "away_team"]
    )

    # ========================================================
    # 5. Validation
    # ========================================================

    print("\n===== VALIDATION =====")
    print("Matchs joués dans la phase retour :", len(played_return))
    print("Matchs restants estimés :", len(remaining_df))

    print("\nMatchs restants par journée :")
    print(remaining_df.groupby("round").size())

    print("\nAperçu des matchs restants :")
    print(remaining_df.head(20))

    remaining_df.to_csv(OUTPUT_FIXTURES, index=False, encoding="utf-8-sig")

    print(f"\nFichier sauvegardé : {OUTPUT_FIXTURES}")


if __name__ == "__main__":
    main()
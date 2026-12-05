import time
import re
import pandas as pd

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options


# ============================================================
# Configuration
# ============================================================

URL = "https://www.flashscore.fr/football/maroc/botola-pro/resultats/"
SEASON = "2025-2026"
OUTPUT_PATH = "botola_matches_2025_2026.csv"


# ============================================================
# Selenium setup
# ============================================================

def setup_driver(headless=False):
    chrome_options = Options()

    if headless:
        chrome_options.add_argument("--headless=new")

    chrome_options.add_argument("--start-maximized")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument("--disable-notifications")
    chrome_options.add_argument("--lang=fr-FR")

    # Même logique que ton ancien scraper
    driver = webdriver.Chrome(options=chrome_options)
    return driver


# ============================================================
# Cookies
# ============================================================

def accept_cookies(driver):
    possible_xpaths = [
        "//button[contains(., 'Accepter')]",
        "//button[contains(., 'Tout accepter')]",
        "//button[contains(., 'Accept')]",
        "//button[contains(., 'I Accept')]",
        "//button[contains(., \"J'accepte\")]",
        "//*[contains(text(), 'Accepter')]",
        "//*[contains(text(), 'Tout accepter')]",
        "//*[contains(text(), 'Accept')]",
        "//*[contains(text(), \"J'accepte\")]"
    ]

    time.sleep(2)

    for xpath in possible_xpaths:
        try:
            button = driver.find_element(By.XPATH, xpath)
            driver.execute_script("arguments[0].click();", button)
            time.sleep(1)
            print("Cookies acceptés.")
            return
        except Exception:
            pass

    print("Aucun bouton cookies trouvé.")


# ============================================================
# Charger tous les matchs joués
# ============================================================

def click_show_more(driver):
    clicked = 0

    while True:
        time.sleep(2)

        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        buttons = []

        css_selectors = [
            ".event__more",
            "a.event__more",
            "div.event__more",
            "button.event__more"
        ]

        for selector in css_selectors:
            try:
                found = driver.find_elements(By.CSS_SELECTOR, selector)
                buttons.extend(found)
            except Exception:
                pass

        xpaths = [
            "//*[contains(text(), 'Afficher plus de matchs')]",
            "//*[contains(text(), 'Montrer plus de matchs')]",
            "//*[contains(text(), 'Afficher plus')]",
            "//*[contains(text(), 'Show more matches')]",
            "//*[contains(text(), 'Show more')]"
        ]

        for xpath in xpaths:
            try:
                found = driver.find_elements(By.XPATH, xpath)
                buttons.extend(found)
            except Exception:
                pass

        visible_buttons = []

        for button in buttons:
            try:
                if button.is_displayed():
                    visible_buttons.append(button)
            except Exception:
                pass

        if not visible_buttons:
            print("Tous les matchs joués semblent chargés.")
            break

        button = visible_buttons[0]

        try:
            driver.execute_script(
                "arguments[0].scrollIntoView({block: 'center'});",
                button
            )
            time.sleep(1)
            driver.execute_script("arguments[0].click();", button)

            clicked += 1
            print(f"Clic Afficher plus de matchs : {clicked}")
            time.sleep(3)

        except Exception as e:
            print("Impossible de cliquer sur Afficher plus :", e)
            break

    return clicked


# ============================================================
# Nettoyage et parsing
# ============================================================

def clean_team_name(name):
    name = name.strip()
    name = re.sub(r"\s+", " ", name)
    return name


def is_full_date_line(text):
    """
    Exemple :
    12.09.2025
    """
    return bool(re.match(r"^\d{1,2}\.\d{1,2}\.\d{4}$", text.strip()))


def is_short_date_with_time_line(text):
    """
    Exemple :
    09.06. 21:00
    01.06. 17:00
    """
    return bool(re.match(r"^\d{1,2}\.\d{1,2}\.\s*\d{1,2}:\d{2}$", text.strip()))


def is_date_line(text):
    """
    Accepte les deux formats :
    - 12.09.2025
    - 09.06. 21:00
    """
    text = text.strip()
    return is_full_date_line(text) or is_short_date_with_time_line(text)


def normalize_date(date_text, season):
    """
    Convertit les dates Flashscore en date complète.

    Cas 1 :
    12.09.2025 -> 12.09.2025

    Cas 2 :
    09.06. 21:00 -> 09.06.2026 pour la saison 2025-2026

    Règle :
    - mois 07 à 12 -> start_year
    - mois 01 à 06 -> end_year
    """
    date_text = date_text.strip()

    if is_full_date_line(date_text):
        return date_text

    match = re.match(r"^(\d{1,2})\.(\d{1,2})\.\s*\d{1,2}:\d{2}$", date_text)

    if not match:
        raise ValueError(f"Format date inconnu : {date_text}")

    day = int(match.group(1))
    month = int(match.group(2))

    start_year, end_year = season.split("-")
    start_year = int(start_year)
    end_year = int(end_year)

    if month >= 7:
        year = start_year
    else:
        year = end_year

    return f"{day:02d}.{month:02d}.{year}"


def is_score_line(text):
    return bool(re.match(r"^\d+$", text.strip()))


def extract_round_number(text):
    """
    Exemple :
    Journée 23 -> 23
    """
    match = re.search(r"(\d+)", text)

    if match:
        return int(match.group(1))

    return None


def get_result(home_goals, away_goals):
    if home_goals > away_goals:
        return "H"
    elif home_goals < away_goals:
        return "A"
    else:
        return "D"


def parse_match_block(text):
    """
    Format normal :
    12.09.2025
    Wydad AC
    Kawkab Marrakech
    1
    0

    Format 2026 :
    09.06. 21:00
    Maghreb Fez
    FAR Rabat
    0
    0
    """

    lines = [line.strip() for line in text.split("\n") if line.strip()]

    ignored_words = {
        "TER",
        "AP",
        "TAB",
        "Reporté",
        "Annulé",
        "Après Prol.",
        "Pen."
    }

    lines = [line for line in lines if line not in ignored_words]

    if len(lines) < 5:
        raise ValueError(f"Bloc trop court : {lines}")

    # 1. Trouver la date
    date_index = None

    for i, line in enumerate(lines):
        if is_date_line(line):
            date_index = i
            break

    if date_index is None:
        raise ValueError(f"Date introuvable : {lines}")

    date = normalize_date(lines[date_index], SEASON)

    # 2. Trouver les deux derniers scores
    score_indices = []

    for i, line in enumerate(lines):
        if is_score_line(line):
            score_indices.append(i)

    if len(score_indices) < 2:
        raise ValueError(f"Scores introuvables : {lines}")

    home_score_index = score_indices[-2]
    away_score_index = score_indices[-1]

    home_goals = int(lines[home_score_index])
    away_goals = int(lines[away_score_index])

    # 3. Trouver les équipes
    # Normalement elles sont entre la date et le premier score
    team_candidates = []

    for line in lines[date_index + 1:home_score_index]:
        if not is_score_line(line):
            team_candidates.append(line)

    # Supprimer les doublons consécutifs éventuels
    cleaned_candidates = []

    for team in team_candidates:
        if not cleaned_candidates or cleaned_candidates[-1] != team:
            cleaned_candidates.append(team)

    if len(cleaned_candidates) < 2:
        raise ValueError(f"Équipes introuvables : {lines}")

    home_team = clean_team_name(cleaned_candidates[0])
    away_team = clean_team_name(cleaned_candidates[1])

    return date, home_team, away_team, home_goals, away_goals


# ============================================================
# Scraping
# ============================================================

def scrape_matches(driver):
    rows = []

    elements = driver.find_elements(
        By.CSS_SELECTOR,
        "div.event__round, div.event__match"
    )

    current_round = None

    print(f"Nombre de blocs détectés : {len(elements)}")

    for element in elements:
        classes = element.get_attribute("class")
        text = element.text.strip()

        if not text:
            continue

        if "event__round" in classes:
            current_round = extract_round_number(text)
            print(f"\n===== Journée {current_round} =====")
            continue

        if "event__match" in classes:

            if current_round is None:
                print("Match ignoré car il n'appartient pas aux journées principales :")
                print(text)
                print("-" * 60)
                continue

            try:
                date, home_team, away_team, home_goals, away_goals = parse_match_block(text)

                result = get_result(home_goals, away_goals)

                rows.append({
                    "season": SEASON,
                    "round": current_round,
                    "date": date,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "result": result
                })

                print(
                    f"OK | J{current_round} | {date} | "
                    f"{home_team} {home_goals}-{away_goals} {away_team} | {result}"
                )

            except Exception as e:
                print("\nMatch ignoré :")
                print("Erreur :", e)
                print("Texte brut :")
                print(text)
                print("-" * 60)

    return rows


# ============================================================
# Validation
# ============================================================

def validate_dataset(df):
    print("\n===== VALIDATION DATASET =====")
    print("Nombre total de matchs joués :", len(df))

    if df.empty:
        print("Aucun match récupéré.")
        return

    print("\nNombre de matchs par journée :")
    print(df.groupby("round").size())

    max_round = int(df["round"].max())
    expected_until_max_round = max_round * 8

    print(f"\nDernière journée détectée : J{max_round}")
    print(f"Matchs attendus jusqu'à J{max_round} : {expected_until_max_round}")

    if len(df) == expected_until_max_round:
        print(f"OK : dataset complet jusqu'à la journée {max_round}.")
    else:
        print(
            f"Attention : {len(df)} matchs trouvés au lieu de "
            f"{expected_until_max_round} jusqu'à J{max_round}."
        )

    matches_per_round = df.groupby("round").size()
    incomplete = matches_per_round[matches_per_round != 8]

    if len(incomplete) > 0:
        print("\nJournées incomplètes ou anormales :")
        print(incomplete)
    else:
        print("\nOK : chaque journée jouée contient 8 matchs.")

    print("\nAperçu :")
    print(df.head(10))


# ============================================================
# Main
# ============================================================

def main():
    driver = setup_driver(headless=False)

    try:
        print("Ouverture de la page...")
        driver.get(URL)
        time.sleep(5)

        accept_cookies(driver)

        print("\nChargement de tous les matchs joués...")
        click_show_more(driver)

        print("\nExtraction des matchs joués...")
        rows = scrape_matches(driver)

        df = pd.DataFrame(rows)

        if not df.empty:
            df = df.drop_duplicates()
            df = df.sort_values(
                by=["round", "date", "home_team"],
                ascending=[True, True, True]
            )

        validate_dataset(df)

        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
        print(f"\nFichier sauvegardé : {OUTPUT_PATH}")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
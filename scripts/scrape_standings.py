import time
import re
import pandas as pd

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options


# ============================================================
# Configuration
# ============================================================

SEASON = "2024-2025"

URLS = {
    "global": "https://www.flashscore.fr/football/maroc/botola-pro-2024-2025/classement/rgOPXZ5h/classements/global/",
    "home": "https://www.flashscore.fr/football/maroc/botola-pro-2024-2025/classement/rgOPXZ5h/classements/domicile/",
    "away": "https://www.flashscore.fr/football/maroc/botola-pro-2024-2025/classement/rgOPXZ5h/classements/exterieur/"
}

OUTPUT_PATH = "botola_standings_2024_2025.csv"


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
# Utils
# ============================================================

def clean_text(text):
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_goals(goals_text):
    """
    Exemple :
    '26:10' -> goals_for=26, goals_against=10
    """
    goals_text = goals_text.strip()

    if ":" not in goals_text:
        raise ValueError(f"Format buts invalide : {goals_text}")

    gf, ga = goals_text.split(":")
    return int(gf), int(ga)


def is_rank(text):
    return bool(re.match(r"^\d+\.$", text.strip()))


def is_int(text):
    return bool(re.match(r"^-?\d+$", text.strip()))


def is_goals(text):
    return bool(re.match(r"^\d+:\d+$", text.strip()))


# ============================================================
# Parsing d'une ligne classement
# ============================================================

def parse_standing_row(row_text, context):
    """
    Exemple Flashscore :

    1.
    FAR Rabat
    15
    10
    5
    0
    26:10
    16
    35
    V
    V
    V
    N
    V
    """

    lines = [line.strip() for line in row_text.split("\n") if line.strip()]
    lines = [clean_text(line) for line in lines]

    # Supprimer les textes inutiles possibles
    ignored = {"Equipe", "MJ", "V", "N", "D", "B", "DIFF", "PTS", "ETAT DE FORME"}
    lines = [line for line in lines if line not in ignored]

    if len(lines) < 9:
        raise ValueError(f"Ligne trop courte : {lines}")

    # Trouver le rang
    rank_index = None
    for i, line in enumerate(lines):
        if is_rank(line):
            rank_index = i
            break

    if rank_index is None:
        raise ValueError(f"Rang introuvable : {lines}")

    rank = int(lines[rank_index].replace(".", ""))

    # Team = ligne juste après le rang
    team = lines[rank_index + 1]

    # Après team, on cherche les stats
    stats = lines[rank_index + 2:]

    # Format attendu :
    # played, wins, draws, losses, goals, goal_diff, points, form...
    if len(stats) < 7:
        raise ValueError(f"Stats insuffisantes : {lines}")

    played = int(stats[0])
    wins = int(stats[1])
    draws = int(stats[2])
    losses = int(stats[3])

    goals_for, goals_against = parse_goals(stats[4])

    goal_diff = int(stats[5])
    points = int(stats[6])

    form_values = stats[7:]
    form = " ".join(form_values)

    return {
        "season": SEASON,
        "context": context,
        "rank": rank,
        "team": team,
        "played": played,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "goals_for": goals_for,
        "goals_against": goals_against,
        "goal_diff": goal_diff,
        "points": points,
        "form": form
    }


# ============================================================
# Scraping classement
# ============================================================

def scrape_standings_page(driver, url, context, accept_cookie=False):
    print(f"\nOuverture classement {context} : {url}")
    driver.get(url)
    time.sleep(5)

    if accept_cookie:
        accept_cookies(driver)
        time.sleep(2)

    rows = []

    possible_selectors = [
        "div.ui-table__row",
        "div.table__row",
        "[class*='ui-table__row']",
        "[class*='table__row']"
    ]

    elements = []

    for selector in possible_selectors:
        found = driver.find_elements(By.CSS_SELECTOR, selector)
        if found:
            elements = found
            print(f"Selector utilisé : {selector}")
            break

    print(f"Nombre de lignes détectées pour {context} : {len(elements)}")

    for elem in elements:
        text = elem.text.strip()

        if not text:
            continue

        try:
            row = parse_standing_row(text, context)
            rows.append(row)

            print(
                f"OK | {context} | #{row['rank']} | {row['team']} | "
                f"MJ={row['played']} | V={row['wins']} | N={row['draws']} | D={row['losses']} | "
                f"B={row['goals_for']}:{row['goals_against']} | "
                f"DIFF={row['goal_diff']} | PTS={row['points']} | FORM={row['form']}"
            )

        except Exception as e:
            print("\nLigne ignorée :")
            print("Erreur :", e)
            print("Texte brut :")
            print(text)
            print("-" * 60)

    return rows


# ============================================================
# Validation
# ============================================================

def validate_standings(df):
    print("\n===== VALIDATION STANDINGS =====")
    print("Nombre total de lignes :", len(df))

    if df.empty:
        print("Aucune ligne récupérée.")
        return

    print("\nNombre d'équipes par contexte :")
    print(df.groupby("context").size())

    expected_contexts = ["global", "home", "away"]

    for context in expected_contexts:
        nb = len(df[df["context"] == context])

        if nb == 16:
            print(f"OK : {context} contient 16 équipes.")
        else:
            print(f"Attention : {context} contient {nb} équipes au lieu de 16.")

    expected_total = 16 * 3

    if len(df) == expected_total:
        print("\nOK : dataset standings complet, 48 lignes trouvées.")
    else:
        print(f"\nAttention : {len(df)} lignes trouvées au lieu de {expected_total}.")

    print("\nAperçu :")
    print(df.head(10))


# ============================================================
# Main
# ============================================================

def main():
    driver = setup_driver(headless=False)

    all_rows = []

    try:
        first_page = True

        for context, url in URLS.items():
            rows = scrape_standings_page(
                driver,
                url,
                context,
                accept_cookie=first_page
            )

            first_page = False
            all_rows.extend(rows)

        df = pd.DataFrame(all_rows)

        if not df.empty:
            df = df.drop_duplicates()
            df = df.sort_values(
                by=["context", "rank"],
                ascending=[True, True]
            )

        validate_standings(df)

        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
        print(f"\nFichier sauvegardé : {OUTPUT_PATH}")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
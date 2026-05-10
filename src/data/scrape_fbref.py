from io import StringIO
from email import policy
from email.parser import BytesParser
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment


PROJECT_ROOT = Path(__file__).resolve().parents[2]
URL = "https://fbref.com/en/squads/53a2f082/2025-2026/all_comps/Real-Madrid-Stats-All-Competitions"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "real_madrid_fbref_all_tables.xlsx"
LOCAL_HTML_FILE = PROJECT_ROOT / "data" / "raw" / "fbref_page.html"
LOCAL_MHTML_FILE = PROJECT_ROOT / "data" / "raw" / "Real Madrid Stats, All Competitions _ FBref.com.mhtml"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
}


def read_mhtml(path):
    with open(path, "rb") as file:
        message = BytesParser(policy=policy.default).parse(file)

    for part in message.walk():
        if part.get_content_type() == "text/html":
            payload = part.get_payload(decode=True)
            charset = part.get_content_charset() or "utf-8"
            return payload.decode(charset, errors="replace")

    raise SystemExit(f"Aucune section HTML trouvee dans {path}.")


def flatten_columns(df):
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    df = df.copy()
    flattened_columns = []
    for column in df.columns:
        labels = [str(label).strip() for label in column if str(label) != "nan"]
        flattened_columns.append(" - ".join(labels))
    df.columns = flattened_columns
    return df


try:
    with open(LOCAL_HTML_FILE, encoding="utf-8") as file:
        html = file.read()
    print(f"Lecture depuis le fichier local : {LOCAL_HTML_FILE}")
except FileNotFoundError:
    try:
        html = read_mhtml(LOCAL_MHTML_FILE)
        print(f"Lecture depuis le fichier MHTML : {LOCAL_MHTML_FILE}")
    except FileNotFoundError:
        response = requests.get(URL, headers=HEADERS, timeout=30)
        print(f"Statut HTTP : {response.status_code}")

        if response.status_code == 403:
            raise SystemExit(
                "FBref refuse la requete automatique (403 Forbidden).\n"
                f"Ouvre l'URL dans ton navigateur, sauvegarde la page sous {LOCAL_HTML_FILE}, "
                f"ou sous {LOCAL_MHTML_FILE}, puis relance ce script."
            )

        response.raise_for_status()
        html = response.text

soup = BeautifulSoup(html, "html.parser")
tables = []

# Tables visibles
for table in soup.find_all("table"):
    df = pd.read_html(StringIO(str(table)))[0]
    tables.append(df)

# FBref cache beaucoup de tableaux dans des commentaires HTML.
comments = soup.find_all(string=lambda text: isinstance(text, Comment))
for comment in comments:
    if "<table" in comment:
        comment_soup = BeautifulSoup(comment, "html.parser")
        for table in comment_soup.find_all("table"):
            df = pd.read_html(StringIO(str(table)))[0]
            tables.append(df)

print(f"Nombre de tableaux trouves : {len(tables)}")

if not tables:
    raise SystemExit("Aucun tableau trouve dans la page HTML.")

with pd.ExcelWriter(OUTPUT_FILE) as writer:
    for i, df in enumerate(tables, start=1):
        df = flatten_columns(df)
        df.to_excel(writer, sheet_name=f"table_{i}", index=False)

print(f"Extraction terminee : {OUTPUT_FILE}")

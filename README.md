# Extraction des donnees FBref - Real Madrid

Ce projet contient un script Python permettant d'extraire les tableaux statistiques du Real Madrid depuis FBref et de les exporter dans un fichier Excel.

## Source des donnees

Les donnees proviennent de la page FBref suivante :

https://fbref.com/en/squads/53a2f082/2025-2026/all_comps/Real-Madrid-Stats-All-Competitions

Cette page regroupe les statistiques du Real Madrid pour la saison 2025-2026, toutes competitions confondues.

## Travail realise

Le script `Scap_Data.py` realise les etapes suivantes :

1. Lecture de la page FBref sauvegardee localement au format MHTML.
2. Analyse du contenu HTML avec `BeautifulSoup`.
3. Extraction des tableaux visibles dans la page.
4. Extraction des tableaux caches dans les commentaires HTML, car FBref stocke souvent ses tableaux de cette maniere.
5. Conversion des tableaux en DataFrames avec `pandas`.
6. Nettoyage des colonnes complexes de type MultiIndex pour permettre l'export Excel.
7. Export de tous les tableaux dans un fichier Excel, avec une feuille par tableau.

## Fichiers importants

- `Scap_Data.py` : script principal d'extraction.
- `Real Madrid Stats, All Competitions _ FBref.com.mhtml` : page FBref sauvegardee depuis le navigateur.
- `real_madrid_fbref_all_tables.xlsx` : fichier Excel genere contenant les tableaux extraits.

## Pourquoi utiliser un fichier MHTML ?

FBref bloque les requetes automatiques directes avec une erreur `403 Forbidden`. Pour contourner ce probleme proprement, la page a ete ouverte dans un navigateur puis sauvegardee localement au format MHTML.

Le script lit donc le fichier local au lieu de scraper directement le site a chaque execution.

## Environnement utilise

Le projet a ete execute sous WSL avec un environnement virtuel Python.

Creation et activation de l'environnement :

```bash
mkdir -p ~/.venvs
python3 -m venv ~/.venvs/projet-ml
source ~/.venvs/projet-ml/bin/activate
```

Installation des dependances :

```bash
python -m pip install pandas requests beautifulsoup4 lxml openpyxl
```

## Execution

Depuis le dossier du projet :

```bash
python Scap_Data.py
```

Si l'extraction fonctionne, le script affiche le nombre de tableaux trouves puis genere le fichier :

```text
real_madrid_fbref_all_tables.xlsx
```

Dans l'execution realisee, le script a trouve 39 tableaux.

## Bibliotheques utilisees

- `requests` : recuperation eventuelle de la page web.
- `BeautifulSoup` : analyse du HTML.
- `pandas` : lecture des tableaux HTML et manipulation des donnees.
- `openpyxl` : export des donnees au format Excel.
- `lxml` : moteur de parsing HTML utilise par pandas.

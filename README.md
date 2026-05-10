# Projet ML - Real Madrid FBref

Projet d'analyse statistique et d'apprentissage automatique sur les statistiques du Real Madrid extraites depuis FBref.

## Source des donnees

Les donnees proviennent de la page FBref suivante :

https://fbref.com/en/squads/53a2f082/2025-2026/all_comps/Real-Madrid-Stats-All-Competitions

FBref bloque souvent les requetes automatiques directes. La page a donc ete sauvegardee localement au format MHTML dans `data/raw/`, puis transformee en fichier Excel exploitable dans `data/processed/`.

## Structure du projet

```text
.
├── config/
├── data/
│   ├── external/
│   ├── processed/
│   │   └── real_madrid_fbref_all_tables.xlsx
│   └── raw/
│       └── Real Madrid Stats, All Competitions _ FBref.com.mhtml
├── docs/
│   └── Projet d'apprentissage automatique vf.pdf
├── models/
├── notebooks/
│   ├── Projet_ML_Real_Madrid.ipynb
│   └── Projet_ML_Real_Madrid.py
├── reports/
│   └── figures/
├── src/
│   ├── data/
│   │   └── scrape_fbref.py
│   ├── features/
│   ├── models/
│   └── visualization/
├── tests/
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Extraction des donnees

Depuis la racine du projet :

```bash
python src/data/scrape_fbref.py
```

Le script lit prioritairement :

- `data/raw/fbref_page.html`
- `data/raw/Real Madrid Stats, All Competitions _ FBref.com.mhtml`

Puis il genere :

```text
data/processed/real_madrid_fbref_all_tables.xlsx
```

## Notebook d'analyse

Le livrable principal est :

```text
notebooks/Projet_ML_Real_Madrid.ipynb
```

Dans VS Code/Jupyter, selectionner le kernel :

```text
Python (.venv-win Real Madrid ML)
```

Si ce kernel n'apparait pas, l'enregistrer avec :

```bash
.\.venv-win\Scripts\python.exe -m ipykernel install --user --name real-madrid-ml-venv --display-name "Python (.venv-win Real Madrid ML)"
```

Il contient :

- comprehension et nettoyage des donnees ;
- analyse exploratoire avancee ;
- modelisation statistique de reference ;
- regressions lineaire et logistique from scratch ;
- selection de variables, Ridge et Lasso ;
- Random Forest, Gradient Boosting, SVM, k-NN et MLP ;
- evaluation experimentale, robustesse et interpretation critique.

La version script synchronisee est :

```text
notebooks/Projet_ML_Real_Madrid.py
```

Pour regenerer le notebook depuis le script :

```bash
python -m jupytext --to ipynb notebooks/Projet_ML_Real_Madrid.py
```

## Preparation MLflow

Les futurs runs MLflow pourront etre stockes dans `mlruns/`, ignore par Git. Les modeles exportes pourront etre places dans `models/`, egalement ignore pour les formats lourds (`.pkl`, `.joblib`, `.onnx`, etc.).

## Bonnes pratiques

- Garder les donnees brutes dans `data/raw/` et ne jamais les modifier directement.
- Ecrire les donnees nettoyees dans `data/processed/`.
- Transformer progressivement le notebook en modules dans `src/features/` et `src/models/`.
- Ajouter des tests dans `tests/` pour verifier le chargement des donnees et le preprocessing.
- Ne pas versionner `.venv/`, `mlruns/`, les fichiers temporaires Office et les artefacts lourds.

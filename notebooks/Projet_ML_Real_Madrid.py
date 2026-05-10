# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python (.venv-win Real Madrid ML)
#     language: python
#     name: real-madrid-ml-venv
# ---

# %% [markdown]
# # Projet d'apprentissage automatique avancé
# ## Analyse statistique et prédiction des performances du Real Madrid avec les données FBref
#
# Ce notebook est un rapport scientifique exécutable. Il s'appuie sur le fichier Excel local
# `real_madrid_fbref_all_tables.xlsx`, extrait depuis FBref.
#
# **Problème principal retenu** : prédire si le Real Madrid gagne un match (`Win = 1`) à partir
# de variables de contexte et de match issues de la feuille `Scores & Fixtures`.
#
# **Problème secondaire de régression** : prédire la différence de buts (`Goal_Diff = GF - GA`)
# afin de vérifier les hypothèses d'un modèle linéaire et comparer Ridge/Lasso.
#
# La consigne recommande au moins 1000 observations. Le fichier Excel disponible contient beaucoup
# moins de lignes exploitables ; cette limite est assumée et discutée explicitement.

# %% [markdown]
# ## 0. Préparation de l'environnement

# %%
from pathlib import Path
import warnings
import os
import importlib.util
import subprocess
import sys

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
REQUIREMENTS_PATH = PROJECT_ROOT / "requirements.txt"
required_modules = [
    "numpy",
    "pandas",
    "sklearn",
    "statsmodels",
    "scipy",
    "matplotlib",
    "seaborn",
    "openpyxl",
]
missing_modules = [module for module in required_modules if importlib.util.find_spec(module) is None]

if missing_modules:
    print("Dépendances manquantes détectées :", ", ".join(missing_modules))
    print(f"Installation depuis {REQUIREMENTS_PATH} avec le Python du kernel : {sys.executable}")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_PATH)])
    except subprocess.CalledProcessError:
        subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_PATH)])
    print("Installation terminée. Si l'import échoue encore, redémarre le kernel puis relance le notebook.")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import display, Markdown

from scipy import stats
from scipy.special import expit

import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "real_madrid_fbref_all_tables.xlsx"
assert DATA_PATH.exists(), f"Fichier introuvable : {DATA_PATH.resolve()}"

# %% [markdown]
# ## 1. Collecte et compréhension des données
#
# Les données viennent de FBref et ont été sauvegardées localement dans un fichier Excel. On inspecte
# toutes les feuilles avant de choisir l'unité statistique principale.

# %%
excel = pd.ExcelFile(DATA_PATH)
summary_rows = []
for sheet in excel.sheet_names:
    tmp = pd.read_excel(DATA_PATH, sheet_name=sheet)
    summary_rows.append(
        {
            "Feuille": sheet,
            "Lignes": tmp.shape[0],
            "Colonnes": tmp.shape[1],
            "Colonnes principales": ", ".join(map(str, tmp.columns[:6])),
        }
    )

sheets_summary = pd.DataFrame(summary_rows)
display(sheets_summary)

# %%
def clean_fbref_columns(df):
    df = df.copy()
    df.columns = [str(c).replace("\t", "").strip() for c in df.columns]
    rename_map = {}
    for col in df.columns:
        if str(col).startswith("Unnamed") and " - " in str(col):
            short_name = str(col).split(" - ")[-1].strip()
            if short_name in {"Player", "Nation", "Pos", "Age", "Matches"}:
                rename_map[col] = short_name
    return df.rename(columns=rename_map)


def read_sheet_with_columns(required_columns, label):
    candidates = []
    for sheet in excel.sheet_names:
        df = clean_fbref_columns(pd.read_excel(DATA_PATH, sheet_name=sheet))
        if set(required_columns).issubset(df.columns):
            candidates.append((sheet, df))
    if not candidates:
        raise ValueError(f"Aucune feuille compatible trouvee pour {label}. Colonnes attendues : {required_columns}")
    sheet, df = max(candidates, key=lambda item: item[1].shape[0])
    print(f"Feuille detectee pour {label} : {sheet} ({df.shape[0]} lignes, {df.shape[1]} colonnes)")
    return df


matches_raw = read_sheet_with_columns(
    ["Date", "Result", "GF", "GA", "Opponent", "Poss", "Attendance"],
    "les matchs",
)
players_raw = read_sheet_with_columns(
    ["Player", "Nation", "Pos", "Age", "Playing Time - Min", "Performance - G+A", "Per 90 Minutes - G+A"],
    "les statistiques joueurs",
)

print("Aperçu de la feuille matchs :")
display(matches_raw.head())
print("Aperçu de la feuille joueurs :")
display(players_raw.head())

# %% [markdown]
# ### Choix métier
#
# Le Real Madrid est un club à forte exigence de résultat. Un staff analyste peut vouloir comprendre
# quels facteurs contextuels sont associés aux victoires : domicile/extérieur, compétition, jour,
# formation, possession, arbitrage, affluence, capitaine, etc.
#
# **Variable cible principale**
#
# - `Win` : variable binaire égale à 1 si le résultat est `W`, 0 sinon (`D` ou `L`).
#
# **Variable cible secondaire**
#
# - `Goal_Diff = GF - GA` : différence de buts, utilisée pour la régression.
#
# **Variables explicatives retenues**
#
# - Numériques : `Poss`, `Attendance`, `Month`, `Round_Number`, `Match_Index`, `Is_Weekend`.
# - Catégorielles : `Comp`, `Venue`, `Day`, `Captain`, `Formation`, `Opp Formation`, `Referee`.
#
# Ces variables incluent plus de cinq prédicteurs et plusieurs variables non numériques.

# %% [markdown]
# ## 2. Nettoyage et construction des variables
#
# FBref répète parfois la ligne d'en-tête au milieu d'un tableau. On supprime ces lignes, on convertit
# les types, puis on crée les cibles.

# %%
def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).replace("\t", "").strip() for c in df.columns]
    return df


def parse_fbref_age(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if "-" in text:
        years, days = text.split("-", 1)
        try:
            return float(years) + float(days) / 365.25
        except ValueError:
            return np.nan
    return pd.to_numeric(text, errors="coerce")


matches = normalize_columns(matches_raw)
players = normalize_columns(players_raw)

matches = matches[matches["Date"].astype(str).str.strip() != "Date"].copy()
players = players[players["Player"].astype(str).str.strip() != "Player"].copy()

matches["Date"] = pd.to_datetime(matches["Date"], errors="coerce")
for col in ["GF", "GA", "Poss", "Attendance"]:
    matches[col] = pd.to_numeric(matches[col], errors="coerce")

completed_matches = matches[matches["Result"].isin(["W", "D", "L"])].copy()
completed_matches["Goal_Diff"] = completed_matches["GF"] - completed_matches["GA"]
completed_matches["Win"] = (completed_matches["Result"] == "W").astype(int)
completed_matches["Month"] = completed_matches["Date"].dt.month
completed_matches["Round_Number"] = pd.to_numeric(
    completed_matches["Round"].astype(str).str.extract(r"(\d+)")[0],
    errors="coerce",
)
completed_matches["Match_Index"] = np.arange(1, len(completed_matches) + 1)
completed_matches["Is_Weekend"] = completed_matches["Day"].isin(["Sat", "Sun"]).astype(int)

for col in [
    "Match played",
    "Playing Time - Starts",
    "Playing Time - Min",
    "Playing Time - 90s",
    "Performance - Gls",
    "Performance - Ast",
    "Performance - G+A",
    "Per 90 Minutes - G+A",
]:
    if col in players.columns:
        players[col] = pd.to_numeric(players[col], errors="coerce")
players["Age_Years"] = players["Age"].apply(parse_fbref_age)

zero_when_no_minutes = [
    "Playing Time - Min",
    "Playing Time - 90s",
    "Performance - Gls",
    "Performance - Ast",
    "Performance - G+A",
    "Per 90 Minutes - G+A",
]
for col in zero_when_no_minutes:
    if col in players.columns:
        players[col] = players[col].fillna(0)

print(f"Matchs terminés exploitables : {len(completed_matches)}")
print(f"Joueurs dans la feuille Standard Stats : {len(players)}")
display(completed_matches.head())

# %%
missing_report = completed_matches.isna().mean().sort_values(ascending=False).to_frame(
    "Taux de valeurs manquantes"
)
display(missing_report.head(12))

target_balance = (
    completed_matches["Win"]
    .value_counts()
    .rename(index={0: "Non-victoire", 1: "Victoire"})
    .to_frame("Nombre")
)
target_balance["Pourcentage"] = 100 * target_balance["Nombre"] / target_balance["Nombre"].sum()
display(target_balance)

if len(completed_matches) < 1000:
    display(
        Markdown(
            f"**Limite importante :** le fichier contient {len(completed_matches)} matchs terminés "
            "exploitables, donc très loin des 1000 observations recommandées. Les modèles ci-dessous "
            "servent surtout à démontrer une démarche rigoureuse ; les résultats ne doivent pas être "
            "interprétés comme une vérité opérationnelle stable."
        )
    )

# %% [markdown]
# ## 3. Analyse exploratoire avancée

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.countplot(data=completed_matches, x="Result", order=["W", "D", "L"], ax=axes[0], palette="Set2")
axes[0].set_title("Distribution des résultats")
axes[0].set_xlabel("Résultat")
axes[0].set_ylabel("Nombre de matchs")

sns.histplot(data=completed_matches, x="Goal_Diff", bins=9, kde=True, ax=axes[1], color="#4C78A8")
axes[1].set_title("Distribution de la différence de buts")
axes[1].set_xlabel("GF - GA")

sns.boxplot(data=completed_matches, x="Win", y="Poss", ax=axes[2], palette="Set3")
axes[2].set_title("Possession selon victoire/non-victoire")
axes[2].set_xlabel("Win")
axes[2].set_ylabel("Possession (%)")
plt.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 4))

venue_rate = completed_matches.groupby("Venue")["Win"].mean().sort_values(ascending=False)
sns.barplot(x=venue_rate.index, y=venue_rate.values, ax=axes[0], palette="Blues")
axes[0].set_title("Taux de victoire par lieu")
axes[0].set_ylabel("Taux de victoire")
axes[0].set_xlabel("Lieu")

comp_rate = completed_matches.groupby("Comp")["Win"].mean().sort_values(ascending=False)
sns.barplot(x=comp_rate.values, y=comp_rate.index, ax=axes[1], palette="Greens")
axes[1].set_title("Taux de victoire par compétition")
axes[1].set_xlabel("Taux de victoire")
axes[1].set_ylabel("Compétition")

sns.scatterplot(data=completed_matches, x="Poss", y="Goal_Diff", hue="Result", s=80, ax=axes[2])
axes[2].set_title("Possession vs différence de buts")
axes[2].set_xlabel("Possession (%)")
axes[2].set_ylabel("Différence de buts")
plt.tight_layout()
plt.show()

# %%
numeric_eda_cols = [
    "GF",
    "GA",
    "Poss",
    "Attendance",
    "Goal_Diff",
    "Month",
    "Round_Number",
    "Match_Index",
    "Is_Weekend",
]
corr_data = completed_matches[numeric_eda_cols].copy()

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
sns.heatmap(corr_data.corr(method="pearson"), annot=True, fmt=".2f", cmap="vlag", center=0, ax=axes[0])
axes[0].set_title("Corrélation linéaire de Pearson")
sns.heatmap(corr_data.corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", center=0, ax=axes[1])
axes[1].set_title("Corrélation monotone de Spearman")
plt.tight_layout()
plt.show()

# %%
player_focus = players[
    ["Player", "Pos", "Nation", "Age_Years", "Playing Time - Min", "Performance - G+A", "Per 90 Minutes - G+A"]
].copy()
player_focus = player_focus.sort_values("Playing Time - Min", ascending=False)
display(player_focus.head(12))

fig, axes = plt.subplots(1, 2, figsize=(15, 4))
sns.scatterplot(
    data=player_focus,
    x="Playing Time - Min",
    y="Performance - G+A",
    hue="Pos",
    s=80,
    ax=axes[0],
)
axes[0].set_title("Minutes jouées vs buts + passes")
axes[0].set_xlabel("Minutes")
axes[0].set_ylabel("G + A")

sns.boxplot(data=player_focus, x="Pos", y="Playing Time - Min", ax=axes[1], palette="Set2")
axes[1].set_title("Distribution des minutes par poste")
axes[1].set_xlabel("Poste")
axes[1].set_ylabel("Minutes")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Préparation des matrices de modélisation
#
# Les colonnes `GF`, `GA`, `Result` et `Goal_Diff` ne sont pas utilisées comme variables explicatives
# de la classification afin d'éviter une fuite directe de la cible. La variable `Poss` est une
# statistique observée pendant/après le match : elle sert ici à l'explication, mais ne serait pas
# disponible dans un modèle pré-match strict.

# %%
numeric_features = ["Poss", "Attendance", "Month", "Round_Number", "Match_Index", "Is_Weekend"]
categorical_features = ["Comp", "Venue", "Day", "Captain", "Formation", "Opp Formation", "Referee"]
feature_cols = numeric_features + categorical_features

model_df = completed_matches[feature_cols + ["Win", "Goal_Diff", "Result"]].copy()
X = model_df[feature_cols]
y_clf = model_df["Win"].astype(int)
y_reg = model_df["Goal_Diff"].astype(float)

train_idx, test_idx = train_test_split(
    model_df.index,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y_clf,
)
X_train, X_test = X.loc[train_idx], X.loc[test_idx]
y_train_clf, y_test_clf = y_clf.loc[train_idx], y_clf.loc[test_idx]
y_train_reg, y_test_reg = y_reg.loc[train_idx], y_reg.loc[test_idx]

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=False)),
    ]
)
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    verbose_feature_names_out=False,
)
preprocessor.set_output(transform="pandas")

n_splits_clf = max(2, min(4, int(y_train_clf.value_counts().min())))
cv_clf = StratifiedKFold(n_splits=n_splits_clf, shuffle=True, random_state=RANDOM_STATE)
cv_reg = KFold(n_splits=min(4, len(X_train)), shuffle=True, random_state=RANDOM_STATE)

print("Taille train/test classification :", X_train.shape, X_test.shape)
display(y_train_clf.value_counts().rename(index={0: "Non-victoire", 1: "Victoire"}).to_frame("Train"))

# %%
X_eda = preprocessor.fit_transform(X)
pca = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca.fit_transform(X_eda)
pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"], index=X.index)
pca_df["Win"] = y_clf.map({0: "Non-victoire", 1: "Victoire"})
pca_df["Result"] = completed_matches.loc[X.index, "Result"]

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Result", style="Win", s=90, ax=ax)
ax.set_title(f"PCA des matchs - variance expliquée : {pca.explained_variance_ratio_.sum():.1%}")
plt.tight_layout()
plt.show()

mi_clf = mutual_info_classif(X_eda, y_clf, discrete_features="auto", random_state=RANDOM_STATE)
mi_reg = mutual_info_regression(X_eda, y_reg, random_state=RANDOM_STATE)
mi_df = pd.DataFrame(
    {
        "Feature": X_eda.columns,
        "MI_classification_Win": mi_clf,
        "MI_regression_Goal_Diff": mi_reg,
    }
).sort_values("MI_classification_Win", ascending=False)
display(mi_df.head(12))

# %%
iso = IsolationForest(contamination=0.08, random_state=RANDOM_STATE)
outlier_flag = iso.fit_predict(X_eda)
outliers = completed_matches.loc[X.index].copy()
outliers["Outlier"] = outlier_flag == -1
outliers["Anomaly_Score"] = iso.decision_function(X_eda)
display(
    outliers[outliers["Outlier"]][
        ["Date", "Comp", "Venue", "Opponent", "Result", "GF", "GA", "Poss", "Attendance", "Anomaly_Score"]
    ]
)

# %% [markdown]
# ## 4. Modélisation statistique de référence
#
# On utilise une régression linéaire OLS avec `statsmodels` pour expliquer `Goal_Diff`, puis une
# régression logistique native avec `scikit-learn` pour prédire `Win`.

# %%
def compact_design_matrix(data):
    compact_numeric = ["Poss", "Attendance", "Month", "Round_Number", "Match_Index", "Is_Weekend"]
    compact_categorical = ["Comp", "Venue", "Formation"]
    compact = data[compact_numeric + compact_categorical].copy()
    for col in compact_numeric:
        compact[col] = pd.to_numeric(compact[col], errors="coerce")
        compact[col] = compact[col].fillna(compact[col].median())
    compact = pd.get_dummies(compact, columns=compact_categorical, drop_first=True, dtype=float)
    compact = compact.fillna(compact.median(numeric_only=True))
    return compact.astype(float)


X_stats = compact_design_matrix(model_df)
X_stats_const = sm.add_constant(X_stats, has_constant="add")
ols_model = sm.OLS(y_reg.loc[X_stats.index], X_stats_const).fit()
print(ols_model.summary())

# %%
ols_pred = ols_model.predict(X_stats_const)
residuals = ols_model.resid

bp_stat, bp_pvalue, _, _ = het_breuschpagan(residuals, ols_model.model.exog)
shapiro_stat, shapiro_pvalue = stats.shapiro(residuals)
dw_stat = durbin_watson(residuals)

assumption_tests = pd.DataFrame(
    {
        "Test": ["Breusch-Pagan", "Shapiro-Wilk", "Durbin-Watson"],
        "Hypothèse évaluée": ["Homoscedasticité", "Normalité des résidus", "Indépendance/autocorrélation"],
        "Statistique": [bp_stat, shapiro_stat, dw_stat],
        "p-value": [bp_pvalue, shapiro_pvalue, np.nan],
    }
)
display(assumption_tests)

vif_rows = []
for i, col in enumerate(X_stats_const.columns):
    if col == "const":
        continue
    try:
        vif_rows.append({"Variable": col, "VIF": variance_inflation_factor(X_stats_const.values, i)})
    except Exception:
        vif_rows.append({"Variable": col, "VIF": np.nan})
vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
display(vif_df.head(12))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.scatterplot(x=ols_pred, y=residuals, ax=axes[0])
axes[0].axhline(0, color="black", linewidth=1)
axes[0].set_title("Résidus vs valeurs ajustées")
axes[0].set_xlabel("Valeurs ajustées")
axes[0].set_ylabel("Résidus")

sm.qqplot(residuals, line="45", fit=True, ax=axes[1])
axes[1].set_title("QQ-plot des résidus")
plt.tight_layout()
plt.show()

# %%
def classifier_metrics(name, y_true, y_pred, y_score):
    return {
        "Modèle": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_score),
        "Average_Precision": average_precision_score(y_true, y_score),
    }


def score_from_estimator(estimator, x_values):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x_values)[:, 1]
    if hasattr(estimator, "decision_function"):
        raw = estimator.decision_function(x_values)
        return (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
    return estimator.predict(x_values)


logit_ref = Pipeline(
    steps=[
        ("preprocess", clone(preprocessor)),
        (
            "model",
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                solver="liblinear",
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

logit_cv = cross_validate(
    logit_ref,
    X_train,
    y_train_clf,
    cv=cv_clf,
    scoring=["accuracy", "f1", "roc_auc"],
    return_train_score=True,
)
logit_ref.fit(X_train, y_train_clf)
logit_pred = logit_ref.predict(X_test)
logit_score = score_from_estimator(logit_ref, X_test)

logit_results = pd.DataFrame([classifier_metrics("Régression logistique native", y_test_clf, logit_pred, logit_score)])
display(logit_results)
print("Scores CV F1 :", np.round(logit_cv["test_f1"], 3), "| moyenne =", round(logit_cv["test_f1"].mean(), 3))
print("\nRapport de classification test :")
print(classification_report(y_test_clf, logit_pred, target_names=["Non-victoire", "Victoire"], zero_division=0))

cm = confusion_matrix(y_test_clf, logit_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Non-victoire", "Victoire"], yticklabels=["Non-victoire", "Victoire"])
plt.title("Matrice de confusion - régression logistique")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.show()

# %%
feature_names = logit_ref.named_steps["preprocess"].get_feature_names_out()
coef = logit_ref.named_steps["model"].coef_[0]
coef_df = pd.DataFrame({"Feature": feature_names, "Coefficient_logit": coef})
coef_df["Odds_Ratio"] = np.exp(coef_df["Coefficient_logit"])
coef_df["Abs"] = coef_df["Coefficient_logit"].abs()
coef_df = coef_df.sort_values("Abs", ascending=False)
display(coef_df.head(15)[["Feature", "Coefficient_logit", "Odds_Ratio"]])

# %% [markdown]
# ### Lecture des hypothèses
#
# - **Linéarité** : inspectée via les résidus OLS.
# - **Indépendance** : approximée par Durbin-Watson ; les matchs sont ordonnés dans le temps, donc
#   l'indépendance parfaite est peu réaliste.
# - **Homoscedasticité** : testée par Breusch-Pagan.
# - **Normalité** : testée par Shapiro-Wilk et QQ-plot.
# - **Colinéarité** : résumée par les VIF.
#
# Pour la régression logistique, les coefficients sont interprétés en log-odds et odds ratios. Comme
# l'échantillon est petit, ils doivent être lus avec prudence.

# %% [markdown]
# ## 5. Implémentation from scratch
#
# Cette section implémente sans modèle prêt à l'emploi :
#
# - Régression linéaire par moindres carrés et descente de gradient.
# - Régression logistique par maximum de vraisemblance et descente de gradient.

# %%
scratch_preprocessor = clone(preprocessor)
X_train_scratch = scratch_preprocessor.fit_transform(X_train).to_numpy(dtype=float)
X_test_scratch = scratch_preprocessor.transform(X_test).to_numpy(dtype=float)


class LinearRegressionScratch:
    def __init__(self, fit_intercept=True, learning_rate=0.03, n_iter=5000, l2=0.0):
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.l2 = l2
        self.loss_history_ = []
        self.coef_ = None

    def _augment(self, x_values):
        x_values = np.asarray(x_values, dtype=float)
        if not self.fit_intercept:
            return x_values
        return np.c_[np.ones(x_values.shape[0]), x_values]

    def fit_closed_form(self, x_values, y_values):
        x_aug = self._augment(x_values)
        y_values = np.asarray(y_values, dtype=float)
        penalty = self.l2 * np.eye(x_aug.shape[1])
        if self.fit_intercept:
            penalty[0, 0] = 0.0
        self.coef_ = np.linalg.pinv(x_aug.T @ x_aug + penalty) @ x_aug.T @ y_values
        return self

    def fit_gradient_descent(self, x_values, y_values):
        x_aug = self._augment(x_values)
        y_values = np.asarray(y_values, dtype=float)
        n_obs, n_features = x_aug.shape
        beta = np.zeros(n_features)
        self.loss_history_ = []
        for _ in range(self.n_iter):
            residual = x_aug @ beta - y_values
            grad = (x_aug.T @ residual) / n_obs
            if self.l2 > 0:
                reg = self.l2 * beta / n_obs
                if self.fit_intercept:
                    reg[0] = 0.0
                grad += reg
            beta -= self.learning_rate * grad
            self.loss_history_.append(float(np.mean(residual**2)))
        self.coef_ = beta
        return self

    def predict(self, x_values):
        return self._augment(x_values) @ self.coef_


class LogisticRegressionScratch:
    def __init__(self, fit_intercept=True, learning_rate=0.05, n_iter=6000, l2=0.2, tol=1e-8):
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.l2 = l2
        self.tol = tol
        self.loss_history_ = []
        self.coef_ = None

    def _augment(self, x_values):
        x_values = np.asarray(x_values, dtype=float)
        if not self.fit_intercept:
            return x_values
        return np.c_[np.ones(x_values.shape[0]), x_values]

    def fit(self, x_values, y_values):
        x_aug = self._augment(x_values)
        y_values = np.asarray(y_values, dtype=float)
        n_obs, n_features = x_aug.shape
        beta = np.zeros(n_features)
        self.loss_history_ = []
        last_loss = np.inf
        for _ in range(self.n_iter):
            logits = np.clip(x_aug @ beta, -35, 35)
            proba = expit(logits)
            eps = 1e-12
            loss = -np.mean(y_values * np.log(proba + eps) + (1 - y_values) * np.log(1 - proba + eps))
            if self.l2 > 0:
                loss += self.l2 * np.sum(beta[1:] ** 2) / (2 * n_obs)
            self.loss_history_.append(float(loss))

            grad = (x_aug.T @ (proba - y_values)) / n_obs
            if self.l2 > 0:
                reg = self.l2 * beta / n_obs
                if self.fit_intercept:
                    reg[0] = 0.0
                grad += reg
            beta -= self.learning_rate * grad
            if abs(last_loss - loss) < self.tol:
                break
            last_loss = loss
        self.coef_ = beta
        return self

    def predict_proba(self, x_values):
        logits = np.clip(self._augment(x_values) @ self.coef_, -35, 35)
        return expit(logits)

    def predict(self, x_values, threshold=0.5):
        return (self.predict_proba(x_values) >= threshold).astype(int)

# %%
lin_closed = LinearRegressionScratch(l2=1e-6).fit_closed_form(X_train_scratch, y_train_reg)
lin_gd = LinearRegressionScratch(learning_rate=0.03, n_iter=5000, l2=1e-3).fit_gradient_descent(
    X_train_scratch, y_train_reg
)

pred_closed = lin_closed.predict(X_test_scratch)
pred_gd = lin_gd.predict(X_test_scratch)

scratch_reg_results = pd.DataFrame(
    [
        {
            "Modèle": "OLS scratch - pseudo-inverse",
            "RMSE": np.sqrt(mean_squared_error(y_test_reg, pred_closed)),
            "MAE": mean_absolute_error(y_test_reg, pred_closed),
            "R2": r2_score(y_test_reg, pred_closed),
        },
        {
            "Modèle": "OLS scratch - descente de gradient",
            "RMSE": np.sqrt(mean_squared_error(y_test_reg, pred_gd)),
            "MAE": mean_absolute_error(y_test_reg, pred_gd),
            "R2": r2_score(y_test_reg, pred_gd),
        },
    ]
)
display(scratch_reg_results)

plt.figure(figsize=(8, 4))
plt.plot(lin_gd.loss_history_)
plt.title("Convergence OLS scratch - MSE train")
plt.xlabel("Itération")
plt.ylabel("MSE")
plt.tight_layout()
plt.show()

# %%
log_scratch = LogisticRegressionScratch(learning_rate=0.05, n_iter=6000, l2=0.2).fit(
    X_train_scratch, y_train_clf
)
log_scratch_score = log_scratch.predict_proba(X_test_scratch)
log_scratch_pred = log_scratch.predict(X_test_scratch)

scratch_clf_results = pd.DataFrame(
    [classifier_metrics("Logistique scratch - gradient", y_test_clf, log_scratch_pred, log_scratch_score)]
)
display(scratch_clf_results)

plt.figure(figsize=(8, 4))
plt.plot(log_scratch.loss_history_)
plt.title("Convergence logistique scratch - log-loss train")
plt.xlabel("Itération")
plt.ylabel("Log-loss")
plt.tight_layout()
plt.show()

# %%
lr_rows = []
for lr in [0.005, 0.01, 0.03, 0.05, 0.10, 0.20]:
    model = LogisticRegressionScratch(learning_rate=lr, n_iter=3000, l2=0.2).fit(
        X_train_scratch, y_train_clf
    )
    scores = model.predict_proba(X_test_scratch)
    preds = (scores >= 0.5).astype(int)
    lr_rows.append(
        {
            "Learning_rate": lr,
            "Itérations": len(model.loss_history_),
            "Loss_finale": model.loss_history_[-1],
            "F1_test": f1_score(y_test_clf, preds, zero_division=0),
            "ROC_AUC_test": roc_auc_score(y_test_clf, scores),
        }
    )
display(pd.DataFrame(lr_rows))

# %% [markdown]
# ### Complexité et stabilité numérique
#
# - OLS par équations normales : coût typique `O(p^3 + np^2)` à cause de l'inversion/pseudo-inversion.
# - OLS par descente de gradient : coût `O(Tnp)`, avec `T` itérations.
# - Logistique par descente de gradient : coût `O(Tnp)`.
# - La standardisation et le clipping de la sigmoid améliorent la stabilité numérique.

# %% [markdown]
# ## 6. Sélection de modèle et régularisation
#
# On applique forward selection, backward elimination, stepwise selection, puis Ridge et Lasso.

# %%
def information_criteria(x_frame, y_values, cols):
    y_values = np.asarray(y_values, dtype=float)
    n_obs = len(y_values)
    if len(cols) == 0:
        x_mat = np.ones((n_obs, 1))
    else:
        x_mat = np.c_[np.ones(n_obs), x_frame[cols].to_numpy(dtype=float)]
    beta = np.linalg.pinv(x_mat) @ y_values
    resid = y_values - x_mat @ beta
    rss = max(float(np.sum(resid**2)), 1e-12)
    k = x_mat.shape[1]
    aic = n_obs * np.log(rss / n_obs) + 2 * k
    bic = n_obs * np.log(rss / n_obs) + np.log(n_obs) * k
    return aic, bic, rss


def forward_selection(x_frame, y_values, criterion="aic"):
    selected = []
    remaining = list(x_frame.columns)
    current = np.inf
    history = []
    idx = 0 if criterion == "aic" else 1
    while remaining:
        scores = []
        for col in remaining:
            score = information_criteria(x_frame, y_values, selected + [col])[idx]
            scores.append((score, col))
        best_score, best_col = min(scores, key=lambda item: item[0])
        if best_score < current - 1e-8:
            selected.append(best_col)
            remaining.remove(best_col)
            current = best_score
            history.append((best_col, current))
        else:
            break
    return selected, history


def backward_elimination(x_frame, y_values, criterion="aic"):
    selected = list(x_frame.columns)
    idx = 0 if criterion == "aic" else 1
    current = information_criteria(x_frame, y_values, selected)[idx]
    history = []
    improved = True
    while improved and len(selected) > 1:
        improved = False
        candidates = []
        for col in selected:
            cols = [c for c in selected if c != col]
            score = information_criteria(x_frame, y_values, cols)[idx]
            candidates.append((score, col))
        best_score, remove_col = min(candidates, key=lambda item: item[0])
        if best_score < current - 1e-8:
            selected.remove(remove_col)
            current = best_score
            improved = True
            history.append((remove_col, current))
    return selected, history


def stepwise_selection(x_frame, y_values, criterion="aic"):
    selected, _ = forward_selection(x_frame, y_values, criterion=criterion)
    if not selected:
        return selected
    reduced, _ = backward_elimination(x_frame[selected], y_values, criterion=criterion)
    return reduced


X_sel_raw = compact_design_matrix(model_df.loc[train_idx])
sel_scaler = StandardScaler()
X_sel = pd.DataFrame(sel_scaler.fit_transform(X_sel_raw), columns=X_sel_raw.columns, index=X_sel_raw.index)

selection_rows = []
for criterion in ["aic", "bic"]:
    fwd, _ = forward_selection(X_sel, y_train_reg, criterion=criterion)
    bwd, _ = backward_elimination(X_sel, y_train_reg, criterion=criterion)
    stp = stepwise_selection(X_sel, y_train_reg, criterion=criterion)
    for method, cols in [("Forward", fwd), ("Backward", bwd), ("Stepwise", stp)]:
        aic, bic, rss = information_criteria(X_sel, y_train_reg, cols)
        selection_rows.append(
            {
                "Critère pilotant": criterion.upper(),
                "Méthode": method,
                "Nb variables": len(cols),
                "AIC": aic,
                "BIC": bic,
                "Variables": ", ".join(cols[:8]) + (" ..." if len(cols) > 8 else ""),
            }
        )

selection_df = pd.DataFrame(selection_rows).sort_values(["Critère pilotant", "BIC"])
display(selection_df)

# %%
regression_models = {
    "Régression linéaire": (LinearRegression(), {}),
    "Ridge": (Ridge(random_state=RANDOM_STATE), {"model__alpha": np.logspace(-3, 3, 13)}),
    "Lasso": (Lasso(max_iter=30000, random_state=RANDOM_STATE), {"model__alpha": np.logspace(-3, 1, 11)}),
}

reg_rows = []
reg_fitted = {}
for name, (estimator, grid) in regression_models.items():
    pipe = Pipeline(steps=[("preprocess", clone(preprocessor)), ("model", estimator)])
    if grid:
        search = GridSearchCV(pipe, grid, cv=cv_reg, scoring="neg_root_mean_squared_error")
        search.fit(X_train, y_train_reg)
        fitted = search.best_estimator_
        best_params = search.best_params_
        cv_rmse = -search.best_score_
    else:
        scores = cross_validate(pipe, X_train, y_train_reg, cv=cv_reg, scoring="neg_root_mean_squared_error")
        pipe.fit(X_train, y_train_reg)
        fitted = pipe
        best_params = {}
        cv_rmse = -scores["test_score"].mean()
    pred = fitted.predict(X_test)
    reg_rows.append(
        {
            "Modèle": name,
            "CV_RMSE": cv_rmse,
            "Test_RMSE": np.sqrt(mean_squared_error(y_test_reg, pred)),
            "Test_MAE": mean_absolute_error(y_test_reg, pred),
            "Test_R2": r2_score(y_test_reg, pred),
            "Meilleurs paramètres": best_params,
        }
    )
    reg_fitted[name] = fitted

reg_compare = pd.DataFrame(reg_rows).sort_values("CV_RMSE")
display(reg_compare)

# %% [markdown]
# ## 7. Modèles de Machine Learning avancés
#
# On compare cinq modèles de classification, ce qui dépasse le minimum demandé de trois modèles :
# Random Forest, Gradient Boosting, SVM RBF, k-NN et MLP simple.

# %%
advanced_models = {
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        {
            "model__n_estimators": [100, 250],
            "model__max_depth": [2, None],
            "model__min_samples_leaf": [1, 3],
        },
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {
            "model__n_estimators": [50, 100],
            "model__learning_rate": [0.05, 0.10],
            "model__max_depth": [1, 2],
        },
    ),
    "SVM RBF": (
        SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        {
            "model__C": [0.3, 1, 3],
            "model__gamma": ["scale", "auto"],
        },
    ),
    "k-NN": (
        KNeighborsClassifier(),
        {
            "model__n_neighbors": [3, 5, 7],
            "model__weights": ["uniform", "distance"],
        },
    ),
    "MLP simple": (
        MLPClassifier(max_iter=2500, early_stopping=True, random_state=RANDOM_STATE),
        {
            "model__hidden_layer_sizes": [(8,), (16,), (12, 6)],
            "model__alpha": [0.0001, 0.01],
        },
    ),
}

advanced_rows = []
fitted_advanced = {}
for name, (model, param_grid) in advanced_models.items():
    pipe = Pipeline(steps=[("preprocess", clone(preprocessor)), ("model", model)])
    search = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=cv_clf,
        scoring="f1",
        n_jobs=None,
        return_train_score=True,
    )
    search.fit(X_train, y_train_clf)
    best_est = search.best_estimator_
    fitted_advanced[name] = best_est
    y_pred = best_est.predict(X_test)
    y_score = score_from_estimator(best_est, X_test)
    metrics = classifier_metrics(name, y_test_clf, y_pred, y_score)
    best_idx = search.best_index_
    metrics.update(
        {
            "CV_F1": search.best_score_,
            "Train_F1_CV": search.cv_results_["mean_train_score"][best_idx],
            "Biais/Variance_gap": search.cv_results_["mean_train_score"][best_idx] - search.best_score_,
            "Meilleurs paramètres": search.best_params_,
        }
    )
    advanced_rows.append(metrics)

advanced_results = pd.DataFrame(advanced_rows).sort_values(["F1", "ROC_AUC"], ascending=False)
display(advanced_results)

# %%
all_clf_results = pd.concat([logit_results, scratch_clf_results, advanced_results], ignore_index=True, sort=False)
all_clf_results = all_clf_results.sort_values(["F1", "ROC_AUC"], ascending=False)
display(all_clf_results[["Modèle", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]])

best_model_name = all_clf_results.iloc[0]["Modèle"]
if best_model_name in fitted_advanced:
    best_clf = fitted_advanced[best_model_name]
elif best_model_name == "Régression logistique native":
    best_clf = logit_ref
else:
    best_clf = None

display(
    Markdown(
        f"**Modèle classification retenu sur ce split :** `{best_model_name}`. "
        "La décision finale reste prudente à cause du faible nombre d'observations."
    )
)

# %%
plt.figure(figsize=(13, 5))

plt.subplot(1, 2, 1)
for name, estimator in {"Logistique native": logit_ref, **fitted_advanced}.items():
    scores = score_from_estimator(estimator, X_test)
    fpr, tpr, _ = roc_curve(y_test_clf, scores)
    auc = roc_auc_score(y_test_clf, scores)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Courbes ROC")
plt.legend(fontsize=8)

plt.subplot(1, 2, 2)
for name, estimator in {"Logistique native": logit_ref, **fitted_advanced}.items():
    scores = score_from_estimator(estimator, X_test)
    precision, recall, _ = precision_recall_curve(y_test_clf, scores)
    ap = average_precision_score(y_test_clf, scores)
    plt.plot(recall, precision, label=f"{name} (AP={ap:.2f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Courbes Precision-Recall")
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Robustesse expérimentale
#
# Deux stress tests sont utilisés : ajout de bruit gaussien aux variables numériques du test et
# réentraînement sur des sous-échantillons du train.

# %%
def evaluate_estimator(estimator, x_values, y_values):
    pred = estimator.predict(x_values)
    score = score_from_estimator(estimator, x_values)
    return {
        "F1": f1_score(y_values, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_values, score),
        "Accuracy": accuracy_score(y_values, pred),
    }


if best_clf is not None:
    rng = np.random.default_rng(RANDOM_STATE)
    noise_rows = []
    for level in [0.00, 0.05, 0.10, 0.20]:
        for rep in range(20):
            noisy = X_test.copy()
            for col in numeric_features:
                sigma = pd.to_numeric(X_train[col], errors="coerce").std()
                noisy[col] = pd.to_numeric(noisy[col], errors="coerce") + rng.normal(
                    0, level * sigma, size=len(noisy)
                )
            scores = evaluate_estimator(best_clf, noisy, y_test_clf)
            scores["Bruit"] = level
            noise_rows.append(scores)
    noise_df = pd.DataFrame(noise_rows).groupby("Bruit").agg(["mean", "std"])
    display(noise_df)

    subsample_rows = []
    for frac in [0.60, 0.80, 1.00]:
        for seed in range(12):
            if frac < 1:
                X_sub, _, y_sub, _ = train_test_split(
                    X_train,
                    y_train_clf,
                    train_size=frac,
                    stratify=y_train_clf,
                    random_state=1000 + seed,
                )
            else:
                X_sub, y_sub = X_train, y_train_clf
            est = clone(best_clf)
            est.fit(X_sub, y_sub)
            scores = evaluate_estimator(est, X_test, y_test_clf)
            scores["Fraction_train"] = frac
            subsample_rows.append(scores)
    subsample_df = pd.DataFrame(subsample_rows).groupby("Fraction_train").agg(["mean", "std"])
    display(subsample_df)
else:
    display(Markdown("Le meilleur modèle est le modèle scratch ; les stress tests pipeline ne sont pas appliqués automatiquement."))

# %% [markdown]
# ## 9. Interprétabilité et analyse critique

# %%
if best_clf is not None:
    perm = permutation_importance(
        best_clf,
        X_test,
        y_test_clf,
        scoring="f1",
        n_repeats=40,
        random_state=RANDOM_STATE,
    )
    perm_df = pd.DataFrame(
        {
            "Variable": X_test.columns,
            "Importance_moyenne": perm.importances_mean,
            "Importance_std": perm.importances_std,
        }
    ).sort_values("Importance_moyenne", ascending=False)
    display(perm_df)

    plt.figure(figsize=(9, 5))
    sns.barplot(data=perm_df.head(10), x="Importance_moyenne", y="Variable", palette="viridis")
    plt.title(f"Importance par permutation - {best_model_name}")
    plt.xlabel("Baisse moyenne du F1")
    plt.ylabel("Variable")
    plt.tight_layout()
    plt.show()

display(coef_df.head(12)[["Feature", "Coefficient_logit", "Odds_Ratio"]])

# %%
best_reg = reg_compare.iloc[0]
best_clf_row = all_clf_results.iloc[0]
summary_text = f"""
### Synthèse des résultats

- Meilleur modèle de régression selon CV RMSE : **{best_reg['Modèle']}** avec un RMSE CV d'environ **{best_reg['CV_RMSE']:.3f}**.
- Meilleur modèle de classification sur le test : **{best_clf_row['Modèle']}** avec F1 = **{best_clf_row['F1']:.3f}** et ROC AUC = **{best_clf_row['ROC_AUC']:.3f}**.
- Les variables les plus visibles dépendent du split, ce qui confirme que l'échantillon est trop petit pour conclure fortement.
- Les résultats sont cohérents pour une démonstration méthodologique, mais pas suffisants pour une décision sportive réelle.
"""
display(Markdown(summary_text))

# %% [markdown]
# ### Discussion critique
#
# **Forces du travail**
#
# - Données réelles issues de FBref, structurées et nettoyées.
# - Séparation train/test, validation croisée, optimisation d'hyperparamètres et courbes ROC/Precision-Recall.
# - Modèles statistiques et ML comparés avec métriques adaptées.
# - Implémentations from scratch de la régression linéaire et logistique avec suivi de convergence.
# - Régularisation, sélection de variables et analyse d'importance.
#
# **Limites**
#
# - Le fichier Excel contient seulement quelques dizaines d'observations exploitables, loin du seuil recommandé de 1000.
# - Les données portent sur un seul club et une seule saison : faible généralisation.
# - Certaines variables comme la possession sont observées pendant/après le match ; elles expliquent mieux qu'elles ne prédisent avant match.
# - Les variables catégorielles ont beaucoup de modalités par rapport au nombre de lignes, ce qui augmente le risque d'overfitting.
# - Les résultats futurs du calendrier présent dans le fichier ne sont pas utilisés car la cible est inconnue.
#
# **Améliorations futures**
#
# - Fusionner plusieurs saisons et plusieurs clubs pour dépasser 1000 observations.
# - Ajouter des variables pré-match : Elo, forme récente, blessures, repos, cotes de bookmakers, classement, valeur d'effectif.
# - Séparer strictement un scénario explicatif post-match d'un scénario prédictif pré-match.
# - Utiliser une validation temporelle plutôt qu'un split aléatoire dès que l'historique devient assez long.
# - Ajouter SHAP ou PDP/ICE pour interpréter les modèles non linéaires lorsque l'échantillon est plus grand.

# %% [markdown]
# ## 10. Conclusion
#
# Le modèle retenu doit être considéré comme un **prototype pédagogique** : il suit une démarche complète
# et reproductible, mais la taille du fichier Excel limite fortement la portée statistique. Pour une
# soutenance, le point fort est de montrer que les méthodes sont maîtrisées et que les limites sont
# reconnues sans surinterprétation.

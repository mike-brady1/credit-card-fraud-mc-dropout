# Détection de fraude bancaire et incertitude : réseau classique vs MC Dropout

> **Version rendue : [`version_finale/`](version_finale/)** (PyTorch). C'est le code qui produit tous les chiffres et figures du rapport
> ([`reports/final/Rapport_Projet_PML_Sujet4_Fraude.pdf`](reports/final/Rapport_Projet_PML_Sujet4_Fraude.pdf)) et des slides
> ([`reports/final/Slides_Projet_PML_Sujet4_Fraude.pptx`](reports/final/Slides_Projet_PML_Sujet4_Fraude.pptx)) :
> MLP 256-128-64, découpage jour 1 → jour 2, résultats bruts dans `version_finale/results/results.json`.
> Le rapport est généré depuis `reports/final/rapport.html` (`pip install playwright && playwright install chromium`, puis `python reports/final/make_pdf.py`).
> Le reste du dépôt (`src/`, `scripts/`, `configs/`, Keras) est le prototype exploratoire qui a précédé cette version.

Projet de groupe, cours de Probabilistic Machine Learning (sujet n°4).

## Objectif

Détecter les fraudes par carte bancaire sur le jeu **Credit Card Fraud Detection** (Kaggle, mlg-ulb : 284 807 transactions, 0,17 % de fraudes) et estimer l'incertitude sur les cas ambigus.

**Question de recherche :** le MC Dropout, appliqué *après l'entraînement seulement* (Dropout activé à l'inférence), repère-t-il mieux les cas ambigus qu'un réseau classique ?

**Métriques :** PR-AUC, rappel sur la fraude, calibration (ECE, score de Brier).

## Feuille de route

1. **Cadrage** : formuler la question, choisir les métriques (PR-AUC, rappel fraude, ECE, Brier).
2. **Données et exploration** : télécharger le jeu, explorer le déséquilibre, `Amount` et `Time`, normaliser, découper train / validation / test de façon stratifiée.
3. **Réseau classique** : réseau dense avec couches Dropout, gestion du déséquilibre (poids de classes ou rééchantillonnage), seuil choisi sur la validation, évaluation sur le test.
4. **MC Dropout après l'entraînement** : même modèle, Dropout actif à l'inférence, 50 à 100 passes ; moyenne, variance et entropie prédictive par transaction.
5. **Comparaison et cas ambigus** : diagrammes de fiabilité, courbes de performance en écartant les cas les plus incertains, lien erreurs / incertitude, analyse de quelques transactions ambiguës.
6. **Restitution** : rapport et soutenance, limites et intérêt métier (envoyer les cas incertains à un analyste).

## Répartition

| Membre | Responsabilités |
|---|---|
| **A** | Données, métriques, calibration, coordination du rapport |
| **B** | Réseau classique, courbes de rejet, reproductibilité |
| **C** | MC Dropout, analyse des cas ambigus, slides |

## Organisation du dépôt

```
data/          # creditcard.csv en local uniquement (non versionné)
notebooks/     # exploration et expériences (01_eda.ipynb, 02_baseline.ipynb, ...)
src/           # code réutilisable (préparation, modèles, métriques)
reports/       # rapport, figures, slides
configs/       # hyperparamètres (default.yaml)
scripts/       # run_experiment.py : pipeline de bout en bout
tests/         # tests rapides (pytest)
```

### Modules de `src/`

| Fichier | Contenu | Rôle |
|---|---|---|
| `data.py` | chargement, prétraitement, splits stratifié / temporel (jour 1 → jour 2) | A |
| `metrics.py` | PR-AUC, Brier, NLL, ECE globale et par classe | A |
| `calibration.py` | temperature scaling, diagrammes de fiabilité | A |
| `models.py`, `train.py` | réseau dense Keras (sortie logit), early stopping, poids de classes | B |
| `selective.py` | courbes de rejet (risque-couverture, fraudes envoyées à l'analyste) | B |
| `uncertainty.py` | MC Dropout (`model(x, training=True)`), entropie, information mutuelle | C |
| `shift.py` | distribution shift synthétique (bruit gaussien) | à attribuer |
| `conformal.py` | prédiction conforme Mondrian (bonus) | à attribuer |

## Exigences du barème à couvrir en plus

Ces points sont obligatoires dans le sujet et sont déjà prévus dans le code :

- **Distribution shift / OOD (15 % de la note)** : split temporel (`data.split: temporal`) et bruit gaussien croissant.
- **NLL** et **coût de calcul** (temps d'entraînement et d'inférence) de chaque approche.
- **Temperature scaling** après l'entraînement, appris sur un jeu de calibration séparé.
- Bonus : prédiction conforme avec couverture empirique par classe.

## Lancer le pipeline

```bash
python scripts/run_experiment.py --synthetic --fast           # test rapide sans le CSV
python scripts/run_experiment.py --config configs/default.yaml  # vraie expérience
python -m pytest -q                                           # tests
```

Le script écrit `metrics_test.csv`, `metrics_shift.csv`, `summary.json` et les figures dans `reports/`.

### Expériences du rapport

```bash
python scripts/run_experiment.py --config configs/exp/stratified.yaml    # référence (split stratifié)
python scripts/run_experiment.py --config configs/exp/temporal.yaml      # shift temporel jour 1 → jour 2
python scripts/run_experiment.py --config configs/exp/pos_weight50.yaml  # effet de la pondération des classes
```

Chaque expérience écrit ses tableaux, sa sortie console (`log.txt`) et ses figures dans `reports/<expérience>/`. Les figures d'EDA (`reports/figures/eda_*.png`) viennent de `notebooks/01_eda.ipynb`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Puis télécharger les données (voir `data/README.md`).

## Règles de travail

- Une branche par tâche (`git checkout -b eda-montant`), puis une pull request vers `main`.
- Ne jamais committer le CSV ni les modèles entraînés.
- Fixer les graines aléatoires (`numpy`, `tensorflow`, découpage) pour que les résultats soient reproductibles.
- Vider les sorties lourdes des notebooks avant de committer.

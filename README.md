# Détection de fraude bancaire et incertitude : réseau classique vs MC Dropout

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
```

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

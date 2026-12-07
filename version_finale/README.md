# Détection de fraude bancaire avec estimation de l'incertitude — Sujet 4

Projet de groupe, *Probabilistic Machine Learning & Uncertainty Quantification* (MSc2 AI, ECE Paris 2026/2027).
Groupe : BOKAGNE KEMOGNE Gilles Arthur, DORKENOO Komlan Junior Hervé Erminio, MBOLIM MBOCK Mike-Brady.

On compare trois façons d'estimer l'incertitude d'un réseau de détection de fraude, et on l'utilise pour renvoyer
les cas ambigus vers un analyste humain :

| Méthode | Ce qui change | Coût |
| --- | --- | --- |
| MLP classique (MAP) | 1 réseau, dropout éteint à l'inférence | 1 entraînement, 1 passe |
| MC Dropout | même réseau, dropout **actif** à l'inférence, T = 50 passes moyennées | 1 entraînement, T passes |
| Deep Ensemble | 5 réseaux entraînés avec des graines différentes, moyennés | 5 entraînements, 5 passes |

Évaluations : AUPRC, ROC-AUC, Brier, NLL, calibration (globale et sur les transactions suspectes) avant/après
temperature scaling, coût de la décision bayésienne (IC bootstrap), détection des erreurs par l'incertitude,
abstention (renvoi vers un analyste), effet de T, prédiction conforme marginale et par classe (Mondrian),
distribution shift temporel (jour 1 → jour 2) et bruit croissant sur les variables.

## Données

*Credit Card Fraud Detection* (ULB / Kaggle) : 284 807 transactions, 492 fraudes, fichier `creditcard.csv` (144 Mo),
non versionné. Le placer dans `version_finale/data/creditcard.csv` :

- Kaggle : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (compte requis), ou
- miroir GitHub : `data/creditcardfraud.zip` du dépôt `curiousily/Credit-Card-Fraud-Detection-using-Autoencoders-in-Keras`, à décompresser.

Contrôle : 284 807 lignes, 31 colonnes, 492 fraudes ; SHA-256 du fichier utilisé
`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.

## Reproduire

```bash
cd version_finale
pip install -r requirements.txt
python run_experiments.py            # ≈ 6 min sur un CPU à 2 cœurs -> results/results.json
python plots.py                      # figures/*.png
```
ou exécuter `notebook.ipynb` (même pipeline, avec tableaux et figures ; fourni déjà exécuté).
Test rapide : `python run_experiments.py --quick --out /tmp/test`.

Variabilité d'entraînement et taux de dropout (environ 25 min sur CPU) :

```bash
python run_ablations.py      # graines d'entraînement 1 et 2, dropout 0,1 et 0,3 -> results/ablations/summary.json
```

Les graines 1 et 2 gardent le même découpage (`--split_seed 0`) : seuls changent les initialisations (réseaux 10·s à 10·s + 4, sans recouvrement entre graines) et les masques MC.

> Résultats : `results/results.json` est l'exécution d'origine (PyTorch 2.15), utilisée pour les sections 5 à 7 du rapport.
> `results/results_colab_torch2.14.json` est la même expérience relancée sur Colab (PyTorch 2.14) avec les champs ajoutés
> ensuite (`ece_suspicious_ci`, `calibration_common`, coût MC corrigé) : MLP et MC Dropout identiques, un membre de
> l'ensemble différent. `results/ablations/summary.json` contient les graines 0-2 et les taux de dropout 0,1 / 0,2 / 0,3.

Toutes les graines sont fixées : deux exécutions complètes donnent exactement les mêmes chiffres. Les résultats du
rapport ont été obtenus sur CPU (2 cœurs), Python 3.13, PyTorch 2.15, scikit-learn, en 6,3 min.

## Découpage

Jour 1 (Time < 86 400 s), stratifié : entraînement 60 % (169 fraudes), validation 10 % (28), calibration conforme 20 % (56),
test 10 % (28). Jour 2 entier : test principal (140 021 transactions, 211 fraudes), puis bruit gaussien
σ = 0,25 × sévérité (1 à 5) sur les variables standardisées.

## Structure

```
.
├── README.md
├── requirements.txt
├── notebook.ipynb          # pipeline complet exécuté, tableaux et figures
├── run_experiments.py      # point d'entrée -> results/results.json
├── plots.py                # figures du rapport depuis results.json
├── build_notebook.py       # régénère notebook.ipynb
├── run_ablations.py        # graines d'entraînement et taux de dropout
├── src/
│   ├── data.py             # chargement, variables, découpage temporel, bruit
│   ├── models.py           # MLP à dropout (vraisemblance de Bernoulli)
│   ├── train.py            # AdamW + weight decay (MAP), sélection sur la NLL de validation
│   └── uncertainty.py      # prédicteurs (classique / MC Dropout / ensemble), incertitude, métriques,
│                           # temperature scaling, décision bayésienne, abstention, prédiction conforme
├── results/results.json
└── figures/fig1..fig6*.png
```

## Arguments de `run_experiments.py`

| Argument | Défaut | Rôle |
| --- | --- | --- |
| `--members` | 5 | taille de l'ensemble (le réseau n°1 sert aussi au MLP classique et au MC Dropout) |
| `--T` | 50 | passes MC Dropout |
| `--epochs` | 30 | époques maximales (arrêt après 10 sans progrès de la NLL de validation) |
| `--dropout` | 0.2 | taux de dropout |
| `--alpha` | 0.05 | niveau d'erreur de la prédiction conforme |
| `--boot` | 500 | rééchantillonnages bootstrap pour les intervalles de confiance |
| `--seed` | 0 | graine des initialisations, des masques MC et du bootstrap |
| `--split_seed` | 0 | graine du découpage |
| `--quick` | — | test rapide |

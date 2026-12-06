# Reprise du projet : où on en est (6 décembre 2026, 21 h 30)

Projet de groupe **Probabilistic ML & Uncertainty Quantification**, sujet 4 : détection de fraude bancaire, réseau classique contre MC Dropout.
Dépôt : https://github.com/mike-brady1/credit-card-fraud-mc-dropout

Le pipeline complet est codé, testé et a tourné sur les vraies données. Il reste à **fusionner la PR #2**, **consolider les résultats** (graines multiples, ablations) et surtout **rédiger le rapport et les slides**.

---

## 1. État du dépôt

| Élément | État |
|---|---|
| `main` | squelette du pipeline (PR #1 fusionnée) |
| `feat/eda-figures` → **PR #2 ouverte** | notebook d'EDA, 3 expériences sur données réelles, figures, corrections → **à relire puis fusionner** |
| Tests (`python -m pytest -q`) | 3/3 OK |
| Données | `data/creditcard.csv` **non versionné**, à télécharger (voir § 2) |

```bash
gh pr merge 2 --repo mike-brady1/credit-card-fraud-mc-dropout --merge
```

---

## 2. Démarrage en 5 minutes

```bash
git clone https://github.com/mike-brady1/credit-card-fraud-mc-dropout.git
cd credit-card-fraud-mc-dropout
git checkout main && git pull          # après la fusion de la PR #2

python -m venv .venv
source .venv/bin/activate              # Windows (Git Bash) : source .venv/Scripts/activate
pip install -r requirements.txt

kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ --unzip
# ou téléchargement manuel : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud → data/creditcard.csv

python -m pytest -q                                        # 3 tests, environ 10 s
python scripts/run_experiment.py --synthetic --fast        # test sans le CSV, environ 30 s
python scripts/run_experiment.py --config configs/exp/stratified.yaml   # vraie expérience, environ 2 min 30 sur CPU
```

> ⚠️ **Windows, erreur « Une stratégie de contrôle d'application a bloqué ce fichier »** : c'est le Smart App Control de Windows qui bloque la DLL de TensorFlow, pas un bug du code. On peut faire tourner le projet sur un autre PC ou sur **Google Colab** :
> ```python
> !git clone https://github.com/mike-brady1/credit-card-fraud-mc-dropout.git   # token GitHub demandé (dépôt privé)
> %cd credit-card-fraud-mc-dropout
> !pip install -q pyyaml
> # déposer creditcard.csv dans data/ via le panneau Fichiers, puis :
> !python scripts/run_experiment.py --config configs/exp/stratified.yaml
> ```

---

## 3. Organisation du code

```
configs/default.yaml        hyperparamètres (MLP 64-32, dropout 0.2, 50 passages MC, 5 membres d'ensemble)
configs/exp/*.yaml          les 3 expériences du rapport (stratified, temporal, pos_weight50)
scripts/run_experiment.py   pipeline de bout en bout : données → modèles → incertitude → calibration → shift → rejet → conforme
notebooks/01_eda.ipynb      exploration des données (figures reports/figures/eda_*.png)
src/
  data.py          chargement, log1p(Amount), heure, splits stratifié / temporel (jour 1 → jour 2), scaler ajusté sur le train
  models.py        MLP Keras, sortie = logit (pour le temperature scaling)
  train.py         entraînement, early stopping sur la NLL de validation, class_weight, Deep Ensembles
  uncertainty.py   MC Dropout (model(x, training=True)), entropie, information mutuelle, sigmoïde stable float64
  metrics.py       PR-AUC, ROC-AUC, Brier, NLL, ECE, ECE sur le top 1 % des scores
  calibration.py   temperature scaling (appris sur le jeu de calibration), diagramme de fiabilité
  shift.py         bruit gaussien croissant
  selective.py     abstention : part des fraudes envoyées à l'analyste selon le % de transactions rejetées
  conformal.py     prédiction conforme Mondrian (couverture garantie par classe)
  plots.py         figures du rapport
reports/<expérience>/       log.txt, metrics_test.csv, metrics_shift.csv, summary.json, figures/
```

**Splits (stratifié)** : train 142 403 / validation 42 721 / calibration 42 721 / test 56 962, avec 0,173 % de fraudes dans chaque jeu.
Le jeu de **calibration** sert au temperature scaling et à la prédiction conforme. On ne touche jamais au test pour ajuster quoi que ce soit.

---

## 4. Résultats obtenus (données réelles, graine 42)

### Performance et coût (`reports/stratified/`)

| Méthode | PR-AUC | ROC-AUC | NLL | Brier | ECE top 1 % | Entraînement | Inférence (test) |
|---|---|---|---|---|---|---|---|
| MLP | 0,820 | 0,971 | 0,0031 | 0,0005 | 0,013 | 11 s | 0,05 s |
| MC Dropout (T = 50) | 0,819 | 0,971 | 0,0030 | 0,0006 | **0,010** | (même modèle) | 5,5 s (×140) |
| Deep Ensemble (M = 5) | **0,849** | **0,977** | **0,0029** | 0,0005 | 0,015 | 78 s (×7) | 0,2 s |
| MLP + temperature scaling | 0,820 | 0,971 | 0,0030 | 0,0005 | 0,013 | + < 1 s | 0,05 s |

### Ce qu'il faut retenir

1. **Discrimination** : le MC Dropout n'améliore pas la PR-AUC, alors que le Deep Ensemble gagne environ 3 points.
2. **Calibration** : les modèles sont déjà bien calibrés. Température apprise T = 1,21 (> 1), donc le MLP est **légèrement surconfiant**, ce qu'on voit sur le diagramme de fiabilité vers p ≈ 0,85. Le temperature scaling corrige un peu la NLL. ⚠️ L'ECE globale (≈ 0,0003) est **sans intérêt**, car elle est écrasée par les 99,8 % de transactions légitimes à p ≈ 0. On rapporte donc l'ECE sur le top 1 % des scores.
3. **Abstention, résultat principal** (`risk_coverage.png`) : en envoyant **0,5 % des transactions** les plus incertaines à un analyste, on capte **90 % des fraudes avec le MC Dropout**, contre 84 % avec le MLP et 77 % avec l'information mutuelle du Deep Ensemble. Les **erreurs** ont une information mutuelle environ **100 fois plus élevée** que les prédictions correctes (`mi_errors_vs_correct.png`).
4. **Shift synthétique** (`shift_noise.png`) : l'information mutuelle **augmente de façon monotone** avec le bruit (de 0,00056 à 0,00101 de σ = 0 à σ = 2). À σ = 2, la NLL du MC Dropout tient mieux (0,0073 contre 0,0090 pour le MLP). La PR-AUC chute pour tout le monde (de 0,82 à 0,62).
5. **Shift temporel, jour 1 → jour 2** (`reports/temporal/`) : il est **faible**. La PR-AUC du jour 2 (0,81 à 0,82) égale celle du test du jour 1 et l'incertitude ne bouge pas. C'est une limite du jeu (seulement 2 jours) à discuter.
6. **Prédiction conforme Mondrian** (α = 0,1) : couverture de 0,90 sur la classe légitime et de 0,93 à 0,94 sur la classe fraude, avec 6 à 10 % d'ensembles ambigus {0, 1}.
7. **`pos_weight=50`** (`reports/pos_weight50/`) : effet **quasi nul**. Le jeu est presque séparable, donc le réseau compense la pondération : les logits ne se décalent que d'environ 1 au lieu de log 50 ≈ 3,9.

### Corrections déjà faites (à mentionner si on vous pose la question)
- Sigmoïde et entropie passées en **float64 stable** : en float32, `exp` débordait et donnait des `log(0)` dans la NLL et l'entropie.
- L'« ECE par classe » a été supprimée, car elle donne **la même valeur pour les deux classes** en binaire. Elle est remplacée par l'ECE sur le top 1 %.
- Diagramme de fiabilité en **bins à effectif égal sur le top 0,5 % des scores** : avec des bins uniformes, la courbe n'était que du bruit.

---

## 5. Ce qu'il reste à faire, dans l'ordre

| # | Tâche | Comment | Pourquoi |
|---|---|---|---|
| 1 | **Fusionner la PR #2** | commande du § 1 | base commune |
| 2 | **3 graines** (42, 43, 44) pour l'expérience stratifiée | copier `configs/exp/stratified.yaml` en changeant `seed` et `output_dir`, puis donner moyenne ± écart-type | le test ne compte que **98 fraudes** : 6 points d'écart ≈ 6 fraudes, il faut des barres d'erreur |
| 3 | **Ablations MC Dropout** : `mc_samples` 50 contre 100, `dropout` 0,1 / 0,2 / 0,3 | nouvelles configs dans `configs/exp/` | justifier les choix d'implémentation |
| 4 | **Temperature scaling pour le MC Dropout et l'ensemble** | `TODO (A/C)` dans `scripts/run_experiment.py` : apprendre T sur les logits moyens du jeu de calibration | le barème demande l'« effet de la correction appliquée » |
| 5 | *(optionnel)* shift plus fort | `shift.feature_shift` (déjà codé) : décaler `log_amount`, ou entraîner sur les petits montants et tester sur les gros | le shift temporel est trop faible pour montrer quelque chose |
| 6 | **Rapport de 8 à 12 pages** | voir le plan ci-dessous | 85 % de la note passe par lui |
| 7 | **Slides (10 min) et répétition** | 8 à 10 slides | oral : 5 % |
| 8 | **Rendu au plus tard 48 h avant la soutenance** | code (dépôt) et rapport PDF | – |

### Plan du rapport (calé sur le barème)

| Section | Contenu | Figures et tableaux | Barème |
|---|---|---|---|
| 1. Problème et données | fraude, coût d'une erreur, déséquilibre, Amount, Time, ACP anonymisée, splits | `eda_class_balance`, `eda_amount`, `eda_time` | 10 % |
| 2. Modélisation probabiliste | y \| x, w ~ Bernoulli(σ(f_w(x))) ; BCE = −log-vraisemblance ; L2 = a priori gaussien (MAP) ; MC Dropout = inférence variationnelle approchée ; entropie = totale, information mutuelle = épistémique | équations | 15 % |
| 3. Méthodes et implémentation | MLP 64-32, dropout 0,2, Adam, early stopping, T = 50 passages, ensemble M = 5, temperature scaling, conforme Mondrian | tableau des hyperparamètres | 20 % |
| 4. Résultats et coût | tableau du § 4 (moyenne ± écart-type sur 3 graines) | `metrics_test.csv` | 20 % |
| 5. Calibration | diagramme de fiabilité, ECE top 1 %, T = 1,21, effet du TS, pourquoi l'ECE globale trompe | `reliability_test` | 15 % |
| 6. Robustesse, abstention, conforme | shift synthétique et temporel, courbes de rejet, couverture par classe, cas ambigus | `shift_noise`, `risk_coverage`, `mi_errors_vs_correct`, `ambiguous_cases` | 15 % |
| 7. Analyse critique | 98 fraudes en test, seulement 2 jours de données, variables ACP non interprétables, MC Dropout = approximation grossière, coût d'inférence ×140, garantie conforme seulement marginale par classe et dépendante de l'échangeabilité | – | 10 % |

---

## 6. Règles et pièges
- **Ne jamais committer `data/creditcard.csv`** (déjà dans `.gitignore`). Vérifier `git status` avant chaque commit.
- Une branche par tâche (`git checkout -b feat/seeds`), puis une PR vers `main`.
- Les tableaux et figures de `reports/<expérience>/` **sont versionnés**, car ce sont les résultats du rapport. Ceux du run par défaut (`reports/*.csv`) ne le sont pas.
- Toujours ajuster T et les seuils conformes sur le **jeu de calibration**, jamais sur le test.
- Ne pas citer l'accuracy (99,9 %) comme une performance : elle n'a pas de sens à 0,17 % de fraudes.

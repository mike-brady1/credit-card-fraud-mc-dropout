"""Builds notebook.ipynb: runs the whole pipeline and shows the tables and figures."""
import nbformat as nbf

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# Détection de fraude bancaire avec estimation de l'incertitude — Sujet 4
**Probabilistic Machine Learning & Uncertainty Quantification — MSc2 AI, ECE Paris 2026/2027**
**Groupe :** BOKAGNE KEMOGNE Gilles Arthur — DORKENOO Komlan Junior Hervé Erminio — MBOLIM MBOCK Mike-Brady

Données : *Credit Card Fraud Detection* (ULB / Kaggle), 284 807 transactions de septembre 2013 sur deux jours, 492 fraudes (0,17 %).
Comparaison : **MLP classique** (une passe, dropout éteint) vs **MC Dropout** (même réseau, T = 50 passes) vs **Deep Ensemble** (5 réseaux).
Entraînement sur le jour 1, test sur le jour 1 (in-distribution) et sur le jour 2 (shift temporel), puis bruit croissant sur les variables.

Prérequis : `data/creditcard.csv` (voir README). Durée ≈ 6-8 min sur un CPU à 2 cœurs.""")
code("""import platform, numpy, scipy, sklearn, torch, matplotlib
print("Python", platform.python_version(), "| torch", torch.__version__, "| numpy", numpy.__version__,
      "| scipy", scipy.__version__, "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__)""")
md("## 1. Expérience complète\nDonnées → 5 réseaux → prédictions → temperature scaling → métriques → incertitude et abstention → effet de T → prédiction conforme → shift.")
code("!python run_experiments.py 2>&1 | grep -v -i warning")
md("## 2. Figures")
code("!python plots.py --results results/results.json --out figures")
code("""from IPython.display import Image, display
import glob
for f in sorted(glob.glob('figures/*.png')):
    print(f); display(Image(f))""")
md("## 3. Tableaux")
code("""import json, pandas as pd
R = json.load(open('results/results.json')); pd.set_option('display.precision', 4)
print('Températures :', R['temperature'])
for split in ['test_id', 'test_shift']:
    print('\\n==', split)
    display(pd.DataFrame({k: {m: v[m] for m in ['auprc', 'roc_auc', 'brier', 'nll', 'ece', 'precision@0.5', 'recall@0.5',
                                              'bayes_cost', 'bayes_missed_frauds', 'bayes_false_alarms']}
                          for k, v in R['perf'][split].items()}).T)
display(pd.DataFrame({(n, k): {s: v[s]['coverage_legit'] for s in ['test_id', 'test_shift']} |
                      {s + '_fraud': v[s]['coverage_fraud'] for s in ['test_id', 'test_shift']}
                      for n, kinds in R['conformal'].items() for k, v in kinds.items()}).T)
print('Coût :', R['cost'])""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebook.ipynb"); print("ok")

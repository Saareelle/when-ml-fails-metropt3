# When Machine Learning Fails — MetroPT-3

**Mini-Projet | Introduction à l'IA et au Machine Learning**
**Ecole Centrale Casablanca — Spring 2026**

---

## Description

Ce projet étudie un cas de **shortcut learning (apprentissage par raccourcis)** sur le jeu de données industriel MetroPT-3. Un Random Forest atteignait un F1 de 0,9991 et un ROC-AUC de 1,0000 — performances trop parfaites pour être fiables. L'investigation révèle que le modèle exploitait des **variables d'état binaires co-activées simultanement avec la cible LPS**, sans apprendre de patterns temporels prédictifs réels.

**Question de recherche :** Les variables binaires de MetroPT-3 sont-elles de vrais prédicteurs ou de simples co-effets contemporains de LPS ?

**Résultat principal :** Δ(F1_A − F1_B) = −0,020 (moy. 5 graines) ≪ seuil pré-enregistré de 0,10 → hypothèse soutenue. Les features continues seules surpassent le modèle complet : les binaires parasitaient le signal sans apporter de pouvoir prédictif autonome.

---

## Équipe

| Nom | Rôle |
|-----|------|
| DICKO Sékou | |
| BADIANE Daro | |
| GUINKO Anaïs | |

---

## Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── mini_project_when_ml_fails.ipynb    ← Notebook principal (pipeline cassé + corrigé)
├── rapport_when_ml_fails_v4.docx       ← Rapport écrit final (Word)
├── rapport_when_ml_fails.pdf           ← Rapport écrit final (PDF)
├── fig1_feature_importance.png         ← Importances MDI (Random Forest)
├── fig2_cooccurrence.png               ← Co-occurrence et Lift des features binaires
├── fig3_event_aligned.png              ← Moyennes alignées sur les onsets LPS
├── fig4_controlled_experiment.png      ← Comparaison conditions A / B / C
├── fig5_confusion_matrices.png         ← Matrices de confusion (test)
├── fig6_horizon_sweep.png              ← F1 et Recall vs horizon de prédiction
└── fig7_class_imbalance.png            ← Mode 2 — Déséquilibre de classes (bonus)
```

---

## Jeu de données

**MetroPT-3** — UCI ML Repository, ID 791
- ~1,5 million d'observations, 10 secondes/échantillon, février–septembre 2020
- Cible : `LPS` (Low Pressure Switch, binaire) — ~6 % de positifs
- 14 features : 7 continues (températures, pressions, courant) + 7 binaires (états de composants, dont `Pressure_switch`)
- Lien : https://archive.ics.uci.edu/dataset/791/metropt-3+dataset

> **Note Google Colab :** Le fichier de données doit être placé dans votre Google Drive sous le nom `Fichier data.csv`. La cellule de chargement utilise le chemin `/content/drive/MyDrive/Fichier data.csv`.

---

## Installation

```bash
# Cloner le dépôt
git clone https://github.com/Saareelle/when-ml-fails-metropt3.git
cd when-ml-fails-metropt3

# Installer les dépendances
pip install -r requirements.txt
```

---

## Lancement

### Sur Google Colab (recommandé)

1. Ouvrir `mini_project_when_ml_fails.ipynb` dans Google Colab
2. Monter Google Drive et placer `Fichier data.csv` à la racine de votre Drive
3. Exécuter toutes les cellules dans l'ordre (`Runtime > Run all`)

### En local

```bash
jupyter notebook mini_project_when_ml_fails.ipynb
```

> **Graine fixe :** `random_state=42` est utilisé partout. Les résultats sont entièrement reproductibles.

---

## Structure du notebook

Le notebook est organisé en **5 sections principales** :

| Section | Contenu |
|---------|---------|
| **0 — Setup** | Imports, constantes, chargement des données, split temporel 70/15/15 |
| **1 — Diagnostic** | Importances MDI (Fig. 1), co-occurrence/Lift (Fig. 2), event-aligned averages (Fig. 3) |
| **2 — Hypothèse** | Question de recherche, hypothèse falsifiable, seuil pré-enregistré Δ ≤ 0,10 |
| **3 — Expérience contrôlée** | Conditions A / B / C, comparaison F1/Recall (Fig. 4 & 5), verdict |
| **4 — Horizon sweep** | Balayage k = 0…60 pas, F1 et Recall vs horizon (Fig. 6) |

### Pipeline cassé vs pipeline corrigé

| Pipeline | Section | Features | F1 test |
|----------|---------|----------|---------|
| **Cassé** (Lab 1/2) | Section 0 (référence) | 14 features (7 continues + 7 binaires) | 0,9991 ⚠️ |
| **Corrigé** (Condition B) | Section 3 | 7 features continues uniquement | 0,9933 ✅ |

Les deux pipelines sont **indépendamment exécutables** depuis les cellules correspondantes.

---

## Résultats clés

| Condition | Features | F1 test (moy. 5 graines) | F1 test (±std) |
|-----------|----------|--------------------------|----------------|
| A — Complet | 14 (continues + binaires) | 0,9729 | ±0,0025 |
| **B — Continu (corrigé)** | **7 continues uniquement** | **0,9933** | **±0,0007** |
| C — Binaire seul | 7 binaires uniquement | 0,0365 | ±0,0000 |

**Δ(A−B) = −0,020 < seuil 0,10 → H0 soutenue (stable sur 5 graines)**

> Les features continues seules surpassent le modèle complet (+2,0 % de F1). Les binaires parasitaient légèrement le signal — elles n'apportent aucune valeur prédictive autonome.

### Balayage d'horizon (pipeline corrigé)

| Horizon | Durée | F1 test |
|---------|-------|---------|
| k = 0 | 0 s | 0,865 |
| k = 3 | 30 s | 0,783 |
| k = 12 | 120 s | 0,665 |
| k = 30 | 5 min | 0,236 |
| k = 60 | 10 min | 0,143 |

---

## Paramètres du modèle

```python
RF_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'class_weight': 'balanced',
    'n_jobs': -1,
    'random_state': 42      # Graine fixe — reproductibilité garantie
}
```

---

## Références

- Veloso et al. (2022). *MetroPT: A benchmark dataset for predictive maintenance*. Scientific Data, 9, 764.
- Geirhos et al. (2020). *Shortcut learning in deep neural networks*. Nature Machine Intelligence, 2(11), 665–673.
- Breiman (2001). *Random forests*. Machine Learning, 45(1), 5–32.

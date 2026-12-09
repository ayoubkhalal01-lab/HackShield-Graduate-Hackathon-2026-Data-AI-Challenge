# VeriClaim — Rapport Technique (Équipe `team-01`)

## 1. Installation et Lancement

```powershell
# 1. Créer et activer l'environnement virtuel (Python 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps

# 2. Exécuter la suite de tests complète
.\.venv\Scripts\pytest.exe -v

# 3. Exécuter la démonstration CLI (sample-claim + synthetic-dataset)
.\.venv\Scripts\python.exe -m vericlaim.cli

# 4. Lancer l'API FastAPI
.\.venv\Scripts\uvicorn.exe vericlaim.api:app --reload
```

Endpoints API : `GET /health`, `GET /claims/demo`, `GET /claims/{claim_id}/evaluate`, `POST /claims/evaluate`, `GET /evaluation/report`.

---

## 2. Architecture : Déterministe vs Probabiliste
- **100 % déterministe dans le socle actuel** :
  - **Intake & Classification** ([src/vericlaim/intake.py](../src/vericlaim/intake.py)) : validation stricte des entrées et types de pièces (`invalid_input`).
  - **Orchestrateur** ([src/vericlaim/orchestrator.py](../src/vericlaim/orchestrator.py)) : code Python pur pilotant les spécialistes (Formulaire, Devis, Image SVG, Contrat) et validant l'`EvidenceStore` contre [contracts/evidence-store.schema.json](../contracts/evidence-store.schema.json).
  - **Arbitre aveugle** ([src/vericlaim/referee.py](../src/vericlaim/referee.py)) : reçoit **uniquement** un objet `EvidenceStore` validé, sans aucun accès aux chemins disque ni aux pièces brutes. Toute décision est contrôlée par `validate_decision_citations()`.
- **Évolution probabiliste prévue (optionnelle)** : branchement d'un modèle VLM/LLM derrière `analyze_image` / `analyze_document` pour les photos réelles (`VehiDE`) et PDF scannés, sans jamais modifier le routage déterministe ni la frontière `EvidenceStore`.

---

## 3. Règles de Fraude et d'Indemnisation
- **Score de fraude** ([src/vericlaim/analysis.py](../src/vericlaim/analysis.py), borné `[0.0, 1.0]`) :
  - Base : `0.05`
  - `+0.40` si `date_devis < date_sinistre`
  - `+0.35` si `|montant_declare - montant_devis| / max(montants) > 0.30`
  - `+0.15` si collision déclarée avec images ne montrant aucun dommage
  - **Pièce manquante (Clause C-03)** : n'ajoute aucune pénalité de fraude ; classe le dossier en `ambiguous` → `human_review`.
- **Indemnisation nette (Clause C-05)** :
  - `max(0.0, montant_devis - franchise_police)` uniquement lorsque `coverage_decision == "covered"` et `route == "automatic"`.

---

## 4. Métriques Mesurées (`run_evaluation_suite`)
Mesures réelles sur **8 dossiers** (4 cas publics `CLM-SYN-001..004` + 4 cas perturbés `CLM-PERT-001..004`) :

| Métrique | Valeur mesurée |
|---|---|
| Exactitude des décisions (`decision_accuracy`) | **1.00** (8 / 8) |
| Exactitude du routage (`route_accuracy`) | **1.00** (8 / 8) |
| Taux de citations valides (`valid_citation_rate`) | **1.00** (100 %) |
| Taux de revue humaine / fraude (`human_review_rate`) | **0.625** (5 / 8) |
| Fraude : Précision / Rappel / F1 | **1.00 / 1.00 / 1.00** (`tp=2, fp=0, tn=6, fn=0`) |
| Latence moyenne / p95 par dossier | **9.086 ms** / **11.056 ms** |
| Échecs d'agents (`agent_failure_count`) | **0** |
| Coût LLM estimé par dossier | **0.00 EUR** (mode local déterministe) |

---

## 5. Limites, Risques et Mesures d'Atténuation

| Limite / Risque identifié | Impact potentiel | Mesure d'atténuation |
|---|---|---|
| **Images raster (`.jpg`/`.png`, ex. VehiDE)** retournent `severity="unknown"` sans modèle vision | Risque de sous-détection de dommages sur photos réelles | Brancher un VLM/classifieur dédié derrière `analyze_image` tout en conservant `low_quality` et l'`EvidenceStore` |
| **Devis PDF binaires / scannés** non supportés par le parseur texte actuel | Rejet `extraction_failed` sur PDF réels | Ajouter `pypdf` / OCR en conservant le schéma de sortie `ev-pdf-estimate-amount` |
| **Croisement zone image vs zone devis** non encore vérifié sémantiquement | Contradiction de zone non signalée si dates et montants concordent | Ajouter une règle de correspondance de zones dans `analysis.py` |
| **Seuil de fraude fixe à `0.50`** | Une seule anomalie isolée (`0.40` ou `0.45`) passe en `human_review` plutôt qu'en `fraud_review` | Prudence volontaire (évite les faux positifs) ; calibration prévue sur un jeu étendu |

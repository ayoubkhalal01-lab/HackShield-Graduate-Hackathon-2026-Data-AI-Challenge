# VeriClaim — Rapport Technique (Équipe `team-01`)

## 1. Installation et Lancement

```powershell
# 1. Créer et activer l'environnement virtuel (Python 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps

# 2. Exécuter la suite de tests complète (124 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 3. Exécuter la démonstration CLI (sample-claim + synthetic-dataset)
.\.venv\Scripts\python.exe -m vericlaim.cli

# 4. Lancer l'API FastAPI et le Dashboard
.\.venv\Scripts\python.exe -m uvicorn vericlaim.api:app --reload
```

Dashboard Web : `http://127.0.0.1:8000/` (ou `/dashboard`).
Endpoints API : `GET /health`, `GET /claims`, `GET /claims/demo`, `GET /claims/{claim_id}/evaluate`, `POST /claims/evaluate`, `POST /claims/submit`, `GET /audit/{trace_id}`, `GET /evaluation/report`.

---

## 2. Architecture et Composants Implémentés
- **100 % déterministe et local dans le socle actuel** :
  - **Intake & Classification** ([src/vericlaim/intake.py](../src/vericlaim/intake.py)) : validation stricte des entrées et types de pièces (`invalid_input`).
  - **Traitement PDF / OCR** ([src/vericlaim/agents/document_agent.py](../src/vericlaim/agents/document_agent.py)) : extraction native via PyMuPDF (`fitz`) et fallback OCR local via RapidOCR (`rapidocr-onnxruntime`) pour les PDF scannés/hybrides.
  - **Analyse des images** ([src/vericlaim/agents/image_agent.py](../src/vericlaim/agents/image_agent.py)) : support SVG et raster (PNG, JPG, JPEG, WEBP) via Pillow/OpenCV, détection de flou (sans pénalité fraude) et extraction EXIF non sensible (sans coordonnées GPS).
  - **Fraud Engine & Cohérence** ([src/vericlaim/analysis.py](../src/vericlaim/analysis.py)) : signaux explicables `[RULE_ID] [+delta] [Qualification]`, distinction stricte entre fait observé et signal de suspicion.
  - **Orchestrateur** ([src/vericlaim/orchestrator.py](../src/vericlaim/orchestrator.py)) : pilote les spécialistes et valide l'`EvidenceStore` contre [contracts/evidence-store.schema.json](../contracts/evidence-store.schema.json).
  - **Arbitre aveugle** ([src/vericlaim/referee.py](../src/vericlaim/referee.py)) : reçoit **uniquement** un objet `EvidenceStore` validé, sans accès aux pièces brutes ; applique l'ordre de priorité (police → preuves critiques/confiance ≥ 0.70 → fraude significative → ambiguïté/contradiction → exclusion `C-02` → couverture `C-01`/`C-05`), règle multi-devis conservatrice et validation systématique via `validate_decision_citations()`.
  - **Audit Trail** ([src/vericlaim/audit.py](../src/vericlaim/audit.py)) : événements horodatés UTC ISO-8601 corrélés par `trace_id`, filtrage des chemins absolus et données sensibles, consultation via `GET /audit/{trace_id}`.
  - **Dashboard Web** ([src/vericlaim/static/](../src/vericlaim/static/)) : interface HTML5/CSS3/JS en français (vue globale, dépôt drag-and-drop Base64, détail preuves/signaux/décision/citations, timeline Audit Trail).

---

## 3. Règles de Fraude et d'Indemnisation
- **Score de fraude** ([src/vericlaim/analysis.py](../src/vericlaim/analysis.py), borné `[0.0, 1.0]`) :
  - Base : `0.05`
  - `+0.40` si `date_devis < date_sinistre` (`FRD_ESTIMATE_BEFORE_INCIDENT`)
  - `+0.35` si `|montant_declare - montant_devis| / max(montants) > 0.30` (`FRD_AMOUNT_DISCREPANCY`)
  - `+0.35` si contradiction > 30 % entre plusieurs devis (`FRD_MULTI_ESTIMATE_CONFLICT`)
  - `+0.30` si déclaration antérieure au sinistre (`FRD_DECLARED_BEFORE_INCIDENT`)
  - `+0.15` si collision déclarée avec images ne montrant aucun dommage (`FRD_IMAGE_NO_DAMAGE`), date EXIF antérieure (`FRD_EXIF_BEFORE_INCIDENT`), ou pièces binaires dupliquées (`FRD_DUPLICATE_ATTACHMENT`)
  - **Pièce manquante (Clause C-03)** : n'ajoute aucune pénalité de fraude ; classe le dossier en `ambiguous` → `human_review`.
- **Indemnisation nette (Clause C-05)** :
  - `min(max(0.0, montant_devis - franchise_police), plafond_garantie)` uniquement lorsque `coverage_decision == "covered"` et `route == "automatic"`.

---

## 4. Métriques Mesurées (`run_evaluation_suite`)
Mesures réelles sur **14 dossiers** (4 cas publics `CLM-SYN-001..004` + 10 cas perturbés `CLM-PERT-001..010`). *Note : ces mesures portent sur le jeu synthétique et perturbé du prototype et ne constituent pas une garantie de performance en production sur des dossiers réels.*

| Métrique | Valeur mesurée |
|---|---|
| Exactitude des décisions (`decision_accuracy`) | **1.00** (14 / 14) |
| Exactitude du routage (`route_accuracy`) | **1.00** (14 / 14) |
| Taux de citations valides (`valid_citation_rate`) | **1.00** (100 %) |
| Taux de revue humaine / fraude (`human_review_rate`) | **0.7857** (11 / 14) |
| Fraude : Précision / Rappel / F1 | **1.00 / 1.00 / 1.00** (`tp=3, fp=0, tn=11, fn=0`) |
| Latence moyenne / p95 par dossier | **41.694 ms** / **49.004 ms** |
| Échecs d'agents (`agent_failure_count`) | **0** |
| Coût LLM estimé par dossier | **0.00 EUR** (mode local déterministe) |

---

## 5. Limites, Risques et Mesures d'Atténuation

| Limite / Risque identifié | Impact potentiel | Mesure d'atténuation |
|---|---|---|
| **Stockage en mémoire uniquement (500 entrées max)** | Perte de l'historique des soumissions de session et de l'Audit Trail au redémarrage | Persistance externe prévue hors périmètre hackathon (ex. base SQL / Supabase) |
| **Absence de test visuel dans un navigateur headless** | Rendu visuel DOM/CSS non vérifié automatiquement par Playwright/Selenium | Routes HTML/CSS/JS et flux API validés via `TestClient` (`124 passed`) |
| **Images raster sans modèle VLM dédié** | Détection de sévérité visuelle limitée aux marqueurs/métadonnées locales | Brancher un VLM/classifieur derrière `analyze_image` tout en conservant `low_quality` et l'`EvidenceStore` |
| **Jeu d'évaluation synthétique (14 cas)** | Ne reflète pas toute la variabilité des sinistres réels en production | Calibration continue sur corpus réel annoté avant mise en production |

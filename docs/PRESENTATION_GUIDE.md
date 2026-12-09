# Guide de Soutenance (5 à 8 minutes) — Équipe `team-01`

## 1. Trame de présentation (6 minutes)
1. **Contexte & Architecture (1 min)** : présenter VeriClaim, la séparation stricte entre l'orchestrateur déterministe, les spécialistes multimodaux, l'`EvidenceStore` validé par schéma et l'arbitre aveugle.
2. **Démonstration en 5 étapes (3 min)** :
   - **Étape 1 – Dossier entrant** : montrer `data/sample-claim/claim.json` (`CLM-DEMO-001`) ou `GET /claims/demo`.
   - **Étape 2 – Sorties des spécialistes** : montrer les `EvidenceItem` (`ev-form-*`, `ev-image-*`, `ev-pdf-*`, `ev-contract-*`).
   - **Étape 3 – `EvidenceStore` & identifiants** : montrer la validation JSON Schema (`contracts/evidence-store.schema.json`) et `results/example-decision.json`.
   - **Étape 4 – Décision, citations & score de fraude** : montrer `CLM-SYN-001` (`covered`, `1550 EUR` après franchise `300 EUR`, clauses `C-01`, `C-05`) et `CLM-SYN-003` (`fraud_review`, score `0.80`, contradictions date/montant).
   - **Étape 5 – Cas dégradé** : montrer `CLM-SYN-002` (devis manquant → `human_review` via `C-03`, non accusé de fraude) et un rejet `invalid_input` sur `POST /claims/evaluate`.
3. **Métriques, limites & coûts (1 min)** : présenter les 34 tests `pytest`, `8/8` sur l'évaluation (latence ~9 ms, coût 0 €), et les limites connues (images raster / PDF binaires).
4. **Questions du jury (1–2 min)**.

---

## 2. Réponses aux 5 questions du jury (`SUBMISSION.md`)

1. **Quelle partie est déterministe et quelle partie est probabiliste ?**
   L'ensemble du socle actuel (validation d'entrée, orchestration, extraction structurée, agrégation fraude, vérification des citations et arbitrage) est **100 % déterministe** et reproductible. Les futurs modèles VLM/LLM (pour photos VehiDE et PDF scannés) sont encapsulés uniquement dans les spécialistes, jamais dans le routage ni l'arbitre.

2. **Comment empêchez-vous l'arbitre d'utiliser une pièce brute ?**
   `arbitrate_blind(store: EvidenceStore)` dans `src/vericlaim/referee.py` n'accepte qu'un objet `EvidenceStore` déjà validé et n'importe aucun module d'accès aux fichiers. Ce comportement est vérifié par le test unitaire `test_blind_referee_runs_without_raw_files` (exécution purement en mémoire sans fichier sur disque).

3. **Comment détectez-vous une citation inventée ?**
   `validate_decision_citations(decision, store)` dans `src/vericlaim/validation.py` vérifie que chaque `evidence_id` cité appartient à l'ensemble `{ev.evidence_id for ev in store.evidences}`. En cas d'identifiant inconnu, une `CitationValidationError` avec le code `citation_invalid` est levée et testée (`test_unknown_citation_raises_citation_invalid`).

4. **Quels cas doivent obligatoirement être transmis à un humain ?**
   - Pièce justificative importante manquante (`CLM-SYN-002`, Clause `C-03` → `human_review`, sans accusation de fraude).
   - Contradictions matérielles / risque de fraude élevé (`CLM-SYN-003`, Clause `C-04` → `fraud_review`).
   - Date hors période de validité de la police (`CLM-PERT-001` → `human_review`).
   - Absence d'informations de police dans l'`EvidenceStore` (`needs_human_review`).

5. **Qu'avez-vous mesure, et quelles erreurs restent non mesurées ?**
   Nous avons mesuré sur 8 dossiers (4 publics + 4 perturbés) : exactitude décision/routage (`1.00`), taux de citations valides (`1.00`), F1 fraude (`1.00`), latence (`9.086 ms` moy., `11.056 ms` p95) et 34 tests unitaires/API. Restent non mesurées à ce stade : la précision visuelle sur photos réelles (`VehiDE`) et l'extraction OCR sur devis PDF scannés.

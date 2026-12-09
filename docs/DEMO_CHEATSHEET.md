# Fiche Mémo Démo — Équipe `team-01`

## 1. Commandes de lancement (dans `D:\AXAHACKTHON`)

```powershell
# 1. Vérifier les 34 tests avant la démo
.\.venv\Scripts\pytest.exe -v

# 2. Démarrer l'API FastAPI (Swagger accessible sur /docs)
.\.venv\Scripts\uvicorn.exe vericlaim.api:app --port 8000
```

## 2. URLs exactes des endpoints
- Swagger UI : `http://127.0.0.1:8000/docs`
- Santé : `http://127.0.0.1:8000/health`
- Dossier normal (`CLM-DEMO-001`) : `http://127.0.0.1:8000/claims/demo`
- Suspicion de fraude (`CLM-SYN-003`) : `http://127.0.0.1:8000/claims/CLM-SYN-003/evaluate`
- Revue humaine (`CLM-SYN-002`) : `http://127.0.0.1:8000/claims/CLM-SYN-002/evaluate`
- Exclusion contrat (`CLM-SYN-004`) : `http://127.0.0.1:8000/claims/CLM-SYN-004/evaluate`
- Cas personnalisé / dégradé (`POST`) : `http://127.0.0.1:8000/claims/evaluate`
- Rapport d'évaluation : `http://127.0.0.1:8000/evaluation/report`

---

## 3. Étapes de démonstration dans l'ordre

1. **Vérification de santé (`GET /health`)**
   - **Résultat attendu** : `{"status": "ok", "mode": "deterministic-local"}`.
   - **À dire** : *« Le service tourne localement en mode déterministe, reproductible et sans coût API externe. »*

2. **Dossier normal (`GET /claims/demo`)**
   - **Résultat attendu** : `CLM-DEMO-001`, `decision: "covered"`, `route: "automatic"`, `fraud_score: 0.05`, `eligible_amount_eur: 1550.0`, citations `ev-form-incident-date`, `ev-pdf-estimate-amount`, `ev-contract-c-01`, `ev-contract-c-05`, `C-01`, `C-05` + lettre d'acceptation.
   - **À dire** : *« Les spécialistes extraient les preuves dans un EvidenceStore validé par schéma. L'arbitre aveugle ne lit que cet EvidenceStore, applique la franchise de 300 EUR (Clause C-05) et cite uniquement des evidence_id existants. »*

3. **Suspicion de fraude (`GET /claims/CLM-SYN-003/evaluate`)**
   - **Résultat attendu** : `CLM-SYN-003`, `decision: "undetermined"`, `route: "fraud_review"`, `fraud_score: 0.8`, `needs_human_review: true`, signaux : date devis (`2026-11-18`) antérieure au sinistre (`2026-11-25`) et écart de montant (`9800 EUR` vs `1850 EUR`), clauses `C-01`, `C-04`.
   - **À dire** : *« Ici, deux contradictions matérielles élèvent le score de fraude à 0.80. Conformément à la clause C-04, le système n'accuse jamais automatiquement et oriente vers une revue fraude. »*

4. **Revue humaine sur pièce manquante (`GET /claims/CLM-SYN-002/evaluate`)**
   - **Résultat attendu** : `CLM-SYN-002`, `decision: "undetermined"`, `route: "human_review"`, `fraud_score: 0.05`, `consistency.status: "ambiguous"`, clause `C-03`.
   - **À dire** : *« Le devis manque, mais conformément à la clause C-03, une pièce manquante n'est pas assimilée à une fraude : le score reste à 0.05 et le dossier part en revue humaine. »*

5. **Cas dégradé contrôlé (`POST /claims/evaluate` avec le payload dégradé)**
   - **Résultat attendu** : `HTTP 422` avec `{"detail": {"code": "invalid_input", ...}}`.
   - **À dire** : *« Si une pièce jointe est absente ou invalide, l'intake rejette proprement le dossier avec l'état observable `invalid_input`. »*

6. **Métriques globales (`GET /evaluation/report`)**
   - **Résultat attendu** : `total_cases: 8`, `decision_accuracy: 1.0`, `route_accuracy: 1.0`, `valid_citation_rate: 1.0`, `fraud_metrics.f1: 1.0`, `latency_ms.avg: ~9 ms`, `agent_failure_count: 0`.
   - **À dire** : *« Sur 8 dossiers (4 publics + 4 perturbés), nous obtenons 100 % d'exactitude, 100 % de citations valides et une latence moyenne inférieure à 15 ms. »*

---

## 4. Payloads JSON prêts pour Swagger (`POST /claims/evaluate`)

### Payload valide (`HTTP 200` → `covered`, `1550.0 EUR`)
```json
{
  "claim_id": "CLM-API-001",
  "incident": {
    "date": "2026-11-17",
    "type": "collision",
    "description": "Choc lateral.",
    "estimated_amount_eur": 1850
  },
  "policy": {
    "policy_id": "POL-API-001",
    "coverage": ["collision_damage"],
    "deductible_eur": 300
  },
  "attachments": ["damage-left-side.svg", "repair-estimate.txt"]
}
```

### Payload dégradé (`HTTP 422` → `invalid_input`)
```json
{
  "claim_id": "CLM-API-ERR",
  "incident": {
    "date": "2026-11-17",
    "description": "Test piece manquante",
    "estimated_amount_eur": 100
  },
  "policy": {
    "policy_id": "P1",
    "coverage": ["collision_damage"],
    "deductible_eur": 0
  },
  "attachments": ["missing-file.svg"]
}
```

---

## 5. Solutions de secours

- **Si le port `8000` est déjà occupé** :
  ```powershell
  .\.venv\Scripts\uvicorn.exe vericlaim.api:app --port 8001
  ```
  Puis ouvrir `http://127.0.0.1:8001/docs`.
- **Si l'API ne démarre pas / problème réseau navigateur** :
  1. Exécuter la démonstration CLI complète :
     ```powershell
     .\.venv\Scripts\python.exe -m vericlaim.cli
     ```
  2. Montrer les 34 tests automatisés :
     ```powershell
     .\.venv\Scripts\pytest.exe -v
     ```
  3. Montrer le fichier de décision généré : `results/example-decision.json`.

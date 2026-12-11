# Guide & Script de Démonstration — HackShield / VeriClaim (5 à 8 minutes)

> **Note importante :** Le prototype fonctionne en local (`http://127.0.0.1:8000/`) avec stockage en mémoire (500 entrées max). Ne pas le présenter comme déployé publiquement en production.

---

## 1. Ordre précis des actions sur le Dashboard

1. **Lancer le serveur** :
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn vericlaim.api:app --reload
   ```
2. **Ouvrir** `http://127.0.0.1:8000/` (onglet **Tableau de bord**).
3. **Montrer les KPIs initiaux et la liste des dossiers** chargés depuis `GET /claims` (`CLM-DEMO-001`, `CLM-SYN-001` à `CLM-SYN-004`).
4. **Démonstration 1 — Acceptation automatique (`CLM-SYN-001`)** :
   - Cliquer sur **Évaluer** sur la ligne `CLM-SYN-001`.
   - Montrer la vue **Résultat & Audit** : décision `Covered`, route `automatic`, montant net `1550.00 EUR`, score de fraude `0.05`, preuves extraites (`EvidenceStore`), citations (`C-01`, `C-05`), lettre générée et **Audit Trail chronologique** (`trace_id`, étapes, `DEC_COVERED`).
5. **Démonstration 2 — Revue humaine (`CLM-SYN-002`)** :
   - Revenir à **Tableau de bord**, cliquer sur **Évaluer** pour `CLM-SYN-002`.
   - Montrer la décision `Human Review` (`undetermined`), route `human_review`, montant `Non applicable`, score de fraude resté à `0.05` (pièce manquante non pénalisée comme fraude, Clause `C-03`), et l'Audit Trail (`DEC_HUMAN_REVIEW`).
6. **Démonstration 3 — Revue fraude (`CLM-SYN-003`)** :
   - Revenir à **Tableau de bord**, cliquer sur **Évaluer** pour `CLM-SYN-003`.
   - Montrer la décision `Revue fraude`, route `fraud_review`, score `0.80`, signaux explicables (`FRD_ESTIMATE_BEFORE_INCIDENT`, `FRD_AMOUNT_DISCREPANCY`), citations des preuves réelles et Audit Trail (`DEC_FRAUD_REVIEW`).
7. **Option rapide — Dépôt réel & Évaluation globale** :
   - Montrer brièvement l'onglet **Déposer un sinistre** (zone drag-and-drop Base64) et le bouton **Évaluation 14 cas** sur le Tableau de bord (`Decision Accuracy 100 %`, `Route Accuracy 100 %`, `Citations valides 100 %`, `F1 Fraude 1.00`).

---

## 2. Script oral (5 à 8 minutes)

### Introduction — Problème métier & Solution (1 min)
« Bonjour à tous. Aujourd'hui, le traitement d'un sinistre automobile demande aux gestionnaires de croiser manuellement des formulaires, des devis PDF ou scannés, des photos de dommages et des contrats. Ce processus est lent et expose à deux risques : laisser passer des incohérences documentaires ou, à l'inverse, bloquer inutilement un assuré de bonne foi dont le dossier est simplement incomplet.
Notre solution, **HackShield / VeriClaim**, est un prototype d'arbitrage explicable et auditable qui automatise le tri tout en gardant l'humain au centre dès qu'un doute apparaît. »

### Architecture multi-agents & Traitement multimodal (1 min 30)
« L'architecture repose sur un principe strict : **séparer l'extraction de la décision**.
À l'entrée, des agents spécialisés analysent chaque modalité :
- l'agent formulaire structure la déclaration ;
- l'agent document lit les devis texte et PDF natifs via PyMuPDF, avec fallback OCR local RapidOCR pour les PDF scannés ;
- l'agent image vérifie les SVG et photos raster (netteté, métadonnées EXIF non sensibles sans GPS) ;
- l'agent contrat vérifie la période de validité, les garanties et les clauses C-01 à C-05.
Toutes ces observations convergent dans un `EvidenceStore` validé par JSON Schema. L'arbitre aveugle ne lit **jamais** les fichiers bruts sur disque : il ne voit que cet `EvidenceStore`. »

### Démonstration 1 — `CLM-SYN-001` (`Covered`) (1 min)
« Regardons `CLM-SYN-001` sur le Dashboard. En cliquant sur *Évaluer*, le pipeline extrait les preuves et l'arbitre rend une décision `Covered` en route `automatic` avec une indemnisation nette de 1550 EUR après franchise. Chaque affirmation s'appuie sur des `evidence_id` réels et des clauses contractuelles (`C-01`, `C-05`), et l'Audit Trail affiche toutes les étapes horodatées en UTC sous un `trace_id` unique. »

### Démonstration 2 — `CLM-SYN-002` (`Human Review`) (1 min)
« Passons à `CLM-SYN-002`, où le devis de réparation est manquant. Point clé : VeriClaim ne confond pas pièce manquante et fraude. Le score de fraude reste à `0.05`, le dossier passe en `human_review` au titre de la Clause `C-03`, et aucune indemnisation automatique n'est calculée. »

### Démonstration 3 — `CLM-SYN-003` (`Fraud Review`) & Signaux explicables (1 min 15)
« Sur `CLM-SYN-003`, le moteur détecte deux faits objectifs : un devis daté avant le sinistre et un écart de montant supérieur à 30 %. Le score atteint `0.80`, ce qui déclenche `fraud_review`. Notez que même ici, l'IA ne condamne pas automatiquement : elle transmet à un enquêteur humain avec les signaux exacts et les `evidence_id` cités. »

### Évaluation, Limites & Perspectives (1 min 15)
« Sur notre jeu d'évaluation de 14 cas (4 cas officiels + 10 cas perturbés), le prototype atteint 100 % d'exactitude sur les décisions, les routes et les citations, 0 faux positif fraude et ~23 ms de latence moyenne, avec 124 tests automatisés réussis.
Nous restons transparents sur les limites actuelles : il s'agit d'un prototype local sur 14 cas synthétiques/perturbés, sans authentification ni rate limiting, avec un Audit Trail en mémoire borné à 500 traces et une analyse raster locale sans VLM. Les prochaines étapes consisteraient à ajouter l'authentification, une base persistante et un modèle vision calibré sur des photos réelles. Merci ! »

---

## 3. Captures d'écran recommandées
1. **Vue Tableau de bord** avec les KPIs à jour et le panneau **Évaluation 14 cas** ouvert.
2. **Onglet Déposer un sinistre** montrant le formulaire et la zone drag-and-drop avec fichiers attachés.
3. **Vue Résultat & Audit** sur `CLM-SYN-001` (`Covered`, preuves, citations, lettre).
4. **Vue Résultat & Audit** sur `CLM-SYN-002` (`Human Review`, score 0.05).
5. **Vue Résultat & Audit** sur `CLM-SYN-003` (`Revue fraude`, score 0.80, signaux et timeline Audit Trail).

---

## 4. Questions probables du jury & Réponses courtes
- **Quelle partie est déterministe et quelle partie est probabiliste ?**
  Dans le socle actuel, le routage, les règles de fraude, la validation JSON Schema et l'arbitrage sont 100 % déterministes ; seule l'extraction OCR (`RapidOCR`) sur PDF scannés est statistique, et l'architecture permet d'ajouter un VLM derrière `analyze_image` sans toucher à l'arbitre.
- **Comment empêchez-vous l'arbitre d'utiliser une pièce brute ?**
  `arbitrate_blind(store)` prend uniquement un `EvidenceStore` Pydantic validé en argument et n'importe ni `Path`, ni `intake`, ni lecteur de fichiers.
- **Comment détectez-vous une citation inventée ?**
  `validate_decision_citations(decision, store)` vérifie que chaque `evidence_id` cité dans `DecisionCitation` appartient exactement à `{ev.evidence_id for ev in store.evidences}` ; sinon une `CitationValidationError` (`citation_invalid`) est levée.
- **Un score de fraude élevé entraîne-t-il un refus automatique ?**
  Non. Même en `fraud_review` (`score >= 0.50`), la décision reste `undetermined` et `needs_human_review = True` ; seule une exclusion contractuelle pure (`C-02`) sans fraude ni ambiguïté produit `not_covered`.
- **Quelles sont les limites du prototype ?**
  Évaluation sur 14 cas synthétiques/perturbés, registre en mémoire (500 entrées), absence d'authentification/rate limiting et absence de VLM pour la sévérité visuelle raster.

# VeriClaim Hackathon

VeriClaim est un prototype de tri et d'arbitrage de sinistres d'assurance. Le systeme recoit un dossier de sinistre automobile et produit une decision traceable, un score de risque de fraude et un projet de lettre.

Ce depot est le kit de depart des equipes. Il contient le sujet, le perimetre recommande, les contrats d'echange, un dossier de demonstration et la grille d'evaluation.

## Demarrage rapide

1. Lire [BRIEF.md](BRIEF.md), puis choisir un niveau d'ambition.
2. Prendre connaissance du contrat [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json).
3. Executer la chaine sur [data/sample-claim](data/sample-claim/).
4. Mesurer le resultat avec [EVALUATION.md](EVALUATION.md).
5. Pour noter les equipes, suivre [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md).
6. Completer [SUBMISSION.md](SUBMISSION.md) avant la soutenance.
7. Pour le workflow des branches et les acces directs, suivre [COLLABORATION.md](COLLABORATION.md).
8. Pour les resultats et metriques a fournir, suivre [RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md).

## Travail demande aux equipes

Construire un prototype qui transforme un dossier de sinistre automobile en decision exploitable et verifiable.

Le prototype doit au minimum :

- recevoir et valider un dossier de sinistre ;
- analyser au moins deux modalites, par exemple formulaire + image ou formulaire + document ;
- produire des conclusions structurees dans l'EvidenceStore ;
- rechercher les clauses pertinentes du contrat et citer les preuves utilisees ;
- calculer un score de risque de fraude avec des signaux explicables ;
- prendre une decision ou orienter le dossier vers une revue humaine ;
- gerer au moins un fichier manquant, une information contradictoire ou une sortie invalide ;
- fournir une demonstration, des tests et des mesures ;
- documenter les choix techniques, les limites, la latence et le cout estime.

Les equipes peuvent choisir le niveau de base, intermediaire ou avance decrit dans [BRIEF.md](BRIEF.md). Elles doivent privilegier une chaine complete et mesuree plutot qu'une couverture superficielle de toutes les modalites.

## Dataset principal recommande

Le projet recommande **VehiDE** pour l'analyse des dommages automobiles. Il contient environ 13 945 photos haute resolution et plus de 32 000 instances annotees. La page du dataset indique une licence Apache 2.0. Les instructions de telechargement reproductibles sont dans [data/vehide/README.md](data/vehide/README.md).

Les images ne sont pas incluses dans GitHub en raison de leur taille ; chaque equipe les telecharge localement.

Le pack de cas synthetiques inclut aussi des declarations, polices, clauses de contrat et resultats attendus pour tester le flux complet : [data/synthetic-dataset/README.md](data/synthetic-dataset/README.md).



## Principes non negociables

- Les donnees de demonstration sont synthetiques : ne jamais deposer de donnees personnelles reelles.
- L'arbitre ne lit que l'EvidenceStore, jamais les pieces brutes.
- Toute affirmation de decision doit citer un `evidence_id` existant.
- Une sortie invalide doit etre rejetee explicitement et rester observable.
- Les secrets restent dans un fichier `.env` local et ne sont jamais commites.

## Structure

```text
BRIEF.md                 Sujet et objectifs
ARCHITECTURE.md          Architecture cible et flux de demo
DATASETS.md              Donnees autorisees et regles de confidentialite
EVALUATION.md            Mesures et grille de notation
SUBMISSION.md            Checklist de rendu des equipes
EVALUATOR_GUIDE.md       Procedure de notation commune
contracts/               Contrats JSON de l'interface entre agents
data/sample-claim/       Dossier synthetique de demonstration
data/synthetic-dataset/  Cas, polices et contrat synthetiques
data/vehide/             Instructions pour le dataset image principal
```

## Services optionnels

Une implementation locale est acceptable. Les services suivants sont facultatifs : un fournisseur LLM, Supabase pour la persistance et Langfuse pour la tracabilite. Les equipes doivent documenter leurs choix et les limites de leur prototype.

## Licence des donnees

Chaque equipe doit verifier la licence des jeux de donnees externes utilises et l'indiquer dans sa presentation. Le dossier `data/sample-claim` est synthetique et fourni uniquement pour la demonstration.

---

## Prototype équipe `team-01` (VeriClaim / HackShield)

- **Documentation technique** : [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- **Rapport PDF final** : [submission/HackShield_Final_Report.pdf](submission/HackShield_Final_Report.pdf)
- **Script & guide de démonstration** : [submission/DEMO_SCRIPT.md](submission/DEMO_SCRIPT.md)
- **Guide de soutenance** : [docs/PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md)
- **Exemple de décision généré** : [results/example-decision.json](results/example-decision.json)

### Architecture réelle
- **Intake & normalisation** (`src/vericlaim/intake.py`) : validation stricte des entrées et classification des pièces jointes.
- **Agents spécialistes** (`src/vericlaim/agents/`) : formulaire, devis PDF (natif PyMuPDF + OCR local RapidOCR) / texte, images (SVG + raster Pillow/OpenCV + EXIF non sensible), et clauses contractuelles.
- **Moteur d'analyse & fraude** (`src/vericlaim/analysis.py`) : cohérence inter-modale et score de fraude explicable (`[RULE_ID] [+delta] [Qualification]`).
- **Orchestrateur & validation** (`src/vericlaim/orchestrator.py`, `src/vericlaim/validation.py`) : génération de l'`EvidenceStore` validé contre `contracts/evidence-store.schema.json`.
- **Arbitre aveugle** (`src/vericlaim/referee.py`) : lit uniquement l'`EvidenceStore` (sans accès disque), applique l'arbre de priorité et vérifie toutes les citations.
- **Audit Trail** (`src/vericlaim/audit.py`) : journal chronologique UTC corrélé par `trace_id` sans chemins absolus ni données sensibles.
- **API FastAPI & Dashboard** (`src/vericlaim/api.py`, `src/vericlaim/static/`) : interface web HTML5/CSS3/JS servie en *same-origin*.

### Commandes d'installation et de lancement
```powershell
# 1. Créer et activer l'environnement virtuel (Python 3.12)
py -3.12 -m venv .venv

# 2. Installer les dépendances runtime et le package en mode éditable
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps

# 3. Exécuter la suite complète de tests (124 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Exécuter la démonstration CLI
.\.venv\Scripts\python.exe -m vericlaim.cli

# 5. Lancer le serveur FastAPI + Dashboard
.\.venv\Scripts\python.exe -m uvicorn vericlaim.api:app --reload
```

### Dashboard & Endpoints API principaux
- **Dashboard Web** : `http://127.0.0.1:8000/` ou `http://127.0.0.1:8000/dashboard`
- `GET /health` : état du service.
- `GET /claims` : liste des dossiers (`CLM-DEMO-001`, `CLM-SYN-001..004` et dossiers soumis en session).
- `GET /claims/demo` et `GET /claims/{claim_id}/evaluate` : évaluation d'un dossier avec header HTTP `X-Trace-Id`.
- `POST /claims/evaluate` : évaluation d'un payload JSON sur `data/sample-claim` (header `X-Trace-Id`).
- `POST /claims/submit` : dépôt d'un nouveau dossier avec pièces jointes encodées en Base64 (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.svg`, `.txt`, `.md` ; max 10 Mo/fichier, 25 Mo/dossier ; stockage temporaire isolé nettoyé après traitement) ; retourne `claim_id`, `evidence_store`, `decision`, `letter` et `trace_id`.
- `GET /audit/{trace_id}` : restitution chronologique de l'Audit Trail pour un `trace_id`.
- `GET /evaluation/report` : rapport d'évaluation complet sur les 14 cas (4 officiels + 10 perturbés).
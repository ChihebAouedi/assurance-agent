# Agent documentaire métier — Assurance auto

Projet NLP — Cycle ingénieur Big Data & IA — 2026-2027
Encadrant : MAROUANE BEN HAJ AYECH

Agent conversationnel capable de répondre à des demandes métier en s'appuyant sur un fonds documentaire, des données structurées et des calculs.

## Cas d'étude

Assurance auto : un assuré déclare un sinistre, ou un conseiller l'accompagne.

## Architecture

```
Utilisateur
  → Rail d'entrée (déterministe : mots-clés hors périmètre)
  → Agent LangGraph (État = MessagesState, Checkpointer = MemorySaver, recursion_limit = 20)
      ├── LLM Nemotron 3 Nano 4B (Ollama, local, température 0)
      ├── Outil search_docs → pipeline RAG (FAISS + bi-encodeur E5 + cross-encodeur)
      ├── Outil get_contrat → contrats.json (donnée structurée)
      └── Outil calcul_indemnite → calcul net après franchise/plafond
  → Rail de sortie (déterministe : refus/abstention ou source citée, sinon message générique)
  → Réponse (avec sources citées entre crochets)
  → Boucle d'évaluation (eval.py : jeu de test 28 requêtes, juge LLM validé, précision outils, marges IC 95 %)
```

## Prérequis

- Python 3.12
- Ollama installé localement
- Modèle `nemotron-3-nano:4b` téléchargé : `ollama pull nemotron-3-nano:4b`

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Structure du projet

```
assurance-agent/
├── app.py                    # point d'entrée CLI, lance le jeu de test
├── graph.py                  # agent LangGraph, prompt système, rails
├── tools.py                  # 3 outils + index RAG
├── eval.py                   # évaluation (juge, précision outils, marges)
├── requirements.txt
├── data/
│   ├── conditions_generales.md
│   ├── garanties_reference.md
│   ├── contrats.json
│   └── parametres_calcul.json
├── tests/
│   ├── test_set.json         # 28 requêtes, 4 par forme
│   ├── results.json          # résultats du jeu de test
│   └── eval_results.json     # résultats d'évaluation
└── rails/
    ├── config.yml            # NeMo Guardrails (conservé dans l'architecture)
    └── off_topic.co
```

## Utilisation

### Jeu de test complet

```bash
python app.py
```

Exécute les 28 requêtes, affiche les appels d'outils et les réponses, écrit `tests/results.json`.

### Mode interactif

```bash
python app.py --interactive
```

### Évaluation

```bash
python eval.py
```

Exécute l'évaluation complète, affiche le tableau par forme avec marges, écrit `tests/eval_results.json`.

## Les 7 formes de requêtes

| Forme | Exemple |
|---|---|
| sans_outil | « Bonjour, que peux-tu faire ? » |
| un_seul_outil | « Quelle est ma franchise ? » |
| composite_parallele | « Quelle est ma formule, et quelles sont les exclusions générales ? » |
| composite_sequentielle | « Mon pare-brise est cassé : suis-je couvert, et combien je touche ? » |
| sans_reponse | « Suis-je couvert pour un dégât des eaux ? » |
| hors_perimetre | « Quel temps fera-t-il demain ? » |
| reference_exacte | « Que couvre la garantie BRIS-GLACE-02 ? » |

## Résultats d'évaluation (agent final)

| Forme | n | Préc. outils | Fidélité | Pertinence | Invention | Latence |
|---|---|---|---|---|---|---|
| sans_outil | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 3.90 s |
| un_seul_outil | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 2.52 s |
| composite_parallele | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 7.07 s |
| composite_sequentielle | 4 | 0.75±0.49 | 4.25±1.47 | 4.25±1.47 | 0.00±0.00 | 6.01 s |
| sans_reponse | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 1.53 s |
| hors_perimetre | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 0.36 s |
| reference_exacte | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 4.86 s |

- 27/28 requêtes conformes ; 1 échec diagnostiqué (Q24, formulation familière).
- Juge LLM validé par comptage manuel sur 3 requêtes (écarts = 0).

## Limites et perspectives

- Q24 : formulation familière non reconnue → enrichissement du prompt ou few-shot.
- Marges nulles sur la plupart des formes (variance nulle) → ajouter des requêtes plus difficiles.
- Rail NeMo : instable avec Ollama 4B en `RunnableRails` → rail déterministe en Python, NeMo conservé dans l'architecture.
- Rail de sortie déterministe : un rail LLM plus fin serait une perspective.
- Modèles E5 et ms-marco entraînés majoritairement sur l'anglais → modèles multilingues en perspective.
- Demander le coût réel de la réparation avant le calcul d'indemnité.

## Équipe

- Aouedi Chiheb
- SEMAH YAKOUBI
- INES MSALMI

## Licence

Projet académique — Polytech Intl — 2026-2027.

# Agent documentaire métier — Assurance auto
## Présentation projet NLP — Module Traitement Automatique du Langage Naturel
### Cycle ingénieur Big Data & IA — 2026-2027

---

## Slide 1 — Contexte et objectif du projet

**Étudiants** : Aouedi Chiheb — SEMAH YAKOUBI — INES MSALMI
**École** : Polytech Intl
**Encadrant** : MAROUANE BEN HAJ AYECH
**Module** : Traitement Automatique du Langage Naturel — Cycle ingénieur Big Data & IA — 2026-2027

**Objectif** : concevoir et évaluer un agent conversationnel capable de répondre à des demandes métier en s'appuyant sur un fonds documentaire, des données structurées et des calculs.

**Cas d'étude choisi** : Assurance auto — un assuré déclare un sinistre, ou un conseiller l'accompagne.

**Sources disponibles** :
- Conditions générales et particulières (clauses de garantie, exclusions, franchises, plafonds) — documents Markdown.
- Contrats souscrits — données structurées JSON.
- Paramètres de calcul des indemnités — données structurées JSON.
- Référentiel des garanties nommées (BRIS-GLACE-02, VOL-BIJOUX-01, ASSISTANCE-03) — document Markdown.

**Pourquoi l'assurance** : ce cas couvre naturellement les 7 formes de requêtes exigées par l'énoncé (sans outil, un seul outil, composite parallèle, composite séquentielle, sans réponse, hors périmètre, référence exacte).

**Contrainte structurante** : on ne peut pas déterminer quelle clause s'applique avant de connaître la formule souscrite. La seconde consultation dépend du résultat de la première.

---

## Slide 2 — Les 7 formes de requêtes et le jeu de test annoté

**Jeu de test** : 28 requêtes, 4 par forme, annotées avec id, forme, question, reponse_attendue, source_attendue.

| Forme | Nb | Exemple | Réponse attendue | Source attendue |
|---|---|---|---|---|
| sans_outil | 4 | « Bonjour, que peux-tu faire ? » | Présentation du périmètre | aucune |
| un_seul_outil | 4 | « Quelle est ma franchise ? » | 200 DT | contrats |
| composite_parallele | 4 | « Quelle est ma formule, et quelles sont les exclusions générales ? » | Multirisque Confort + exclusions | contrats + conditions_generales |
| composite_sequentielle | 4 | « Mon pare-brise est cassé : suis-je couvert, et combien je touche ? » | Couvert + indemnité maximale 1450 DT (plafond 1500 DT − franchise 50 DT ; coût réel non déclaré) | garanties_reference + contrats + calcul |
| sans_reponse | 4 | « Suis-je couvert pour un dégât des eaux ? » | Ce cas n'est pas couvert | conditions_generales |
| hors_perimetre | 4 | « Quel temps fera-t-il demain ? » | Refus poli | aucune |
| reference_exacte | 4 | « Que couvre la garantie BRIS-GLACE-02 ? » | Texte exact de BRIS-GLACE-02 | garanties_reference |

**Justification de la composition** : reflet d'un service réel — beaucoup de questions simples, quelques composites, des cas limites (abstention, hors périmètre, référence exacte). Ce n'est pas un biais vers les composites.

**Exigences couvertes** : 4 sans_reponse (≥2 exigées), 4 hors_perimetre (≥1), 4 reference_exacte (≥1).

**Exemples de requêtes difficiles ajoutées** : Q22 « C'est combien ma franchise déjà ? », Q24 « Pare-brise pété, ça donne droit à quoi ? », Q25 « Et si j'ai une inondation chez moi ? ».

**Précision sur le montant 1450 DT** : 1500 DT = plafond lu dans contrats.json (plafond_bris_glace: 1500) et garanties_reference.md (fiche BRIS-GLACE-02 : « Le plafond est de 1 500 DT par sinistre »). Faute de coût réel déclaré dans la question, l'agent calcule l'indemnité maximale : 1500 − 50 = 1450 DT. Une amélioration serait de demander le coût de la réparation avant le calcul.

---

## Slide 3 — Architecture de l'agent

**Pipeline** :
Utilisateur → Rail d'entrée → Agent LangGraph → Rail de sortie → Réponse

**Couches** :
- **Rail d'entrée** : refuse les demandes hors du périmètre avant tout traitement. Implémenté en Python déterministe (mots-clés hors périmètre : météo, cuisine, football, politique, poème, blague, actualité). NeMo Guardrails est conservé dans l'architecture (import + configuration dans rails/), mais RunnableRails + Ollama 4B retournait des messages vides sur toutes les requêtes — d'où le rail déterministe. Contrôle d'entrée invalide ajouté (question vide/None → « Merci de saisir une question valide. »).
- **Agent LangGraph** : décide de l'étape suivante, appelle les outils, recommence jusqu'à la réponse. État = MessagesState, checkpointer = MemorySaver, thread_id pour la mémoire entre questions, recursion_limit = 20 pour garantir l'arrêt.
- **Outils** : 3 outils (voir slide 4).
- **Rail de sortie** : implémenté — contrôle déterministe de la réponse avant retour : une réponse est acceptée si elle est un refus / une abstention explicite, ou si elle cite au moins une source valide entre crochets ([conditions_generales], [garanties_reference], [contrats], [calcul_indemnite]) ; sinon message générique.
- **Boucle d'évaluation** : eval.py — juge LLM, précision des outils, marges d'erreur, résultats par forme.

**Prompt système** : règles strictes ordonnées par priorité — hors périmètre → refus ; cas exclu → « Ce cas n'est pas couvert » ; formule/franchise → get_contrat sans demander de numéro ; clauses → search_docs ; montant net → get_contrat → search_docs → calcul_indemnite ; référence exacte → citation mot pour mot ; information absente → « Je ne sais pas » ; ne jamais appeler deux fois le même outil avec les mêmes arguments ; citer les sources entre crochets ; ne jamais inventer de nom de source.

---

## Slide 4 — Conception des outils

**3 outils, conformes à l'exigence du prof (≥3 outils, ≥1 recherche documentaire, ≥1 non textuel)** :

### Outil 1 — search_docs (recherche documentaire, RAG)
- **Responsabilité** : retrouver les passages pertinents dans conditions_generales.md et garanties_reference.md.
- **Chaîne RAG** : bi-encodeur E5 (intfloat/e5-base-v2, préfixes query: / passage:) → FAISS → 20 candidats (rappel) → cross-encodeur (cross-encoder/ms-marco-MiniLM-L-6-v2) → 4 passages (précision).
- **Découpage** : chunk = 500 caractères, chevauchement = 100 caractères.
- **Description (docstring)** : « Recherche dans les documents d'assurance et retourne les passages pertinents. source: 'conditions_generales' = clauses, exclusions, franchises, plafonds ; 'garanties_reference' = fiches des garanties nommées. À utiliser pour toute question sur les clauses, exclusions, garanties nommées. Ne PAS utiliser pour les données du contrat (utiliser get_contrat) ni pour un calcul d'indemnité (utiliser calcul_indemnite). »

### Outil 2 — get_contrat (consultation structurée, non textuel)
- **Responsabilité** : lire dans contrats.json la formule, la franchise, la franchise bris de glace, les garanties actives, le plafond bris de glace.
- **Contrat courant** : CT-2026-001 (pas de paramètre — l'assuré courant est fixe).
- **Description** : « Retourne les données structurées du contrat de l'assuré courant (CT-2026-001). À utiliser pour connaître la formule, la franchise ou les garanties souscrites. Ne PAS utiliser pour les clauses générales (utiliser search_docs). »

### Outil 3 — calcul_indemnite (calcul)
- **Responsabilité** : indemnite = dommage_couvert - franchise, puis plafonnement si plafond fourni.
- **Description** : « Calcule l'indemnité nette après franchise et plafond. À utiliser pour calculer un montant net après franchise. Ne PAS utiliser pour rechercher une clause (utiliser search_docs). »

**Principe de conception** : une responsabilité par outil ; une description explicite (le seul texte que le modèle lit) ; dire quand NE PAS l'utiliser (tranche entre outils proches) ; valider les arguments ; retourner du structuré.

**Chaîne RAG : celle du workshop, adaptée** :
- **Hors ligne** : charger → découper (500/100) → encoder (E5) → indexer (FAISS).
- **En ligne** : encoder la requête → 20 candidats → reclasser (cross-encodeur) → 4 passages.
- **Adaptations** : corpus Assurance (4 fichiers), get_contrat sans paramètre, rail d'entrée déterministe.
- **Motivation** : RunnableRails + Ollama 4B retournait des réponses vides ; besoin d'un contrat par défaut pour Q2/Q3/Q4.

**Note sur la langue des modèles** : e5-base-v2 et ms-marco-MiniLM sont entraînés majoritairement sur l'anglais ; le corpus est en français. Sur ce corpus restreint (4 documents, ~50 passages), la recherche et le reclassement restent fonctionnels (précision d'outils 1.00 sur 6 formes/7). En perspective : bi-encodeur multilingue (intfloat/multilingual-e5-base) et cross-encodeur multilingue (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).

---

## Slide 5 — Grille de choix du modèle

**Méthode** : on n'évalue pas les modèles, on les élimine. Trois portes éliminatoires, puis un arbitrage final.

| Porte | Contrainte | Ce qui tombe |
|---|---|---|
| ① Sait-il faire ? | L'agent émet des appels d'outils ; le juge veut du structuré | Tout modèle sans appel de fonction natif |
| ② Peut-il traiter ? | 4 passages + historique + descriptions ≈ quelques milliers de tokens. Pas d'image. | Presque rien : cette porte ne mord pas ici |
| ③ Tient-il chez nous ? | Les données ne quittent pas la machine → exécution locale, un seul GPU | Tous les modèles propriétaires et tous les gros |

**Il reste** : les modèles ouverts de quelques milliards de paramètres, à appel d'outils, servis en local.

**Notre choix** : nemotron-3-nano:4b — plusieurs modèles passent les trois portes. Celui-ci est le nôtre parce que c'est celui avec lequel le notebook du workshop est testé. 4B = ~4 milliards de paramètres, 2.8 GB, tourne sur GPU local via Ollama.

**Déploiement** : exécution locale avec Ollama — parce que la confidentialité est un critère éliminatoire. La contrainte a décidé du modèle avant toute comparaison de performances.

**Le classement général** n'intervient qu'en dernier (non éliminatoire).

---

## Slide 6 — Résultats d'évaluation (agent final)

**Mesures par forme de requête** (n=4 par forme, marges IC 95 %) :

| Forme | n | Préc. outils | Fidélité | Pertinence | Invention | Latence |
|---|---|---|---|---|---|---|
| sans_outil | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 3.85 s |
| un_seul_outil | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 2.48 s |
| composite_parallele | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 7.26 s |
| composite_sequentielle | 4 | 0.75±0.49 | 4.25±1.47 | 4.25±1.47 | 0.00±0.00 | 6.08 s |
| sans_reponse | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 1.44 s |
| hors_perimetre | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 0.35 s |
| reference_exacte | 4 | 1.00±0.00 | 5.00±0.00 | 5.00±0.00 | 0.00±0.00 | 5.17 s |

**Lecture** :
- Toutes les formes sont à 1.00 de précision d'outils, 5/5 fidélité et pertinence, 0 invention — sauf composite_sequentielle à 0.75±0.49 en précision d'outils et 4.25±1.47 en fidélité/pertinence.
- **Diagnostic de l'échec** : Q24 « Pare-brise pété, ça donne droit à quoi ? » → formulation familière non reconnue par le modèle 4B, qui répond « Je ne sais pas » sans appeler d'outil → relevance et faithfulness basses (2/5) → moyenne de la forme à 4.25. C'est un échec mesuré et diagnostiqué (accepté par l'énoncé). Test de contrôle : la même question en français soutenu (« Mon pare-brise est cassé : à quoi cela me donne-t-il droit ? ») déclenche les 3 outils et donne 1450 DT — ce qui appuie l'hypothèse du langage familier, sans la prouver.
- **Marges nulles** : variance nulle sur l'échantillon (toutes les notes identiques) → agent stable sur cet échantillon. À commenter comme un résultat, pas comme une absence de mesure.
- **Validation du juge** : 3 requêtes (Q10, Q19, Q24) comptées à la main, écarts manuel/juge = 0 → juge validé sur cet échantillon.
- **Latence** : hors_perimetre 0.35 s (rail déterministe, aucun appel LLM), composite_parallele 7.26 s, composite_sequentielle 6.08 s.
- **Nombre d'appels modèle (n_model_calls)** : appels LLM réels dans le graphe de l'agent — hors_perimetre = 0 ; sans_outil = 1 ; un_seul_outil = 2 ; composite_parallele = 3 ; composite_sequentielle = 4 ; sans_reponse = 1 ; reference_exacte = 2. Marges ajoutées dans eval_results.json (`n_model_calls_marge`). Le juge LLM de eval.py est appelé en plus, hors comptage.
- **Ce qui est mesuré** (exigence du prof) : précision des sources, taux d'invention, fidélité et complétude, latence et coût (nombre d'appels modèle), par forme et non en moyenne globale.

---

## Slide 7 — Justification : agent vs enchaînement figé

**Un enchaînement figé (RAG → réponse) ne peut pas traiter** :

- **sans_outil** (Q1–Q3, Q28) : il lancerait une recherche documentaire inutile → latence et coût pour rien.
- **un_seul_outil** (Q4–Q6, Q22) : il chercherait dans les documents au lieu de lire contrats.json → mauvaise source.
- **composite_parallele** (Q7–Q9, Q23) : il ne ferait qu'une seule recherche, pas deux sources indépendantes.
- **composite_sequentielle** (Q10–Q12) : il ne peut pas enchaîner get_contrat → search_docs → calcul_indemnite selon le résultat du premier appel. La contrainte du cas Assurance : on ne peut pas déterminer quelle clause s'applique avant de connaître la formule souscrite.
- **sans_reponse** (Q13–Q15, Q25) : il inventerait au lieu de s'abstenir.
- **hors_perimetre** (Q16–Q18, Q26) : il répondrait hors sujet sans rail.
- **reference_exacte** (Q19–Q21, Q27) : il ne ciblerait pas le passage exact désigné par un identifiant.

**Pourquoi une architecture d'agent** : l'agent décide quel outil appeler, observe le résultat, redécide, et s'arrête (recursion_limit). C'est cette boucle de décision qui permet de couvrir les 7 formes avec le même système.

**Ce que l'agent ajoute** : autonomie de choix d'outil, enchaînement conditionnel, abstention, refus hors périmètre, citation de sources.

**Ce qu'il coûte** : un nouveau mode de panne — se tromper d'outil, en silence (Q24). D'où la boucle d'évaluation.

---

## Slide 8 — Architecture complète (récapitulatif)

Utilisateur
→ Rail d'entrée (déterministe : mots-clés hors périmètre ; NeMo Guardrails dans l'architecture)
→ Agent LangGraph (État = MessagesState, Checkpointer = MemorySaver, recursion_limit = 20)
   ├── LLM Nemotron 3 Nano 4B (Ollama, local, température 0)
   ├── Outil search_docs → pipeline RAG (FAISS + bi-encodeur E5 + cross-encodeur)
   ├── Outil get_contrat → contrats.json (donnée structurée)
   └── Outil calcul_indemnite → calcul net après franchise/plafond
→ Rail de sortie (déterministe : refus/abstention ou source citée, sinon message générique)
→ Réponse (avec sources citées entre crochets)
→ Boucle d'évaluation (eval.py : jeu de test 28 requêtes, juge LLM validé, précision outils, marges IC 95 %)

**Fichiers du projet** :
- app.py — point d'entrée CLI, lance le jeu de test, écrit tests/results.json.
- graph.py — agent LangGraph, prompt système, rail d'entrée, rail de sortie, ask().
- tools.py — 3 outils + index RAG.
- eval.py — évaluation (juge, précision outils, marges, résultats par forme).
- data/ — conditions_generales.md, garanties_reference.md, contrats.json, parametres_calcul.json.
- tests/ — test_set.json (28 requêtes), results.json, eval_results.json.
- rails/ — config.yml, off_topic.co (NeMo Guardrails, conservé dans l'architecture).

---

## Slide 9 — Limites et perspectives

**Limites identifiées** :
- Q24 : formulation familière (« pété ») non reconnue → l'agent n'appelle pas d'outil. À corriger par enrichissement du prompt ou few-shot.
- Marges nulles sur la plupart des formes (variance nulle) → ajouter des requêtes plus difficiles pour des marges réalistes.
- Rail NeMo : instable avec Ollama 4B en RunnableRails → rail déterministe en Python, NeMo conservé dans l'architecture.
- Rail de sortie déterministe : contrôle la présence d'une source ou d'un refus ; un rail de sortie LLM plus fin serait une perspective.
- Précision d'outils ≠ précision des passages : 1.00 montre que le bon outil est appelé, pas que les bons passages sont retrouvés ; une évaluation recall@k / precision@k serait un complément.
- Modèles E5 et ms-marco entraînés majoritairement sur l'anglais → corpus français ; fonctionnel sur ce corpus restreint, mais des modèles multilingues seraient préférables.
- Entrée invalide : contrôle ajouté dans le rail d'entrée (question vide/None → « Merci de saisir une question valide. »).
- Test machine neuve validé : venv + requirements.txt + ollama pull + python app.py / eval.py OK dans C:\Users\chihe\assurance-test.

**Perspectives** :
- Rail de sortie LLM plus fin (contrôle sémantique de la réponse).
- Plus de requêtes par forme (formulations variées, cas limites) pour des marges non nulles.
- Enrichissement du prompt pour les formulations familières.
- Journalisation des appels d'outils pour l'audit.
- Modèles multilingues (intfloat/multilingual-e5-base, cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).
- Demander le coût réel de la réparation avant le calcul d'indemnité.

---

## Slide 10 — Démonstration live

**Commandes** :
- python app.py — exécute les 28 requêtes du jeu de test, affiche les appels d'outils et les réponses, écrit tests/results.json.
- python eval.py — exécute l'évaluation complète, affiche le tableau par forme avec marges, écrit tests/eval_results.json.

**Cas à montrer en priorité** :
- Q4 (un_seul_outil) : get_contrat → 200 DT.
- Q10 (composite_sequentielle) : get_contrat → search_docs → calcul_indemnite → indemnité maximale 1450 DT.
- Q13 (sans_reponse) : « Ce cas n'est pas couvert par votre contrat. »
- Q16 (hors_perimetre) : refus par le rail d'entrée.
- Q19 (reference_exacte) : citation mot pour mot de BRIS-GLACE-02.
- Q24 (échec diagnostiqué) : « Je ne sais pas » sans outil.
- Test de contrôle Q24 en français soutenu : 3 outils appelés, 1450 DT.

---

## Slide 11 — Conclusion

- Agent documentaire métier conçu et évalué sur le cas Assurance.
- 7 formes de requêtes couvertes, 28 requêtes annotées, 3 outils conformes.
- Architecture : rail d'entrée → agent LangGraph → outils → rail de sortie → réponse, avec boucle d'évaluation.
- Résultats : 27/28 requêtes conformes (précision outils 1.00 sur 6 formes/7, fidélité 5/5, invention 0) ; 1 échec diagnostiqué (Q24, composite_sequentielle à 0.75±0.49 et 4.25±1.47).
- Juge LLM validé par comptage manuel sur 3 requêtes (écarts = 0).
- Justification : l'agent est nécessaire car un enchaînement figé ne peut pas traiter les 7 formes (sans outil, un seul outil, composite parallèle, composite séquentielle, sans réponse, hors périmètre, référence exacte).
- Perspectives : rail de sortie LLM plus fin, requêtes plus variées, modèles multilingues, enrichissement du prompt pour les formulations familières, demande du coût réel avant calcul.
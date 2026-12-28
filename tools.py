"""
tools.py — Outils de l'agent assurance.

Trois outils :
1. search_docs      : recherche documentaire (RAG : FAISS + bi-encodeur + cross-encodeur)
2. get_contrat      : consultation d'une donnée structurée (contrat de l'assuré)
3. calcul_indemnite : calcul de l'indemnité nette après franchise et plafond
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import CrossEncoder

# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
EMBED_MODEL = "intfloat/e5-base-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE, CHUNK_OVERLAP = 500, 100
TOP_K_RETRIEVE = 20
TOP_N_RERANK = 4

# ---------------------------------------------------------------
# Index RAG (hors ligne)
# ---------------------------------------------------------------
_embedder = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
)

_docs: list[Document] = []
for _p in sorted(DATA_DIR.glob("*.md")):
    _docs.append(Document(page_content=_p.read_text(encoding="utf-8"),
                          metadata={"source": _p.stem}))

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
_chunks = _splitter.split_documents(_docs)

_vectorstore = FAISS.from_documents(_chunks, _embedder)

_reranker = CrossEncoder(RERANK_MODEL)


def _retrieve_and_rerank(query: str, source: str | None = None) -> list[Document]:
    """Recherche : 20 candidats (rappel) puis reclassement cross-encodeur (précision)."""
    filt = {"source": source} if source else None
    candidates = _vectorstore.similarity_search(query, k=TOP_K_RETRIEVE, filter=filt)
    scores = _reranker.predict([(query, d.page_content) for d in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])[:TOP_N_RERANK]
    return [
        Document(
            page_content=d.page_content,
            metadata={**d.metadata, "relevance_score": float(s)},
        )
        for d, s in ranked
    ]


def _format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata['source']}] {d.page_content}" for d in docs
    )


# ---------------------------------------------------------------
# Outil 1 — Recherche documentaire (RAG)
# ---------------------------------------------------------------
@tool
def search_docs(
    query: str,
    source: Literal["conditions_generales", "garanties_reference"] | None = None,
) -> str:
    """Recherche dans les documents d'assurance et retourne les passages pertinents.

    source:
      - 'conditions_generales' : clauses de garantie, exclusions, franchises, plafonds
      - 'garanties_reference'  : fiches des garanties nommées (BRIS-GLACE-02, etc.)
      - None                   : cherche dans tous les documents

    À utiliser pour toute question sur les clauses, exclusions, garanties nommées.
    Ne PAS utiliser pour les données du contrat de l'assuré (utiliser get_contrat)
    ni pour un calcul d'indemnité (utiliser calcul_indemnite).
    """
    docs = _retrieve_and_rerank(query, source)
    return _format_docs(docs)


# ---------------------------------------------------------------
# Outil 2 — Consultation structurée (contrat)
# ---------------------------------------------------------------
_CONTRATS = json.loads(
    (DATA_DIR / "contrats.json").read_text(encoding="utf-8")
)["contrats"]

_PARAMS = json.loads(
    (DATA_DIR / "parametres_calcul.json").read_text(encoding="utf-8")
)


@tool
def get_contrat() -> str:
    """Retourne les données structurées du contrat de l'assuré courant (CT-2026-001).
    Contient : formule souscrite, montant de la franchise, franchise bris de glace,
    garanties actives, plafond bris de glace.
    À utiliser pour connaître la formule, la franchise ou les garanties souscrites.
    Ne PAS utiliser pour les clauses générales (utiliser search_docs)."""
    c = _CONTRATS[0]
    return json.dumps(c, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------
# Outil 3 — Calcul (indemnité nette)
# ---------------------------------------------------------------
@tool
def calcul_indemnite(
    dommage_couvert: float,
    franchise: float,
    plafond: float | None = None,
) -> str:
    """Calcule l'indemnité nette après franchise et plafond.

    Formule : indemnite = dommage_couvert - franchise, puis plafonnée si plafond fourni.
    À utiliser pour calculer un montant net après franchise.
    Ne PAS utiliser pour rechercher une clause (utiliser search_docs).
    """
    if dommage_couvert < 0 or franchise < 0:
        return json.dumps(
            {
                "erreur": "Valeurs invalides : dommage_couvert et franchise doivent être positifs.",
                "dommage_couvert": dommage_couvert,
                "franchise": franchise,
            },
            ensure_ascii=False,
            indent=2,
        )

    net = dommage_couvert - franchise
    if net < 0:
        net = 0.0
    if plafond is not None and net > plafond:
        net = float(plafond)
    return json.dumps(
        {
            "dommage_couvert": dommage_couvert,
            "franchise": franchise,
            "plafond": plafond,
            "indemnite_nette": net,
            "devise": _PARAMS.get("devise", "DT"),
        },
        ensure_ascii=False,
        indent=2,
    )


# ---------------------------------------------------------------
# Liste des outils exposés à l'agent
# ---------------------------------------------------------------
tools = [search_docs, get_contrat, calcul_indemnite]
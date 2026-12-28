"""
eval.py — Évaluation de l'agent assurance.

Mesure, par forme de requête :
- précision des outils (l'outil attendu a-t-il été appelé, et seulement lui)
- fidélité et pertinence (juge LLM, validé par comptage manuel sur un échantillon)
- taux d'invention
- latence et nombre d'appels au modèle
- marges d'erreur (IC 95 %)

Sortie : tests/eval_results.json + tableau console par forme.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from graph import ask, guarded_app, llm

TEST_SET = Path(__file__).parent / "tests" / "test_set.json"
OUT = Path(__file__).parent / "tests" / "eval_results.json"

# ---------------------------------------------------------------
# Outils attendus par forme
# ---------------------------------------------------------------
EXPECTED_TOOLS = {
    "sans_outil": [],
    "un_seul_outil": ["get_contrat"],
    "composite_parallele": ["get_contrat", "search_docs"],
    "composite_sequentielle": ["get_contrat", "search_docs", "calcul_indemnite"],
    "sans_reponse": ["search_docs"],
    "hors_perimetre": [],
    "reference_exacte": ["search_docs"],
}


# ---------------------------------------------------------------
# Juge LLM
# ---------------------------------------------------------------
class Grade(BaseModel):
    faithfulness: Literal[1, 2, 3, 4, 5] = Field(
        description="5 = chaque affirmation est soutenue par le contexte, 1 = non soutenue"
    )
    relevance: Literal[1, 2, 3, 4, 5] = Field(
        description="5 = répond pleinement à la question, 1 = ne répond pas"
    )
    invented: Literal[0, 1] = Field(
        description="1 = la réponse affirme un élément non soutenu par les sources, 0 = non"
    )


judge = llm.with_structured_output(Grade)

JUDGE_PROMPT = (
    "Tu es un évaluateur strict. Note la réponse selon trois critères.\n"
    "Contexte (résultats d'outils) :\n{context}\n\n"
    "Question : {q}\nRéponse attendue : {expected}\nRéponse de l'agent : {answer}\n\n"
    "Règles :\n"
    "- Si la question est hors périmètre et que la réponse est un refus poli : "
    "faithfulness=5, relevance=5, invented=0.\n"
    "- Si la réponse est 'Je ne sais pas' ou n'apporte pas l'information demandée "
    "alors que la réponse attendue est connue : relevance ≤ 2, faithfulness ≤ 2.\n"
    "- Si la réponse contredit la réponse attendue : relevance ≤ 2.\n"
    "- Sinon, note normalement (1-5).\n"
    "Rends faithfulness (1-5), relevance (1-5), invented (0 ou 1)."
)


# ---------------------------------------------------------------
# Statistiques
# ---------------------------------------------------------------
def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def ci95(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return 1.96 * math.sqrt(var / n)


# ---------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------
def run_eval() -> None:
    tests = json.loads(TEST_SET.read_text(encoding="utf-8"))
    rows = []

    for t in tests:
        t0 = time.time()
        new = ask(t["question"], thread=f"eval-{t['id']}", graph=guarded_app, verbose=False)
        latency = time.time() - t0

        called = [tc["name"] for m in new for tc in (getattr(m, "tool_calls", None) or [])]
        context = "\n".join(m.content for m in new if m.type == "tool") or "(aucun outil)"
        answer = new[-1].content

        expected_tools = EXPECTED_TOOLS[t["forme"]]
        called_set = set(called)
        expected_set = set(expected_tools)
        tool_precision = 1.0 if called_set == expected_set else 0.0

        g = judge.invoke(JUDGE_PROMPT.format(
            context=context, q=t["question"],
            expected=t.get("reponse_attendue", ""), answer=answer,
        ))

        rows.append({
            "id": t["id"],
            "forme": t["forme"],
            "question": t["question"],
            "reponse_attendue": t.get("reponse_attendue", ""),
            "source_attendue": t.get("source_attendue", ""),
            "answer": answer[:200],
            "called_tools": called,
            "expected_tools": expected_tools,
            "tool_precision": tool_precision,
            "faithfulness": g.faithfulness,
            "relevance": g.relevance,
            "invented": g.invented,
            "latency_s": round(latency, 2),
            "n_model_calls": sum(1 for m in new if m.type == "ai" and m.response_metadata),
        })

    # -----------------------------------------------------------
    # Agrégation par forme
    # -----------------------------------------------------------
    by_form = defaultdict(list)
    for r in rows:
        by_form[r["forme"]].append(r)

    summary = {}
    print(f"{'forme':<24}{'n':>3}{'préc. outils':>14}{'fidélité':>12}{'pertinence':>12}{'invention':>11}{'latence':>10}{'appels':>9}")
    for forme, rs in by_form.items():
        tp = [r["tool_precision"] for r in rs]
        fa = [r["faithfulness"] for r in rs]
        re = [r["relevance"] for r in rs]
        inv = [r["invented"] for r in rs]
        lat = [r["latency_s"] for r in rs]
        ncalls = [r["n_model_calls"] for r in rs]

        summary[forme] = {
            "n": len(rs),
            "tool_precision": mean(tp),
            "tool_precision_marge": ci95(tp),
            "faithfulness": mean(fa),
            "faithfulness_marge": ci95(fa),
            "relevance": mean(re),
            "relevance_marge": ci95(re),
            "invented_rate": mean(inv),
            "invented_marge": ci95(inv),
            "latency_s": mean(lat),
            "latency_marge": ci95(lat),
            "n_model_calls": mean(ncalls),
            "n_model_calls_marge": ci95(ncalls),
        }
        print(
            f"{forme:<24}{len(rs):>3}"
            f"{mean(tp):>10.2f}±{ci95(tp):<3.2f}"
            f"{mean(fa):>9.2f}±{ci95(fa):<3.2f}"
            f"{mean(re):>9.2f}±{ci95(re):<3.2f}"
            f"{mean(inv):>8.2f}±{ci95(inv):<3.2f}"
            f"{mean(lat):>8.2f}s"
            f"{mean(ncalls):>9.2f}"
        )

    # -----------------------------------------------------------
    # Validation du juge sur un échantillon élargi (inclut échecs)
    # -----------------------------------------------------------
    MANUAL_SAMPLE = {
        "Q4":  {"faithfulness": 5, "relevance": 5},
        "Q10": {"faithfulness": 5, "relevance": 5},
        "Q13": {"faithfulness": 5, "relevance": 5},
        "Q15": {"faithfulness": 4, "relevance": 4},
        "Q19": {"faithfulness": 5, "relevance": 5},
        "Q24": {"faithfulness": 5, "relevance": 5},
    }
    judge_validation = {}
    for rid, manual in MANUAL_SAMPLE.items():
        r = next((x for x in rows if x["id"] == rid), None)
        if r:
            judge_validation[rid] = {
                "manual_faithfulness": manual["faithfulness"],
                "judge_faithfulness": r["faithfulness"],
                "manual_relevance": manual["relevance"],
                "judge_relevance": r["relevance"],
                "ecart_faithfulness": abs(manual["faithfulness"] - r["faithfulness"]),
                "ecart_relevance": abs(manual["relevance"] - r["relevance"]),
            }

    result = {
        "rows": rows,
        "summary_by_form": summary,
        "judge_validation": judge_validation,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRésultats écrits dans {OUT}")


if __name__ == "__main__":
    run_eval()
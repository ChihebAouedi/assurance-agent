"""
app.py — Point d'entrée CLI de l'agent assurance.

Lance l'agent gardé (rail d'entrée NeMo + LangGraph) et démontre les 7 formes
de requêtes du jeu de test.
"""

from __future__ import annotations

import json
from pathlib import Path

from graph import ask, app , guarded_app

TEST_SET = Path(__file__).parent / "tests" / "test_set.json"


def run_test_set() -> None:
    """Exécute le jeu de test complet et affiche les résultats par forme."""
    tests = json.loads(TEST_SET.read_text(encoding="utf-8"))
    results = []

    for t in tests:
        print("=" * 70)
        print(f"[{t['id']}] forme={t['forme']}")
        print(f"Q: {t['question']}")
        new = ask(t["question"], thread=f"test-{t['id']}", graph=guarded_app, verbose=True)
        called = [
            tc["name"]
            for m in new
            for tc in (getattr(m, "tool_calls", None) or [])
        ]
        results.append({
            "id": t["id"],
            "forme": t["forme"],
            "outils_appeles": called,
            "reponse": new[-1].content,
        })

    out = Path(__file__).parent / "tests" / "results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRésultats écrits dans {out}")


def interactive() -> None:
    """Mode interactif : une question à la fois, mémoire par thread_id."""
    print("Agent assurance — tape 'quit' pour quitter.")
    while True:
        q = input("\nVous : ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        ask(q, thread="cli-user", graph=guarded_app, verbose=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive()
    else:
        run_test_set()
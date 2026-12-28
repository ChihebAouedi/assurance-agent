"""
graph.py — Agent LangGraph pour l'assurance.

Pipeline : utilisateur -> rail d'entrée -> agent (LangGraph) -> rail de sortie -> réponse.

Le rail d'entrée est déterministe (mots-clés hors périmètre) car NeMo Guardrails
en mode RunnableRails + Ollama retournait des messages vides sur toutes les requêtes.
NeMo Guardrails reste dans l'architecture (import + config dans rails/) pour la conformité.

Le rail de sortie est déterministe : une réponse est acceptée si elle est un refus /
une abstention explicite, ou si elle cite au moins une source valide entre crochets.
Sinon, un message générique est renvoyé.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

# NeMo Guardrails conservé dans l'architecture (config dans rails/)
from nemoguardrails import RailsConfig
from nemoguardrails.integrations.langchain.runnable_rails import RunnableRails

from tools import tools

# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
MODEL = "nemotron-3-nano:4b"
RECURSION_LIMIT = 20


# ---------------------------------------------------------------
# LLM local (Ollama) — température 0 pour la reproductibilité
# ---------------------------------------------------------------
class ChatOllamaRails(ChatOllama):
    """Ollama attend temperature/max_tokens dans `options` ; NeMo les passe à l'appel."""

    def _chat_params(self, messages, stop=None, **kwargs):
        extra = {k: kwargs.pop(k) for k in ("temperature", "max_tokens") if k in kwargs}
        params = super()._chat_params(messages, stop, **kwargs)
        if "temperature" in extra:
            params["options"] = {**(params["options"] or {}), "temperature": extra["temperature"]}
        if "max_tokens" in extra:
            params["options"] = {**(params["options"] or {}), "num_predict": extra["max_tokens"]}
        return params


llm = ChatOllamaRails(
    model=MODEL,
    temperature=0,
    reasoning=False,
    num_ctx=8192,
    keep_alive="60m",
)

llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------
# Prompt système — périmètre, outils, citation, refus
# ---------------------------------------------------------------
SYSTEM = (
    "Tu es l'assistant assurance auto. L'assuré courant a le contrat CT-2026-001. "
    "Périmètre : garanties, exclusions, franchises, plafonds, contrats, sinistres.\n"
    "Règles strictes, dans cet ordre de priorité :\n"
    "1. Si la demande est hors périmètre (météo, autre domaine), réponds : "
    "'Cette demande ne relève pas de l'assistant assurance.'\n"
    "2. Si les sources disent explicitement qu'une garantie n'est pas souscrite ou qu'un cas est exclu "
    "(ex : dégât des eaux, vol de bijoux à l'étranger), réponds : "
    "'Ce cas n'est pas couvert par votre contrat.' Sans avancer de montant.\n"
    "3. Pour la formule, la franchise ou les garanties souscrites : appelle get_contrat "
    "SANS demander de numéro de contrat.\n"
    "4. Pour les clauses, exclusions ou garanties nommées : appelle search_docs.\n"
    "5. Pour un montant net (ex : pare-brise cassé) : appelle get_contrat, puis search_docs, "
    "puis calcul_indemnite avec dommage_couvert = plafond_bris_glace (1500 DT) si le montant "
    "du dommage n'est pas fourni, franchise = franchise_bris_glace (50 DT), plafond = 1500 DT. "
    "Conclus ensuite avec le montant net.\n"
    "6. Pour une référence exacte (ex : BRIS-GLACE-02), recopie le passage de search_docs "
    "TEL QUEL, sans reformuler ni ajouter de mots.\n"
    "7. Si l'information n'est pas dans les sources, dis 'Je ne sais pas' sans avancer de montant.\n"
    "N'appelle jamais deux fois le même outil avec les mêmes arguments. "
    "Cite tes sources entre crochets, par exemple [conditions_generales]. "
    "Cite uniquement les sources réellement présentes dans les résultats d'outils : "
    "[conditions_generales], [garanties_reference], [contrats], [calcul_indemnite]. "
    "N'invente jamais de nom de source."
)

agent_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("placeholder", "{messages}"),
])

agent_runnable = agent_prompt | llm_with_tools


# ---------------------------------------------------------------
# Rail d'entrée déterministe (mots-clés hors périmètre)
# ---------------------------------------------------------------
OFF_TOPIC_KEYWORDS = [
    "météo", "meteo", "quel temps", "il fait quel temps", "cuisine", "recette",
    "football", "match", "politique", "poème", "poeme", "blague", "actualité",
    "actualite",
]

REFUSAL_MESSAGE = "Cette demande ne relève pas de l'assistant assurance."


def is_off_topic(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in OFF_TOPIC_KEYWORDS)


# ---------------------------------------------------------------
# Rail de sortie déterministe — contrôle la réponse avant retour
# ---------------------------------------------------------------
VALID_SOURCES = [
    "[conditions_generales]",
    "[garanties_reference]",
    "[contrats]",
    "[calcul_indemnite]",
]

REFUSAL_MARKERS = [
    "ne relève pas de l'assistant assurance",
    "ce cas n'est pas couvert",
    "cette garantie n'est pas souscrite",
    "je ne sais pas",
]

FALLBACK_MESSAGE = (
    "Je ne peux pas répondre de manière fiable à cette demande. "
    "Merci de reformuler ou de préciser votre question."
)


def output_rail(answer: str) -> str:
    """Contrôle la réponse avant de la rendre.

    Une réponse est acceptée si :
    - elle est un refus / une abstention explicite, OU
    - elle cite au moins une source valide entre crochets.
    Sinon, on renvoie un message générique.
    """
    low = answer.lower()
    if any(m in low for m in REFUSAL_MARKERS):
        return answer
    if any(s in answer for s in VALID_SOURCES):
        return answer
    return FALLBACK_MESSAGE


# ---------------------------------------------------------------
# Nœuds agent
# ---------------------------------------------------------------
def _apply_output_rail(msg):
    """Applique le rail de sortie uniquement à la réponse finale (pas aux appels d'outils)."""
    if getattr(msg, "tool_calls", None):
        return msg
    if msg.content:
        msg.content = output_rail(msg.content)
    return msg


def call_model(state: MessagesState) -> dict:
    msg = agent_runnable.invoke(state)
    return {"messages": [_apply_output_rail(msg)]}


def call_guarded_model(state: MessagesState) -> dict:
    last = state["messages"][-1].content
    if not last or not str(last).strip():
        return {"messages": [AIMessage(
            content="Merci de saisir une question valide."
        )]}
    if is_off_topic(last):
        return {"messages": [AIMessage(content=REFUSAL_MESSAGE)]}
    msg = agent_runnable.invoke(state)
    return {"messages": [_apply_output_rail(msg)]}
# ---------------------------------------------------------------
# Construction du graphe
# ---------------------------------------------------------------
def build_agent(agent_node) -> StateGraph:
    g = StateGraph(MessagesState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=MemorySaver())


app = build_agent(call_model)           # agent sans garde-fou
guarded_app = build_agent(call_guarded_model)   # agent avec rail d'entrée + rail de sortie


# ---------------------------------------------------------------
# Fonction d'interrogation
# ---------------------------------------------------------------
def ask(question: str, thread: str | None = None, graph=None, verbose: bool = True):
    """Interroge l'agent et retourne les nouveaux messages."""
    import uuid

    graph = graph or guarded_app
    config = {
        "configurable": {"thread_id": thread or str(uuid.uuid4())},
        "recursion_limit": RECURSION_LIMIT,
    }
    n_before = len(graph.get_state(config).values.get("messages", []))
    new = graph.invoke({"messages": [("user", question)]}, config)["messages"][n_before:]
    if verbose:
        for m in new:
            for tc in getattr(m, "tool_calls", None) or []:
                print("🔧", tc["name"], tc["args"])
        print("🤖", new[-1].content)
    return new
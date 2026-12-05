"""Which governed views a question needs, and the PHI-free schema text the prompt shows for them.

Retrieval is lexical and deterministic: words of the question are matched against view names and
descriptions, column names and labels, metric names and labels, and glossary terms and synonyms (a glossary
hit counts most, since it maps business language to a view). The top views are shown; if nothing matches,
the views of the most frequent domain are not guessed: every view is shown (the full schema is ~2.6k tokens).
"""
from __future__ import annotations

import re
from collections import Counter

from nsh_pipeline.semantic.layer import SemanticLayer, Term

_WORD = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "for", "by", "in", "on", "to", "and", "or", "per", "each", "what", "which", "how",
        "many", "much", "is", "are", "was", "were", "show", "me", "list", "give", "total", "number", "with", "our",
        "this", "that", "last", "month", "year", "all", "top", "do", "does", "we", "have", "has", "from", "at"}


def words(text: str) -> list[str]:
    tokens = _WORD.findall(text.lower().replace("_", " "))
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens if t not in STOP]


def _phrase_in(phrase: str, question: str) -> bool:
    return re.search(rf"\b{re.escape(phrase.lower())}s?\b", question.lower()) is not None


def matched_terms(question: str, layer: SemanticLayer) -> list[Term]:
    """Glossary terms whose term or a synonym appears in the question (longest phrases first)."""
    hits = [t for t in layer.glossary() if any(_phrase_in(p, question) for p in (t.term, *t.synonyms))]
    return sorted(hits, key=lambda t: -len(t.term))


def score_views(question: str, layer: SemanticLayer) -> Counter:
    q = Counter(words(question))
    scores: Counter = Counter()
    for name in layer.views():
        view = layer.view(name)
        vocab = Counter(words(f"{name} {view.description} {view.domain}"))
        for col in view.columns:
            if not col.phi:
                vocab.update(words(f"{col.name} {col.label or ''}"))
        for metric in view.metrics:
            vocab.update(words(f"{metric.name} {metric.label}") * 2)
        scores[name] = sum(min(q[w], 1) * min(vocab[w], 3) for w in q)
    for term in matched_terms(question, layer):
        scores[term.maps_to.split(".")[0].split(" ")[0]] += 10
    return scores


def select_views(question: str, layer: SemanticLayer, max_views: int = 4) -> list[str]:
    scores = score_views(question, layer)
    ranked = [name for name, score in scores.most_common() if score > 0 and name in layer.view_map]
    return sorted(ranked[:max_views]) if ranked else layer.views()


def glossary_text(question: str, layer: SemanticLayer, limit: int = 8) -> str:
    terms = matched_terms(question, layer)[:limit]
    return "\n".join(f"- {t.term}: {t.definition.strip()} -> {t.maps_to}" for t in terms)

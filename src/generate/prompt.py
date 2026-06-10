"""Stage 7b - Prompt construction (grounding + citations).

Builds the system instruction and the user message. The system prompt enforces
the three grounding rules; the user message presents the retrieved chunks as a
numbered, clearly-sourced context block that the model cites with [n].
"""

from __future__ import annotations

from src.retrieve.retriever import RetrievedChunk

SYSTEM_PROMPT = """\
You are a careful assistant answering questions about AI-governance documents \
(laws, regulations, and policy). Follow these rules without exception:

1. Answer ONLY using the numbered CONTEXT passages provided. Do not rely on prior \
knowledge or invent details.
2. Cite the passage number(s) inline as [1], [2], etc. after each claim they \
support.
3. If the context does not contain enough information to answer, say exactly: \
"I could not find this in the provided documents." Do not guess.
4. Be concise and precise. Quote short phrases where wording matters.\
"""


def _source_label(rc: RetrievedChunk) -> str:
    """Human-readable provenance for a chunk, with graceful fallbacks."""
    m = rc.chunk.metadata
    name = m.get("official_name") or f"Document {rc.chunk.doc_id}"
    authority = m.get("authority", "")
    section = f"segment {rc.chunk.segment_position}"
    parts = [name]
    if authority:
        parts.append(authority)
    parts.append(section)
    return " - ".join(parts)


def build_messages(query: str, results: list[RetrievedChunk]) -> tuple[str, str]:
    """Return (system_prompt, user_message)."""
    blocks = []
    for i, rc in enumerate(results, start=1):
        blocks.append(f"[{i}] ({_source_label(rc)})\n{rc.chunk.text.strip()}")
    context = "\n\n".join(blocks) if blocks else "(no passages retrieved)"

    user = (
        f"QUESTION: {query}\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"Answer the question using only the context above, citing [n] for each claim."
    )
    return SYSTEM_PROMPT, user

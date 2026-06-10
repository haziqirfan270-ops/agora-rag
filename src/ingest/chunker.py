"""Stage 3 - Chunker (targeted sub-splitting).

The corpus is already segmented into legal sections, so we do NOT re-chunk
everything. We only sub-split the oversized tail (segments above
MAX_CHUNK_TOKENS) so no single chunk dilutes retrieval or dominates the LLM
context budget.

Splitting is boundary-aware: we break on the largest natural separator that
fits (paragraphs -> sentences -> whitespace) rather than slicing blindly through
a sentence. Adjacent sub-chunks share a small overlap so facts on a boundary
stay readable in both pieces.
"""

from __future__ import annotations

import re

import config
from src.ingest.loader import Chunk


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) - avoids a tokenizer dependency."""
    return len(text) // config.CHARS_PER_TOKEN


def _sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences on ., !, ? followed by whitespace."""
    parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [p for p in parts if p]


def _atomic_units(text: str, target_chars: int) -> list[str]:
    """Break text into units no larger than target_chars, preferring paragraphs,
    then sentences, then a hard whitespace split as a last resort."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= target_chars:
            units.append(para)
            continue
        # Paragraph too big -> sentences.
        for sent in _sentences(para):
            if len(sent) <= target_chars:
                units.append(sent)
            else:
                # Sentence still too big (e.g. a long enumerated list) -> hard wrap.
                words, cur = sent.split(), ""
                for w in words:
                    if cur and len(cur) + len(w) + 1 > target_chars:
                        units.append(cur)
                        cur = w
                    else:
                        cur = f"{cur} {w}".strip()
                if cur:
                    units.append(cur)
    return units


def _pack(units: list[str], target_chars: int, overlap_chars: int) -> list[str]:
    """Greedily pack units into pieces up to target_chars, carrying an overlap
    tail from the previous piece into the next for continuity."""
    pieces: list[str] = []
    cur = ""
    for unit in units:
        if cur and len(cur) + len(unit) + 1 > target_chars:
            pieces.append(cur.strip())
            tail = cur[-overlap_chars:] if overlap_chars else ""
            cur = f"{tail} {unit}".strip()
        else:
            cur = f"{cur}\n{unit}".strip() if cur else unit
    if cur.strip():
        pieces.append(cur.strip())
    return pieces


def subsplit(chunk: Chunk) -> list[Chunk]:
    """Return [chunk] if it's within budget, else several boundary-aware pieces."""
    if estimate_tokens(chunk.text) <= config.MAX_CHUNK_TOKENS:
        return [chunk]

    target_chars = config.SUBSPLIT_TOKENS * config.CHARS_PER_TOKEN
    overlap_chars = config.SUBSPLIT_OVERLAP * config.CHARS_PER_TOKEN
    units = _atomic_units(chunk.text, target_chars)
    pieces = _pack(units, target_chars, overlap_chars)

    out: list[Chunk] = []
    for k, piece in enumerate(pieces):
        out.append(
            Chunk(
                chunk_id=f"{chunk.chunk_id}#{k}",
                doc_id=chunk.doc_id,
                segment_position=chunk.segment_position,
                text=piece,
                # Share doc metadata; flag that this is a sub-piece of a segment.
                metadata={**chunk.metadata, "sub_split": True, "sub_index": k},
            )
        )
    return out


def chunk_all(chunks: list[Chunk]) -> list[Chunk]:
    """Apply targeted sub-splitting across the whole corpus."""
    out: list[Chunk] = []
    for c in chunks:
        out.extend(subsplit(c))
    return out


if __name__ == "__main__":
    from src.ingest.loader import load_chunks

    raw = load_chunks()
    split = chunk_all(raw)
    oversized = [c for c in raw if estimate_tokens(c.text) > config.MAX_CHUNK_TOKENS]

    lens = sorted(estimate_tokens(c.text) for c in split)
    n = len(lens)
    print(f"[chunker] input segments : {len(raw)}")
    print(f"[chunker] oversized (> {config.MAX_CHUNK_TOKENS} tok): {len(oversized)} "
          f"({100*len(oversized)/len(raw):.1f}%)")
    print(f"[chunker] output chunks  : {n}  (+{n - len(raw)})")
    print(f"[chunker] token sizes    : min={lens[0]} median={lens[n//2]} "
          f"p90={lens[int(n*0.9)]} max={lens[-1]}")

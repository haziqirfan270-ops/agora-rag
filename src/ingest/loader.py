"""Stage 2 - Loader.

Turns the four relational Agora CSVs into a flat list of self-contained,
enriched `Chunk` records. Each chunk is one document segment plus all the
document-level metadata needed to (a) cite it precisely and (b) filter on it.

After this stage, nothing downstream needs to know the corpus is relational or
that it lives in CSVs - they all just consume `Chunk` objects.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field

import config

# Topic-tag columns in documents.csv are grouped under these prefixes. We
# collapse the ~80 boolean columns into a flat list of the ones set to "True".
TAG_PREFIXES = ("Applications:", "Harms:", "Incentives:", "Risk factors:", "Strategies:")


@dataclass
class Chunk:
    """One retrievable passage with everything needed to cite and filter it."""

    chunk_id: str            # e.g. "444:3"  (doc_id:segment_position), "#k" if sub-split
    doc_id: str
    segment_position: int
    text: str
    metadata: dict = field(default_factory=dict)


def _read_csv(path) -> list[dict]:
    """Read a CSV into dict rows. utf-8-sig strips the BOM on the first column."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _is_true(value: str) -> bool:
    return str(value).strip().lower() == "true"


def load_authorities() -> dict[str, dict]:
    """name -> {jurisdiction, parent}. Lets us attach a jurisdiction to each doc."""
    out: dict[str, dict] = {}
    for row in _read_csv(config.AUTHORITIES_CSV):
        name = row["Name"].strip()
        out[name] = {
            "jurisdiction": row.get("Jurisdiction", "").strip(),
            "parent": row.get("Parent authority", "").strip(),
        }
    return out


def load_documents(authorities: dict[str, dict]) -> dict[str, dict]:
    """AGORA ID -> document metadata, enriched with the authority's jurisdiction."""
    docs: dict[str, dict] = {}
    for row in _read_csv(config.DOCUMENTS_CSV):
        doc_id = row["AGORA ID"].strip()
        authority = row.get("Authority", "").strip()
        # Collapse the boolean topic-tag columns into a flat list of active tags.
        tags = [
            col for col, val in row.items()
            if col.startswith(TAG_PREFIXES) and _is_true(val)
        ]
        docs[doc_id] = {
            "official_name": row.get("Official name", "").strip(),
            "casual_name": row.get("Casual name", "").strip(),
            "authority": authority,
            "jurisdiction": authorities.get(authority, {}).get("jurisdiction", ""),
            "collections": row.get("Collections", "").strip(),
            "link": row.get("Link to document", "").strip(),
            "proposed_date": row.get("Proposed date", "").strip(),
            "most_recent_activity": row.get("Most recent activity", "").strip(),
            "doc_summary": row.get("Short summary", "").strip(),
            "tags": tags,
        }
    return docs


def load_chunks() -> list[Chunk]:
    """Join segments to their document metadata, producing enriched chunks."""
    authorities = load_authorities()
    docs = load_documents(authorities)

    chunks: list[Chunk] = []
    skipped = 0
    for row in _read_csv(config.SEGMENTS_CSV):
        doc_id = row["Document ID"].strip()
        text = (row.get("Text") or "").strip()
        if not text:
            skipped += 1
            continue

        doc = docs.get(doc_id, {})
        try:
            position = int(row.get("Segment position", "0") or 0)
        except ValueError:
            position = 0

        metadata = {
            **doc,                                  # doc-level: name, authority, etc.
            "segment_summary": (row.get("Summary") or "").strip(),
            "not_ai_related": _is_true(row.get("Not AI-related", "")),
            "non_operative": _is_true(row.get("Non-operative", "")),
        }
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:{position}",
                doc_id=doc_id,
                segment_position=position,
                text=text,
                metadata=metadata,
            )
        )

    if skipped:
        print(f"[loader] skipped {skipped} segments with empty text")
    return chunks


if __name__ == "__main__":
    # Quick, runnable sanity check so the loader's output is visible.
    chunks = load_chunks()
    print(f"[loader] built {len(chunks)} chunks from "
          f"{len({c.doc_id for c in chunks})} documents")

    sample = chunks[0]
    print("\n--- sample chunk ---")
    print("chunk_id        :", sample.chunk_id)
    print("text (120 chars):", sample.text[:120].replace("\n", " "), "...")
    for key in ("official_name", "authority", "jurisdiction", "collections",
                "link", "segment_summary", "tags"):
        val = sample.metadata.get(key)
        print(f"{key:16}:", (str(val)[:100]))

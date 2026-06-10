"""Command-line interface for the Agora RAG system.

    python cli.py ingest
    python cli.py query "What must providers of high-risk AI systems do?"
    python cli.py query "..." --jurisdiction "European Union" --top-n 6
    python cli.py chat                      # interactive session (loads once)
"""

from __future__ import annotations

import click
from dotenv import load_dotenv

load_dotenv()  # pick up LLM provider / API keys from a .env file if present


def _collect_filters(jurisdiction, authority, collection) -> dict | None:
    filters = {k: v for k, v in {
        "jurisdiction": jurisdiction, "authority": authority, "collection": collection,
    }.items() if v}
    return filters or None


def _render_answer(ans) -> None:
    """Print an answer with its grounded, cited sources."""
    click.echo("\n" + ans.text.strip())
    click.echo("\n" + "-" * 70)
    click.echo("SOURCES")
    click.echo("-" * 70)
    for i, rc in enumerate(ans.sources, start=1):
        m = rc.chunk.metadata
        name = m.get("official_name") or f"Document {rc.chunk.doc_id}"
        click.echo(f"[{i}] {name}")
        meta_line = "    " + "  |  ".join(filter(None, [
            m.get("authority"), m.get("jurisdiction"),
            f"segment {rc.chunk.segment_position}",
        ]))
        click.echo(meta_line)
        if m.get("link"):
            click.echo(f"    {m['link']}")
    click.echo()


@click.group()
def cli() -> None:
    """Question answering over the Agora AI-governance corpus."""


@cli.command()
def ingest() -> None:
    """Build the indexes from the corpus (run once)."""
    from src.ingest.build import build_index
    build_index()


@cli.command()
@click.argument("question")
@click.option("--top-n", default=None, type=int, help="Passages to ground on.")
@click.option("--jurisdiction", default=None, help="Filter, e.g. 'European Union'.")
@click.option("--authority", default=None, help="Filter, e.g. 'United States Congress'.")
@click.option("--collection", default=None, help="Filter, e.g. 'federal'.")
def query(question: str, top_n: int | None, jurisdiction: str | None,
          authority: str | None, collection: str | None) -> None:
    """Answer a single QUESTION with grounded, cited context."""
    import config
    from src.pipeline import RAGPipeline

    pipe = RAGPipeline.load()
    click.echo("\n" + "=" * 70)
    click.echo(f"Q: {question}")
    click.echo("=" * 70)
    click.echo("Thinking... (local generation on CPU can take ~20-60s)")
    ans = pipe.answer(question, top_n=top_n or config.FINAL_TOP_N,
                      filters=_collect_filters(jurisdiction, authority, collection))
    _render_answer(ans)


@cli.command()
@click.option("--top-n", default=None, type=int, help="Passages to ground on.")
@click.option("--jurisdiction", default=None, help="Filter, e.g. 'European Union'.")
@click.option("--authority", default=None, help="Filter, e.g. 'United States Congress'.")
@click.option("--collection", default=None, help="Filter, e.g. 'federal'.")
def chat(top_n: int | None, jurisdiction: str | None,
         authority: str | None, collection: str | None) -> None:
    """Interactive Q&A session. Loads models/indexes once, then loops."""
    import config
    from src.pipeline import RAGPipeline

    filters = _collect_filters(jurisdiction, authority, collection)
    click.echo("Loading models and indexes (one-time) ...")
    pipe = RAGPipeline.load()
    if config.USE_RERANKER:
        _ = pipe.retriever.reranker   # warm up now so the first question is fast
    click.echo("Ready. Ask about AI-governance documents. "
               "Type 'exit' or press Ctrl-D to quit.")
    if filters:
        click.echo(f"(active filter: {filters})")

    while True:
        try:
            question = click.prompt("\nYou", prompt_suffix=" > ").strip()
        except (EOFError, click.Abort):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        click.echo("Thinking... (local generation on CPU can take ~20-60s)")
        ans = pipe.answer(question, top_n=top_n or config.FINAL_TOP_N, filters=filters)
        _render_answer(ans)

    click.echo("\nBye.")


if __name__ == "__main__":
    cli()

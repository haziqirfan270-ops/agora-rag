"""The query pipeline - ties retrieval and generation together.

answer(query) = retrieve hybrid context -> build grounded prompt -> LLM ->
return the answer text alongside the exact sources it was grounded in.
"""

from __future__ import annotations

from dataclasses import dataclass

import config
from src.generate.llm import LLMClient, get_llm
from src.generate.prompt import build_messages
from src.retrieve.retriever import RetrievedChunk, Retriever


@dataclass
class Answer:
    query: str
    text: str
    sources: list[RetrievedChunk]


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient):
        self.retriever = retriever
        self.llm = llm

    @classmethod
    def load(cls) -> "RAGPipeline":
        return cls(Retriever.load(), get_llm())

    def answer(self, query: str, top_n: int = config.FINAL_TOP_N,
               filters: dict[str, str] | None = None) -> Answer:
        results = self.retriever.retrieve(query, top_n=top_n, filters=filters)
        system, user = build_messages(query, results)
        text = self.llm.complete(system, user)
        return Answer(query=query, text=text, sources=results)

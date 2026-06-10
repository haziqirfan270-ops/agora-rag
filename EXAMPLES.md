# Example Usage

Real, unedited output from the system over the Agora corpus. Answers are
**generated locally** by `Qwen/Qwen2.5-1.5B-Instruct` (Hugging Face, no API key)
and grounded in the retrieved passages, which are listed under **SOURCES** with
full provenance (document, authority, jurisdiction, section, source URL).

Reproduce with: `LLM_PROVIDER=local python cli.py query "<question>"`.

---

## Example 1 - Semantic question, grounded answer with citation

```
$ python cli.py query "What must providers of high-risk AI systems do?" --top-n 3
```

**Answer:**
> To provide high-risk AI systems, providers must:
> - Ensure compliance with Section 2's requirements ([1])
> - Indicate their name, address, or contact information ([1])
> - Have a quality management system in place complying with Article 17 ([1])
> - Keep the required documentation ([1])
> - Maintain logs from their high-risk AI systems when under their control ([1])
> - Conduct relevant conformity assessment procedures prior to placing them on
>   the market or putting them into service ([1])

**Sources:**
```
[1] REGULATION (EU) 2024/1689 ... (Artificial Intelligence Act)
    European Union | Multinational | segment 43   (Article 16)
    https://eur-lex.europa.eu/eli/reg/2024/1689/oj
[2] ... segment 60
[3] ... segment 45
```
The answer is a faithful extraction of **Article 16** ("Obligations of providers
of high-risk AI systems"), the exact provision retrieved as source [1].

---

## Example 2 - Metadata filter (authority), grounded answer

```
$ python cli.py query "What transparency obligations apply to AI systems that interact with people?" \
    --authority "European Union" --top-n 3
```

**Answer (abridged):**
> The transparency obligations for AI systems that interact with people include:
> - **Providers**: Must inform natural persons that they are interacting with an
>   AI system if it's not obvious from the context ...
> - **Deployers**: Must inform individuals when deploying an emotion recognition
>   or biometric categorization system ...
> - **Deepfake generators**: Must disclose that the generated or manipulated
>   content is artificial ...
> - **AI-generated public-interest text**: Must disclose that the text is
>   artificially generated ...
> These obligations must be provided ... at the latest at the time of the first
> interaction or exposure.

**Sources:** EU AI Act segments 104, 105, 36 (Article 50 - Transparency
obligations). The `--authority "European Union"` filter restricted retrieval to
EU-authored documents before generation.

---

## Example 3 - Grounding refusal (out-of-corpus question)

```
$ python cli.py query "What is the eligibility age for US Medicare benefits?"
```

**Answer:**
> [I could not find this in the provided documents.]

Medicare eligibility is not an AI-governance topic and is absent from the corpus.
Rather than answer from prior knowledge (it "knows" the answer is 65), the system
**refuses** - this is the anti-hallucination safeguard working as intended.

---

## A real tradeoff we measured: refusal strictness vs. hallucination

The grounding prompt was tuned against observed behaviour of the small local
model, and the result is an honest finding worth recording. Across three prompt
variants on three probe questions:

| prompt rule | deep-synthesis Q (answer in corpus) | Medicare Q (not in corpus) |
|---|---|---|
| **strict** (shipped) | over-refuses sometimes | **correctly refuses** |
| lenient ("use any relevant passage") | answers correctly | **hallucinates "65" + fake [1]** |
| middle ("judge relevance first") | over-refuses | hallucinates |

A 1.5B model cannot reliably judge passage relevance, so loosening the prompt to
cut over-refusals reintroduces hallucination - the cardinal sin for a grounded
system. We therefore **ship the strict prompt**: its only failure mode is the
*safe* one (saying "I don't know" when an answer does exist). A larger model
(e.g. Claude via `LLM_PROVIDER=anthropic`) handles both cleanly - it neither
over-refuses on the deep-synthesis question nor hallucinates on Medicare. This is
a model-capacity limitation, not a retrieval one: retrieval surfaced the correct
passages in every case.

---

## Retrieval transparency

`python -m src.retrieve.retriever "<question>"` prints each result's dense and
sparse rank, showing how RRF fusion combines them - e.g. a chunk at dense rank 3
and sparse rank 2 fuses to the overall #1, a result neither retriever ranked
first on its own.

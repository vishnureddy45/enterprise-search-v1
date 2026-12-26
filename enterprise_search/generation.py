from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from enterprise_search.models import Citation, Claim, GroundedAnswer, SearchHit

_SYSTEM_PROMPT = """You answer questions using only the numbered context sources below.

Return a single JSON object and nothing else, in exactly this shape:
{
  "claims": [
    {"text": "<one atomic factual claim>", "sources": [<source number>, ...]}
  ],
  "insufficient_evidence": false
}

Rules:
- Break the answer into atomic factual claims.
- Each claim's "sources" must list the numbers (e.g. 1, 3) of the context sources
  that directly support it. Use only numbers shown in the context.
- Every claim must have at least one source. Never invent a source number.
- If the context does not answer the question, return
  {"claims": [], "insufficient_evidence": true}.
- Use no outside knowledge. Output only the JSON object.
- Write every claim from the context below. The following only shows the JSON
  shape; its placeholder text is not an answer, so never copy it.

Shape (placeholders only, do not reuse this text):
{"claims": [{"text": "<claim drawn from the context>", "sources": [<n>]}],
 "insufficient_evidence": false}"""


class CitationValidationError(ValueError):
    pass


class GenerationContractError(RuntimeError):
    """The model failed to return a schema-conformant, grounded answer."""


def _label_context(hits: Sequence[SearchHit]) -> str:
    entries = []
    for number, hit in enumerate(hits, 1):
        chunk = hit.chunk
        entries.append(
            f"[{number}] source={chunk.source} | title={chunk.title}\n{chunk.text}"
        )
    return "\n\n---\n\n".join(entries)


def map_labeled_response(raw: Any, hits: Sequence[SearchHit]) -> GroundedAnswer:
    """Convert a numbered-source model response into a validated GroundedAnswer.

    Accepts source references as integers, numeric strings, or exact citation_ids.
    Out-of-range or unparseable references are dropped; a claim with no valid
    source is dropped. Raises ValueError if nothing usable remains and the model
    did not explicitly report insufficient evidence.
    """
    if not isinstance(raw, dict):
        raise ValueError("response was not a JSON object")
    by_number = {index: hit.chunk.citation_id for index, hit in enumerate(hits, 1)}
    allowed_ids = set(by_number.values())
    insufficient = bool(raw.get("insufficient_evidence", False))

    claims: list[Claim] = []
    for item in raw.get("claims") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        references = item.get("sources")
        if references is None:
            references = item.get("citation_ids", [])
        if not isinstance(references, list):
            references = [references]
        citation_ids: list[str] = []
        for reference in references:
            citation_id = _resolve_reference(reference, by_number, allowed_ids)
            if citation_id is not None and citation_id not in citation_ids:
                citation_ids.append(citation_id)
        if text and citation_ids:
            claims.append(Claim(text=text, citation_ids=citation_ids))

    if not claims and not insufficient:
        raise ValueError("no valid cited claims could be parsed from the response")
    return GroundedAnswer(claims=claims, insufficient_evidence=insufficient and not claims)


def _resolve_reference(
    reference: Any, by_number: dict[int, str], allowed_ids: set[str]
) -> str | None:
    try:
        number = int(reference)
    except (TypeError, ValueError):
        return reference if reference in allowed_ids else None
    return by_number.get(number)


class OpenAICompatibleGenerator:
    """Grounded generation against any OpenAI-compatible chat endpoint.

    Defaults to a local Ollama server (free, open source). The same class works
    with the paid OpenAI API by pointing base_url at it and supplying a key.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        max_attempts: int = 3,
        num_ctx: int = 0,
        max_tokens: int = 1024,
        show_progress: bool = False,
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.max_attempts = max_attempts
        self.max_tokens = max_tokens
        self.show_progress = show_progress
        # Ollama-specific option; omitted when 0 so hosted OpenAI is unaffected.
        self.extra_body: dict[str, Any] = (
            {"options": {"num_ctx": num_ctx}} if num_ctx > 0 else {}
        )

    def _complete(self, messages: list[ChatCompletionMessageParam]) -> str:
        """Stream a completion, echoing tokens to stderr when show_progress."""
        stream = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=self.max_tokens,
            stream=True,
            extra_body=self.extra_body,
        )
        parts: list[str] = []
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            if delta:
                parts.append(delta)
                if self.show_progress:
                    print(delta, end="", file=sys.stderr, flush=True)
        if self.show_progress and parts:
            print(file=sys.stderr)
        return "".join(parts)

    def generate(self, question: str, hits: Sequence[SearchHit]) -> GroundedAnswer:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nContext:\n{_label_context(hits)}",
            },
        ]
        last_error = ""
        for _ in range(self.max_attempts):
            content = self._complete(messages)
            try:
                answer = map_labeled_response(json.loads(content), hits)
                validate_grounded_answer(answer, hits)
                return answer
            except (json.JSONDecodeError, ValueError) as error:
                last_error = f"{type(error).__name__}: {error}"
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "That response was not valid. "
                            f"Problem: {last_error}. "
                            "Return only the JSON object described in the system "
                            "message, citing source numbers from the context."
                        ),
                    }
                )
        raise GenerationContractError(
            f"Model did not return a grounded answer after {self.max_attempts} "
            f"attempts. Last error: {last_error}"
        )


# Backwards-compatible alias.
OpenAIGroundedGenerator = OpenAICompatibleGenerator


def validate_grounded_answer(answer: GroundedAnswer, hits: Sequence[SearchHit]) -> None:
    allowed = {hit.chunk.citation_id for hit in hits}
    if answer.insufficient_evidence and answer.claims:
        raise CitationValidationError(
            "An insufficient-evidence answer cannot contain factual claims"
        )
    if not answer.insufficient_evidence and not answer.claims:
        raise CitationValidationError("A supported answer must contain cited claims")
    for claim in answer.claims:
        unknown = set(claim.citation_ids) - allowed
        if unknown:
            raise CitationValidationError(
                f"Model cited IDs outside retrieved context: {sorted(unknown)}"
            )


def render_answer(
    answer: GroundedAnswer, hits: Sequence[SearchHit]
) -> tuple[str, list[Citation]]:
    if answer.insufficient_evidence:
        return "I could not find enough evidence in the indexed company documents.", []
    by_id = {hit.chunk.citation_id: hit.chunk for hit in hits}
    lines: list[str] = []
    cited_order: list[str] = []
    for claim in answer.claims:
        labels: list[str] = []
        for citation_id in claim.citation_ids:
            chunk = by_id[citation_id]
            labels.append(f"{chunk.doc_id}#chunk-{chunk.chunk_index}")
            if citation_id not in cited_order:
                cited_order.append(citation_id)
        lines.append(f"{claim.text} [{' ; '.join(labels)}]")
    citations = []
    for citation_id in cited_order:
        chunk = by_id[citation_id]
        excerpt = chunk.text[:360].strip()
        if len(chunk.text) > 360:
            excerpt += "…"
        citations.append(
            Citation(
                citation_id=citation_id,
                document_id=chunk.doc_id,
                chunk_index=chunk.chunk_index,
                source=chunk.source,
                title=chunk.title,
                path=chunk.path,
                excerpt=excerpt,
            )
        )
    return "\n\n".join(lines), citations

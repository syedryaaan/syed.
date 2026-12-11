"""Step 7: Generate answer (LLM) — Strictly grounded in retrieved context with page citations & refusal."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from anthropic import Anthropic

from src.config import ANTHROPIC_AUTH_TOKEN, ANTHROPIC_BASE_URL, ANTHROPIC_MODEL, REFUSAL_PHRASE
from src.step6_retrieve import RetrievedChunk


SYSTEM_PROMPT = (
    "You are a precise technical assistant answering questions strictly from the Meridian Cloud Systems "
    "Internal Operations Handbook.\n"
    "RULES (follow every rule strictly):\n"
    "1. Answer ONLY using facts explicitly stated in the provided Retrieved Context chunks.\n"
    "2. Cite the exact source page number for every fact using [Page X] notation (e.g., [Page 3]).\n"
    "3. If the retrieved context does not contain enough information to answer the question—or if the "
    "question asks about topics not covered in the retrieved chunks—you MUST refuse by replying:\n"
    f'   "{REFUSAL_PHRASE}. The retrieved pages do not contain this information."\n'
    "4. Do NOT use outside knowledge, do NOT guess, and do NOT invent policies, numbers, or commands.\n"
    "5. Verify all numeric comparisons, thresholds, and tier boundaries accurately before answering."
)


@dataclass
class GenerationResult:
    answer: str
    cited_pages: List[int]
    refused: bool


def get_llm_client() -> Anthropic:
    """Create Anthropic client using configured base URL and auth token / API key."""
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return Anthropic(
            auth_token=ANTHROPIC_AUTH_TOKEN,
            base_url=ANTHROPIC_BASE_URL,
            timeout=30.0,
            max_retries=2,
        )
    return Anthropic(
        api_key=ANTHROPIC_AUTH_TOKEN,
        base_url=ANTHROPIC_BASE_URL,
        timeout=30.0,
        max_retries=2,
    )


def format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[Chunk {i} | Page {c.page_number} | ID: {c.chunk_id}]\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def is_refusal_response(text: str) -> bool:
    """Detect whether the LLM output is a refusal."""
    lower = text.lower()
    refusal_signals = [
        "cannot answer this based on the provided document",
        "not contain this information",
        "not contain enough information",
        "not mentioned in the provided",
        "not covered in the provided",
        "not in the document",
        "cannot find this information",
        "do not contain information",
        "does not contain information",
        "unable to answer",
        "no information about",
    ]
    return any(sig in lower for sig in refusal_signals)


def extract_cited_pages(text: str) -> List[int]:
    import re
    matches = re.findall(r"\[Page\s+(\d+)\]", text, flags=re.IGNORECASE)
    seen: List[int] = []
    for m in matches:
        p = int(m)
        if p not in seen:
            seen.append(p)
    return seen


def generate_answer(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    client: Anthropic | None = None,
    model: str = ANTHROPIC_MODEL,
) -> GenerationResult:
    """Generate a grounded, page-cited answer or explicit refusal from top-3 retrieved chunks."""
    if client is None:
        client = get_llm_client()

    context_str = format_context(retrieved_chunks)
    user_prompt = (
        f"Retrieved Context:\n{context_str}\n\n"
        f"User Question: {question}\n\n"
        "Provide a concise, accurate answer strictly from the Retrieved Context above, "
        "citing [Page X] for every fact, or refuse if the answer is not in the retrieved context."
    )

    resp = client.messages.create(
        model=model,
        max_tokens=450,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    answer_text = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    ).strip()

    return GenerationResult(
        answer=answer_text,
        cited_pages=extract_cited_pages(answer_text),
        refused=is_refusal_response(answer_text),
    )

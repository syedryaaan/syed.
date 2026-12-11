"""Step 8: Evaluate — Run Baseline A (plain top-3 dense) vs Pipeline B (Hybrid RRF + Steps 1-7)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from anthropic import Anthropic

from src.config import ANTHROPIC_MODEL, GOLDEN_TEST_PATH, RESULTS_PATH, TOP_K
from src.step6_retrieve import HybridRetriever, RetrievedChunk
from src.step7_generate import format_context, generate_answer, get_llm_client


@dataclass
class PipelineMetrics:
    pipeline_name: str
    hit_rate_at_3: float
    mrr_at_3: float
    answer_correctness: float
    faithfulness: float
    refusal_rate: float
    wrongly_refused_in_scope: int
    avg_time_sec: float


def _parse_expected_pages(val) -> List[int]:
    if pd.isna(val) or str(val).strip() == "":
        return []
    pages: List[int] = []
    for x in str(val).split(","):
        s = x.strip()
        if not s:
            continue
        try:
            pages.append(int(float(s)))
        except ValueError:
            continue
    return pages


def _compute_retrieval_metrics(
    retrieved: List[RetrievedChunk],
    expected_pages: List[int],
) -> Tuple[float, float]:
    """Compute Hit@3 and Reciprocal Rank@3 for an answerable question."""
    if not expected_pages:
        return float("nan"), float("nan")
    retrieved_pages = [c.page_number for c in retrieved]
    hit = 1.0 if any(p in expected_pages for p in retrieved_pages) else 0.0
    rr = 0.0
    for rank, p in enumerate(retrieved_pages, start=1):
        if p in expected_pages:
            rr = 1.0 / rank
            break
    return hit, rr


def _judge_answer(
    client: Anthropic,
    question: str,
    reference_answer: str,
    generated_answer: str,
    retrieved_chunks: List[RetrievedChunk],
    should_refuse: bool,
    refused: bool,
    model: str = ANTHROPIC_MODEL,
) -> Tuple[float, float]:
    """Use LLM-as-judge to score Answer Correctness (0-1) and Faithfulness (0-1)."""
    context_str = format_context(retrieved_chunks)

    if should_refuse:
        return float("nan"), (1.0 if refused else 0.0)

    if refused:
        return 0.0, 1.0

    judge_prompt = (
        "You are an objective RAG evaluation judge. Score the Candidate Answer on two metrics from 0.0 to 1.0:\n"
        "1. answer_correctness: How accurately and completely the Candidate Answer matches the Reference Answer "
        "(1.0 = all key facts & commands/numbers match; 0.5 = partially correct; 0.0 = wrong or misses key facts).\n"
        "2. faithfulness: Whether EVERY factual claim and page citation in the Candidate Answer is directly supported "
        "by the Retrieved Context without hallucinated facts (1.0 = fully supported; 0.5 = minor unsupported detail; 0.0 = hallucinated).\n\n"
        f"Question: {question}\n\n"
        f"Reference Answer: {reference_answer}\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Candidate Answer: {generated_answer}\n\n"
        'Respond ONLY with valid JSON: {"answer_correctness": <float>, "faithfulness": <float>}'
    )

    resp = client.messages.create(
        model=model,
        max_tokens=120,
        messages=[{"role": "user", "content": judge_prompt}],
    )
    raw = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            corr = max(0.0, min(1.0, float(data.get("answer_correctness", 0.0))))
            faith = max(0.0, min(1.0, float(data.get("faithfulness", 0.0))))
            return corr, faith
        except (ValueError, json.JSONDecodeError):
            pass
    return 0.0, 0.0


def run_evaluation(
    retriever: HybridRetriever,
    golden_path: Path = GOLDEN_TEST_PATH,
    results_path: Path = RESULTS_PATH,
    client: Anthropic | None = None,
) -> Tuple[pd.DataFrame, List[PipelineMetrics]]:
    """Run Naive RAG baseline and Required pipeline over golden_test_set.csv."""
    if client is None:
        client = get_llm_client()

    df_golden = pd.read_csv(golden_path, dtype={"expected_pages": str})
    rows: List[Dict] = []

    pipelines = [
        ("Naive RAG", retriever.retrieve_dense_only),
        ("Required", retriever.retrieve_hybrid_rrf),
    ]

    for pipe_name, retrieve_fn in pipelines:
        for _, item in df_golden.iterrows():
            qid = str(item["question_id"])
            question = str(item["question"])
            expected_pages = _parse_expected_pages(item["expected_pages"])
            ref_answer = "" if pd.isna(item["reference_answer"]) else str(item["reference_answer"])
            should_refuse = str(item["should_refuse"]).strip().lower() == "true"
            category = str(item["category"])

            t0 = time.perf_counter()
            chunks = retrieve_fn(question, top_k=TOP_K)
            gen = generate_answer(question, chunks, client=client)
            elapsed = time.perf_counter() - t0

            hit, rr = _compute_retrieval_metrics(chunks, expected_pages)
            corr, faith = _judge_answer(
                client=client,
                question=question,
                reference_answer=ref_answer,
                generated_answer=gen.answer,
                retrieved_chunks=chunks,
                should_refuse=should_refuse,
                refused=gen.refused,
            )

            rows.append(
                {
                    "pipeline": pipe_name,
                    "question_id": qid,
                    "category": category,
                    "should_refuse": should_refuse,
                    "expected_pages": ",".join(map(str, expected_pages)),
                    "retrieved_pages": ",".join(str(c.page_number) for c in chunks),
                    "retrieved_chunk_ids": ",".join(c.chunk_id for c in chunks),
                    "hit_at_3": hit,
                    "rr_at_3": rr,
                    "answer_correctness": corr,
                    "faithfulness": faith,
                    "refused": gen.refused,
                    "cited_pages": ",".join(map(str, gen.cited_pages)),
                    "latency_sec": round(elapsed, 3),
                    "question": question,
                    "generated_answer": gen.answer,
                }
            )

    df_results = pd.DataFrame(rows)
    df_results.to_csv(results_path, index=False)

    summaries: List[PipelineMetrics] = []
    for pipe_name, _ in pipelines:
        sub = df_results[df_results["pipeline"] == pipe_name]
        ans_sub = sub[sub["should_refuse"] == False]
        ref_sub = sub[sub["should_refuse"] == True]

        summaries.append(
            PipelineMetrics(
                pipeline_name=pipe_name,
                hit_rate_at_3=float(ans_sub["hit_at_3"].mean()),
                mrr_at_3=float(ans_sub["rr_at_3"].mean()),
                answer_correctness=float(ans_sub["answer_correctness"].mean()),
                faithfulness=float(sub["faithfulness"].mean()),
                refusal_rate=float(ref_sub["refused"].mean()) if len(ref_sub) else 0.0,
                wrongly_refused_in_scope=int(ans_sub["refused"].sum()) if len(ans_sub) else 0,
                avg_time_sec=float(sub["latency_sec"].mean()),
            )
        )

    return df_results, summaries

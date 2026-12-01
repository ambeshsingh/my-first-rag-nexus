import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root and src to sys.path for direct script execution
project_root = Path(__file__).resolve().parents[2]
src_dir = Path(__file__).resolve().parents[1]
for path in (str(project_root), str(src_dir)):
    if path not in sys.path:
        sys.path.insert(0, path)

from google import genai
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from src.document_embedder.chroma_store import get_or_create_vector_store
from src.document_retriever.rag_retriever import ask_question_conversational

# ==============================================================================
# BLOCK: Ragas Evaluator Configuration & File Paths
# Purpose: Defines dataset location, output artifacts, and Vertex AI project
#          settings so Ragas runs completely on GCP without OpenAI keys.
# ==============================================================================
DATASET_PATH = project_root / "data" / "eval_dataset.json"
RAGAS_JSON_PATH = project_root / "data" / "ragas_results.json"
RAGAS_REPORT_PATH = project_root / "ragas_report.md"

GCP_PROJECT = "poc-data-analytics-501104"
LLM_MODEL = "gemini-3.5-flash"
LLM_LOCATION = "global"
EMBED_MODEL = "text-embedding-005"
EMBED_LOCATION = "us-central1"


# ==============================================================================
# BLOCK: Vertex AI Judge Factory for Ragas v2 Collections
# Purpose: Binds Ragas metrics to GCP Vertex AI (Gemini LLM + text-embedding-005)
#          using google-genai clients and Ragas's native llm_factory/GoogleEmbeddings.
# ==============================================================================
def build_ragas_judges(
    project_id: str = GCP_PROJECT,
    llm_model: str = LLM_MODEL,
    llm_location: str = LLM_LOCATION,
    embed_model: str = EMBED_MODEL,
    embed_location: str = EMBED_LOCATION,
) -> Dict[str, Any]:
    """
    Creates the Ragas v2 LLM and Embedding instances backed by Google Vertex AI.
    Zero OpenAI credentials required.
    """
    llm_client = genai.Client(
        vertexai=True,
        project=project_id,
        location=llm_location,
    )
    emb_client = genai.Client(
        vertexai=True,
        project=project_id,
        location=embed_location,
    )

    ragas_llm = llm_factory(
        llm_model,
        provider="google",
        client=llm_client,
        temperature=0.0,
    )
    ragas_embeddings = GoogleEmbeddings(
        client=emb_client,
        model=embed_model,
        use_vertex=False,  # Uses the new google-genai SDK Client passed above
    )

    return {
        "faithfulness": Faithfulness(llm=ragas_llm),
        "answer_relevancy": AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
        "context_precision": ContextPrecision(llm=ragas_llm),
        "context_recall": ContextRecall(llm=ragas_llm),
    }


# ==============================================================================
# BLOCK: Context Normalization Helper
# Purpose: Formats retrieved LangChain Documents with their source filename and
#          page number so Ragas evaluates the exact context visible to the LLM.
# ==============================================================================
def format_contexts_for_ragas(retrieved_docs: List[Any]) -> List[str]:
    """
    Converts LangChain Document objects into context strings preserving source
    and page headers so claim verification reflects what Gemini actually received.
    """
    contexts: List[str] = []
    for doc in retrieved_docs:
        source = Path(doc.metadata.get("source", "Unknown")).name
        page = doc.metadata.get("page", "N/A")
        content = doc.page_content.strip()
        contexts.append(f"[Source: {source}, Page: {page}]\n{content}")
    return contexts


# ==============================================================================
# BLOCK: Single-Sample Asynchronous Metric Scorer with Retry & Concurrency Guard
# Purpose: Evaluates all 4 Ragas metrics for a single (mode, test_case) record
#          while bounding concurrent Vertex AI calls to avoid quota throttling.
# ==============================================================================
async def score_sample_with_ragas(
    metrics: Dict[str, Any],
    sample: Dict[str, Any],
    semaphore: asyncio.Semaphore,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """
    Runs Faithfulness, AnswerRelevancy, ContextPrecision, and ContextRecall
    asynchronously for one retrieved RAG response.
    """
    user_input = sample["question"]
    response = sample["response"]
    contexts = sample["retrieved_contexts"]
    reference = sample["reference"]

    async def _run_metric(coro_factory):
        async with semaphore:
            for attempt in range(max_retries + 1):
                try:
                    res = await coro_factory()
                    val = float(res.value)
                    return None if math.isnan(val) else val
                except Exception as exc:
                    if attempt == max_retries:
                        print(f"       [WARN] Metric grading failed for {sample['id']}: {exc}")
                        return None
                    await asyncio.sleep(1.5 * (attempt + 1))

    f_score, ar_score, cp_score, cr_score = await asyncio.gather(
        _run_metric(
            lambda: metrics["faithfulness"].ascore(
                user_input=user_input,
                response=response,
                retrieved_contexts=contexts,
            )
        ),
        _run_metric(
            lambda: metrics["answer_relevancy"].ascore(
                user_input=user_input,
                response=response,
            )
        ),
        _run_metric(
            lambda: metrics["context_precision"].ascore(
                user_input=user_input,
                retrieved_contexts=contexts,
                reference=reference,
            )
        ),
        _run_metric(
            lambda: metrics["context_recall"].ascore(
                user_input=user_input,
                retrieved_contexts=contexts,
                reference=reference,
            )
        ),
    )

    return {
        "id": sample["id"],
        "question": user_input,
        "persona": sample["persona"],
        "ground_truth_doc": sample["ground_truth_doc"],
        "faithfulness": f_score,
        "answer_relevancy": ar_score,
        "context_precision": cp_score,
        "context_recall": cr_score,
        "latency_sec": sample["latency_sec"],
    }


# ==============================================================================
# BLOCK: Mode-Level Ragas Evaluation Orchestrator
# Purpose: Collects RAG pipeline outputs for all test cases in a given mode
#          ('mmr', 'hybrid', or 'rerank') and executes Ragas grading.
# ==============================================================================
async def evaluate_mode_with_ragas(
    vector_store: Any,
    test_cases: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    mode: str,
    max_concurrency: int = 4,
) -> List[Dict[str, Any]]:
    """
    Runs all evaluation queries through the specified retrieval mode and grades
    the resulting contexts and responses with Ragas.
    """
    print(f"\n--- Collecting & Grading Mode: {mode.upper()} ---")
    collected_samples: List[Dict[str, Any]] = []

    for item in test_cases:
        q_id = item["id"]
        question = item["question"]
        persona = item["authorized_persona"]
        reference = item.get("reference", "")

        if not reference:
            raise ValueError(
                f"Test case {q_id} is missing a 'reference' answer in {DATASET_PATH}."
            )

        start_t = time.perf_counter()
        rag_output = ask_question_conversational(
            vector_store=vector_store,
            question=question,
            chat_history=None,
            persona=persona,
            search_mode=mode,
            k=5,
            initial_k=15,
        )
        elapsed_sec = time.perf_counter() - start_t

        contexts = format_contexts_for_ragas(rag_output.get("retrieved_docs", []))
        collected_samples.append({
            "id": q_id,
            "question": question,
            "persona": persona,
            "ground_truth_doc": item["ground_truth_doc"],
            "response": rag_output.get("answer", ""),
            "retrieved_contexts": contexts,
            "reference": reference,
            "latency_sec": elapsed_sec,
        })

    semaphore = asyncio.Semaphore(max_concurrency)
    scored_records = await asyncio.gather(
        *[
            score_sample_with_ragas(metrics, sample, semaphore)
            for sample in collected_samples
        ]
    )

    for rec in scored_records:
        f_str = f"{rec['faithfulness']:.2f}" if rec["faithfulness"] is not None else "N/A"
        ar_str = f"{rec['answer_relevancy']:.2f}" if rec["answer_relevancy"] is not None else "N/A"
        cp_str = f"{rec['context_precision']:.2f}" if rec["context_precision"] is not None else "N/A"
        cr_str = f"{rec['context_recall']:.2f}" if rec["context_recall"] is not None else "N/A"
        print(
            f"  {rec['id']} [{rec['persona'].upper():11s}] | "
            f"Faith: {f_str} | AnsRel: {ar_str} | CtxPrec: {cp_str} | CtxRec: {cr_str}"
        )

    return list(scored_records)


# ==============================================================================
# BLOCK: Metric Aggregation & Markdown Report Generator
# Purpose: Aggregates valid Ragas scores per retrieval strategy and writes both
#          JSON artifacts and a formatted Markdown report (ragas_report.md).
# ==============================================================================
def _mean_valid(values: List[Optional[float]]) -> float:
    """Computes arithmetic mean ignoring None/NaN entries."""
    valid = [v for v in values if v is not None and not math.isnan(v)]
    return (sum(valid) / len(valid)) if valid else 0.0


def generate_ragas_markdown_report(
    summary: Dict[str, Dict[str, float]],
    details_by_mode: Dict[str, List[Dict[str, Any]]],
) -> str:
    """Generates a GitHub-flavored Markdown report summarizing Ragas scores."""
    labels = {
        "mmr": "Dense MMR Only",
        "hybrid": "Hybrid Search (MMR + BM25)",
        "rerank": "Two-Stage Rerank (FlashRank)",
    }

    lines = [
        "# Nexus Enterprise RAG — Ragas Evaluation Report",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Judge LLM:** `{LLM_MODEL}` (Vertex AI, `temperature=0.0`)",
        f"**Judge Embeddings:** `{EMBED_MODEL}` (Vertex AI)",
        "",
        "---",
        "",
        "## 📊 Ragas Comparative Scorecard",
        "",
        "| Retrieval Strategy | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Avg RAG Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode, stats in summary.items():
        name = labels.get(mode, mode.upper())
        lines.append(
            f"| **{name}** | {stats['faithfulness']:.3f} | {stats['answer_relevancy']:.3f} | "
            f"{stats['context_precision']:.3f} | {stats['context_recall']:.3f} | {stats['avg_latency_sec']:.2f}s |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 🔍 Per-Question Breakdown (Two-Stage Rerank)",
        "",
        "| ID | Persona | Target Document | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
    ])

    rerank_rows = details_by_mode.get("rerank") or next(iter(details_by_mode.values()), [])
    for rec in rerank_rows:
        f_val = f"{rec['faithfulness']:.3f}" if rec["faithfulness"] is not None else "N/A"
        ar_val = f"{rec['answer_relevancy']:.3f}" if rec["answer_relevancy"] is not None else "N/A"
        cp_val = f"{rec['context_precision']:.3f}" if rec["context_precision"] is not None else "N/A"
        cr_val = f"{rec['context_recall']:.3f}" if rec["context_recall"] is not None else "N/A"
        lines.append(
            f"| `{rec['id']}` | `{rec['persona']}` | `{rec['ground_truth_doc']}` | "
            f"{f_val} | {ar_val} | {cp_val} | {cr_val} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 📝 Metric Definitions",
        "- **Faithfulness**: Fraction of atomic claims in the generated response strictly supported by retrieved chunks.",
        "- **Answer Relevancy**: Semantic alignment (cosine similarity) between generated synthetic questions and the original prompt.",
        "- **Context Precision**: Signal-to-noise ranking quality — whether ground-truth-relevant chunks appear at top ranks.",
        "- **Context Recall**: Coverage of the ground-truth `reference` statements within the retrieved chunks.",
        "",
    ])

    return "\n".join(lines)


# ==============================================================================
# BLOCK: Benchmark Entrypoint
# Purpose: Runs the full Ragas suite across MMR, Hybrid, and Rerank modes and
#          saves structured results for review and comparison.
# ==============================================================================
async def run_ragas_benchmark(
    dataset_path: Path = DATASET_PATH,
    modes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Orchestrates the full Ragas evaluation benchmark across retrieval modes."""
    modes = modes or ["mmr", "hybrid", "rerank"]

    print("\n" + "=" * 80)
    print("🧪 NEXUS ENTERPRISE RAG — RAGAS BENCHMARK SUITE (VERTEX AI)")
    print(f"Dataset: {dataset_path.name}")
    print(f"Modes  : {', '.join([m.upper() for m in modes])}")
    print("=" * 80)

    with open(dataset_path, "r") as f:
        test_cases = json.load(f)

    vector_store = get_or_create_vector_store()
    metrics = build_ragas_judges()

    details_by_mode: Dict[str, List[Dict[str, Any]]] = {}
    summary: Dict[str, Dict[str, float]] = {}

    for mode in modes:
        records = await evaluate_mode_with_ragas(
            vector_store=vector_store,
            test_cases=test_cases,
            metrics=metrics,
            mode=mode,
        )
        details_by_mode[mode] = records
        summary[mode] = {
            "faithfulness": _mean_valid([r["faithfulness"] for r in records]),
            "answer_relevancy": _mean_valid([r["answer_relevancy"] for r in records]),
            "context_precision": _mean_valid([r["context_precision"] for r in records]),
            "context_recall": _mean_valid([r["context_recall"] for r in records]),
            "avg_latency_sec": _mean_valid([r["latency_sec"] for r in records]),
        }

    # Print formatted scorecard
    labels = {
        "mmr": "Dense MMR Only",
        "hybrid": "Hybrid (MMR + BM25)",
        "rerank": "Two-Stage Rerank (FlashRank)",
    }
    print("\n" + "=" * 88)
    print("🏆 FINAL RAGAS BENCHMARK SCORECARD")
    print("=" * 88)
    print(
        f"{'Retrieval Strategy':<28} | {'Faithful':<8} | {'AnsRel':<8} | "
        f"{'CtxPrec':<8} | {'CtxRec':<8} | {'Latency':<8}"
    )
    print("-" * 88)
    for mode in modes:
        s = summary[mode]
        name = labels.get(mode, mode.upper())
        print(
            f"{name:<28} | {s['faithfulness']:>8.3f} | {s['answer_relevancy']:>8.3f} | "
            f"{s['context_precision']:>8.3f} | {s['context_recall']:>8.3f} | {s['avg_latency_sec']:>6.2f}s"
        )
    print("=" * 88 + "\n")

    output_payload = {
        "summary": summary,
        "details_by_mode": details_by_mode,
    }
    with open(RAGAS_JSON_PATH, "w") as f:
        json.dump(output_payload, f, indent=2)

    report_md = generate_ragas_markdown_report(summary, details_by_mode)
    with open(RAGAS_REPORT_PATH, "w") as f:
        f.write(report_md)

    print(f"Saved Ragas Markdown report to: {RAGAS_REPORT_PATH}")
    print(f"Saved raw Ragas JSON results to: {RAGAS_JSON_PATH}")

    return output_payload


if __name__ == "__main__":
    asyncio.run(run_ragas_benchmark())

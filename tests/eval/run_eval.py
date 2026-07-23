"""
RAGAS eval harness for the RAG pipeline.

What this does:
  1. Loads a golden dataset (question + expected answer + expected contexts).
  2. Runs YOUR pipeline (`answer_stream`) on each question.
  3. Scores the results with 4 core RAGAS metrics using Groq as the judge LLM.
  4. Writes a timestamped JSON report to tests/eval/results/.

The metrics (all 0..1, higher = better):
  - context_precision:  of retrieved chunks, how many are actually relevant?
  - context_recall:     of the chunks that SHOULD have been retrieved, how many were?
  - faithfulness:       is every claim in the answer supported by the context?
                        (catches hallucination)
  - answer_relevancy:   does the answer actually address the question?

Usage:
    # 1. Ingest your documents into namespace="eval" FIRST:
    #    python scripts/ingest.py path/to/doc.pdf
    #    (or edit scripts/ingest.py to use namespace="eval" and drop files in
    #    data/raw_pdfs/)
    #
    # 2. Fill in tests/eval/golden_dataset.json with real Q&A pairs for your docs.
    #
    # 3. Run:
    #    python tests/eval/run_eval.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

# Make imports work when running as `python tests/eval/run_eval.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import structlog
from datasets import Dataset
from langchain_groq import ChatGroq
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from config import settings
from src.logging_config import setup_logging
from src.pipeline import answer_stream
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_core.embeddings import Embeddings
from src.embed import embed_texts


class OllamaRagasEmbeddings(Embeddings):
    """Reuses our existing bge-m3/Ollama embeddings so RAGAS doesn't need OpenAI."""
    def embed_documents(self, texts):
        return embed_texts(texts)

    def embed_query(self, text):
        return embed_texts([text])[0]
    
setup_logging()
log = structlog.get_logger(__name__)

EVAL_NAMESPACE = "eval"
GOLDEN_PATH = Path(__file__).parent / "golden_dataset.json"
RESULTS_DIR = Path(__file__).parent / "results"


def run_pipeline(question: str) -> tuple[str, list[str]]:
    """Run our RAG on one question. Return (answer, [context_texts])."""
    chunks: list = []
    answer_parts: list[str] = []

    for event in answer_stream(question, namespace=EVAL_NAMESPACE):
        if event["type"] == "chunks":
            chunks = event["chunks"]
        elif event["type"] == "token":
            answer_parts.append(event["text"])
        elif event["type"] == "error":
            log.error("eval.pipeline_error", message=event["message"])
            return "", []

    return "".join(answer_parts), [c.text for c in chunks]


def main() -> None:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY must be set to run RAGAS (used as judge LLM).")

    # ---- Load golden set ---------------------------------------------------
    with open(GOLDEN_PATH) as f:
        golden = json.load(f)
    log.info("eval.begin", n_examples=len(golden))

    # ---- Run our pipeline on each question --------------------------------
    rows = []
    for i, item in enumerate(golden, 1):
        log.info("eval.example.begin", i=i, q=item["question"][:60])
        answer, contexts = run_pipeline(item["question"])
        rows.append(
            {
                "question": item["question"],
                "answer": answer,
                "contexts": contexts,
                "ground_truth": item["ground_truth_answer"],
                # RAGAS's context_recall wants the reference contexts too.
                "reference_contexts": item.get("ground_truth_contexts", []),
            }
        )
        log.info(
            "eval.example.done",
            i=i,
            answer_len=len(answer),
            n_contexts=len(contexts),
        )

    # ---- Score with RAGAS --------------------------------------------------
    # RAGAS defaults to OpenAI. We wire in Groq via langchain so you don't
    # need a second API key.
    judge_llm = LangchainLLMWrapper(
        ChatGroq(model=settings.groq_model, temperature=0, api_key=settings.groq_api_key)
    )

    dataset = Dataset.from_list(rows)
    log.info("eval.ragas.begin", n_rows=len(rows))

    result = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=judge_llm,
        embeddings=LangchainEmbeddingsWrapper(OllamaRagasEmbeddings()),

    )

    log.info("eval.ragas.done", scores=dict(result))

    # ---- Persist report ----------------------------------------------------
    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = RESULTS_DIR / f"{ts}.json"

    df = result.to_pandas()
    report = {
        "timestamp": ts,
        "aggregate": {
            k: float(df[k].mean()) for k in df.columns if df[k].dtype.kind == "f"
        },
        "per_question": df.to_dict(orient="records"),
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n=== RAGAS aggregate scores ===")
    for k, v in report["aggregate"].items():
        print(f"  {k:22s} {v:.3f}")
    print(f"\nFull report: {out_path}")


if __name__ == "__main__":
    main()

# RAGAS Eval Harness

Automated, repeatable quality testing for the RAG pipeline.

## What each metric means

All metrics range 0..1 (higher is better). RAGAS uses an LLM ("judge LLM") to
score most of them because grading things like "is this claim supported by
the context?" is itself a language understanding task. We use Groq as the
judge to avoid needing an OpenAI key.

| Metric              | Question it answers                                                 |
| ------------------- | ------------------------------------------------------------------- |
| `context_precision` | Of the chunks we retrieved, how many were actually relevant?        |
| `context_recall`    | Of the chunks that *should* have been retrieved, how many were?     |
| `faithfulness`      | Is every claim in the answer supported by the retrieved chunks?     |
| `answer_relevancy`  | Does the answer actually address the question?                      |

`context_precision` and `context_recall` measure the **retrieval** stage
(embed + BM25 + rerank). `faithfulness` and `answer_relevancy` measure the
**generation** stage (the Groq LLM). This split tells you *where* to fix
things when scores drop.

## Setup

1. Fill in `golden_dataset.json` with real Q&A pairs for YOUR documents.
   Aim for 20-50 examples once you're serious. Start with 5-10 to prove the
   harness works. Include:
   - Simple factual questions (`"Who wrote this?"`)
   - Multi-hop questions (`"Compare X and Y"`)
   - At least one no-answer question (`"What does the doc say about Z?"`
     where Z isn't in it) to test refusal.

2. Ingest your source documents under the `eval` namespace. The easiest way:
   drop them in `data/raw_pdfs/` and adjust `scripts/ingest.py` to use
   `namespace="eval"` (currently it uses `"cli"`).

3. Make sure `GROQ_API_KEY` is set (in `.env` or exported).

## Run

```bash
python tests/eval/run_eval.py
```

Output goes to `results/YYYY-MM-DD_HH-MM-SS.json` with per-question
scores plus aggregates. Diff two runs to see whether a tuning change
helped or hurt.

## Cost

Each question costs roughly 4-8 Groq LLM calls (one per RAGAS metric).
On the free tier this is fine for a 50-question eval. If you scale up,
budget accordingly.

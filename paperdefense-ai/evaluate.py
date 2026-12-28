"""
evaluate.py — Reproducible Retrieval & Refusal Gate Benchmark for PaperDefense AI.

Evaluates BM25, Dense (FAISS), Equal Hybrid RRF, Weighted Hybrid RRF, and
Hybrid + Cross-Encoder Rerank on Hit@1, Hit@3, MRR@3, Latency (ms), plus
Refusal Gate accuracy on out-of-scope trap questions.

Run:
    python evaluate.py
"""

import os
import time
import urllib.request
from typing import Callable, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from retriever import HybridRAGPipeline, weighted_rrf

DEFAULT_PDF = "attention_paper.pdf"
DEFAULT_URL = "https://arxiv.org/pdf/1706.03762.pdf"

ANSWERABLE_SET: List[Tuple[str, List[str]]] = [
    ("What warmup steps did the Adam optimizer use?", ["warmup_steps = 4000", "4000"]),
    ("Which GPUs were used to train the Transformer models?", ["p100"]),
    ("What formula defines Scaled Dot-Product Attention?", ["softmax(qkt", "attention(q, k, v)"]),
    ("What BLEU score did the big Transformer reach on WMT 2014 English-to-German?", ["28.4"]),
    ("What BLEU score did the Transformer achieve on WMT 2014 English-to-French?", ["41.0", "41.8"]),
    ("How many identical layers are in the encoder and decoder stack?", ["n = 6", "6 identical"]),
    ("How many parallel attention heads h are used in Multi-Head Attention?", ["h = 8"]),
    ("What is the model hidden dimension d_model for the base Transformer?", ["512"]),
    ("What regularization technique with value 0.1 was applied to labels?", ["label smoothing"]),
    ("What mathematical functions are used for positional encoding?", ["sine", "cosine"]),
    ("What subword tokenization method was used on the English-to-German dataset?", ["byte-pair"]),
    ("What dropout rate was used in the base Transformer model?", ["pdrop = 0.1", "dropout"]),
]

UNANSWERABLE_TRAPS: List[str] = [
    "What is the capital city of France?",
    "Who won the 2026 FIFA World Cup final?",
    "How do you bake a chocolate birthday cake?",
    "What is the current stock price of Apple?",
    "Which hospital performed the first heart transplant?",
]


def is_hit(chunk_text: str, keywords: List[str]) -> bool:
    low = chunk_text.lower()
    return any(k.lower() in low for k in keywords)


def eval_method(
    name: str,
    pipe: HybridRAGPipeline,
    retrieve_fn: Callable[[str], List[int]],
) -> dict:
    hit1 = hit3 = 0
    mrr_sum = 0.0
    t0 = time.perf_counter()

    for q, keywords in ANSWERABLE_SET:
        ids = retrieve_fn(q)
        rank_found = None
        for r, cid in enumerate(ids[:3], start=1):
            if is_hit(pipe.chunks[cid]["text"], keywords):
                rank_found = r
                break
        if rank_found == 1:
            hit1 += 1
        if rank_found is not None:
            hit3 += 1
            mrr_sum += 1.0 / rank_found

    latency_ms = (time.perf_counter() - t0) * 1000.0 / len(ANSWERABLE_SET)
    n = len(ANSWERABLE_SET)
    return {
        "Method": name,
        "Hit@1": round(hit1 / n, 3),
        "Hit@3": round(hit3 / n, 3),
        "MRR@3": round(mrr_sum / n, 3),
        "Latency (ms)": round(latency_ms, 2),
    }


def main() -> None:
    if not os.path.exists(DEFAULT_PDF):
        print(f"Downloading {DEFAULT_PDF}...")
        urllib.request.urlretrieve(DEFAULT_URL, DEFAULT_PDF)

    pipe = HybridRAGPipeline()
    n_chunks = pipe.index_pdfs([DEFAULT_PDF])
    print(f"Indexed {n_chunks} chunks from {DEFAULT_PDF}\n")

    def hybrid_equal(q: str) -> List[int]:
        bm = pipe.retrieve_bm25(q, 10)
        dn = pipe.retrieve_dense(q, 10)
        return weighted_rrf(bm, dn, w_dense=0.5, w_bm25=0.5, top_n=3)

    def hybrid_weighted(q: str) -> List[int]:
        return pipe.retrieve_hybrid(q, top_n=3, w_dense=0.7, w_bm25=0.3)

    def hybrid_rerank(q: str) -> List[int]:
        _, results, _ = pipe.query(q, top_k=3, refusal_threshold=-999.0)
        return [c["chunk_id"] for c, _ in results]

    rows = [
        eval_method("BM25 (Keyword)", pipe, lambda q: pipe.retrieve_bm25(q, 3)),
        eval_method("Dense (FAISS)", pipe, lambda q: pipe.retrieve_dense(q, 3)),
        eval_method("Hybrid RRF (50/50)", pipe, hybrid_equal),
        eval_method("Weighted RRF (70/30)", pipe, hybrid_weighted),
        eval_method("Hybrid + Rerank", pipe, hybrid_rerank),
    ]

    df = pd.DataFrame(rows)
    print("=== Retrieval Benchmark (Answerable Set, n=12) ===")
    print(df.to_string(index=False))

    # Refusal Gate check on unanswerable trap questions
    refused = 0
    print("\n=== Refusal Gate Test (Threshold = -2.0) ===")
    for trap in UNANSWERABLE_TRAPS:
        grounded, results, _ = pipe.query(trap, top_k=1, refusal_threshold=-2.0)
        score = results[0][1]
        status = "REFUSED" if not grounded else "FALSE PASS"
        if not grounded:
            refused += 1
        print(f"  [{status} | score={score:.2f}] {trap}")
    print(f"Refusal Accuracy: {refused}/{len(UNANSWERABLE_TRAPS)}")

    # Plot quality vs. latency figure
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    df.set_index("Method")[["Hit@1", "Hit@3", "MRR@3"]].plot(
        kind="bar", ax=axes[0], color=["#93c5fd", "#1d4ed8", "#0f766e"], width=0.75
    )
    axes[0].set_title("Retrieval Quality (Higher is Better)")
    axes[0].set_ylim(0, 1.1)
    axes[0].tick_params(axis="x", rotation=22)
    axes[0].legend(loc="lower right")

    axes[1].bar(df["Method"], df["Latency (ms)"], color="#1e3a5f")
    axes[1].set_title("Avg Latency per Query (ms — Lower is Faster)")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].set_ylabel("Milliseconds")

    plt.tight_layout()
    plt.savefig("rag_benchmark.png", dpi=150)
    print("\nSaved benchmark chart: rag_benchmark.png")


if __name__ == "__main__":
    main()

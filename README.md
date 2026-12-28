# PaperDefense AI — Cited Hybrid RAG Engine & Professor Viva Coach

Multi-paper **Retrieval-Augmented Generation (RAG)** engine with **Hybrid Retrieval (`BM25` + `FAISS` Weighted RRF)**, **Cross-Encoder Reranking**, an **Anti-Hallucination Refusal Gate**, and an interactive **Professor Viva Coach**—built 100% with open-source models (zero paid API keys).

## Architecture
- `retriever.py`: Modular `HybridRAGPipeline` class (PDF ingestion, overlapping page-aware chunking with source tracking, BM25 + FAISS cosine similarity, weighted RRF `0.7 Dense / 0.3 BM25`, Cross-Encoder reranking, and refusal gate).
- `evaluate.py`: Reproducible benchmark evaluating 5 retrieval pipelines (`Hit@1`, `Hit@3`, `MRR@3`, `Latency`) plus unanswerable trap questions for the refusal gate.
- `app.py`: Multi-PDF **Gradio** web interface ready for permanent free hosting on **Hugging Face Spaces** (with clickable examples and downloadable `.md` viva cheat sheet).

## Verified Retrieval Benchmark (12 Technical Questions — *Attention Is All You Need*)
| Method | Hit@1 | Hit@3 | MRR@3 | Avg Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (Keyword) | 0.667 | 0.833 | 0.750 | **0.30 ms** |
| Dense (`FAISS`) | 0.833 | 1.000 | 0.903 | **19.27 ms** |
| Hybrid RRF (50/50) | 0.750 | 0.917 | 0.833 | **18.68 ms** |
| **Hybrid + Rerank** | **1.000** | **1.000** | **1.000** | **1,567.78 ms** |

**Key Trade-Off:** Cross-Encoder reranking boosted **Hit@1 from 66.7% (BM25) / 83.3% (Dense) to 100% (1.000 MRR)** at the cost of ~81× higher CPU latency (`1,568 ms` vs. `19 ms`).

**Refusal Gate Check:** Trap query (*"What is the capital city of France?"*) scored **`-11.03`** vs. **`+6.35` to `+9.09`** for grounded paper questions (threshold `-2.0`).

## Run Locally
```bash
pip install -r requirements.txt
python evaluate.py   # Run benchmark & generate rag_benchmark.png
python app.py        # Launch Gradio web app
```

## Deploy Permanently for Free (Hugging Face Spaces)
1. Create a new Space at `https://huggingface.co/spaces` (SDK: **Gradio**).
2. Upload `app.py`, `retriever.py`, and `requirements.txt`.
3. Paste the live Space URL at the top of this README and on your CV.

## Limitations & Next Steps
- Starter benchmark covers 12 answerable questions on a single 15-page paper; expand to 50+ multi-paper queries including adversarial unanswerable prompts.
- Add GPU-batched reranking to reduce latency below ~200 ms.

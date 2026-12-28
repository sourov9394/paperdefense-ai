"""
app.py — PaperDefense AI v2 Gradio Application.

Designed for one-click deployment on Hugging Face Spaces (Gradio SDK).
Supports multi-PDF indexing, weighted hybrid retrieval (FAISS + BM25 RRF),
Cross-Encoder reranking, anti-hallucination refusal gating, and a
Professor Viva Coach with downloadable Markdown study sheets.
"""

import os
import re
import tempfile
import urllib.request
from typing import List, Tuple

import gradio as gr
import numpy as np

from retriever import HybridRAGPipeline

DEFAULT_PDF = "attention_paper.pdf"
DEFAULT_URL = "https://arxiv.org/pdf/1706.03762.pdf"

if not os.path.exists(DEFAULT_PDF):
    urllib.request.urlretrieve(DEFAULT_URL, DEFAULT_PDF)

pipeline = HybridRAGPipeline()
pipeline.index_pdfs([DEFAULT_PDF])
viva_items: List[Tuple[str, str, int, str]] = []


def handle_index(file_list) -> str:
    global viva_items
    if not file_list:
        return f"Using default paper: `{DEFAULT_PDF}` ({len(pipeline.chunks)} chunks)"
    paths = [f.name for f in file_list]
    n_chunks = pipeline.index_pdfs(paths)
    viva_items = []
    names = ", ".join(f"`{n}`" for n in pipeline.sources)
    return f"**Indexed {len(pipeline.sources)} PDF(s):** {names} — **{n_chunks} chunks ready.**"


def handle_query(question: str, top_k: int, threshold: float) -> str:
    if not question.strip():
        return "Enter a question or click one of the example prompts below."
    is_grounded, results, ms = pipeline.query(
        question, top_k=int(top_k), refusal_threshold=float(threshold)
    )
    best_score = results[0][1]

    if not is_grounded:
        return (
            f"### 🛑 Refused — Not Found in Uploaded Papers\n"
            f"Top rerank score **`{best_score:.2f}`** is below safety threshold "
            f"**`{threshold:.1f}`** (`{ms:.0f} ms`).\n\n"
            f"Refusing to hallucinate an unsupported answer."
        )

    lines = [
        f"### ✅ Grounded Evidence Found\n"
        f"**Top Rerank Score:** `{best_score:.2f}` &nbsp;|&nbsp; "
        f"**Latency:** `{ms:.0f} ms` &nbsp;|&nbsp; "
        f"**Papers Searched:** `{len(pipeline.sources)}`\n"
    ]
    for rank, (chunk, score) in enumerate(results, start=1):
        lines.append(
            f"**#{rank} &nbsp; `{chunk['source']}` · Page {chunk['page']}** "
            f"*(Rerank: `{score:.2f}`)*\n> {chunk['text']}\n"
        )
    return "\n".join(lines)


def handle_generate_viva():
    global viva_items
    patterns = [
        ("Methodology", r"\b(we propose|we compute|architecture|equation|attention|algorithm|method)\b"),
        ("Training & Setup", r"\b(optimizer|learning rate|warmup|dropout|gpu|trained|batch|epochs)\b"),
        ("Results & Metrics", r"\b(bleu|accuracy|f1|outperforms|achieves|table|result|score)\b"),
        ("Design / Regularization", r"\b(label smoothing|regularization|positional encoding|multi-head|layer)\b"),
    ]
    used = set()
    items = []
    for label, pat in patterns:
        for c in pipeline.chunks:
            key = (c["source"], c["page"])
            if key in used:
                continue
            if re.search(pat, c["text"], re.I):
                prompts = {
                    "Methodology": f"Explain the core mechanism described in `{c['source']}` (Page {c['page']}).",
                    "Training & Setup": f"What key training setup or hyperparameter choice is reported in `{c['source']}` (Page {c['page']})?",
                    "Results & Metrics": f"What main experimental result or metric does `{c['source']}` report on Page {c['page']}?",
                    "Design / Regularization": f"Why did the authors use the design or regularization choice in `{c['source']}` (Page {c['page']})?",
                }
                items.append((f"[{label} | {c['source']} p.{c['page']}] {prompts[label]}", c["source"], c["page"], c["text"]))
                used.add(key)
                break

    viva_items = items
    if not items:
        return gr.update(choices=[], value=None), "No structured sections detected—try a longer research paper.", None

    sheet = [
        "# PaperDefense AI — Viva Prep Cheat Sheet\n",
        f"**Indexed Papers:** {', '.join(pipeline.sources)}\n",
    ]
    for i, (q_txt, src, pg, ev) in enumerate(items, start=1):
        sheet.append(f"## Question {i}\n**Prompt:** {q_txt}\n\n**Source Evidence (`{src}`, Page {pg}):**\n> {ev}\n")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_viva_sheet.md", mode="w", encoding="utf-8")
    tmp.write("\n".join(sheet))
    tmp.close()

    qs = [x[0] for x in items]
    return gr.update(choices=qs, value=qs[0]), f"Generated **{len(items)} cited viva questions** and a downloadable cheat sheet.", tmp.name


def handle_grade(selected_q: str, student_answer: str) -> str:
    if not selected_q or not student_answer.strip():
        return "Select a question and type your answer first."
    match = next((x for x in viva_items if x[0] == selected_q), None)
    if not match:
        return "Click **Generate Viva Questions** first."
    _, src, pg, evidence = match
    vecs = pipeline.embedder.encode([student_answer, evidence], normalize_embeddings=True)
    sim = float(np.dot(vecs[0], vecs[1]))
    pct = max(0, min(100, int(round((sim - 0.10) / 0.65 * 100))))
    badge = "🟢 Strong Defense" if pct >= 70 else ("🟡 Partial — Add Key Terms" if pct >= 40 else "🔴 Needs Review")
    return (
        f"### {badge} — Evidence Match Score: **{pct}%** *(cosine: `{sim:.2f}`)*\n\n"
        f"**Ground-Truth Evidence (`{src}`, Page {pg}):**\n> {evidence}"
    )


with gr.Blocks(theme=gr.themes.Soft(primary_hue="slate", secondary_hue="blue"), title="PaperDefense AI") as demo:
    gr.Markdown(
        "# PaperDefense AI\n"
        "**Multi-Paper Cited Hybrid RAG Engine** *(Weighted RRF: 0.7 Dense + 0.3 BM25 · "
        "Cross-Encoder Rerank · Anti-Hallucination Refusal Gate)* **& Professor Viva Coach**"
    )
    with gr.Row():
        pdfs_in = gr.File(label="Upload 1–5 Research Paper PDFs", file_types=[".pdf"], file_count="multiple")
        idx_btn = gr.Button("Index Papers", variant="primary")
    status_box = gr.Markdown(f"**Ready:** `{DEFAULT_PDF}` ({len(pipeline.chunks)} chunks indexed)")
    idx_btn.click(handle_index, inputs=pdfs_in, outputs=status_box)

    with gr.Tab("Ask Papers (Cited RAG)"):
        q_in = gr.Textbox(
            label="Ask a technical question across all uploaded PDFs",
            placeholder="e.g., What BLEU score did the big Transformer achieve on WMT 2014 English-to-German?",
        )
        with gr.Row():
            topk_in = gr.Slider(1, 5, value=3, step=1, label="Top-K citations")
            thr_in = gr.Slider(-6.0, 2.0, value=-2.0, step=0.5, label="Refusal threshold")
        ask_btn = gr.Button("Search with Citations", variant="primary")
        rag_out = gr.Markdown()
        gr.Examples(
            examples=[
                ["What optimizer and warmup steps did the Transformer use?"],
                ["What BLEU score did the big Transformer achieve on WMT 2014 English-to-German?"],
                ["What is the capital city of France?"],
            ],
            inputs=q_in,
        )
        ask_btn.click(handle_query, inputs=[q_in, topk_in, thr_in], outputs=rag_out)

    with gr.Tab("Professor Viva Coach"):
        gen_btn = gr.Button("Generate Viva Questions + Cheat Sheet", variant="primary")
        viva_status = gr.Markdown()
        sheet_out = gr.File(label="Downloadable Viva Cheat Sheet (.md)")
        viva_drop = gr.Dropdown(label="Choose a Viva Question", choices=[])
        ans_in = gr.Textbox(label="Type your defense in your own words", lines=3)
        grade_btn = gr.Button("Grade My Defense", variant="primary")
        grade_out = gr.Markdown()
        gen_btn.click(handle_generate_viva, outputs=[viva_drop, viva_status, sheet_out])
        grade_btn.click(handle_grade, inputs=[viva_drop, ans_in], outputs=grade_out)


if __name__ == "__main__":
    demo.launch()

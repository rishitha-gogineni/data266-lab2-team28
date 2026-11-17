# AI usage: Part 1, Dhruv Patel

**The code in this folder was written by an AI coding assistant under Dhruv Patel's direction.**
Dhruv chose the approach (two retrieval tracks behind one answer layer, open-weight models only,
LlamaIndex for Track A, LangGraph for control flow), set the constraints, and reviews and runs the results.

| What | AI assistant | Human role |
|---|---|---|
| Ingestion, table parser, figure cropping, trust handling | The assistant wrote the code and checked crops and table parses against the PDFs | Dhruv: requirements, review |
| Track A retriever (LlamaIndex, ChromaDB, BM25, reranker) | The assistant | Dhruv: framework choice, review |
| LangGraph answer graph, memory, checks | The assistant | Dhruv: design decisions, review |
| Development questions (`data/dev_questions.json`) | The assistant wrote them from the PDFs before tuning, and checked they are not copied or paraphrased from `Questions.csv` | Dhruv: review |
| Kaggle notebook builder (`tools/build_notebook.py`, inline stage cells) and the equivalence checks | The assistant wrote the builder and checked the inline code against `src/part1`; it also introduced the bug that failed Kaggle v3, then fixed it | Dhruv: asked for the inline layout, approved the private check runs and the rule that the rows must match the scored run |
| Evaluation runs and reported numbers | The assistant ran them on Dhruv's RTX 5080 laptop; every number comes from a saved run output | Dhruv: verification |

Models used at run time are open-weight and local (Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B,
Qwen3-VL-4B-Instruct). No hosted LLM/VLM API is called by this code.

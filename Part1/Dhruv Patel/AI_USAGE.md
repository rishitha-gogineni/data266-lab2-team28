# AI usage: Part 1, Dhruv Patel

**The code in this folder was written by an AI assistant (Mana) under Dhruv Patel's direction.**
Dhruv chose the approach (two retrieval tracks behind one answer layer, open-weight models only,
LlamaIndex for Track A, LangGraph for control flow), set the constraints, and reviews and runs the results.

| What | AI assistant | Human role |
|---|---|---|
| Ingestion, table parser, figure cropping, trust handling | Mana wrote the code and checked crops and table parses against the PDFs | Dhruv: requirements, review |
| Track A retriever (LlamaIndex, ChromaDB, BM25, reranker) | Mana | Dhruv: framework choice, review |
| LangGraph answer graph, memory, checks | Mana | Dhruv: design decisions, review |
| Development questions (`data/dev_questions.json`) | Mana wrote them from the PDFs before tuning, and checked they are not copied or paraphrased from `Questions.csv` | Dhruv: review |
| Evaluation runs and reported numbers | Mana ran them on Dhruv's RTX 5080 laptop; every number comes from a saved run output | Dhruv: verification |

Models used at run time are open-weight and local (Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B,
Qwen3-VL-4B-Instruct). No hosted LLM/VLM API is called by this code.

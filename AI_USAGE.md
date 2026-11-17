# AI usage

This file declares the AI coding assistants used on Lab 2 and what each was
used for, as the course requires. Each member declares their own use.

Tools used: ChatGPT and Codex (OpenAI), and Claude Code (Anthropic).

The same text is also kept beside each part, in that part's folder.

---

# Part 1

## Rishitha Gogineni

For Part 1, I used ChatGPT and Claude to understand the concepts involved in building a multimodal RAG system, including document processing, embeddings, retrieval, source trust levels, and evaluation. I mainly used AI to clarify concepts that I found difficult, understand Python syntax, and learn the purpose of different libraries, imports, and functions used in the code. I also used it to understand error messages and troubleshoot issues related to PDF processing, retrieval results, and JSON responses. While preparing the report, I used AI to help organize my observations and improve the clarity of my written explanations without changing the technical meaning.

## Example Prompts

### Understanding Concepts

- "I'm a little confused about how RAG works. Can you explain how retrieval and answer generation are connected?"
- "Why do we convert document content into embeddings instead of searching only with keywords?"
- "What is the difference between semantic similarity and cosine similarity?"
- "How does the system decide which PDF contains the most relevant information for a question?"
- "If two documents give different information, how should a RAG system decide which source to trust?"
- "Why do we need trust levels when retrieving information from multiple documents?"
- "What is a golden question set, and how is it used to evaluate a RAG system?"
- "What is prompt injection, and why should a RAG system ignore instructions found inside a retrieved document?"
- "How does conversation memory help when a user asks a follow-up question?"

### Python Syntax and Imports

- "Can you explain what these Python imports are doing and why we need them?"
- "What's the difference between `import json` and `from json import loads`?"
- "Why do we use `import pandas as pd` instead of importing pandas directly?"
- "What does `Path()` do in Python, and how is it different from using a file path as a string?"
- "Can you explain how a Python dictionary stores the question, retrieved context, and generated answer?"
- "I don't understand this function's parameters and return value. Can you explain them one by one?"
- "What does `.get()` do when we are reading values from a dictionary?"
- "How does `json.dumps()` differ from `json.loads()`?"
- "Can you explain how a loop processes multiple questions from a test dataset?"

### Debugging and Troubleshooting

- "I'm getting a `ModuleNotFoundError`. How do I check which package is missing?"
- "The PDF loads, but the extracted text is incomplete. What could be causing this?"
- "My retrieval results don't seem related to the question. What should I check first?"
- "Why does the same question sometimes retrieve different chunks of text?"
- "I'm getting a `KeyError` while accessing the response dictionary. Can you help me understand it?"
- "The generated answer is not following the required JSON format. How can I debug this?"
- "My code works for one question but fails when I run the full golden question set. How do I find the problem?"
- "The model is using information from a lower-trust source even though a higher-trust source is available. How can I check the source selection logic?"
- "How can I check whether the system is carrying information from the previous question into the next response?"

## Dhruv Patel

Folded in from `Part1/Dhruv Patel/AI_USAGE.md`, which Dhruv wrote. Dhruv to confirm.

The code in `Part1/Dhruv Patel/` was written by an AI coding assistant under Dhruv Patel's
direction. He chose the approach (two retrieval tracks behind one answer layer, open-weight models
only, LlamaIndex for Track A, LangGraph for control flow), set the constraints, and reviewed and
ran the results.

| What | AI assistant | Human role |
|---|---|---|
| Ingestion, table parser, figure cropping, trust handling | Wrote the code and checked crops and table parses against the PDFs | Dhruv: requirements, review |
| Track A retriever (LlamaIndex, ChromaDB, BM25, reranker) | The assistant | Dhruv: framework choice, review |
| LangGraph answer graph, memory, checks | The assistant | Dhruv: design decisions, review |
| Development questions (`data/dev_questions.json`) | Wrote them from the PDFs before tuning and checked they are not copied or paraphrased from `Questions.csv` | Dhruv: review |
| Kaggle notebook builder and the equivalence checks | Wrote the builder and checked the inline code against `src/part1`; it also introduced the bug that failed Kaggle v3, then fixed it | Dhruv: asked for the inline layout, approved the check runs and the rule that the rows must match the scored run |
| Evaluation runs and reported numbers | Ran them on Dhruv's RTX 5080 laptop; every number comes from a saved run output | Dhruv: verification |

Models used at run time are open-weight and local (Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B,
Qwen3-VL-4B-Instruct). No hosted LLM or VLM API is called by this code.

---

# Part 2

## Rishitha Gogineni

For Part 2, I used ChatGPT and Claude to understand Stable Diffusion, LoRA fine-tuning, and the image generation process. I mainly used AI to clarify concepts such as LoRA rank, training parameters, and image evaluation metrics. I also used it to learn PyTorch and Hugging Face syntax, understand the purpose of different imports and functions, and troubleshoot errors related to model loading, GPU memory, and running experiments in Google Colab. AI also helped me review parts of the code, compare experiment results, and organize my written observations in clearer language without changing their technical meaning.

## Example AI Prompts

### 1. Understanding Concepts

- "Can you explain how Stable Diffusion generates an image from a text prompt?"
- "I understand basic diffusion, but what happens during the denoising steps?"
- "What is LoRA, and why do we use it instead of training the whole model?"
- "Can you explain what LoRA rank means and how rank 4 differs from rank 32?"
- "What is the purpose of the UNet in Stable Diffusion?"
- "How do inference steps and guidance scale affect a generated image?"
- "Why do we keep the same random seed when comparing generated images?"
- "What does CLIP similarity tell us about the generated image?"
- "Can you explain KID and LPIPS in simple terms and how they differ?"

### 2. Python Syntax and Imports

- "What are `torch`, `diffusers`, `transformers`, and `accelerate` used for in this notebook?"
- "Can you explain why we import `StableDiffusionPipeline` from `diffusers`?"
- "What does `torch.float16` mean, and why is it used on the GPU?"
- "What happens when I write `model.to('cuda')`?"
- "Can you explain the difference between a function argument and a default parameter?"
- "What does `with torch.no_grad():` do during image generation?"
- "Why do we call `.eval()` on a model before evaluation?"
- "Can you explain how the `DataLoader` works in the training loop?"
- "How do I save generated images and metric results to Google Drive from Colab?"

### 3. Debugging and Troubleshooting

- "I'm getting a CUDA out-of-memory error in Colab. How do I find what is using GPU memory?"
- "Can you explain this error when I try to import a package from `diffusers`?"
- "Why are the LoRA weights not loading into the Stable Diffusion pipeline?"
- "My Colab runtime disconnected during training. How can I check which outputs were saved?"
- "Why is the model taking much longer to generate images than I expected?"
- "I'm getting a tensor shape mismatch. Can you help me understand the expected dimensions?"
- "Why does the same prompt give different images when I run it again?"
- "Can you help me check whether the image evaluation code is comparing the correct files?"
- "This code works on CPU but fails on the GPU. What should I check first?"

## Dhruv Patel

Folded in from `Part2/Dhruv Patel/AI_USAGE.md`. That file had no Part 2 counterpart and was
drafted from his own README, notebooks and configs to match his Part 1 and Part 3 declarations.
Dhruv to confirm or correct.

An AI coding assistant was used for the config-driven structure of the run, the data cleaning and
the grouped seed-266 split, the training loop and its scheduler, EMA, min-SNR loss weighting and
caption dropout, the sweep and selection logic, the metric implementations (KID, CLIP, LPIPS), the
safety and memorization checks, the failure-mode selection, the figures, the Hugging Face release
code, and the separate audit notebook. Dhruv chose the dataset, the sweep design and the
preregistered selection rule, set the budget, and reviewed and ran everything.

Training and generation use local open-weight models only: Stable Diffusion 1.5 with the LoRA
adapters trained here, and `openai/clip-vit-base-patch32` for the CLIP and memorization
measurements. No hosted inference API is called by this code.

Every number in `results/` and in the notebook outputs came from running the pipeline, none was
typed in, and the human evaluation was filled in by the three raters themselves.

---

# Part 3

## Rishitha Gogineni

For Part 3, I used ChatGPT and Claude to understand how a multimodal multi-agent system works, including the planner, vision, prompting, generation, and critique agents. I mainly used AI to learn how agents share information, how the critique loop works, and how to handle unsafe or incomplete requests. I also used it to understand Python classes, imports, Pydantic models, and Gradio syntax, and to debug errors in the agent workflow and image generation pipeline. AI helped with reviewing and revising parts of the code, adding tests, calculating evaluation metrics from saved results, and organizing the documentation. I used AI to improve the clarity of my written analysis while keeping the reported experimental results unchanged.

## Example AI Prompts

### 1. Understanding Concepts

- "Can you explain how the five agents work together in this system?"
- "What should the planner agent do before sending a request to the other agents?"
- "Why do we need shared state when multiple agents are working on one request?"
- "How does the vision agent use the uploaded image to answer a question?"
- "What is the difference between the prompting agent and the generation agent?"
- "How does CLIP help the critique agent check a generated image?"
- "Why do we need a maximum number of revisions in the critique loop?"
- "What is a red-team test, and how is it different from a normal test case?"
- "How should we compare the system with and without the critique agent?"

### 2. Python Syntax and Imports

- "Can you explain how Python classes help us keep each agent separate?"
- "What does `from pathlib import Path` do, and when should I use it?"
- "Why do we use Pydantic `BaseModel` for the shared state?"
- "What is the difference between a Python dictionary and a Pydantic model?"
- "Can you explain how to import one agent class from another Python file?"
- "What does `Optional` mean in a Python type annotation?"
- "Can you explain how `try` and `except` handle errors in this workflow?"
- "How do I return an image and text together from a Gradio function?"
- "What is the purpose of `json.dump()` when saving an execution trace?"

### 3. Debugging and Troubleshooting

- "I'm getting an import error when running the project in Colab. How should I check the package path?"
- "Why is Gradio not showing the generated image even though the request finished?"
- "The planner is choosing the wrong route for this request. What should I inspect?"
- "Can you help me trace where the shared state is getting updated incorrectly?"
- "How can I check that the critique agent stops after at most two revisions?"
- "Why are the CLIP scores changing after each image revision?"
- "The LoRA model works separately but fails inside the agent pipeline. What should I check?"
- "Can you help me understand why a request is marked successful even though the image does not meet the rubric?"
- "How do I calculate task success rate and reviewer agreement from the saved CSV files?"

## Dhruv Patel

Folded in from `Part3/Dhruv Patel/AI_USAGE.md`, which Dhruv wrote. Dhruv to confirm.

An AI coding assistant was used for reading the assignment and the teammate's Part 3 reference,
drafting the architecture, writing and debugging the notebook code, writing the test fixtures and
rubrics, setting up the environment, the live Gradio test and the audit notebook.

The application uses local open-weight models only: `Qwen/Qwen3-VL-4B-Instruct`, Stable Diffusion
1.5, `openai/clip-vit-base-patch32` and the Part 2 adapter `dhruv1672/data266-pokemon-lora` at tag
`v2.1`. No hosted inference API is called.

Every output, trace and number in `results/` was produced by running the pipeline, and none was
written or edited by hand. The automated rubric judgements are labelled as automated estimates,
and the human ratings were filled in by the team members themselves.

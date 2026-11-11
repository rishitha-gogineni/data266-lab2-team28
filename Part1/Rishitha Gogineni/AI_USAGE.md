# AI usage, Lab 2 Part 1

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

TODO: Dhruv to declare his own use for Part 1.

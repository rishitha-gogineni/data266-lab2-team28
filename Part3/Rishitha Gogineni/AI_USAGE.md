# AI usage, Lab 2 Part 3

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

TODO: Dhruv to declare his own use for Part 3.

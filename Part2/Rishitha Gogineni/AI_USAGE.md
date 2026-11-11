# AI usage, Lab 2 Part 2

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

TODO: Dhruv to declare his own use for Part 2.

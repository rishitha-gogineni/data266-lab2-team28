"""Local open-weight models, loaded lazily and shared within one process.

Settings (environment variables):
  P1_DEVICE      cuda | cpu (default: cuda if available)
  P1_DTYPE       auto | bfloat16 | float16 | float32 (auto: bf16 when the GPU supports it, else fp16)
  P1_VLM_QUANT   none | 8bit | 4bit (bitsandbytes; default none)
  P1_VLM_MAX_SIDE  longest image side in pixels sent to the VLM (default 1280)
  P1_LEAN_ATTENTION  1 | 0 (default 1): see lean_attention()
No model here calls a hosted API.
"""
from __future__ import annotations

import os
import threading
from typing import Optional

from .contracts import EMBED_MODEL, RERANK_MODEL, VLM_MODEL, SEED
from .guard import block_hosted_apis

block_hosted_apis()
_lock = threading.Lock()
_cache: dict = {}


def local_model_path(repo_id: str) -> str:
    """Resolve a model to a local directory so offline runs (Kaggle without internet) work.

    Order: $P1_MODEL_DIR/<model name> (e.g. an attached Kaggle dataset; several folders may be given,
    separated by the path separator), then the Hugging Face hub cache (no network), then the repo id
    (downloads when online). LlamaIndex otherwise looks in its own cache directory and does not find a
    model that is present in the hub cache.
    """
    for base in (os.environ.get("P1_MODEL_DIR") or "").split(os.pathsep):
        if not base:
            continue
        for cand in (os.path.join(base, repo_id.split("/")[-1]), os.path.join(base, repo_id.replace("/", "--"))):
            if os.path.isdir(cand):
                return cand
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id, local_files_only=True)
    except Exception:
        return repo_id


def device() -> str:
    import torch

    d = os.environ.get("P1_DEVICE")
    if d:
        return d
    return "cuda" if torch.cuda.is_available() else "cpu"


def dtype():
    import torch

    name = os.environ.get("P1_DTYPE", "auto")
    if name == "auto":
        if device() == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return getattr(torch, name)


def seed_everything(seed: int = SEED) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lean_attention() -> bool:
    """Keep grouped-query attention on a kernel whose memory grows with the prompt length, not its square.

    Qwen3 shares each key/value head among several query heads. transformers hands that to PyTorch as
    enable_gqa=True. PyTorch's memory-efficient kernel does not accept that flag, so on a GPU without the flash
    kernel (a T4, or any GPU under Windows) attention falls back to the kernel that builds a
    heads x length x length matrix. Measured with Qwen3-VL-4B in float16: a 4,000-token prompt needed more than
    5 GiB on top of the model (out of memory under a 14 GiB limit) against 0.85 GiB here, and ran three times slower.
    With the flag off, the library takes its own other branch and repeats the keys and values per query head
    before calling the same PyTorch function; the attention computed is the same.
    P1_LEAN_ATTENTION=0 keeps the library default. Returns whether the setting is active.
    """
    if os.environ.get("P1_LEAN_ATTENTION", "1") != "1":
        return False
    try:
        from transformers.integrations import sdpa_attention
    except Exception:
        return False
    if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        return False
    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key, value: False
    return True


# ----------------------------------------------------------------------------- embeddings
EMBED_QUERY_INSTRUCTION = ("Instruct: Given a question about three economics documents, retrieve the text "
                           "passage, table or figure that answers it\nQuery: ")


def embed_model_name() -> str:
    """Embedding model id; P1_EMBED_MODEL overrides (e.g. Qwen/Qwen3-Embedding-4B)."""
    return os.environ.get("P1_EMBED_MODEL") or EMBED_MODEL


def free_embedding() -> None:
    """Unload the embedding model (corpus is embedded once; frees GPU memory for the VLM)."""
    with _lock:
        _cache.pop("embed", None)
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def llama_embedding():
    """LlamaIndex embedding wrapper around Qwen3-Embedding (sentence-transformers backend)."""
    with _lock:
        if "embed" not in _cache:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            lean_attention()
            dev = os.environ.get("P1_EMBED_DEVICE") or device()
            _cache["embed"] = HuggingFaceEmbedding(
                model_name=local_model_path(embed_model_name()), device=dev, query_instruction=EMBED_QUERY_INSTRUCTION,
                text_instruction="", normalize=True, embed_batch_size=16,
                model_kwargs={"dtype": dtype()} if dev == "cuda" else {"dtype": __import__("torch").float32},
            )
        return _cache["embed"]


# ----------------------------------------------------------------------------- reranker
class QwenReranker:
    """Qwen3-Reranker: relevance = P("yes") for (instruction, query, document)."""

    INSTRUCTION = ("Given a question about economics documents, judge whether the document (a text passage, "
                   "a table, or a figure with its description) contains the information needed to answer it")

    def __init__(self, model_name: str = RERANK_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        lean_attention()
        model_name = local_model_path(model_name)
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        # P1_RERANK_OFFLOAD=1 (default): weights stay in CPU memory and visit the GPU only while scoring,
        # so the reranker does not add to the answer model's peak GPU memory
        self.offload = os.environ.get("P1_RERANK_OFFLOAD", "1") == "1" and device() == "cuda"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype()).to(
            "cpu" if self.offload else device()).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
                       "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                       "<|im_start|>user\n")
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.torch = torch

    @staticmethod
    def max_doc_chars() -> int:
        return int(os.environ.get("P1_RERANK_DOC_CHARS", "1200"))

    def score(self, query: str, docs: list[str], batch: int = 4) -> list[float]:
        if self.offload:
            self.model.to(device())
        try:
            return self._score(query, docs, batch)
        finally:
            if self.offload:
                self.model.to("cpu")
            if device() == "cuda":
                self.torch.cuda.empty_cache()

    def _score(self, query: str, docs: list[str], batch: int = 4) -> list[float]:
        out = []
        for i in range(0, len(docs), batch):
            texts = [f"{self.prefix}<Instruct>: {self.INSTRUCTION}\n<Query>: {query}\n<Document>: "
                     f"{d[:self.max_doc_chars()]}{self.suffix}" for d in docs[i:i + batch]]
            enc = self.tok(texts, padding=True, truncation=True, max_length=640, return_tensors="pt").to(device())
            with self.torch.no_grad():
                try:  # only the last position is needed; avoids a (batch x length x vocab) logits tensor
                    logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    logits = self.model(**enc).logits[:, -1, :]
            pair = self.torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out += self.torch.softmax(pair, dim=1)[:, 1].tolist()
        if device() == "cuda":
            self.torch.cuda.empty_cache()
        return out


def reranker() -> QwenReranker:
    with _lock:
        if "rerank" not in _cache:
            _cache["rerank"] = QwenReranker()
        return _cache["rerank"]


# ----------------------------------------------------------------------------- vision-language model
def patch_conv3d_as_linear(model) -> int:
    """Run the vision patch embedding (a Conv3d whose stride equals its kernel) as one matmul.

    Mathematically identical; on some GPU/driver combinations (here: RTX 5080 laptop, Windows) the Conv3d
    kernel cost about 8 ms per patch, which made every figure read take 15-20 s.
    """
    import torch
    import torch.nn.functional as F

    n = 0
    for mod in model.modules():
        proj = getattr(mod, "proj", None)
        if isinstance(proj, torch.nn.Conv3d) and tuple(proj.kernel_size) == tuple(proj.stride) and \
                proj.padding in ((0, 0, 0), 0, "valid") and proj.groups == 1:
            w = proj.weight.detach().reshape(proj.out_channels, -1)
            b = proj.bias.detach() if proj.bias is not None else None
            k = w.shape[1]

            def fwd(hidden_states, _w=w, _b=b, _k=k, _e=proj.out_channels):
                x = hidden_states.reshape(-1, _k).to(_w.dtype)
                return F.linear(x, _w, _b).view(-1, _e)

            mod.forward = fwd
            n += 1
    return n


class QwenVL:
    """Qwen3-VL Instruct for figure reading and answer writing (greedy decoding)."""

    def __init__(self, model_name: str = VLM_MODEL):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.lean_attention = lean_attention()
        model_name = local_model_path(model_name)
        quant = os.environ.get("P1_VLM_QUANT", "none")
        kw = {"dtype": dtype()}
        if quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype(),
                                                            bnb_4bit_quant_type="nf4")
                                         if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
            kw["device_map"] = {"": 0}
        self.model = AutoModelForImageTextToText.from_pretrained(model_name, **kw)
        if quant not in ("4bit", "8bit"):
            self.model = self.model.to(device())
        self.model.eval()
        if os.environ.get("P1_PATCH_CONV3D", "1") == "1":
            self.patched = patch_conv3d_as_linear(self.model)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.max_side = int(os.environ.get("P1_VLM_MAX_SIDE", "1280"))
        self.torch = torch

    def _image(self, path):
        from PIL import Image

        im = Image.open(path).convert("RGB")
        w, h = im.size
        s = self.max_side / max(w, h)
        if s < 1:
            im = im.resize((max(28, int(w * s)), max(28, int(h * s))))
        return im

    def generate(self, prompt: str, images: Optional[list] = None, system: Optional[str] = None,
                 max_new_tokens: int = 400) -> str:
        content = []
        for p in images or []:
            content.append({"type": "image", "image": self._image(p)})
        content.append({"type": "text", "text": prompt})
        messages = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        text = self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()
        del inputs, out
        self.torch.cuda.empty_cache() if self.torch.cuda.is_available() else None
        return text


def vlm() -> QwenVL:
    with _lock:
        if "vlm" not in _cache:
            _cache["vlm"] = QwenVL()
        return _cache["vlm"]


def peak_gpu_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:
        pass
    return 0.0

"""EmbeddingGemma 2 (text part, 270M, INT8 ONNX) on the CPU: no torch, no GPU memory taken from ComfyUI.

The model loads on first use and is dropped after MODEL_IDLE_UNLOAD seconds without calls.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from memory_mcp import config

log = logging.getLogger(__name__)

QUERY_PREFIX = "task: search result | query: "
DOC_PREFIX = "title: {title} | text: "
MAX_TOKENS = 512   # memories are short; longer ones are cut, the head carries the meaning

_lock = threading.Lock()
_state: dict = {"session": None, "tok": None, "last": 0.0}


def model_id() -> str:
    return f"{config.MODEL_REPO}/{config.MODEL_FILE}@{config.DIM}"


MODEL_FILES = ("{model}_data", "{model}", "tokenizer.json")


def download() -> tuple[str, str]:
    """Model and tokenizer paths: from the local Hugging Face cache, downloaded once if missing (~330 MB)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    paths = []
    for name in MODEL_FILES:
        name = name.format(model=config.MODEL_FILE)
        try:
            paths.append(hf_hub_download(config.MODEL_REPO, name, local_files_only=True))
        except LocalEntryNotFoundError:
            log.info("downloading %s/%s", config.MODEL_REPO, name)
            paths.append(hf_hub_download(config.MODEL_REPO, name))
    return paths[1], paths[2]


def _load() -> None:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    t0 = time.monotonic()
    path, tok_path = download()
    tok = Tokenizer.from_file(tok_path)
    tok.enable_truncation(MAX_TOKENS)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = config.THREADS
    opts.enable_cpu_mem_arena = False   # the arena keeps peak buffers: 1.1 GB vs 0.5 GB resident, same speed
    _state["session"] = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    _state["tok"] = tok
    log.info("embedding model loaded in %.1f s", time.monotonic() - t0)


def loaded() -> bool:
    return _state["session"] is not None


def unload_if_idle() -> bool:
    with _lock:
        if loaded() and time.monotonic() - _state["last"] > config.MODEL_IDLE_UNLOAD:
            _state["session"] = _state["tok"] = None
            log.info("embedding model unloaded after idle")
            return True
    return False


def _run(texts: list[str]) -> np.ndarray:
    with _lock:
        if not loaded():
            _load()
        _state["last"] = time.monotonic()
        enc = _state["tok"].encode_batch(texts)
        width = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), width), np.int64)
        mask = np.zeros((len(enc), width), np.int64)
        for i, e in enumerate(enc):
            ids[i, : len(e.ids)] = e.ids
            mask[i, : len(e.ids)] = 1
        empty = np.zeros((0, 512), np.float32)
        feeds = {"input_ids": ids, "attention_mask": mask,
                 "image_features": empty, "video_features": empty, "audio_features": empty}
        vec = _state["session"].run(["sentence_embedding"], feeds)[0][:, : config.DIM]
    vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
    return vec.astype(np.float32)


def encode_docs(texts: list[str], titles: list[str | None] | None = None, batch: int = 16) -> np.ndarray:
    titles = titles or [None] * len(texts)
    full = [DOC_PREFIX.format(title=t or "none") + x for t, x in zip(titles, texts)]
    return np.vstack([_run(full[i : i + batch]) for i in range(0, len(full), batch)])


def encode_query(text: str) -> np.ndarray:
    return _run([QUERY_PREFIX + text])[0]


class EmbeddingProvider:
    """What the index needs from an embedding model; another model only has to implement these four."""

    def encode_documents(self, texts: list[str], titles: list[str | None] | None = None) -> np.ndarray:
        raise NotImplementedError

    def encode_query(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def get_model_id(self) -> str:
        raise NotImplementedError

    def get_dimension(self) -> int:
        raise NotImplementedError


class GemmaOnnx(EmbeddingProvider):
    def encode_documents(self, texts, titles=None):
        return encode_docs(texts, titles)

    def encode_query(self, query):
        return encode_query(query)

    def get_model_id(self):
        return model_id()

    def get_dimension(self):
        return config.DIM


default_provider = GemmaOnnx()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
translate_nllb.py
────────────────────────────────────────────────────────────
Robust NLLB-200 helper that **never drops timestamps or formatting**,
tuned for 32 GB GPUs (Blackwell/Ada+).

Key upgrades
• Default model: facebook/nllb-200-1.3B (override via NLLB_MODEL)
• Auto-pick GPU with most free memory (override policy via GPU_SELECT_POLICY)
• bf16/fp16 + AMP, SDPA/Flash attention when available
• Token-budget batching to keep the GPU busy
• Optional torch.compile + warmup

Environment knobs (all optional)
────────────────────────────────
NLLB_MODEL=facebook/nllb-200-1.3B
TGT_LANG=hin_Deva
GPU_SELECT_POLICY=max_free      # max_free | max_total | env
CUDA_DEVICE=cuda:0              # used when GPU_SELECT_POLICY=env
AMP_DTYPE=bf16                  # bf16 | fp16
ATTN_IMPL=sdpa                  # sdpa | flash_attention_2 | eager
MAX_TOKENS_PER_BATCH=16384
MAX_NEW_DEFAULT=256
TOKENIZER_THREADS=2
"""

from __future__ import annotations
import logging
import os
import pathlib
from typing import Dict, List, Tuple

LOG_DIR = pathlib.Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Prefer 'regex' for Unicode \p{}; fall back to 're'
try:
    import regex as re
    _HAS_REGEX = True
except ModuleNotFoundError:
    import re  # type: ignore
    _HAS_REGEX = False

import torch
from langdetect import detect
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ─────────── Config ───────────
MODEL_NAME  = os.getenv("NLLB_MODEL", "facebook/nllb-200-1.3B")
TGT_LANG    = os.getenv("TGT_LANG", "hin_Deva")
GPU_POLICY  = os.getenv("GPU_SELECT_POLICY", "max_free")   # max_free | max_total | env
REQUESTED_CUDA = os.getenv("CUDA_DEVICE")                  # respected only if GPU_POLICY=env

AMP_DTYPE_STR = os.getenv("AMP_DTYPE", "bf16").lower()     # bf16 | fp16
ATTN_IMPL     = os.getenv("ATTN_IMPL", "sdpa")             # sdpa | flash_attention_2 | eager

BATCH_SIZE  = 12                                           # fallback limiter
MAX_TOKENS_PER_BATCH = int(os.getenv("MAX_TOKENS_PER_BATCH", "16384"))
MAX_NEW_DEFAULT      = int(os.getenv("MAX_NEW_DEFAULT", "256"))
TOKENIZER_THREADS    = int(os.getenv("TOKENIZER_THREADS", "2"))

# Global PyTorch hints
torch.set_float32_matmul_precision("high")
torch.set_num_threads(max(1, TOKENIZER_THREADS))
try:
    # Allow TF32 on FP32 matmuls (Ampere+)
    torch.backends.cuda.matmul.allow_tf32 = True
except Exception:
    pass
# Prefer fast SDPA kernels if available
try:
    from torch.backends.cuda import sdp_kernel
    # Enable fast paths; disable pure-math fallback
    sdp_kernel.enable_flash(True)
    sdp_kernel.enable_mem_efficient(True)
    sdp_kernel.enable_math(False)
except Exception:
    pass

logging.basicConfig(
    filename=LOG_DIR / "translate.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    force=True,
)

# ─────────── Language codes ───────────
LANG_CODE_MAP: Dict[str, str] = {
    "af": "afr_Latn", "ar": "arb_Arab", "bn": "ben_Beng", "bg": "bul_Cyrl",
    "cs": "ces_Latn", "da": "dan_Latn", "de": "deu_Latn", "el": "ell_Grek",
    "en": "eng_Latn", "es": "spa_Latn", "fa": "fas_Arab", "fi": "fin_Latn",
    "fr": "fra_Latn", "gu": "guj_Gujr", "he": "heb_Hebr", "hi": "hin_Deva",
    "hr": "hrv_Latn", "hu": "hun_Latn", "id": "ind_Latn", "it": "ita_Latn",
    "ja": "jpn_Jpan", "ko": "kor_Hang", "ml": "mal_Mlym", "mr": "mar_Deva",
    "ms": "zsm_Latn", "nl": "nld_Latn", "no": "nob_Latn", "pa": "pan_Guru",
    "pl": "pol_Latn", "pt": "por_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl",
    "sv": "swe_Latn", "ta": "tam_Taml", "te": "tel_Telu", "th": "tha_Thai",
    "tr": "tur_Latn", "uk": "ukr_Cyrl", "ur": "urd_Arab", "vi": "vie_Latn",
    "zh": "zho_Hans", "zh-cn": "zho_Hans", "zh-tw": "zho_Hant",
}

# ─────────── Markdown link round-trip ───────────
LINK_RE = re.compile(r"\[([^\]]+?)\]\((https?://[^\s)]+)\)")
def md_to_html(text: str) -> str:
    return LINK_RE.sub(r'<a href="\2">\1</a>', text)

HTML_LINK_RE = re.compile(r'<a\s+href="(https?://[^"]+)">(.*?)</a>', re.I | re.S)
def html_to_md(text: str) -> str:
    return HTML_LINK_RE.sub(r'[\2](\1)', text)

# ─────────── Protect e-mail / code / emojis ───────────
_EMOJI_RE = (
    r"(?:\p{Extended_Pictographic}|&\#(?:x[0-9A-Fa-f]{4,6}|\d{3,7});)"
    if _HAS_REGEX else
    r"(?:[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]|&\#(?:x[0-9A-Fa-f]{4,6}|\d{3,7});)"
)
PROTECT_RE = re.compile(rf"""(
      [\w.+-]+@[\w.-]+                 | # e-mail
      `[^`]+`                          | # inline code
      {_EMOJI_RE}                        # emojis
)""", re.X)
S_L, S_R = "§§", "§§"

def _protect(txt: str) -> Tuple[str, Dict[str, str]]:
    repl: Dict[str, str] = {}
    def sub(m):
        tag = f"{S_L}{len(repl)}{S_R}"
        repl[tag] = m.group(0)
        return tag
    return PROTECT_RE.sub(sub, txt), repl

def _restore(txt: str, repl: Dict[str, str]) -> str:
    for tag, payload in repl.items():
        txt = txt.replace(tag, payload)
    return txt

# ─────────── Timestamp / index preservation ───────────
IDX_RE  = re.compile(r"^\d+$")
TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3}")
TIMESTAMP_LINE = re.compile(
    r"""^(\s*[-•]?\s*(?:\*\*[0-9:. ]+\*\*|\[[0-9:. ]+\])\s*[–-]\s*)(.*)$""",
    re.X,
)

# ─────────── GPU selection ───────────
def _auto_select_cuda_device() -> str:
    if not torch.cuda.is_available():
        logging.warning("CUDA not available; falling back to CPU.")
        return "cpu"

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    # Map visible devices so we can log nicely
    visible_map = [v.strip() for v in visible.split(",") if v.strip()] or [str(i) for i in range(torch.cuda.device_count())]

    if GPU_POLICY == "env" and REQUESTED_CUDA:
        logging.info("GPU policy=env, using CUDA_DEVICE=%s", REQUESTED_CUDA)
        return REQUESTED_CUDA

    candidates = list(range(torch.cuda.device_count()))
    if not candidates:
        return "cpu"

    if GPU_POLICY == "max_total":
        best = max(candidates, key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        reason = "max_total"
    else:
        # default: max_free
        def free_bytes(i: int) -> int:
            try:
                free, total = torch.cuda.mem_get_info(i)
                return free
            except Exception:
                return 0
        best = max(candidates, key=free_bytes)
        reason = "max_free"

    name = torch.cuda.get_device_name(best)
    cap  = torch.cuda.get_device_capability(best)
    total = torch.cuda.get_device_properties(best).total_memory / (1024**3)
    logging.info("Selected GPU %s (logical %d via %s): %s, cc=%s, total=%.1f GB",
                 visible_map[best] if best < len(visible_map) else best, best, reason, name, cap, total)
    return f"cuda:{best}"

# ─────────── Dtype / AMP selection (favor Blackwell bf16) ───────────
def _choose_amp_dtype(device: str):
    if device == "cpu":
        return None, None
    # Try to prefer bf16 on Blackwell/Ada+
    try:
        idx = int(device.split(":")[1])
        major, minor = torch.cuda.get_device_capability(idx)
    except Exception:
        major = 0
    prefer_bf16 = (AMP_DTYPE_STR == "bf16") or (major >= 9)  # cc 9.x ~ Blackwell
    if prefer_bf16 and torch.cuda.is_bf16_supported():
        return torch.bfloat16, torch.bfloat16
    return torch.float16, torch.float16

# ─────────── Model load (fp16/bf16 + SDPA/Flash + compile + warmup) ───────────
def load_model():
    device = _auto_select_cuda_device()
    amp_param_dtype, amp_cast_dtype = _choose_amp_dtype(device)

    logging.info("Loading model %s on %s …", MODEL_NAME, device)
    logging.info("Attention impl requested: %s", ATTN_IMPL)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # Try to request optimized attention at load time; fall back gracefully
    model_kwargs = {}
    if amp_param_dtype is not None:
        model_kwargs["torch_dtype"] = amp_param_dtype
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME,
            attn_implementation=ATTN_IMPL,
            **model_kwargs
        )
    except TypeError:
        # Older HF: attn_implementation not accepted
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, **model_kwargs)
        try:
            model.config.attn_implementation = ATTN_IMPL
        except Exception:
            pass

    model = model.to(device).eval()

    # Log device/dtype
    try:
        p = next(model.parameters())
        logging.info("Model device=%s dtype=%s", p.device, p.dtype)
    except Exception:
        pass

    # Optional torch.compile (PyTorch ≥2.1). Dynamic shapes may limit gains; safe try.
    try:
        model = torch.compile(model, mode="max-autotune")
        logging.info("torch.compile enabled")
    except Exception as e:
        logging.info("torch.compile skipped: %s", e)

    # Warmup to populate kernels/autotune
    try:
        _warmup(tok, model, device, amp_cast_dtype)
        logging.info("Warmup completed")
    except Exception as e:
        logging.info("Warmup skipped: %s", e)

    return tok, model, device, amp_cast_dtype

def _warmup(tok: AutoTokenizer, model: AutoModelForSeq2SeqLM, device: str, amp_cast_dtype):
    dummy = ["Warmup line."] * 64
    with torch.inference_mode(), (
        torch.autocast(device_type="cuda", dtype=amp_cast_dtype) if device.startswith("cuda") else contextlib.nullcontext()  # type: ignore
    ):
        enc = tok(dummy, padding=True, truncation=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        _ = model.generate(**enc, max_new_tokens=16, num_beams=1, do_sample=False, use_cache=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

# Lazy import to avoid unconditional dependency
import contextlib

tok, model, CUDA_DEVICE, AMP_CAST_DTYPE = load_model()

# ─────────── Batched translate with AMP & token budget ───────────
def _translate_batch(lines: List[str], src: str, bos: int) -> List[str]:
    use_amp = CUDA_DEVICE.startswith("cuda") and AMP_CAST_DTYPE is not None
    amp_ctx = torch.autocast(device_type="cuda", dtype=AMP_CAST_DTYPE) if use_amp else contextlib.nullcontext()
    with torch.inference_mode(), amp_ctx:
        enc = tok(
            lines,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(CUDA_DEVICE, non_blocking=True) for k, v in enc.items()}
        seq_len = int(enc["input_ids"].shape[1])
        budget = max(min(int(seq_len * 1.3) + 8, 1024), MAX_NEW_DEFAULT)
        ids = model.generate(
            **enc,
            forced_bos_token_id=bos,
            max_new_tokens=budget,
            no_repeat_ngram_size=3,
            num_beams=1,
            do_sample=False,
            use_cache=True,
        )
        outs = tok.batch_decode(ids, skip_special_tokens=True)
    return outs

# ─────────── Public API ───────────
def translate_text(raw: str, target_lang: str = TGT_LANG, src_lang: str | None = None) -> str | None:
    if not isinstance(raw, str):
        logging.error("translate_text expected string input, got %s: %r", type(raw).__name__, raw)
        return None

    # Detect once per request if not provided
    try:
        src_code = (src_lang or detect(raw)).lower()
    except Exception:
        src_code = "en"
    src = LANG_CODE_MAP.get(src_code, "eng_Latn")
    tgt = LANG_CODE_MAP.get(target_lang.lower(), target_lang)
    if src == tgt:
        return raw

    bos_id = tok.convert_tokens_to_ids(tgt)

    # 1) Markdown links → HTML anchors (safer through translation)
    raw = md_to_html(raw)

    # 2) Protect e-mails / inline code / emojis
    protected, repl = _protect(raw)
    lines = protected.splitlines(False)

    out: List[str] = []
    batch: List[str] = []
    prefixes: List[str] = []

    # Precompute token lengths for packing
    line_tokens = [
        (len(tok(ln, truncation=True, max_length=512).input_ids) if ln.strip() else 1)
        for ln in lines
    ]

    def flush():
        if not batch:
            return
        translated = _translate_batch(batch, src, bos_id)
        out.extend(p + t for p, t in zip(prefixes, translated))
        batch.clear(); prefixes.clear()
        flush.cur_tokens = 0
    flush.cur_tokens = 0  # type: ignore[attr-defined]

    for ln, ln_len in zip(lines, line_tokens):
        # Preserve blank lines / indices / SRT timestamps
        if not ln.strip():
            flush(); out.append(""); continue
        if IDX_RE.match(ln) or TIME_RE.match(ln):
            flush(); out.append(ln); continue

        m = TIMESTAMP_LINE.match(ln)
        if m:
            flush()
            prefix, body = m.group(1), m.group(2)
            if body.strip():
                body_tr = _translate_batch([body], src, bos_id)[0]
                out.append(prefix + body_tr)
            else:
                out.append(prefix)
            continue

        # Pack non-timestamp lines by token budget
        if flush.cur_tokens + ln_len > MAX_TOKENS_PER_BATCH:
            flush()
        prefixes.append("")
        batch.append(ln)
        flush.cur_tokens += ln_len  # type: ignore[attr-defined]

        # Helpful early flush to avoid huge latency with many tiny lines
        if len(batch) >= BATCH_SIZE and flush.cur_tokens >= MAX_TOKENS_PER_BATCH // 2:
            flush()

    flush()

    # 3) Restore protected parts & HTML→Markdown
    result = _restore("\n".join(out), repl)
    return html_to_md(result)


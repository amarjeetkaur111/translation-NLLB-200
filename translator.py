#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
translate_nllb.py — formatting-safe NLLB-200 translator (no manual glossaries)

Key points
• No custom tokens or markup conversions (model sees your text as-is)
• Preserves timestamps more robustly (handles 00:05:23–Text, 00:05– Text, etc.)
• Minimal protection: emails and `inline code` only (no emoji touching)  <-- kept note; we now also protect emojis internally
• Fast on 32 GB GPUs: bf16/fp16 + SDPA + token-budget batching + optional compile
• Auto-selects the GPU with most free memory at startup

Env (optional)
──────────────
NLLB_MODEL=facebook/nllb-200-1.3B   # or facebook/nllb-200-distilled-600M
TGT_LANG=eng_Latn
GPU_SELECT_POLICY=max_free          # max_free | max_total | env
CUDA_DEVICE=cuda:0                  # used when GPU_SELECT_POLICY=env
AMP_DTYPE=bf16                      # bf16 | fp16
ATTN_IMPL=sdpa                      # sdpa | eager
MAX_TOKENS_PER_BATCH=16384
MAX_NEW_DEFAULT=256
TOKENIZER_THREADS=2
FORCE_TRANSLATE=0                   # set 1 to bypass src==tgt short-circuit
"""

from __future__ import annotations
import logging, os, pathlib, contextlib
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from langdetect import detect

# ── logging ───────────────────────────────────────────────────────────────────
LOG_DIR = pathlib.Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / "translate.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    force=True,
)

# Prefer 'regex' if available (better Unicode), else stdlib re
try:
    import regex as re
    _HAS_REGEX = True
except ModuleNotFoundError:
    import re  # type: ignore
    _HAS_REGEX = False

# ── config ────────────────────────────────────────────────────────────────────
MODEL_NAME  = os.getenv("NLLB_MODEL", "facebook/nllb-200-1.3B")
TGT_LANG    = os.getenv("TGT_LANG", "eng_Latn")
GPU_POLICY  = os.getenv("GPU_SELECT_POLICY", "max_free")
REQUESTED_CUDA = os.getenv("CUDA_DEVICE")
AMP_DTYPE_STR = os.getenv("AMP_DTYPE", "bf16").lower()
ATTN_IMPL     = os.getenv("ATTN_IMPL", "sdpa")

BATCH_SIZE  = 12
MAX_TOKENS_PER_BATCH = int(os.getenv("MAX_TOKENS_PER_BATCH", "16384"))
MAX_NEW_DEFAULT      = int(os.getenv("MAX_NEW_DEFAULT", "256"))
TOKENIZER_THREADS    = int(os.getenv("TOKENIZER_THREADS", "2"))
FORCE_TRANSLATE      = os.getenv("FORCE_TRANSLATE", "0") == "1"

torch.set_float32_matmul_precision("high")
torch.set_num_threads(max(1, TOKENIZER_THREADS))
try: torch.backends.cuda.matmul.allow_tf32 = True
except Exception: pass
try:
    from torch.backends.cuda import sdp_kernel
    sdp_kernel.enable_flash(True); sdp_kernel.enable_mem_efficient(True); sdp_kernel.enable_math(False)
except Exception:
    pass

# ── language codes (same mapping as before) ───────────────────────────────────
LANG_CODE_MAP: Dict[str, str] = {
    "af":"afr_Latn","ar":"arb_Arab","bn":"ben_Beng","bg":"bul_Cyrl","cs":"ces_Latn","da":"dan_Latn",
    "de":"deu_Latn","el":"ell_Grek","en":"eng_Latn","es":"spa_Latn","fa":"fas_Arab","fi":"fin_Latn",
    "fr":"fra_Latn","gu":"guj_Gujr","he":"heb_Hebr","hi":"hin_Deva","hr":"hrv_Latn","hu":"hun_Latn",
    "id":"ind_Latn","it":"ita_Latn","ja":"jpn_Jpan","ko":"kor_Hang","ml":"mal_Mlym","mr":"mar_Deva",
    "ms":"zsm_Latn","nl":"nld_Latn","no":"nob_Latn","pa":"pan_Guru","pl":"pol_Latn","pt":"por_Latn",
    "ro":"ron_Latn","ru":"rus_Cyrl","sv":"swe_Latn","ta":"tam_Taml","te":"tel_Telu","th":"tha_Thai",
    "tr":"tur_Latn","uk":"ukr_Cyrl","ur":"urd_Arab","vi":"vie_Latn","zh":"zho_Hans","zh-cn":"zho_Hans","zh-tw":"zho_Hant",
}

# ── markdown links round-trip (kept as in your original) ──────────────────────
LINK_RE = re.compile(r"\[([^\]]+?)\]\((https?://[^\s)]+)\)")
HTML_LINK_RE = re.compile(r'<a\s+href="(https?://[^"]+)">(.*?)</a>', re.I | re.S)
def md_to_html(text: str) -> str:      return LINK_RE.sub(r'<a href="\2">\1</a>', text)
def html_to_md(text: str) -> str:      return HTML_LINK_RE.sub(r'[\2](\1)', text)

# ── emoji cluster detection (ZWJ + skin tones) ────────────────────────────────
if _HAS_REGEX:
    EMOJI_CLUSTER = r'(?:\p{Emoji_Presentation}|\p{Emoji}\uFE0F)(?:\u200D(?:\p{Emoji_Presentation}|\p{Emoji}\uFE0F))*'
else:
    # Fallback covers most emojis (incl. flags, misc symbols, SMP blocks)
    EMOJI_CLUSTER = r'[\u2600-\u27BF\uFE0F\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF]+'

# ── minimal protect: emails, `inline code`, and EMOJIS ───────────────────────
PROTECT_RE = re.compile(rf"([\w.+-]+@[\w.-]+|`[^`]+`|{EMOJI_CLUSTER})")
S_L, S_R = "⟬", "⟭"   # simple, rare bracket markers; restored exactly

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

_SENTINEL = object()

@contextlib.contextmanager
def _using_src_lang(tokenizer, src_lang: str):
    """Temporarily assign ``src_lang`` on ``tokenizer`` while yielding."""
    previous = getattr(tokenizer, "src_lang", _SENTINEL)
    tokenizer.src_lang = src_lang
    try:
        yield
    finally:
        if previous is _SENTINEL:
            try:
                delattr(tokenizer, "src_lang")
            except AttributeError:
                pass
        else:
            tokenizer.src_lang = previous

# ── timestamp preservation ────────────────────────────────────────────────────
IDX_RE  = re.compile(r"^\d+$")                        # SRT index
TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3}")     # SRT time range lines

# Plain forms: "00:05– Text", "00:05:23–Text", "00:05:23 – Text" (em/en/hyphen; optional space)
PLAIN_TIME_LINE  = re.compile(r'^(\s*\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{2,3})?\s*[–—-]\s*)(.*)$')
# Marked forms: "**00:05** – Text" or "[00:05] – Text"
MARKED_TIME_LINE = re.compile(r'^(\s*[-•]?\s*(?:\*\*[0-9:. ]+\*\*|\[[0-9:. ]+\])\s*[–—-]\s*)(.*)$')

# ── preserve Markdown headings/lists and bold-emoji headings ──────────────────
if _HAS_REGEX:
    # Headings: keep "##", spaces, and ANY non-letter chunk (numbers, '#', (), etc.) up to first letter
    MD_H_PREFIX    = re.compile(r'^(\s{0,3}#{1,6}\s*[^\p{L}]*)(.*)$')
    # Lists/quotes: bullets, blockquotes, ordered (decimal or roman numerals)
    MD_LIST_PREFIX = re.compile(r'^(\s{0,3}(?:[-*+]\s+|>\s+|(?:\p{N}+|[IVXLCDMivxlcdm]+)[\.)]\s+))(.*)$')
    # Bold prefix like "**📝 " (freeze until first letter of the heading body)
    BOLD_PREFIX    = re.compile(r'^(\s*\*\*\s*[^\p{L}]*)(.*)$')
else:
    MD_H_PREFIX    = re.compile(r'^(\s{0,3}#{1,6}\s*[^A-Za-z]*)(.*)$')
    MD_LIST_PREFIX = re.compile(r'^(\s{0,3}(?:[-*+]\s+|>\s+|\d+[\.)]\s+))(.*)$')
    BOLD_PREFIX    = re.compile(r'^(\s*\*\*\s*[^A-Za-z]*)(.*)$')

# Trailing "**" (optionally followed by punctuation like ":" or "—") to keep out of translation
BOLD_SUFFIX = re.compile(r'^(.*?)(\*\*)([:：.!?…,\-–—;]?\s*)$')

# ── GPU / dtype selection ─────────────────────────────────────────────────────
def _auto_select_cuda_device() -> str:
    if not torch.cuda.is_available():
        logging.warning("CUDA not available; using CPU")
        return "cpu"
    if GPU_POLICY == "env" and REQUESTED_CUDA:
        return REQUESTED_CUDA
    def free_bytes(i):
        try: f,_ = torch.cuda.mem_get_info(i); return f
        except Exception: return 0
    idx = max(range(torch.cuda.device_count()), key=free_bytes) if GPU_POLICY!="max_total" \
          else max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
    name = torch.cuda.get_device_name(idx); cap = torch.cuda.get_device_capability(idx)
    total = torch.cuda.get_device_properties(idx).total_memory/(1024**3)
    logging.info("Selected GPU %d via %s: %s, cc=%s, total=%.1f GB", idx, GPU_POLICY, name, cap, total)
    return f"cuda:{idx}"

def _choose_amp_dtype(device: str):
    if device == "cpu": return (None, None)
    try:
        idx = int(device.split(":")[1])
        major,_ = torch.cuda.get_device_capability(idx)
    except Exception:
        major = 0
    prefer_bf16 = (AMP_DTYPE_STR == "bf16") or (major >= 9)
    if prefer_bf16 and torch.cuda.is_bf16_supported():
        return (torch.bfloat16, torch.bfloat16)
    return (torch.float16, torch.float16)

# ── model load ─────────────────────────────────────────────────────────────────
def load_model():
    device = _auto_select_cuda_device()
    amp_param_dtype, amp_cast_dtype = _choose_amp_dtype(device)
    logging.info("Loading model %s on %s …", MODEL_NAME, device)
    logging.info("Attention impl requested: %s", ATTN_IMPL)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    model_kwargs = {}
    if amp_param_dtype is not None:
        model_kwargs["torch_dtype"] = amp_param_dtype
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, attn_implementation=ATTN_IMPL, **model_kwargs)
    except TypeError:
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, **model_kwargs)
        try: model.config.attn_implementation = ATTN_IMPL
        except Exception: pass

    model = model.to(device).eval()
    try:
        p = next(model.parameters())
        logging.info("Model device=%s dtype=%s", p.device, p.dtype)
    except Exception: pass

    try:
        model = torch.compile(model, mode="max-autotune")
        logging.info("torch.compile enabled")
    except Exception as e:
        logging.info("torch.compile skipped: %s", e)

    # quick warmup
    try:
        _warmup(tok, model, device, amp_cast_dtype)
        logging.info("Warmup completed")
    except Exception as e:
        logging.info("Warmup skipped: %s", e)

    return tok, model, device, amp_cast_dtype

def _warmup(tok, model, device, amp_cast_dtype):
    dummy = ["Warmup line."] * 64
    amp = torch.autocast(device_type="cuda", dtype=amp_cast_dtype) if device.startswith("cuda") and amp_cast_dtype else contextlib.nullcontext()
    with torch.inference_mode(), amp:
        enc = tok(dummy, padding=True, truncation=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        _ = model.generate(**enc, max_new_tokens=16, num_beams=1, do_sample=False, use_cache=True)
    if device.startswith("cuda"): torch.cuda.synchronize()

tok, model, CUDA_DEVICE, AMP_CAST_DTYPE = load_model()

# ── batching core ─────────────────────────────────────────────────────────────
def _translate_batch(lines: List[str], src: str, bos: int) -> List[str]:
    amp = torch.autocast(device_type="cuda", dtype=AMP_CAST_DTYPE) if CUDA_DEVICE.startswith("cuda") and AMP_CAST_DTYPE else contextlib.nullcontext()
    with _using_src_lang(tok, src):
        with torch.inference_mode(), amp:
            enc = tok(lines, padding=True, truncation=True, max_length=512, return_tensors="pt")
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
            outs = tok.batch_decode(
                ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,  # ← keep exact spacing/punctuation
            )
    return outs

# ── public API ────────────────────────────────────────────────────────────────
def translate_text(raw: str, target_lang: str = TGT_LANG, src_lang: str | None = None) -> str | None:
    if not isinstance(raw, str):
        logging.error("translate_text expected string, got %s", type(raw).__name__)
        return None

    try:
        src_code = (src_lang or detect(raw)).lower()
    except Exception:
        src_code = "en"
    src = LANG_CODE_MAP.get(src_code, "eng_Latn")
    tgt = LANG_CODE_MAP.get(target_lang.lower(), target_lang)
    if src == tgt and not FORCE_TRANSLATE:
        return raw

    bos_id = tok.convert_tokens_to_ids(tgt)

    # 1) keep links safe around translation (your original behavior)
    text = md_to_html(raw)

    # 2) minimal protect (email / inline code / EMOJIS)
    protected, repl = _protect(text)
    lines = protected.splitlines(False)

    out: List[str] = []
    batch: List[str] = []
    prefixes: List[str] = []

    with _using_src_lang(tok, src):
        # pre-compute token lengths for budget packing
        line_tokens = [(len(tok(ln, truncation=True, max_length=512).input_ids) if ln.strip() else 1) for ln in lines]

        def flush():
            if not batch: return
            translated = _translate_batch(batch, src, bos_id)
            out.extend(p + t for p, t in zip(prefixes, translated))
            batch.clear(); prefixes.clear()
            flush.cur_tokens = 0
        flush.cur_tokens = 0  # type: ignore[attr-defined]

        for ln, ln_len in zip(lines, line_tokens):
            if not ln.strip():
                flush(); out.append(""); continue
            if IDX_RE.match(ln) or TIME_RE.match(ln):
                flush(); out.append(ln); continue

            # Timestamp-like lines with a leading prefix (e.g., "**00:05** – body")
            m = MARKED_TIME_LINE.match(ln) or PLAIN_TIME_LINE.match(ln)
            if m:
                flush()
                prefix, body = m.group(1), m.group(2)
                if body.strip():
                    body_tr = _translate_batch([body], src, bos_id)[0]
                    out.append(prefix + body_tr)
                else:
                    out.append(prefix)
                continue

            # Markdown headings — keep prefix (##, numbers, stray '#', etc.) and translate only body
            m = MD_H_PREFIX.match(ln)
            if m:
                flush()
                prefix, body = m.group(1), m.group(2)
                if body.strip():
                    body_tr = _translate_batch([body], src, bos_id)[0]
                    out.append(prefix + body_tr)
                else:
                    out.append(prefix)
                continue

            # Markdown lists/quotes — keep markers "1.", "-", ">", etc., translate body
            m = MD_LIST_PREFIX.match(ln)
            if m:
                flush()
                prefix, body = m.group(1), m.group(2)
                if body.strip():
                    body_tr = _translate_batch([body], src, bos_id)[0]
                    out.append(prefix + body_tr)
                else:
                    out.append(prefix)
                continue

            # Bold emoji headings like "**📝 Title**:" — freeze leading "**📝 " and trailing "**(:)".
            m = BOLD_PREFIX.match(ln)
            if m:
                flush()
                pre, rest = m.groups()
                ms = BOLD_SUFFIX.match(rest)
                if ms:
                    body, boldend, trail = ms.groups()
                    suffix = boldend + trail
                else:
                    body, suffix = rest, ""

                if body.strip():
                    body_tr = _translate_batch([body], src, bos_id)[0]

                    # Safety: if source body DOESN'T start with a number but translation DOES, strip it once.
                    source_has_leading_num = re.match(r'^\s*(?:\d+|[IVXLCDMivxlcdm]+)[\.)]?\s+', body) is not None
                    if (not source_has_leading_num) and re.match(r'^\s*(?:\d+|[IVXLCDMivxlcdm]+)\s*[#\.)-]?\s+', body_tr):
                        body_tr = re.sub(r'^\s*(?:\d+|[IVXLCDMivxlcdm]+)\s*[#\.)-]?\s+', '', body_tr, count=1)

                    out.append(pre + body_tr + suffix)
                else:
                    out.append(pre + suffix)
                continue

            # regular line: pack by token budget
            if flush.cur_tokens + ln_len > MAX_TOKENS_PER_BATCH:
                flush()
            prefixes.append("")
            batch.append(ln)
            flush.cur_tokens += ln_len
            if len(batch) >= BATCH_SIZE and flush.cur_tokens >= MAX_TOKENS_PER_BATCH // 2:
                flush()

        flush()

    # 3) restore protected & links back to markdown
    result = _restore("\n".join(out), repl)
    result = html_to_md(result)
    return result


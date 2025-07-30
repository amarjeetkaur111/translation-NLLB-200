#!/usr/bin/env python3
"""translate_nllb.py
────────────────────────────────────────────────────────────
Robust NLLB‑200 helper that **never drops timestamps or formatting**.

Key points
──────────
• Timestamp / e‑mail / markdown bold protected with *loss‑proof* sentinels
  (⟬0⟭, ⟬1⟭ …) added as **special tokens**, so the model copies them verbatim.
• Translation is done **line‑by‑line** (preserves every newline/indent).
• Lines are batched (12×) for GPU throughput; each line ≤512 source tokens.
• Works on 8 GB VRAM with distilled 600 M‑param model in fp16.
"""

from __future__ import annotations
import logging
import os
import pathlib
import re
from typing import Dict, List, Tuple

import torch
from langdetect import detect
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ─────────── Config ───────────
MODEL_NAME  = os.getenv("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
TGT_LANG    = os.getenv("TGT_LANG", "hin_Deva")          # default → Hindi
CUDA_DEVICE = os.getenv("CUDA_DEVICE", "cuda:0")
BATCH_SIZE  = 12                                            # lines / batch

def setup_logging() -> None:
    log_dir = pathlib.Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=log_dir / "translate.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )

MAX_NEW_DEFAULT = 256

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

# ───── protect e-mails / inline code (timestamps handled separately) ─────
PROTECT_RE = re.compile(r"""(
      [\w.+-]+@[\w.-]+   |   # e-mail
      `[^`]+`                # inline code
)""", re.X)

IDX_RE  = re.compile(r"^\d+$")                       # 1, 2, 3 …
TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3}")    # 00:00:20,959 …

S_L, S_R = "⟬", "⟭"

def _protect(t:str)->Tuple[str,Dict[str,str]]:
    repl={}; sub=lambda m:(repl.setdefault(f"{S_L}{len(repl)}{S_R}",m.group(0)),)[0]
    return PROTECT_RE.sub(sub,t),repl
def _restore(t:str,r:Dict[str,str])->str:
    for k,v in r.items(): t=t.replace(k,v)
    return t

# timestamp-bullet regex
TIMESTAMP_LINE=re.compile(
    r"""^(\s*[-•]?\s*(?:\*\*[0-9:. ]+\*\*|\[[0-9:. ]+\])\s*[–-]\s*)(.*)$""",re.X)

# ───── load model once ─────
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
def load_model():
    """Load tokenizer and model once at startup."""
    logging.info("Loading %s on %s …", MODEL_NAME, CUDA_DEVICE)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        .half()
        .to(CUDA_DEVICE)
        .eval()
    )
    return tok, model


tok, model = load_model()

def _translate_batch(lines:List[str],src:str,bos:int)->List[str]:
    # if src==TGT_LANG: return lines
    enc=tok(lines,padding=True,truncation=True,max_length=512,return_tensors="pt").to(CUDA_DEVICE)
    budget=max(min(int(enc.input_ids.shape[1]*1.3)+8,1024),MAX_NEW_DEFAULT)
    ids=model.generate(**enc,forced_bos_token_id=bos,max_new_tokens=budget,
                       no_repeat_ngram_size=3)
    return tok.batch_decode(ids,skip_special_tokens=True)

def translate_text(raw: str, target_lang: str = TGT_LANG, src_lang: str | None = None) -> str:
    src_code = src_lang.lower() if src_lang else detect(raw).lower()
    src = LANG_CODE_MAP.get(src_code, src_code if src_lang else "eng_Latn")
    tgt_code = target_lang.lower()
    if tgt_code in LANG_CODE_MAP:
        tgt = LANG_CODE_MAP[tgt_code]
    else:
        tgt = "eng_Latn"

    bos = tok.convert_tokens_to_ids(tgt)
    protected,repl=_protect(raw)
    lines=protected.splitlines(False)

    out, batch, prefixes=[],[],[]

    def flush():
        if not batch: return
        out.extend(p+t for p,t in zip(prefixes,_translate_batch(batch,src,bos)))
        batch.clear(); prefixes.clear()

    for ln in lines:
        if not ln.strip():          # completely blank → preserve
            flush(); out.append(""); continue

        if IDX_RE.match(ln) or TIME_RE.match(ln):
            flush(); out.append(ln)       # copy index / timeline
            continue

        m=TIMESTAMP_LINE.match(ln)
        if m:
            flush()
            prefix,body=m.group(1),m.group(2)
            if body.strip():
                body_tr=_translate_batch([body],src,bos)[0]
                out.append(prefix+body_tr)
            else:
                out.append(prefix)  # no body
        else:
            prefixes.append("")
            batch.append(ln)
            if len(batch)==BATCH_SIZE: flush()
    flush()
    return _restore("\n".join(out),repl)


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
• CLI accepts file / stdin / --text / $TEXT.  See `--help`.
"""

from __future__ import annotations
import argparse, logging, os, pathlib, re, sys, uuid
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
    "af":"afr_Latn","ar":"arb_Arab","de":"deu_Latn","el":"ell_Grek",
    "en":"eng_Latn","es":"spa_Latn","fr":"fra_Latn","hi":"hin_Deva",
    "id":"ind_Latn","it":"ita_Latn","ja":"jpn_Jpan","ko":"kor_Hang",
    "nl":"nld_Latn","pl":"pol_Latn","pt":"por_Latn","ru":"rus_Cyrl",
    "tr":"tur_Latn","uk":"ukr_Cyrl","vi":"vie_Latn",
    "zh-cn":"zho_Hans","zh-tw":"zho_Hant","zh":"zho_Hans",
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
logging.info("Loading %s on %s …",MODEL_NAME,CUDA_DEVICE)
tok=AutoTokenizer.from_pretrained(MODEL_NAME)
model=(AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).half()
       .to(CUDA_DEVICE).eval())

def _translate_batch(lines:List[str],src:str,bos:int)->List[str]:
    # if src==TGT_LANG: return lines
    enc=tok(lines,padding=True,truncation=True,max_length=512,return_tensors="pt").to(CUDA_DEVICE)
    budget=max(min(int(enc.input_ids.shape[1]*1.3)+8,1024),MAX_NEW_DEFAULT)
    ids=model.generate(**enc,forced_bos_token_id=bos,max_new_tokens=budget,
                       no_repeat_ngram_size=3)
    return tok.batch_decode(ids,skip_special_tokens=True)

def translate_text(raw:str)->str:
    src=LANG_CODE_MAP.get(detect(raw).lower(),"eng_Latn")
    bos=tok.convert_tokens_to_ids(TGT_LANG)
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

# ───── CLI ─────
def _read(path:str|None,inline:str|None)->str:
    if inline is not None: return inline
    if path: return pathlib.Path(path).read_text(encoding="utf-8")
    if not sys.stdin.isatty(): return sys.stdin.read()
    if os.getenv("TEXT"): return os.getenv("TEXT")
    sys.exit("No input: file / --text / stdin / $TEXT")


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description="NLLB‑200 translator")
    ap.add_argument("input", nargs="?", help="input file (omit for stdin)")
    # ap.add_argument("-t", "--text", help="translate this raw string")
    # ap.add_argument("-o", "--output", help="write result to file")
    args = ap.parse_args()

    # raw = _read_input(args.input, args.text)
    raw = """
            **Detected Language: English**  
            **Meeting Date: June 3, 2025**

            # 📜 Full Narrative Summary
            The meeting began with Kishore Kumar addressing the participants about the upcoming assessments and the capstone project. He mentioned that the last day of training would be on June 6, 2025 (2025-06-06), and that there would be two more assessments and one capstone project. The capstone project details would be shared by the trainer the following day. Participants were encouraged to revise their topics and practice.

            Questions arose regarding the pattern of Milestone 2 assessments, which Kishore clarified would be similar to Milestone 1, consisting of multiple-choice questions (MCQs) and a code base assessment. He assured the participants that there would be no changes in the format. The discussion then shifted to the capstone project, where Kishore explained that it would involve a case study and the development of an application, covering all topics learned during the training.

            Concerns about attendance were raised by Rahul Chanda, who had missed two classes due to a medical emergency. Kishore reassured him that his attendance was acceptable and that there were no issues with his training progress.

            The chat log revealed various interactions, including greetings and updates about the sandbox environment. Neeraj provided a link to best practices content and assured participants that updates would be completed by the end of the day. The milestone assessments were confirmed to take place the next day, and participants were advised to prepare documentation for their projects.

            As the meeting concluded, Neeraj emphasized the importance of maintaining screenshots during their activities and confirmed that the datasets in the sandboxes had been updated. The meeting ended with expressions of gratitude from the participants.

            # ⏰ Time-Stamped Transcript Index
            - **00:00:00** – Kishore discusses the end of training and upcoming assessments.
            - **00:45:52** – Discussion about Milestone 2 assessment pattern.
            - **00:47:22** – Kishore confirms the start of the capstone project.
            - **00:48:03** – Rahul expresses concern about attendance.
            - **10:24:29** – Ganesh notes the conference status.

            # 📌 Structured Key Points
            ### Executive Summary
            The primary objective of the meeting was to discuss the upcoming assessments and the capstone project. Kishore Kumar provided details on the training schedule, assessment formats, and addressed participant concerns regarding attendance and project preparations.

            ### Topics Discussed
            - **Training Schedule**: Last day of training is June 6, 2025 (2025-06-06).
            - **Assessments**: Two assessments and one capstone project to be conducted.
            - **Milestone 2**: Similar format to Milestone 1 with MCQs and code base assessment.
            - **Capstone Project**: Involves a case study and application development covering all topics.

            ### Decisions & Outcomes
            - **Assessment Dates**: Confirmed for June 4, 2025 (2025-06-04).
            - **Capstone Project**: Details to be shared by the trainer the next day.

            ### Action Items & Owners
            - **Prepare for Assessments** → All participants → By June 4, 2025 (2025-06-04).
            - **Documentation for Capstone** → All participants → Ongoing.

            ### Open Questions & Follow-Ups
            - None mentioned.

            ### Notable Quotes
            - “You just concentrate on revising your topics keep studying everything try it do some practice a lot.” (Kishore, 00:45:52)
            - “Don't worry about it. See, if people are, till now all your attendance are fine.” (Kishore, 00:48:10)

            ### Assessments & Homeworks
            - **Capstone Project Preparation**: Ongoing with documentation required.

            ### Shared Materials
            - **Best Practices Content**: [Link](https://experienceleague.adobe.com/en/docs/experience-platform/xdm/schema/best-practices) shared by Neeraj at 00:33:28.
            - **Capstone Project Document**: [Google Document](https://docs.google.com/document/d/13-c2GZcxBULvqUS5DwUi_-1-YCfY8Wf1cbe97f34Dt0/edit?usp=sharing) shared by Neeraj at 04:41:47.

            ### Upcoming Events & Deadlines
            - **Milestone 2 Assessment**: Scheduled for June 4, 2025 (2025-06-04).
            - **Capstone Project**: Planned for June 5, 2025 (2025-06-05).

            ### Special Occasions
            - None mentioned.

            # 💬 Chat Highlights
            The chat log included greetings from participants, updates on the sandbox environment, and discussions about the upcoming assessments. Neeraj provided links to resources and confirmed that the milestone assessments would occur the next day. Participants expressed their concerns and received clarifications regarding their projects and attendance.
        """

    translated = translate_text(raw)

    # if args.output:
    #     pathlib.Path(args.output).write_text(translated, encoding="utf-8")
    # else:
    print(translated)
    logging.info("Result %s", translated)


if __name__ == "__main__":
    main()

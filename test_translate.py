# test_translate.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch, logging, pathlib, os, sys

log_dir = pathlib.Path(__file__).parent / "logs"
log_dir.mkdir(exist_ok=True)
logging.basicConfig(filename=log_dir / "translate.log",
                    level=logging.INFO,
                    format="%(asctime)s  %(message)s",
                    force=True)

logging.info("Transformers runtime version = %s",
             __import__("transformers").__version__)

SRC_LANG = "arb_Arab"
TGT_LANG =  "eng_Latn"
RAW_TEXT = """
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
        """
MODEL    = "facebook/nllb-200-distilled-600M"

tok = AutoTokenizer.from_pretrained(
    MODEL,
    src_lang=SRC_LANG,             # <-- critical
    trust_remote_code=True         # just in case a future rev needs it
)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to("cuda")
print("\n=== Target Language ===\n", TGT_LANG)

bos_id    = tok.convert_tokens_to_ids(TGT_LANG)

encoded = tok(RAW_TEXT, return_tensors="pt").to("cuda")
generated = model.generate(
    **encoded,
    forced_bos_token_id=bos_id,
    max_length=512,
)
translation = tok.batch_decode(generated, skip_special_tokens=True)[0]
print("\n=== TRANSLATION ===\n", translation)
logging.info("Result = %s", translation)
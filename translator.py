import os
import logging
import pathlib
from langdetect import detect
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL = "facebook/nllb-200-distilled-600M"
TGT_LANG = os.getenv("TGT_LANG", "eng_Latn")
MAX_LEN = 512

LANG_CODE_MAP = {
    "en": "eng_Latn",
    "ar": "arb_Arab",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "ja": "jpn_Jpan",
    "zh": "zho_Hans",
    "zh-cn": "zho_Hans",
    "zh-tw": "zho_Hant",
}


def setup_logging() -> None:
    log_dir = pathlib.Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=log_dir / "translate.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    # try:
    #     model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, device_map="auto")
    #     # model = model.half()
    # except ValueError:
    #     logging.warning("'accelerate' not available, loading model on GPU only")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to("cuda")
    logging.info("Model and tokenizer loaded")
    return tokenizer, model


def translate_text(text: str) -> str:
    """Translate the given ``text``."""

    tokenizer, model = load_model()
    lang_code = detect(text)
    src_lang = LANG_CODE_MAP.get(lang_code)
    if not src_lang:
        logging.warning("Unmapped language '%s', defaulting to eng_Latn", lang_code)
        src_lang = "eng_Latn"
    logging.info("Detected language: %s -> %s", lang_code, src_lang)

    bos_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
    tokenizer.src_lang = src_lang
    encoded = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            forced_bos_token_id=bos_id,
            max_length=MAX_LEN,
        )
    result = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
    return result


def main():
    setup_logging()
    input_path = None
    if len(os.sys.argv) > 1:
        input_path = os.sys.argv[1]
    if input_path and os.path.exists(input_path):
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = (
            """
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
        )
        logging.info("Using built-in sample text")
    result = translate_text(text)
    print("\n=== TRANSLATION ===\n", result)
    logging.info("Result = %s", result)


if __name__ == "__main__":
    main()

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
from logging.handlers import RotatingFileHandler
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from langdetect import detect

# ── logging ───────────────────────────────────────────────────────────────────
LOG_DIR = pathlib.Path(__file__).parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
_MAX_LOG_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
_MAX_LOG_FILES = 10


def _configure_logging() -> None:
    """Configure application logging with rotation to keep log sizes bounded."""

    handler = RotatingFileHandler(
        LOG_DIR / "translate.log",
        maxBytes=_MAX_LOG_SIZE_BYTES,
        backupCount=_MAX_LOG_FILES - 1,
        encoding="utf-8",
    )
    formatter = logging.Formatter(_LOG_FORMAT)
    handler.setFormatter(formatter)

    logging.basicConfig(
        handlers=[handler],
        level=logging.INFO,
        format=_LOG_FORMAT,
        force=True,
    )


_configure_logging()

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
LANG_CODE_MAP = {
    "af": "afr_Latn",      # Afrikaans
    "am": "amh_Ethi",      # Amharic
    "ar": "arb_Arab",      # Arabic (Modern Standard)
    "ar-latn": "arb_Latn", # Arabic (MSA, Latin transliteration)
    "ar-eg": "arz_Arab",   # Arabic (Egyptian)
    "ar-ma": "ary_Arab",   # Arabic (Moroccan Darija)
    "ar-sa": "ars_Arab",   # Arabic (Najdi)
    "ar-tn": "aeb_Arab",   # Arabic (Tunisian)
    "ar-ye": "acq_Arab",   # Arabic (Ta'izzi-Adeni / Yemeni)
    "ar-iq": "acm_Arab",   # Arabic (Mesopotamian / Iraqi)
    "apc": "apc_Arab",     # Arabic (North Levantine)
    "ajp": "ajp_Arab",     # Arabic (South Levantine)
    "ak": "aka_Latn",      # Akan / Twi-Fante
    "as": "asm_Beng",      # Assamese
    "ast": "ast_Latn",     # Asturian
    "awa": "awa_Deva",     # Awadhi
    "ay": "ayr_Latn",      # Aymara (Central)
    "ayr": "ayr_Latn",     # Aymara (Central)
    "az": "azj_Latn",      # Azerbaijani (North Azeri, Latin)
    "azj": "azj_Latn",     # Azerbaijani (North Azeri, Latin)
    "azb": "azb_Arab",     # Azerbaijani (South Azeri, Arabic script)
    "ba": "bak_Cyrl",      # Bashkir
    "bak": "bak_Cyrl",     # Bashkir
    "bm": "bam_Latn",      # Bambara
    "bam": "bam_Latn",     # Bambara
    "ban": "ban_Latn",     # Balinese
    "be": "bel_Cyrl",      # Belarusian
    "bel": "bel_Cyrl",     # Belarusian
    "bem": "bem_Latn",     # Bemba
    "bn": "ben_Beng",      # Bengali
    "ben": "ben_Beng",     # Bengali
    "bho": "bho_Deva",     # Bhojpuri
    "bjn": "bjn_Latn",     # Banjar (Latin)
    "bjn-arab": "bjn_Arab",# Banjar (Arabic)
    "bo": "bod_Tibt",      # Tibetan
    "bod": "bod_Tibt",     # Tibetan
    "bs": "bos_Latn",      # Bosnian
    "bos": "bos_Latn",     # Bosnian
    "bug": "bug_Latn",     # Buginese
    "bg": "bul_Cyrl",      # Bulgarian
    "bul": "bul_Cyrl",     # Bulgarian
    "ca": "cat_Latn",      # Catalan / Valencian
    "cat": "cat_Latn",     # Catalan / Valencian
    "ceb": "ceb_Latn",     # Cebuano
    "cs": "ces_Latn",      # Czech
    "ces": "ces_Latn",     # Czech
    "cjk": "cjk_Latn",     # Chokwe
    "ckb": "ckb_Arab",     # Kurdish (Central / Sorani, Arabic script)
    "crh": "crh_Latn",     # Crimean Tatar
    "cy": "cym_Latn",      # Welsh
    "cym": "cym_Latn",     # Welsh
    "da": "dan_Latn",      # Danish
    "dan": "dan_Latn",     # Danish
    "de": "deu_Latn",      # German
    "deu": "deu_Latn",     # German
    "dik": "dik_Latn",     # Dinka (South-Central)
    "dyu": "dyu_Latn",     # Dyula
    "dz": "dzo_Tibt",      # Dzongkha
    "dzo": "dzo_Tibt",     # Dzongkha
    "el": "ell_Grek",      # Greek
    "ell": "ell_Grek",     # Greek
    "en": "eng_Latn",      # English
    "en-us": "eng_Latn",   # English (US)
    "en-gb": "eng_Latn",   # English (UK)
    "eng": "eng_Latn",     # English
    "eo": "epo_Latn",      # Esperanto
    "epo": "epo_Latn",     # Esperanto
    "et": "est_Latn",      # Estonian
    "est": "est_Latn",     # Estonian
    "eu": "eus_Latn",      # Basque
    "eus": "eus_Latn",     # Basque
    "ee": "ewe_Latn",      # Ewe
    "ewe": "ewe_Latn",     # Ewe
    "fo": "fao_Latn",      # Faroese
    "fao": "fao_Latn",     # Faroese
    "fj": "fij_Latn",      # Fijian
    "fij": "fij_Latn",     # Fijian
    "fi": "fin_Latn",      # Finnish
    "fin": "fin_Latn",     # Finnish
    "fon": "fon_Latn",     # Fon
    "fr": "fra_Latn",      # French
    "fr-ca": "fra_Latn",   # French (Canada)
    "fra": "fra_Latn",     # French
    "fur": "fur_Latn",     # Friulian
    "ff": "fuv_Latn",      # Fulfulde (Nigerian Fulfulde)
    "fuv": "fuv_Latn",     # Fulfulde (Nigerian Fulfulde)
    "gd": "gla_Latn",      # Scottish Gaelic
    "gla": "gla_Latn",     # Scottish Gaelic
    "ga": "gle_Latn",      # Irish
    "gle": "gle_Latn",     # Irish
    "gl": "glg_Latn",      # Galician
    "glg": "glg_Latn",     # Galician
    "gn": "grn_Latn",      # Guarani
    "grn": "grn_Latn",     # Guarani
    "gu": "guj_Gujr",      # Gujarati
    "guj": "guj_Gujr",     # Gujarati
    "ht": "hat_Latn",      # Haitian Creole
    "hat": "hat_Latn",     # Haitian Creole
    "ha": "hau_Latn",      # Hausa (Latin)
    "hau": "hau_Latn",     # Hausa (Latin)
    "he": "heb_Hebr",      # Hebrew
    "iw": "heb_Hebr",      # Hebrew (legacy code)
    "heb": "heb_Hebr",     # Hebrew
    "hi": "hin_Deva",      # Hindi
    "hin": "hin_Deva",     # Hindi
    "hne": "hne_Deva",     # Chhattisgarhi
    "hr": "hrv_Latn",      # Croatian
    "hrv": "hrv_Latn",     # Croatian
    "hu": "hun_Latn",      # Hungarian
    "hun": "hun_Latn",     # Hungarian
    "hy": "hye_Armn",      # Armenian
    "hye": "hye_Armn",     # Armenian
    "ig": "ibo_Latn",      # Igbo
    "ibo": "ibo_Latn",     # Igbo
    "ilo": "ilo_Latn",     # Ilocano
    "id": "ind_Latn",      # Indonesian
    "in": "ind_Latn",      # Indonesian (legacy code)
    "ind": "ind_Latn",     # Indonesian
    "is": "isl_Latn",      # Icelandic
    "isl": "isl_Latn",     # Icelandic
    "it": "ita_Latn",      # Italian
    "ita": "ita_Latn",     # Italian
    "jv": "jav_Latn",      # Javanese
    "jw": "jav_Latn",      # Javanese (legacy code)
    "jav": "jav_Latn",     # Javanese
    "ja": "jpn_Jpan",      # Japanese
    "jpn": "jpn_Jpan",     # Japanese
    "kab": "kab_Latn",     # Kabyle
    "kac": "kac_Latn",     # Jingpho / Kachin
    "kam": "kam_Latn",     # Kamba
    "kn": "kan_Knda",      # Kannada
    "kan": "kan_Knda",     # Kannada
    "ks": "kas_Arab",      # Kashmiri (Arabic)
    "ks-deva": "kas_Deva", # Kashmiri (Devanagari)
    "kas": "kas_Arab",     # Kashmiri (Arabic)
    "kat": "kat_Geor",     # Georgian
    "ka": "kat_Geor",      # Georgian
    "knc": "knc_Latn",     # Kanuri (Central, Latin)
    "knc-arab": "knc_Arab",# Kanuri (Central, Arabic)
    "kk": "kaz_Cyrl",      # Kazakh (Cyrillic)
    "kaz": "kaz_Cyrl",     # Kazakh (Cyrillic)
    "kbp": "kbp_Latn",     # Kabiyè
    "kea": "kea_Latn",     # Kabuverdianu (Cape Verdean Creole)
    "km": "khm_Khmr",      # Khmer
    "khm": "khm_Khmr",     # Khmer
    "ki": "kik_Latn",      # Kikuyu
    "kik": "kik_Latn",     # Kikuyu
    "rw": "kin_Latn",      # Kinyarwanda
    "kin": "kin_Latn",     # Kinyarwanda
    "ky": "kir_Cyrl",      # Kyrgyz (Cyrillic)
    "kir": "kir_Cyrl",     # Kyrgyz (Cyrillic)
    "kmb": "kmb_Latn",     # Kimbundu
    "ku": "kmr_Latn",      # Kurdish (Kurmanji, Latin)
    "kmr": "kmr_Latn",     # Kurdish (Kurmanji, Latin)
    "kg": "kon_Latn",      # Kongo
    "kon": "kon_Latn",     # Kongo
    "ko": "kor_Hang",      # Korean (Hangul)
    "kor": "kor_Hang",     # Korean (Hangul)
    "lo": "lao_Laoo",      # Lao
    "lao": "lao_Laoo",     # Lao
    "lij": "lij_Latn",     # Ligurian
    "li": "lim_Latn",      # Limburgish
    "lim": "lim_Latn",     # Limburgish
    "ln": "lin_Latn",      # Lingala
    "lin": "lin_Latn",     # Lingala
    "lt": "lit_Latn",      # Lithuanian
    "lit": "lit_Latn",     # Lithuanian
    "lmo": "lmo_Latn",     # Lombard
    "ltg": "ltg_Latn",     # Latgalian
    "lb": "ltz_Latn",      # Luxembourgish
    "ltz": "ltz_Latn",     # Luxembourgish
    "lua": "lua_Latn",     # Luba-Kasai
    "lg": "lug_Latn",      # Luganda
    "lug": "lug_Latn",     # Luganda
    "luo": "luo_Latn",     # Luo (Dholuo)
    "lus": "lus_Latn",     # Mizo
    "lv": "lvs_Latn",      # Latvian
    "lvs": "lvs_Latn",     # Latvian
    "mag": "mag_Deva",     # Magahi
    "mai": "mai_Deva",     # Maithili
    "ml": "mal_Mlym",      # Malayalam
    "mal": "mal_Mlym",     # Malayalam
    "mr": "mar_Deva",      # Marathi
    "mar": "mar_Deva",     # Marathi
    "min": "min_Latn",     # Minangkabau (Latin)
    "min-arab": "min_Arab",# Minangkabau (Arabic)
    "mk": "mkd_Cyrl",      # Macedonian
    "mkd": "mkd_Cyrl",     # Macedonian
    "mg": "plt_Latn",      # Malagasy (Plateau Malagasy)
    "plt": "plt_Latn",     # Malagasy (Plateau)
    "mt": "mlt_Latn",      # Maltese
    "mlt": "mlt_Latn",     # Maltese
    "mni": "mni_Beng",     # Meitei (Manipuri, Bengali script)
    "mn": "khk_Cyrl",      # Mongolian (Halh, Cyrillic)
    "khk": "khk_Cyrl",     # Mongolian (Halh, Cyrillic)
    "mos": "mos_Latn",     # Mossi
    "mi": "mri_Latn",      # Māori
    "mri": "mri_Latn",     # Māori
    "my": "mya_Mymr",      # Burmese
    "mya": "mya_Mymr",     # Burmese
    "nl": "nld_Latn",      # Dutch
    "nld": "nld_Latn",     # Dutch
    "nn": "nno_Latn",      # Norwegian Nynorsk
    "nno": "nno_Latn",     # Norwegian Nynorsk
    "no": "nob_Latn",      # Norwegian Bokmål
    "nb": "nob_Latn",      # Norwegian Bokmål
    "nob": "nob_Latn",     # Norwegian Bokmål
    "ne": "npi_Deva",      # Nepali
    "npi": "npi_Deva",     # Nepali
    "nso": "nso_Latn",     # Northern Sotho / Sepedi
    "nus": "nus_Latn",     # Nuer
    "ny": "nya_Latn",      # Nyanja / Chewa
    "nya": "nya_Latn",     # Nyanja / Chewa
    "oc": "oci_Latn",      # Occitan
    "oci": "oci_Latn",     # Occitan
    "om": "gaz_Latn",      # Oromo (West Central / Afaan Oromo)
    "gaz": "gaz_Latn",     # Oromo (West Central)
    "or": "ory_Orya",      # Odia (Oriya)
    "ory": "ory_Orya",     # Odia (Oriya)
    "pag": "pag_Latn",     # Pangasinan
    "pa": "pan_Guru",      # Punjabi (Gurmukhi)
    "pan": "pan_Guru",     # Punjabi (Gurmukhi)
    "pap": "pap_Latn",     # Papiamento
    "fa": "pes_Arab",      # Persian (Iranian / Western Persian)
    "pes": "pes_Arab",     # Persian (Iranian / Western Persian)
    "pl": "pol_Latn",      # Polish
    "pol": "pol_Latn",     # Polish
    "pt": "por_Latn",      # Portuguese
    "pt-br": "por_Latn",   # Portuguese (Brazil)
    "pt-pt": "por_Latn",   # Portuguese (Portugal)
    "por": "por_Latn",     # Portuguese
    "prs": "prs_Arab",     # Dari (Afghan Persian)
    "fa-af": "prs_Arab",   # Dari (Afghanistan)
    "ps": "pbt_Arab",      # Pashto (Southern)
    "pbt": "pbt_Arab",     # Pashto (Southern)
    "qu": "quy_Latn",      # Quechua (Ayacucho)
    "quy": "quy_Latn",     # Quechua (Ayacucho)
    "ro": "ron_Latn",      # Romanian
    "ron": "ron_Latn",     # Romanian
    "rn": "run_Latn",      # Rundi (Kirundi)
    "run": "run_Latn",     # Rundi (Kirundi)
    "ru": "rus_Cyrl",      # Russian
    "rus": "rus_Cyrl",     # Russian
    "sg": "sag_Latn",      # Sango
    "sag": "sag_Latn",     # Sango
    "sa": "san_Deva",      # Sanskrit
    "san": "san_Deva",     # Sanskrit
    "sat": "sat_Olck",     # Santali (Ol Chiki)
    "scn": "scn_Latn",     # Sicilian
    "shn": "shn_Mymr",     # Shan
    "si": "sin_Sinh",      # Sinhala
    "sin": "sin_Sinh",     # Sinhala
    "sk": "slk_Latn",      # Slovak
    "slk": "slk_Latn",     # Slovak
    "sl": "slv_Latn",      # Slovenian
    "slv": "slv_Latn",     # Slovenian
    "sm": "smo_Latn",      # Samoan
    "smo": "smo_Latn",     # Samoan
    "sn": "sna_Latn",      # Shona
    "sna": "sna_Latn",     # Shona
    "sd": "snd_Arab",      # Sindhi (Arabic)
    "snd": "snd_Arab",     # Sindhi (Arabic)
    "so": "som_Latn",      # Somali
    "som": "som_Latn",     # Somali
    "st": "sot_Latn",      # Southern Sotho (Sesotho)
    "sot": "sot_Latn",     # Southern Sotho
    "es": "spa_Latn",      # Spanish
    "es-419": "spa_Latn",  # Spanish (Latin America)
    "spa": "spa_Latn",     # Spanish
    "sq": "als_Latn",      # Albanian (Gheg)
    "als": "als_Latn",     # Albanian (Gheg)
    "sc": "srd_Latn",      # Sardinian
    "srd": "srd_Latn",     # Sardinian
    "sr": "srp_Cyrl",      # Serbian (Cyrillic)
    "srp": "srp_Cyrl",     # Serbian (Cyrillic)
    "ss": "ssw_Latn",      # Swati (siSwati)
    "ssw": "ssw_Latn",     # Swati (siSwati)
    "su": "sun_Latn",      # Sundanese
    "sun": "sun_Latn",     # Sundanese
    "sv": "swe_Latn",      # Swedish
    "swe": "swe_Latn",     # Swedish
    "sw": "swh_Latn",      # Swahili (Kiswahili)
    "swh": "swh_Latn",     # Swahili
    "szl": "szl_Latn",     # Silesian
    "ta": "tam_Taml",      # Tamil
    "tam": "tam_Taml",     # Tamil
    "tt": "tat_Cyrl",      # Tatar (Cyrillic)
    "tat": "tat_Cyrl",     # Tatar (Cyrillic)
    "te": "tel_Telu",      # Telugu
    "tel": "tel_Telu",     # Telugu
    "tg": "tgk_Cyrl",      # Tajik (Cyrillic)
    "tgk": "tgk_Cyrl",     # Tajik (Cyrillic)
    "tl": "tgl_Latn",      # Tagalog / Filipino
    "fil": "tgl_Latn",     # Filipino
    "tgl": "tgl_Latn",     # Tagalog
    "th": "tha_Thai",      # Thai
    "tha": "tha_Thai",     # Thai
    "ti": "tir_Ethi",      # Tigrinya
    "tir": "tir_Ethi",     # Tigrinya
    "taq": "taq_Latn",     # Tamasheq (Latin)
    "taq-tfng": "taq_Tfng",# Tamasheq (Tifinagh)
    "tpi": "tpi_Latn",     # Tok Pisin
    "tn": "tsn_Latn",      # Tswana (Setswana)
    "tsn": "tsn_Latn",     # Tswana (Setswana)
    "ts": "tso_Latn",      # Tsonga (Xitsonga)
    "tso": "tso_Latn",     # Tsonga
    "tk": "tuk_Latn",      # Turkmen
    "tuk": "tuk_Latn",     # Turkmen
    "tum": "tum_Latn",     # Tumbuka
    "tr": "tur_Latn",      # Turkish
    "tur": "tur_Latn",     # Turkish
    "tw": "twi_Latn",      # Twi
    "twi": "twi_Latn",     # Twi
    "tzm": "tzm_Tfng",     # Central Atlas Tamazight (Tifinagh)
    "ug": "uig_Arab",      # Uyghur (Arabic)
    "uig": "uig_Arab",     # Uyghur (Arabic)
    "uk": "ukr_Cyrl",      # Ukrainian
    "ukr": "ukr_Cyrl",     # Ukrainian
    "umb": "umb_Latn",     # Umbundu
    "ur": "urd_Arab",      # Urdu
    "urd": "urd_Arab",     # Urdu
    "uz": "uzn_Latn",      # Uzbek (Northern, Latin)
    "uzn": "uzn_Latn",     # Uzbek (Northern, Latin)
    "vec": "vec_Latn",     # Venetian
    "vi": "vie_Latn",      # Vietnamese
    "vie": "vie_Latn",     # Vietnamese
    "war": "war_Latn",     # Waray
    "wo": "wol_Latn",      # Wolof
    "wol": "wol_Latn",     # Wolof
    "xh": "xho_Latn",      # Xhosa
    "xho": "xho_Latn",     # Xhosa
    "yi": "ydd_Hebr",      # Yiddish
    "ji": "ydd_Hebr",      # Yiddish (legacy code)
    "ydd": "ydd_Hebr",     # Yiddish
    "yo": "yor_Latn",      # Yoruba
    "yor": "yor_Latn",     # Yoruba
    "yue": "yue_Hant",     # Yue Chinese (Cantonese, Traditional)
    "zh": "zho_Hans",      # Chinese (Simplified)
    "zh-cn": "zho_Hans",   # Chinese (Simplified, Mainland)
    "zh-tw": "zho_Hant",   # Chinese (Traditional, Taiwan)
    "zh-hk": "zho_Hant",   # Chinese (Traditional, Hong Kong)
    "zho": "zho_Hans",     # Chinese (Simplified)
    "zho-hant": "zho_Hant",# Chinese (Traditional)
    "ms": "zsm_Latn",      # Malay (Standard Malay)
    "zsm": "zsm_Latn",     # Malay (Standard Malay)
    "zu": "zul_Latn",      # Zulu
    "zul": "zul_Latn",     # Zulu
    "ace": "ace_Latn",     # Acehnese (Latin)
    "ace-arab": "ace_Arab",# Acehnese (Arabic)
    "acm": "acm_Arab",     # Arabic (Mesopotamian / Iraqi)
    "acq": "acq_Arab",     # Arabic (Ta'izzi-Adeni / Yemeni)
    "aeb": "aeb_Arab",     # Arabic (Tunisian)
    "aka": "aka_Latn",     # Akan
    "arb": "arb_Arab",     # Arabic (Modern Standard)
    "arb-latn": "arb_Latn",# Arabic (MSA, Latin transliteration)
    "ars": "ars_Arab",     # Arabic (Najdi)
    "ary": "ary_Arab",     # Arabic (Moroccan Darija)
    "arz": "arz_Arab"      # Arabic (Egyptian)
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


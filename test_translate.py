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
كده؟
يا حسين تسونا لحرجع ورمسك
بسم الله والصلاة والسلام على خير خير الله سيدي ونبيه محمد صلى الله عليه وسلم
اللهم صلي وسلم وبارك عليه
اللهم قل لنا يا معا نرفع أصواتنا أو نخفضك بالدعوات
يعني أي زول يدر الليلة
لأنه يدعى ذلك
سبحانه وتعالى يومك في السوداء
ويجعل حصاب صبرهم ثمارة خالية من الآخر
وعادة الخليط للطالب والسوداء
ويجعل نفسهم لأنه أفضل
ويجعل أسوأ بالقلم
إنه يملكم
إذا كرته وكتاب وعرض
وكتاب ومشار
ومن حسين
ومشار
ومشار
ومشار
ومشار
ومشار
ومشار
ومشار
ومشار
جمعت الورد بره مع الباب
ومشار
حتة دي صعبة جدا جدا مؤلمة
عشان كده نساء
والله يجنبكم النساء
وهم جنبنا الخطأ والنساء
وجنبنا النساء
وجنبنا النساء
واجنبنا
واجنبنا
واجنبنا
سلام عليك يا سلام عليك يا تاية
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
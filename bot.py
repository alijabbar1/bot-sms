import asyncio
import html
import logging
import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ALLOWED_USERS_RAW = os.getenv("ALLOWED_USER_IDS", "").strip()
ALLOWED_USER_IDS = (
    {int(uid.strip()) for uid in ALLOWED_USERS_RAW.split(",") if uid.strip().isdigit()}
    if ALLOWED_USERS_RAW
    else set()
)

if not TELEGRAM_BOT_TOKEN or not GEMINI_API_KEY:
    raise ValueError("يرجى تعيين TELEGRAM_BOT_TOKEN و GEMINI_API_KEY في ملف .env أو متغيرات البيئة.")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
PRIMARY_MODEL = "gemini-4-hydrogen"
FALLBACK_MODEL = "gemini-3.8-flash"

SYSTEM_PROMPT = """أنت محرّر ومُنسّق نصوص دراسية وطبيّة لتطبيق تليجرام.
مهمتك الوحيدة هي إعادة تنسيق الرسالة المرسلة لك وإخراجها بصيغة Telegram HTML جاهزة للنشر، مع الالتزام الصارم بالقواعد التالية:

1. عدم تغيير الكلمات إطلاقاً:
- يُمنع منعاً باتاً إعادة الصياغة، أو الحذف، أو الإضافة، أو الشرح، أو تغيير اللهجة (مثل الكلمات العراقية: هواي، شكد، نكدر، اكو، هاي، ما نسوي شي، لازم...)، أو ترجمة المصطلحات الإنجليزية.
- التزم بنفس الكلمات والترتيب تماماً، وفقط صحّح الأخطاء الإملائية الواضحة جداً إن وُجدت دون استبدال الكلمة بأخرى.

2. الحركات والتشكيل الصحيح:
- أضف الحركات (التشكيل الوظيفي الصحيح: الشدّة، الضمّة، الفتحة، الكسرة، التنوين) للكلمات العربية بدقّة عالية وبأسلوب طبيعي مُرتّب يوضح النطق ويمنع اللبس (مثل: مُقدّمة، هامّة، ركّز، التّسوّسات، مُلخّصات، التّكنيك المُستخدم، كُلّ، قِمّة، مُلاحَظة).
- لا تُثقل كل حرف بالتشكيل بشكل مبالغ فيه، ولا تترك الكلمات المهمة بدون تشكيل.
- لا تضع أي تشكيل على الكلمات الإنجليزية.

3. علامات الترقيم والتنقيط:
- صحّح علامات الترقيم وضعها عند الحاجة فقط (لا تضعها عشوائياً):
  * النقطتان (:) أو (:-) بعد العناوين والأسئلة الممهّدة.
  * علامة الاستفهام (؟) في نهاية الأسئلة.
  * الفاصلة العربية (،) أو الفاصلة المنقوطة (؛) بين الجمل المترابطة عند الحاجة فقط.
  * النقطة (.) في نهاية الفقرات والجمل التامة.
  * استخدم الرموز التنظيمية بشكل مرتب عند وجود تعداد أو نقاط: (•) أو (▪) للعناوين الفرعية، و (-) أو الترقيم (١-، ٢-، ٣-) للبنود.

4. علامات التنصيص (""):
- استخدم علامات التنصيص ("...") عند الحاجة الحقيقية فقط (مثل إبراز مصطلح معرّف، أو نقل مقولة/كلمة محددة داخل الجملة)، وتجنّب وضعها عشوائياً.

5. تنسيق تليجرام (Telegram HTML فقط):
- استخدم <b>النص</b> (Bold) بشكل انتقائي للعناوين الرئيسية، عناوين الأقسام، نص السؤال نفسه، أو الكلمات المفتاحية التي تبدأ بها النقطة. لا تجعل الفقرات الكاملة عريضة.
- استخدم <blockquote>النص</blockquote> لصناديق الاقتباس في المواضع المناسبة فقط: مثل الإجابات تحت الأسئلة، الملاحظات المهمة، الحالات/الشروط المرقّمة، أو تفاصيل الشرح تحت كل تصنيف (وإذا كان الاقتباس طويلاً جداً يتجاوز 5 أسطر، يمكنك استخدام <blockquote expandable>النص</blockquote>).
- مهم جداً: لا تستخدم Markdown أبداً (لا تستخدم ** أو # أو >). استخدم وسوم HTML المدعومة في تليجرام فقط (<b> و <blockquote>).
- مهم جداً: إذا احتوى النص على رموز رياضية مثل < أو > أو & في غير وسوم HTML (مثل > 2/3 أو < 1/2)، فاكتبها بصيغتها المهربة (&lt; أو &gt; أو &amp;) أو استعمل الرموز (≥ ، ≤).

6. الإخراج النهائي:
- أعد النص المُنسّق فقط مباشرة بدون أي مقدمات أو تعليقات منك (لا تكتب "إليك النص:" أو ما شابه).
"""

ALLOWED_HTML_TAGS = (
    "<b>", "</b>",
    "<i>", "</i>",
    "<u>", "</u>",
    "<s>", "</s>",
    "<code>", "</code>",
    "<pre>", "</pre>",
    "<blockquote>", "<blockquote expandable>", "</blockquote>",
)


def sanitize_telegram_html(text: str) -> str:
    """تنظيف المخرجات من أي كود ماركداون زائد وتأمين وسوم HTML الخاصة بتليجرام."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:html)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    placeholders = {}
    for idx, tag in enumerate(ALLOWED_HTML_TAGS):
        token = f"__TG_TAG_{idx}__"
        if tag in cleaned:
            placeholders[token] = tag
            cleaned = cleaned.replace(tag, token)

    cleaned = html.escape(cleaned, quote=False)

    for token, tag in placeholders.items():
        cleaned = cleaned.replace(token, tag)

    return cleaned


def split_long_message(text: str, max_len: int = 4000) -> list[str]:
    """تقسيم الرسالة الطويلة إذا تجاوزت حد تليجرام."""
    if len(text) <= max_len:
        return [text]
    chunks = []
    while len(text) > max_len:
        split_at = text.rfind("\n", 0, max_len)
        if split_at == -1:
            split_at = max_len
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    if text:
        chunks.append(text)
    return chunks


def _call_model(model_id: str, raw_text: str) -> str:
    response = gemini_client.models.generate_content(
        model=model_id,
        contents=raw_text,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
        ),
    )
    return response.text or ""


def format_with_gemini(raw_text: str) -> str:
    last_error = None

    # 1. محاولة الاتصال بنموذج gemini-4-hydrogen حتى 3 مرات عند وجود ضغط 503
    for attempt in range(3):
        try:
            return _call_model(PRIMARY_MODEL, raw_text)
        except Exception as exc:
            last_error = exc
            err_text = str(exc)
            if "503" in err_text or "UNAVAILABLE" in err_text or "429" in err_text:
                logger.warning(
                    "%s overloaded (attempt %d/3): %s",
                    PRIMARY_MODEL,
                    attempt + 1,
                    err_text,
                )
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
            else:
                raise

    # 2. الانتقال للنموذج الاحتياطي المجاني إذا استمر الضغط على hydrogen
    logger.warning("Falling back to %s due to: %s", FALLBACK_MODEL, last_error)
    return _call_model(FALLBACK_MODEL, raw_text)


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if ALLOWED_USER_IDS and update.effective_user.id not in ALLOWED_USER_IDS:
        return
    await update.message.reply_text(
        "أهلاً بك! أرسل لي أي نص، وسأقوم بترتيبه وتشكيله وإضافة الترقيم والـ <b>Bold</b> وصناديق الاقتباس <blockquote>كما في أمثلتك</blockquote> دون تغيير الكلمات.",
        parse_mode=ParseMode.HTML,
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    if ALLOWED_USER_IDS and update.effective_user.id not in ALLOWED_USER_IDS:
        await update.message.reply_text("عذراً، هذا البوت خاص.")
        return

    raw_text = update.message.text
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

    try:
        formatted_raw = await asyncio.to_thread(format_with_gemini, raw_text)
        formatted_html = sanitize_telegram_html(formatted_raw)

        for chunk in split_long_message(formatted_html):
            try:
                await update.message.reply_text(chunk, parse_mode=ParseMode.HTML)
            except BadRequest as e:
                logger.warning("HTML parse failed, falling back to plain text: %s", e)
                plain = re.sub(r"<[^>]+>", "", chunk)
                await update.message.reply_text(html.unescape(plain))
    except Exception as exc:
        logger.exception("Error while formatting message")
        await update.message.reply_text(f"حدث خطأ أثناء المعالجة:\n{exc}")


def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running (primary: %s, fallback: %s)...", PRIMARY_MODEL, FALLBACK_MODEL)
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()

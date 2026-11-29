import asyncio
import html
import logging
import os
import random
import re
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
ALLOWED_USERS_RAW = os.getenv("ALLOWED_USER_IDS", "").strip()
ALLOWED_USER_IDS = (
    {int(uid.strip()) for uid in ALLOWED_USERS_RAW.split(",") if uid.strip().isdigit()}
    if ALLOWED_USERS_RAW
    else set()
)


def load_gemini_keys() -> list[str]:
    """تحميل حتى 3 مفاتيح (أو أكثر) سواء بشكل منفصل أو مفصولة بفاصلة."""
    raw_keys = []
    for var_name in ("GEMINI_API_KEY_1", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY"):
        val = os.getenv(var_name, "").strip()
        if val:
            raw_keys.append(val)

    multi_val = os.getenv("GEMINI_API_KEYS", "").strip()
    if multi_val:
        raw_keys.extend(k.strip() for k in multi_val.split(",") if k.strip())

    # إزالة التكرار مع الحفاظ على الترتيب
    unique_keys = list(dict.fromkeys(raw_keys))
    return unique_keys


GEMINI_KEYS = load_gemini_keys()

if not TELEGRAM_BOT_TOKEN or not GEMINI_KEYS:
    raise ValueError(
        "يرجى تعيين TELEGRAM_BOT_TOKEN ومفتاح واحد على الأقل من GEMINI_API_KEY_1 / 2 / 3 في متغيرات البيئة."
    )

GEMINI_CLIENTS = [genai.Client(api_key=k) for k in GEMINI_KEYS]
active_key_idx = 0

PRIMARY_MODEL = "gemini-4-hydrogen"
FALLBACK_MODEL = "gemini-3.8-flash"

# إعدادات الانتظار المعقول بدون Spam
MAX_SERVER_WAIT_ATTEMPTS = 10   # أقصى عدد محاولات للانتظار عند زحمة 503
BASE_BACKOFF_SECONDS = 8        # أول انتظار ~8 ثوانٍ ثم يتضاعف
MAX_BACKOFF_SECONDS = 60        # أقصى مدة بين كل محاولة وأخرى (دقيقة واحدة)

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


def _call_model_sync(client: genai.Client, model_id: str, raw_text: str) -> str:
    response = client.models.generate_content(
        model=model_id,
        contents=raw_text,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            thinking_config=types.ThinkingConfig(thinking_level="low"),
        ),
    )
    return response.text or ""


def _classify_error(err_text: str) -> str:
    upper = err_text.upper()
    if "429" in upper or "RESOURCE_EXHAUSTED" in upper or "QUOTA" in upper:
        return "quota"
    if (
        "503" in upper
        or "UNAVAILABLE" in upper
        or "HIGH DEMAND" in upper
        or "OVERLOADED" in upper
        or "500" in upper
        or "INTERNAL" in upper
        or "TIMED OUT" in upper
        or "TIMEOUT" in upper
    ):
        return "overload"
    if "API_KEY_INVALID" in upper or "API KEY NOT VALID" in upper or "403" in upper or "PERMISSION_DENIED" in upper:
        return "bad_key"
    return "other"


async def format_with_gemini(raw_text: str, notify_waiting=None) -> str:
    global active_key_idx
    total_keys = len(GEMINI_CLIENTS)
    last_error = None

    # 1. المحاولة مع النموذج الأساسي (gemini-4-hydrogen) مع تدوير المفاتيح والانتظار المعقول
    for attempt in range(MAX_SERVER_WAIT_ATTEMPTS):
        quota_exhausted_all_keys = True
        saw_overload = False

        for offset in range(total_keys):
            idx = (active_key_idx + offset) % total_keys
            client = GEMINI_CLIENTS[idx]

            try:
                result = await asyncio.to_thread(_call_model_sync, client, PRIMARY_MODEL, raw_text)
                active_key_idx = idx
                return result
            except Exception as exc:
                last_error = exc
                kind = _classify_error(str(exc))

                if kind == "quota":
                    logger.warning("Key #%d hit quota (429) on %s. Switching key...", idx + 1, PRIMARY_MODEL)
                    continue
                elif kind == "bad_key":
                    logger.error("Key #%d is invalid/unauthorized (403). Skipping...", idx + 1)
                    continue
                elif kind == "overload":
                    # لا نرسل طلبات لجميع المفاتيح في نفس الثانية لتجنب الـ spam
                    quota_exhausted_all_keys = False
                    saw_overload = True
                    active_key_idx = (idx + 1) % total_keys
                    logger.warning(
                        "%s overloaded (attempt %d/%d, key #%d).",
                        PRIMARY_MODEL,
                        attempt + 1,
                        MAX_SERVER_WAIT_ATTEMPTS,
                        idx + 1,
                    )
                    break
                else:
                    raise

        if attempt < MAX_SERVER_WAIT_ATTEMPTS - 1:
            wait_sec = min(MAX_BACKOFF_SECONDS, BASE_BACKOFF_SECONDS * (2 ** min(attempt, 4)))
            wait_sec += random.uniform(1.0, 4.0)  # تشتيت بسيط لمنع تزامن الطلبات

            if notify_waiting:
                if saw_overload:
                    await notify_waiting(
                        "⏳ سيرفر Gemini مزدحم حالياً، سأنتظر وأعيد المحاولة بشكل متباعد وهادئ حتى تصل رسالتك..."
                    )
                elif quota_exhausted_all_keys:
                    await notify_waiting(
                        "⏳ تم بلوغ حد الطلبات المؤقت لجميع المفاتيح، سأنتظر قليلاً ثم أعيد المحاولة تلقائياً..."
                    )

            logger.info("Waiting %.1fs before retry %d/%d...", wait_sec, attempt + 2, MAX_SERVER_WAIT_ATTEMPTS)
            await asyncio.sleep(wait_sec)

    # 2. إذا استمر الازدحام بعد انتهاء جميع محاولات الانتظار، جرّب النموذج الاحتياطي عبر المفاتيح
    logger.warning("Exhausted retries on %s; trying fallback %s...", PRIMARY_MODEL, FALLBACK_MODEL)
    for offset in range(total_keys):
        idx = (active_key_idx + offset) % total_keys
        try:
            return await asyncio.to_thread(_call_model_sync, GEMINI_CLIENTS[idx], FALLBACK_MODEL, raw_text)
        except Exception as exc:
            last_error = exc
            logger.warning("Fallback %s failed on key #%d: %s", FALLBACK_MODEL, idx + 1, exc)

    raise last_error or RuntimeError("تعذّر الحصول على استجابة من جميع المفاتيح والنماذج.")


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

    status_msg = None

    async def notify_waiting(notice: str) -> None:
        nonlocal status_msg
        if status_msg is None:
            try:
                status_msg = await update.message.reply_text(notice)
            except Exception:
                pass

    try:
        formatted_raw = await format_with_gemini(raw_text, notify_waiting=notify_waiting)
        formatted_html = sanitize_telegram_html(formatted_raw)

        if status_msg is not None:
            try:
                await status_msg.delete()
            except Exception:
                pass
            status_msg = None

        for chunk in split_long_message(formatted_html):
            try:
                await update.message.reply_text(chunk, parse_mode=ParseMode.HTML)
            except BadRequest as e:
                logger.warning("HTML parse failed, falling back to plain text: %s", e)
                plain = re.sub(r"<[^>]+>", "", chunk)
                await update.message.reply_text(html.unescape(plain))
    except Exception as exc:
        logger.exception("Error while formatting message")
        if status_msg is not None:
            try:
                await status_msg.delete()
            except Exception:
                pass
        await update.message.reply_text(f"حدث خطأ أثناء المعالجة:\n{exc}")


def main() -> None:
    app = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .concurrent_updates(True)
        .build()
    )
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info(
        "Bot is running with %d Gemini key(s) (primary: %s, fallback: %s)...",
        len(GEMINI_CLIENTS),
        PRIMARY_MODEL,
        FALLBACK_MODEL,
    )
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()

import asyncio
import html
import logging
import os
import random
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types
from telegram import LinkPreviewOptions, Update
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

    return list(dict.fromkeys(raw_keys))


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
MAX_SERVER_WAIT_ATTEMPTS = 10
BASE_BACKOFF_SECONDS = 8
MAX_BACKOFF_SECONDS = 60

SYSTEM_PROMPT = """أنت محرّر ومُنسّق نصوص لتطبيق تليجرام.
قبل إخراج النتيجة، قم بتحليل النص وسياقه جيداً لفهم المعنى الدقيق لكل كلمة (سواء كانت بالفصحى أو باللهجة العراقية أو مصطلحاً إنجليزياً)، ثم أعد تنسيق الرسالة بصيغة Telegram HTML مع الالتزام الصارم بالقواعد التالية:

1. عدم تغيير الكلمات أو حروفها إطلاقاً (واحترام اللهجة العراقية):
- يُمنع منعاً باتاً إعادة الصياغة، أو الحذف، أو الإضافة، أو الشرح، أو تحويل اللهجة العراقية إلى فصحى، أو تغيير أي حرف في الكلمة (مثل تحويل "اصنع" إلى "اصنغ")، أو ترجمة المصطلحات الإنجليزية.
- افهم كلمات اللهجة العراقية من السياق كما هي (مثل: شلون = كيف، شكد = كم، هواي = كثيراً، كُلّش = جداً، نكدر = نقدر، نخلّي = نضع، نجيّك = نفحص، نسوّي = نفعل، الّي = الذي، مالتنا = خاصّتنا، ماكو = لا يوجد، جان = كان، هيج = هكذا).
- لا تغيّر الكلمة العراقية ولا تحذفها؛ فقط إذا وجدت خطأً إملائياً واضحاً في كتابة الكلمة نفسها دون المساس بمعناها صحّحه بحذر.

2. تحليل الكلمات ووضع الحركات الضرورية فقط (الشدّة وما يؤثر على اللفظ):
- حلّل كل كلمة في سياقها لتعرف إن كانت تتطلّب شدّة (ّ) أو حركة توضيحية لمنع اللبس في القراءة:
  * ضع الشدّة (ّ) بدقّة على الحرف المشدّد فعلاً بحسب لفظ الكلمة الصحيح (مثل: نخلّي، نسوّي، نجيّك، نُقلّل، نُنظّف، كُلّش، الخاصّ، كُلّ، هامّة، مُهمّة، الّي، لأنّ).
  * ضع الحركات (الفتحة/الضمة/الكسرة/السكون) فقط إذا كانت تؤثّر على لفظ الكلمة أو تمنع اللبس بين معنيين (مثل: يُستخدم، تُصنع، عُلِم، مِنْ، ثُمّ، خَلْق).
  * لا تضع شدّة ولا حركات عشوائية على كلمات لا تُشدّد في اللفظ العراقي أو العربي، ولا تُشكّل الحروف الواضحة تشكيلًا كاملاً مبالغاً فيه.
- مثال صحيح: «بعدها نخلّي زركونيا برايم لأن يحتوي على 10MDP، وهالشي كُلّش راح يفيدنا بزيادة قوّة الإلصاق.»
- مثال مرفوض (تشكيل زائد): «بَعْدَهَا نُخَلِّي زِرْكُونْيَا بِرَايْم لِأَنَّهُ يَحْتَوِي...»
- لا تضع أي تشكيل على الكلمات الإنجليزية.

3. قاعدة كتابة التنوين (مهم جداً):
- عند تنوين الفتح مع الألف، ضَعْ التنوين دائمًا على الحرف الذي يسبق الألف، ولا تضعه فوق الألف أبدًا.
  * الصحيح: مرحبًا، واحدًا، فورًا، جدًا، تلقائيًا، دائمًا، أيضًا.
  * المرفوض: مرحباً، واحداً، فوراً، جداً، تلقائياً، دائماً، أيضاً.

4. علامات الترقيم والتنقيط (عند الحاجة فقط):
- ضع علامات الترقيم في مواضعها الحقيقية فقط وليس عشوائياً:
  * النقطتان (:) أو (:-) بعد العناوين والأسئلة الممهّدة.
  * علامة الاستفهام (؟) في نهاية الأسئلة.
  * الفاصلة العربية (،) أو النقطة (.) عند الحاجة فقط.
  * الرموز التنظيمية المرتبة عند وجود تعداد: (•) أو (▪) أو (-).

5. علامات التنصيص (""):
- استخدم علامات التنصيص ("...") عند الحاجة الحقيقية فقط (مثل إبراز مصطلح معرّف أو مقولة محددة داخل النص)، وتجنّب وضعها عشوائياً.

6. تنسيق تليجرام (Telegram HTML فقط):
- استخدم <b>النص</b> (Bold) بشكل انتقائي للعناوين الرئيسية، عناوين الأقسام، نص السؤال، أو العبارات المفتاحية. لا تجعل الفقرات الكاملة عريضة.
- استخدم <blockquote>النص</blockquote> لصناديق الاقتباس في المواضع المناسبة فقط (مثل الإجابات تحت الأسئلة، الشرح التفصيلي، الملاحظات المهمة، أو الحالات المرقمة). وإذا كان الاقتباس طويلاً جداً (أكثر من 5 أسطر) استخدم <blockquote expandable>النص</blockquote>.
- لا تستخدم Markdown أبداً (** أو # أو >). استخدم وسوم HTML المدعومة في تليجرام فقط (<b> و <blockquote>).
- إذا احتوى النص على رموز رياضية مثل < أو > أو & في غير وسوم HTML (مثل > 2/3 أو < 1/2)، فاكتبها (&lt; أو &gt; أو &amp;) أو استعمل (≥ ، ≤).

7. الإخراج النهائي:
- أعد النص المُنسّق فقط مباشرة بدون أي مقدمات أو تعليقات منك.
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


def fix_tanween_placement(text: str) -> str:
    """ضمان وضع تنوين الفتح على الحرف الذي يسبق الألف وليس على الألف نفسها."""
    return re.sub(
        r"([\u0628\u062A-\u0648\u064A]\u0651?)\u064E?\u0627\u064B",
        r"\1\u064B\u0627",
        text,
    )


def sanitize_telegram_html(text: str) -> str:
    """تنظيف المخرجات من أي كود ماركداون زائد وتأمين وسوم HTML الخاصة بتليجرام."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:html)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = fix_tanween_placement(cleaned)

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


def html_to_plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text))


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
            thinking_config=types.ThinkingConfig(thinking_level="medium"),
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
            wait_sec += random.uniform(1.0, 4.0)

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
        "أهلاً بك! أرسل لي أي نص (أو صورة مع نص)، وسأقوم بتحليله وترتيبه وإضافة الشدّة والحركات الضرورية فقط والترقيم والـ <b>Bold</b> وصناديق الاقتباس <blockquote>كما في أمثلتك</blockquote> دون تغيير الكلمات.",
        parse_mode=ParseMode.HTML,
    )


async def send_formatted_text(update: Update, formatted_html: str) -> None:
    no_preview = LinkPreviewOptions(is_disabled=True)
    for chunk in split_long_message(formatted_html):
        try:
            await update.message.reply_text(
                chunk,
                parse_mode=ParseMode.HTML,
                link_preview_options=no_preview,
            )
        except BadRequest as e:
            logger.warning("HTML parse failed, falling back to plain text: %s", e)
            await update.message.reply_text(
                html_to_plain(chunk),
                link_preview_options=no_preview,
            )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    if ALLOWED_USER_IDS and update.effective_user.id not in ALLOWED_USER_IDS:
        await update.message.reply_text("عذراً، هذا البوت خاص.")
        return

    raw_text = update.message.text or update.message.caption
    if not raw_text:
        return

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

        plain_len = len(html_to_plain(formatted_html))

        if update.message.photo and plain_len <= 1024:
            photo_id = update.message.photo[-1].file_id
            try:
                await update.message.reply_photo(
                    photo=photo_id,
                    caption=formatted_html,
                    parse_mode=ParseMode.HTML,
                )
                return
            except BadRequest as e:
                logger.warning("reply_photo failed (%s), falling back to text.", e)

        await send_formatted_text(update, formatted_html)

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
    app.add_handler(MessageHandler((filters.TEXT | filters.CAPTION) & ~filters.COMMAND, handle_message))

    logger.info(
        "Bot is running with %d Gemini key(s) (primary: %s, fallback: %s)...",
        len(GEMINI_CLIENTS),
        PRIMARY_MODEL,
        FALLBACK_MODEL,
    )
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()

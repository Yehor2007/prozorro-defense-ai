"""Sending answers: Markdown with a plain-text fallback, chunking, and the
shared "placeholder -> work in a thread -> deliver" flow."""

import asyncio
import logging
from collections.abc import Callable

from aiogram.exceptions import TelegramBadRequest
from aiogram.types import BufferedInputFile, Message

from bot.formatting import markdown_to_plain, split_message
from bot.limits import MSG_BUDGET, admission
from bot.texts import PLACEHOLDER_TEXT
from prozorro.db import BUSY_MESSAGE, DatabaseBusyError
from prozorro.llm.usage import BudgetExceededError

logger = logging.getLogger(__name__)


# Vector-path answers contain legacy-Markdown links (clickable tender
# numbers). Free-form LLM/DB text can still contain a stray _/*/`/[ that
# breaks Telegram's parser — never let a formatting edge case silently
# swallow a response: fall back to plain text (turning a link into
# "text (url)") rather than raising.
async def send_markdown(message: Message, text: str) -> None:
    try:
        await message.answer(text, parse_mode="Markdown")
    except TelegramBadRequest:
        logger.warning("Markdown parse failed on send — falling back to plain text")
        await message.answer(markdown_to_plain(text))


async def edit_markdown(placeholder: Message, text: str) -> None:
    try:
        await placeholder.edit_text(text, parse_mode="Markdown")
    except TelegramBadRequest:
        logger.warning("Markdown parse failed on edit — falling back to plain text")
        await placeholder.edit_text(markdown_to_plain(text))


async def deliver(placeholder: Message, message: Message, answer: str) -> None:
    """Replace the placeholder with the first chunk, send the rest as new messages."""
    chunks = split_message(answer)
    await edit_markdown(placeholder, chunks[0])
    for chunk in chunks[1:]:
        await send_markdown(message, chunk)


async def answer_with_placeholder(
    message: Message,
    work: Callable[..., str],
    *args,
    error_text: str,
    log_message: str,
) -> str | None:
    """Send a placeholder immediately — LLM generation can take tens of
    seconds, and a bare "typing..." indicator alone reads as stalled — run
    the synchronous `work(*args)` off the event loop (so the bot keeps
    responding to other chats while it works), then edit the placeholder in
    place with the answer rather than leaving it and sending a second message.
    Returns the answer text (for conversation memory), or None if it failed.
    """
    chat_id = message.chat.id
    denial = admission.try_admit(chat_id)
    if denial:
        logger.info("Request from chat %s refused by limits", chat_id)
        await message.answer(denial)
        return None
    try:
        placeholder = await message.answer(PLACEHOLDER_TEXT)
        await message.bot.send_chat_action(chat_id, "typing")
        try:
            answer = await asyncio.to_thread(work, *args)
        except DatabaseBusyError:
            logger.warning("Database busy (nightly merge in progress) — told the user to retry")
            await placeholder.edit_text(BUSY_MESSAGE)
            return None
        except BudgetExceededError:
            logger.warning("Daily LLM budget reached mid-request — refused")
            await placeholder.edit_text(MSG_BUDGET)
            return None
        except Exception:
            logger.exception(log_message)
            await placeholder.edit_text(error_text)
            return None
        await deliver(placeholder, message, answer)
        return answer
    finally:
        admission.release(chat_id)


async def send_chart(message: Message, png: bytes, caption: str | None = None) -> None:
    await message.answer_photo(BufferedInputFile(png, filename="chart.png"), caption=caption)

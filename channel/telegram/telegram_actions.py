"""Telegram inline-keyboard cards, sent and edited over the Bot API.

The channel itself uses ``python-telegram-bot``, but cards also originate
outside a running PTB application: the scheduler delivers them, and the
``send_action_card`` tool sends them from an agent turn. Both use plain
``urllib`` against ``sendMessage``/``editMessageText`` so they do not need an
event loop, a Bot instance, or a place on the channel's reply thread.

A card is text plus rows of buttons. Action buttons never carry ids: each one
gets a 24-character registry token and ``callback_data`` is ``v1:<token>``
(27 bytes, well under Telegram's 64-byte cap). URL buttons carry a URL and no
token. ``send_card`` attaches the resulting ``message_id`` to every token it
created, so the callback handler can verify the tap came from the card it
thinks it did.

The bot token is never logged, returned, or put in an error message. Telegram's
HTTP errors embed the full request URL (which contains the token), so only the
API's own ``description`` field and status code are surfaced.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Optional

from common import action_registry
from common.log import logger
from config import conf

API_ROOT = "https://api.telegram.org"

CALLBACK_PREFIX = "v1:"
MAX_CALLBACK_BYTES = 64
MAX_BUTTONS_PER_ROW = 8
MAX_BUTTONS = 100
MAX_BUTTON_TEXT = 64
MAX_MESSAGE_TEXT = 4096
MAX_ANSWER_TEXT = 200


def owner_bot_token() -> str:
    return str(conf().get("telegram_token") or "").strip()


def owner_chat_id() -> Optional[int]:
    """The owner's private chat id: the first allow-listed user, by convention."""
    allowed = conf().get("telegram_allowed_user_ids") or []
    if not isinstance(allowed, list) or not allowed:
        return None
    try:
        return int(allowed[0])
    except (TypeError, ValueError):
        return None


def encode_callback(token: str) -> str:
    data = CALLBACK_PREFIX + token
    if len(data.encode("utf-8")) > MAX_CALLBACK_BYTES:
        raise ValueError("callback_data exceeds 64 bytes")
    return data


def _button_text(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("button text is required")
    if len(text) > MAX_BUTTON_TEXT:
        raise ValueError(f"button text exceeds {MAX_BUTTON_TEXT} characters")
    return text


def _normalize_rows(rows: Any) -> list:
    if rows is None:
        return []
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list of button rows")
    normalized = []
    total = 0
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("each keyboard row must be a non-empty list")
        if len(row) > MAX_BUTTONS_PER_ROW:
            raise ValueError(f"at most {MAX_BUTTONS_PER_ROW} buttons per row")
        buttons = []
        for button in row:
            if not isinstance(button, dict):
                raise ValueError("each button must be a dict")
            text = _button_text(button.get("text"))
            url = str(button.get("url") or "").strip()
            verb = str(button.get("verb") or "").strip()
            if url and verb:
                raise ValueError("a button is either a URL or an action, not both")
            if url:
                if not url.lower().startswith(("https://", "http://")):
                    raise ValueError("URL buttons must be http(s)")
                buttons.append({"text": text, "url": url})
            elif verb:
                if not action_registry._VERB_RE.fullmatch(verb):
                    raise ValueError("button verb is malformed")
                buttons.append({"text": text, "verb": verb,
                                "target": button.get("target", ""),
                                "payload": button.get("payload", "")})
            else:
                raise ValueError("a button needs a verb or a url")
        total += len(buttons)
        if total > MAX_BUTTONS:
            raise ValueError(f"at most {MAX_BUTTONS} buttons per keyboard")
        normalized.append(buttons)
    return normalized


def build_inline_keyboard(rows, chat_id: Optional[int] = None, task_id: str = "",
                          card_text: str = "") -> list:
    """Turn row definitions into Bot API inline-keyboard rows.

    Action buttons are registered here, before the message exists, with
    ``message_id=0``; ``send_card`` fills it in once Telegram answers. URL
    buttons pass through untouched.
    """
    normalized = _normalize_rows(rows)
    if not normalized:
        return []
    has_actions = any("verb" in button for row in normalized for button in row)
    if has_actions and chat_id is None:
        chat_id = owner_chat_id()
    if has_actions and chat_id is None:
        raise ValueError("chat_id is required for action buttons")

    keyboard = []
    for row in normalized:
        built = []
        for button in row:
            if "url" in button:
                built.append({"text": button["text"], "url": button["url"]})
                continue
            token = action_registry.create_action(
                chat_id=chat_id,
                message_id=0,
                verb=button["verb"],
                target=button.get("target", ""),
                payload=button.get("payload", ""),
                label=button["text"],
                card_text=card_text,
                task_id=task_id,
            )
            built.append({"text": button["text"],
                          "callback_data": encode_callback(token)})
        keyboard.append(built)
    return keyboard


def _opener():
    proxy = str(conf().get("telegram_proxy") or "").strip()
    if proxy:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    return urllib.request.build_opener()


def _post(url: str, body: bytes, timeout: float = 20.0) -> dict:
    """The socket layer, kept separate so tests can replace it wholesale."""
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with _opener().open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _api_call(method: str, payload: dict, bot_token: Optional[str] = None) -> dict:
    token = (bot_token or owner_bot_token()).strip()
    if not token:
        return {"ok": False, "description": "Telegram bot token is not configured."}
    url = f"{API_ROOT}/bot{token}/{method}"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        result = _post(url, body)
    except urllib.error.HTTPError as exc:
        # Never log or return the URL: it contains the bot token.
        description = ""
        try:
            error_body = json.loads(exc.read().decode("utf-8"))
            description = str(error_body.get("description") or "")
        except Exception:
            description = ""
        logger.warning(f"[TelegramActions] {method} failed: HTTP {exc.code}")
        return {"ok": False, "description": description or f"HTTP {exc.code}"}
    except Exception as exc:
        logger.warning(f"[TelegramActions] {method} failed: {type(exc).__name__}")
        return {"ok": False, "description": f"network error ({type(exc).__name__})"}
    if not isinstance(result, dict):
        return {"ok": False, "description": "Unexpected Telegram response."}
    if not result.get("ok"):
        description = str(result.get("description") or "request failed")
        logger.warning(f"[TelegramActions] {method} rejected: {description}")
        return {"ok": False, "description": description,
                "error_code": result.get("error_code")}
    return result


def _resolve_owner(bot_token: Optional[str], chat_id: Optional[int]):
    resolved_token = (bot_token or owner_bot_token()).strip()
    if chat_id in (None, "", 0):
        resolved_chat = owner_chat_id()
    else:
        try:
            resolved_chat = int(chat_id)
        except (TypeError, ValueError):
            resolved_chat = None
    return resolved_token, resolved_chat


def _check_text(text: Any) -> str:
    value = "" if text is None else str(text)
    if not value.strip():
        raise ValueError("card text is required")
    if len(value) > MAX_MESSAGE_TEXT:
        raise ValueError(f"card text exceeds {MAX_MESSAGE_TEXT} characters")
    return value


def _attach_message_ids(keyboard: list, message_id: int) -> None:
    for row in keyboard:
        for button in row:
            callback = button.get("callback_data") or ""
            if not callback.startswith(CALLBACK_PREFIX):
                continue
            try:
                action_registry.attach_message(
                    callback[len(CALLBACK_PREFIX):], message_id
                )
            except Exception:
                logger.warning("[TelegramActions] could not attach message id")


def send_card(bot_token: Optional[str] = None, chat_id: Optional[int] = None,
              text: str = "", rows=None, task_id: str = "",
              silent: bool = False) -> dict:
    """Send one card; returns ``{ok, message_id}`` or ``{ok: False, error}``."""
    token, chat = _resolve_owner(bot_token, chat_id)
    if not token:
        return {"ok": False, "error": "Telegram bot token is not configured."}
    if chat is None:
        return {"ok": False, "error": "No owner chat is configured."}
    try:
        body_text = _check_text(text)
        keyboard = build_inline_keyboard(
            rows, chat_id=chat, task_id=task_id, card_text=body_text
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    payload = {"chat_id": chat, "text": body_text}
    if keyboard:
        payload["reply_markup"] = {"inline_keyboard": keyboard}
    if silent:
        payload["disable_notification"] = True

    result = _api_call("sendMessage", payload, bot_token=token)
    if not result.get("ok"):
        return {"ok": False, "error": str(result.get("description") or "send failed")}

    message_id = int(((result.get("result") or {}).get("message_id")) or 0)
    if message_id:
        _attach_message_ids(keyboard, message_id)
    return {"ok": True, "message_id": message_id}


def edit_card(bot_token: Optional[str] = None, chat_id: Optional[int] = None,
              message_id: int = 0, text: str = "", rows=None) -> dict:
    """Replace a card's text and keyboard; ``rows=None`` strips the keyboard."""
    token, chat = _resolve_owner(bot_token, chat_id)
    if not token:
        return {"ok": False, "error": "Telegram bot token is not configured."}
    if chat is None or not message_id:
        return {"ok": False, "error": "chat_id and message_id are required."}
    try:
        body_text = _check_text(text)
        keyboard = build_inline_keyboard(rows, chat_id=chat, card_text=body_text)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    payload = {"chat_id": chat, "message_id": int(message_id), "text": body_text}
    if keyboard:
        payload["reply_markup"] = {"inline_keyboard": keyboard}

    result = _api_call("editMessageText", payload, bot_token=token)
    if not result.get("ok"):
        description = str(result.get("description") or "")
        if "message is not modified" in description.lower():
            if not keyboard:
                # Identical text means the edit was a no-op; strip explicitly.
                stripped = remove_keyboard(
                    bot_token=token, chat_id=chat, message_id=message_id
                )
                return {"ok": bool(stripped.get("ok")), "unchanged": True,
                        "message_id": int(message_id),
                        "error": stripped.get("error", "")}
            return {"ok": True, "unchanged": True, "message_id": int(message_id)}
        return {"ok": False, "error": description or "edit failed"}
    if keyboard:
        _attach_message_ids(keyboard, int(message_id))
    return {"ok": True, "message_id": int(message_id)}


def remove_keyboard(bot_token: Optional[str] = None, chat_id: Optional[int] = None,
                    message_id: int = 0) -> dict:
    """Strip a card's keyboard without touching its text."""
    token, chat = _resolve_owner(bot_token, chat_id)
    if not token:
        return {"ok": False, "error": "Telegram bot token is not configured."}
    if chat is None or not message_id:
        return {"ok": False, "error": "chat_id and message_id are required."}
    result = _api_call(
        "editMessageReplyMarkup",
        {"chat_id": chat, "message_id": int(message_id)},
        bot_token=token,
    )
    if not result.get("ok"):
        description = str(result.get("description") or "")
        if "message is not modified" in description.lower():
            return {"ok": True, "unchanged": True}
        return {"ok": False, "error": description or "edit failed"}
    return {"ok": True}


def answer_callback(bot_token: Optional[str] = None, callback_query_id: str = "",
                    text: str = "") -> dict:
    """Stop the button's spinner; ``text`` is a toast, capped at 200 chars."""
    token = (bot_token or owner_bot_token()).strip()
    if not token or not callback_query_id:
        return {"ok": False, "error": "callback query id is required."}
    payload = {"callback_query_id": str(callback_query_id)}
    if text:
        payload["text"] = str(text)[:MAX_ANSWER_TEXT]
    result = _api_call("answerCallbackQuery", payload, bot_token=token)
    return {"ok": bool(result.get("ok")),
            "error": "" if result.get("ok") else str(result.get("description") or "")}

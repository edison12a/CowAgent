"""Telegram cards for the daily listing digests.

The daily real-estate, Visor and Lithia workflows already write an export CSV
next to their report. This tool runs the same workflow, reads that export and
turns the top rows into one card each: the listing's title, its price/miles/
location/age, and three buttons -- open the listing, save it as a follow-up
task, or hide it from future digests.

Card text is built here from the CSV, never by the model, so the values on the
buttons and in the text come from the same row. A run with nothing new is
deliberately silent: the successful result is an empty string, because the
cards are the message.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from agent.tools.base_tool import BaseTool, ToolResult
from channel.telegram.telegram_actions import send_card
from common.log import logger
from config import conf


TASK_ID = "digest_cards"
PYTHON = "/opt/homebrew/bin/python3"
WORKFLOW_TIMEOUT = 600
_DATE_FMT = "%Y-%m-%d"

# source -> (display label, daily_workflow.py workflow, export filename)
_SOURCES: Dict[str, Dict[str, str]] = {
    "realestate": {
        "label": "Real estate",
        "workflow": "realestate_search",
        "export": "real-estate.csv",
    },
    "visor": {
        "label": "Visor deals",
        "workflow": "visor_car_deals_search",
        "export": "visor-deals.csv",
    },
    "lithia_bargain": {
        "label": "Lithia bargain",
        "workflow": "lithia_bargain_inventory",
        "export": "lithia-bargain.csv",
    },
    "lithia_rav4": {
        "label": "Lithia RAV4",
        "workflow": "lithia_rav4_inventory",
        "export": "lithia-rav4.csv",
    },
}


def _workspace() -> Path:
    """The configured agent workspace; tests pin this to a temp directory."""
    root = str(conf().get("agent_workspace") or "~/cow")
    return Path(root).expanduser()


def _clip(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _int_arg(value: Any, default: int, low: int, high: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, number))


def _bool_arg(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


# ---------------------------------------------------------------- CSV rows


def _field(row: dict, *names: str) -> str:
    """A cell by header name, falling back to a case-insensitive match."""
    lowered = {
        str(key).strip().lower(): value
        for key, value in row.items()
        if key is not None
    }
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return str(value).strip()
        value = lowered.get(name.lower())
        if value not in (None, ""):
            return str(value).strip()
    return ""


def _money(value: Any) -> str:
    text = _clip(value, 40)
    if not text:
        return ""
    if text.startswith("$"):
        return text
    digits = text.replace("$", "").replace(",", "").strip()
    try:
        number = float(digits)
    except ValueError:
        return text
    if number <= 0:
        return text
    return f"${number:,.0f}"


def _miles(value: Any) -> str:
    text = _clip(value, 40)
    if not text:
        return ""
    digits = re.sub(r"(?i)\s*(?:miles|mi)\.?$", "", text).replace(",", "").strip()
    try:
        number = int(float(digits))
    except ValueError:
        return text
    if number < 0:
        return text
    return f"{number:,}"


def _days(value: Any) -> str:
    text = _clip(value, 40)
    if not text:
        return ""
    match = re.fullmatch(r"([0-9][0-9,]*)\s*(?:days?|d)?", text, re.IGNORECASE)
    if not match:
        return text
    return f"{int(match.group(1).replace(',', ''))}d"


def _location(*parts: str) -> str:
    return ", ".join(part for part in (_clip(p, 80) for p in parts) if part)


def _item(row: dict, source: str) -> Dict[str, str]:
    """Map one export row to the fields a card and its buttons need."""
    if source == "realestate":
        title = _field(row, "Address")
        location = _location(_field(row, "City"), _field(row, "State"))
        price = _money(_field(row, "Price"))
        miles = ""
        days = _days(_field(row, "Days on MLS", "Days Listed"))
        url = _field(row, "Listing URL", "URL", "Link")
    elif source == "visor":
        title = " ".join(part for part in (
            _field(row, "Year"), _field(row, "Make"),
            _field(row, "Model"), _field(row, "Trim"),
        ) if part)
        location = _field(row, "Dealer") or _location(
            _field(row, "City"), _field(row, "State")
        )
        price = _money(_field(row, "Price"))
        miles = _miles(_field(row, "Miles"))
        days = _days(_field(row, "Days Listed", "Days on Market"))
        url = _field(row, "Listing URL", "URL", "Link")
    elif source == "lithia_bargain":
        title = _field(row, "Vehicle")
        location = _field(row, "Dealer/Location") or _location(
            _field(row, "City"), _field(row, "State")
        )
        price = _money(_field(row, "Price"))
        miles = _miles(_field(row, "Miles"))
        days = _days(_field(row, "Days Listed"))
        url = _field(row, "Listing URL", "URL", "Link")
    else:  # lithia_rav4 -- the export is counts per trim, not listings
        title = " ".join(part for part in (
            _field(row, "Model"), _field(row, "Trim"),
        ) if part)
        location = ""
        price = _money(_field(row, "Price"))
        miles = _miles(_field(row, "Miles"))
        days = _days(_field(row, "Days Listed"))
        url = _field(row, "Listing URL", "URL", "Link")

    title = _clip(title, 160)
    key = url or f"{title}|{price}"
    return {
        "title": title,
        "price": price,
        "location": _clip(location, 120),
        "miles": miles,
        "days": days,
        "url": url,
        "key": key,
    }


def _is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _read_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _export_path(workspace: Path, filename: str) -> Optional[Path]:
    """The newest CSV for the source, including any dated variant."""
    exports = workspace / "exports"
    stem = Path(filename).stem
    try:
        candidates = [
            path for path in exports.glob(f"{stem}*.csv") if path.is_file()
        ]
    except OSError:
        return None
    if not candidates:
        exact = exports / filename
        return exact if exact.is_file() else None
    return max(candidates, key=lambda path: (path.stat().st_mtime, path.name))


# ---------------------------------------------------------------- hidden keys


def _hidden_path(workspace: Path) -> Path:
    return workspace / "system" / "digest_hidden.json"


def _hidden_keys(workspace: Path) -> Set[str]:
    try:
        raw = json.loads(_hidden_path(workspace).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    keys: List[Any] = []
    if isinstance(raw, dict):
        listed = raw.get("keys")
        if isinstance(listed, list):
            keys.extend(listed)
        hidden = raw.get("hidden")
        if isinstance(hidden, dict):
            keys.extend(hidden.keys())
    elif isinstance(raw, list):
        keys.extend(raw)
    return {str(key).strip() for key in keys if str(key or "").strip()}


# ---------------------------------------------------------------- workflow


def _error_line(output: str) -> str:
    for line in (output or "").splitlines():
        clean = line.strip()
        if clean.startswith("ERROR:"):
            return _clip(clean, 200)
    return ""


def _run_workflow(workspace: Path, workflow: str, label: str) -> str:
    """Run the daily workflow; return '' on success or a visible failure."""
    script = workspace / "scripts" / "daily_workflow.py"
    if not script.is_file():
        logger.warning(f"[digest_cards] workflow script missing: {script}")
        return f"{label} workflow is unavailable."

    try:
        completed = subprocess.run(
            [PYTHON, str(script), workflow],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=WORKFLOW_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        logger.warning(f"[digest_cards] {workflow} timed out after {WORKFLOW_TIMEOUT}s")
        return f"{label} workflow timed out after {WORKFLOW_TIMEOUT}s."
    except OSError as exc:
        logger.warning(
            f"[digest_cards] {workflow} could not start: {type(exc).__name__}"
        )
        return f"{label} workflow could not be started."

    detail = _error_line((completed.stdout or "") + "\n" + (completed.stderr or ""))
    if completed.returncode != 0:
        logger.warning(
            f"[digest_cards] {workflow} failed: rc={completed.returncode} "
            f"{detail or _clip(completed.stderr, 200)!r}"
        )
        return (
            f"{label} workflow failed: {detail}" if detail
            else f"{label} workflow failed (exit {completed.returncode})."
        )
    if detail:
        logger.warning(f"[digest_cards] {workflow} reported: {detail}")
        return f"{label} workflow failed: {detail}"
    return ""


# ---------------------------------------------------------------- cards


def _card_text(item: dict, label: str) -> str:
    text = f"{label} — {item['title']}"
    facts: List[str] = []
    if item["price"]:
        facts.append(item["price"])
    if item["miles"]:
        facts.append(f"{item['miles']} mi")
    if item["location"]:
        facts.append(item["location"])
    if item["days"]:
        facts.append(f"listed {item['days']}")
    if facts:
        text += "\n" + " · ".join(facts)
    return text


def _card_rows(item: dict, source: str) -> List[List[dict]]:
    return [[
        {"text": "Open listing", "url": item["url"]},
        {
            "text": "Save",
            "verb": "save_listing",
            "target": item["url"],
            "payload": {
                "title": item["title"],
                "price": item["price"],
                "url": item["url"],
                "source": source,
            },
        },
        {
            "text": "Hide",
            "verb": "hide_listing",
            "target": item["url"],
            "payload": {"key": item["key"], "source": source},
        },
    ]]


def _log_summary(workspace: Path, source: str, shown: int, total: int,
                 hidden: int) -> None:
    """Append one JSONL line; a logging problem must not cost the cards."""
    now = datetime.now()
    path = workspace / "logs" / "daily" / f"{now.strftime(_DATE_FMT)}.log"
    record = {
        "ts": now.isoformat(timespec="seconds"),
        "task": TASK_ID,
        "source": source,
        "shown": shown,
        "total": total,
        "hidden": hidden,
    }
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    data = line.encode("utf-8")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            written = os.write(fd, data)
            if written != len(data):
                raise OSError(f"short append to {path}")
        finally:
            os.close(fd)
    except OSError as exc:
        logger.warning(f"[digest_cards] could not write daily log: {type(exc).__name__}")


class DigestCards(BaseTool):
    """Run a listing workflow and send one actionable card per top result."""

    name: str = "digest_cards"
    description: str = (
        "Run a daily listing workflow and send Telegram cards for its newest "
        "export. Each card opens the listing and offers Save (a follow-up task) "
        "and Hide (never show it again). Sources: realestate, visor, "
        "lithia_bargain, lithia_rav4. Returns nothing when cards were sent; "
        "workflow or export failures are returned so they stay visible."
    )

    params: dict = {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "enum": list(_SOURCES),
                "description": (
                    "Which listing digest to send: realestate, visor, "
                    "lithia_bargain or lithia_rav4."
                ),
            },
            "limit": {
                "type": "integer",
                "description": "Cards to send (1-5, default 3).",
                "minimum": 1,
                "maximum": 5,
                "default": 3,
            },
            "run_workflow": {
                "type": "boolean",
                "description": (
                    "Run daily_workflow.py for the source first (default true). "
                    "Set false to digest the export already on disk."
                ),
                "default": True,
            },
            "chat_id": {
                "type": "integer",
                "description": "Override the owner chat. Defaults to the owner's private chat.",
            },
        },
        "required": ["source"],
    }

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        source = str(args.get("source") or "").strip().lower()
        if source not in _SOURCES:
            return ToolResult.fail(
                f"Unknown digest source: {source or '(missing)'}."
            )
        spec = _SOURCES[source]
        label = spec["label"]
        limit = _int_arg(args.get("limit"), 3, 1, 5)
        run_workflow = _bool_arg(args.get("run_workflow"), True)
        chat_id = args.get("chat_id")
        workspace = _workspace()

        if run_workflow:
            failure = _run_workflow(workspace, spec["workflow"], label)
            if failure:
                return ToolResult.fail(failure)

        path = _export_path(workspace, spec["export"])
        if path is None:
            logger.warning(f"[digest_cards] {source} export unavailable")
            return ToolResult.fail(f"{label} export is unavailable.")
        try:
            rows = _read_csv(path)
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            logger.warning(
                f"[digest_cards] {source} export unreadable: {type(exc).__name__}"
            )
            return ToolResult.fail(f"{label} export could not be read.")

        items = []
        for row in rows:
            item = _item(row, source)
            if not item["title"] or not _is_url(item["url"]):
                continue
            items.append(item)

        total = len(items)
        hidden_keys = _hidden_keys(workspace)
        visible = [item for item in items if item["key"] not in hidden_keys]
        hidden = total - len(visible)

        shown = 0
        for item in visible[:limit]:
            try:
                result = send_card(
                    chat_id=chat_id,
                    text=_card_text(item, label),
                    rows=_card_rows(item, source),
                    task_id=TASK_ID,
                )
            except Exception as exc:
                logger.warning(
                    f"[digest_cards] send failed: {type(exc).__name__}"
                )
                _log_summary(workspace, source, shown, total, hidden)
                return ToolResult.fail(
                    f"{label} card not sent ({type(exc).__name__})."
                )

            if not isinstance(result, dict) or not result.get("ok"):
                error = _clip(
                    result.get("error") if isinstance(result, dict) else "",
                    200,
                )
                logger.warning(
                    f"[digest_cards] send rejected: {error or 'unknown error'}"
                )
                _log_summary(workspace, source, shown, total, hidden)
                return ToolResult.fail(
                    f"{label} card not sent: {error or 'unknown error'}"
                )
            shown += 1

        _log_summary(workspace, source, shown, total, hidden)
        return ToolResult.success(
            "", ext_data={"shown": shown, "total": total, "hidden": hidden}
        )

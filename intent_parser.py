from __future__ import annotations

import os
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from project_data import (
    AgentState,
    CANCEL_WORDS,
    COMMAND_ESCAPE_RE,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    IntentExtraction,
    UNCLEAR_SLOT_ANSWERS,
    build_project_record,
    transient_reset,
)
from project_repository import ProjectRepository

# System prompt instructing the structured-output LLM to extract intent and fields
# strictly when stated, avoiding synthetic project names like "<Customer>'s Project".
INTENT_SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a project management intent parser. Extract structured fields from the user's message:\n"
        "- intent: 'create' (create project or customer), 'list' (list all projects), "
        "'get' (inspect one project), 'update' (edit fields or rename a project), "
        "'delete' (delete a project), or 'unknown'.\n"
        "- project_name: ONLY extract an explicitly stated project name when creating or renaming. "
        "NEVER invent or synthesize names like \"<Customer>'s Project\" or \"<Customer> Project\". "
        "If omitted, return null.\n"
        "- target_project_name: existing project name when getting, updating/renaming, or deleting.\n"
        "- customer, start_date, location, status, notes: include ONLY if explicitly mentioned."
    )
)


def create_intent_llm(
    model: Optional[str] = None,
    provider: Optional[str] = None,
):
    """Build a structured-output intent parser backed by Ollama (default) or OpenRouter."""
    chosen_provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
    if chosen_provider == "openrouter":
        # OpenRouter exposes an OpenAI-compatible API; require an explicit API key.
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required for openrouter.")
        return ChatOpenAI(
            model=model or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
        ).with_structured_output(IntentExtraction)

    # Default to local Ollama with temperature=0 for deterministic intent extraction.
    return ChatOllama(
        model=model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        temperature=0,
    ).with_structured_output(IntentExtraction)


def _is_unclear_slot_answer(text: str) -> bool:
    """Return True if a reply is blank, a known filler/uncertain phrase, or has no alphanumerics."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    if not cleaned or cleaned in UNCLEAR_SLOT_ANSWERS:
        return True
    return not re.search(r"[a-z0-9]", cleaned)


def _sanitize_slot_value(raw_value: str) -> Optional[str]:
    """Normalize whitespace on a slot candidate and reject unclear answers."""
    candidate = re.sub(r"\s+", " ", raw_value.strip())
    if not candidate or _is_unclear_slot_answer(candidate):
        return None
    return candidate


def extract_project_name_fallback(text: str) -> Optional[str]:
    """Extract an explicit project name using regex when LLM output omits it."""
    match = re.search(
        r"\b(?:project\s+(?:called|named)?|named)\s+([A-Za-z0-9 _.-]+?)"
        r"(?=\s+(?:for\s+customer|customer|with|on|at|status|location|notes)\b|[.,;!?]|$)",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if match:
        candidate = match.group(1).strip()
        # Guard against capturing leading articles ("a", "an", "the") as a project name.
        if candidate.lower() not in {"a", "an", "the"}:
            return candidate
    return None


def extract_customer_fallback(text: str) -> Optional[str]:
    """Extract a customer name from 'for [customer] <name>' or 'customer <name>' phrases."""
    match = re.search(
        r"\b(?:for(?:\s+customer)?|create\s+customer|customer)\s+([A-Za-z0-9 _.-]+?)"
        r"(?=\s+(?:with|on|at|status|location|notes|project)\b|[.,;!?]|$)",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return match.group(1).strip() if match else None


def is_project_for_customer_without_name(text: str) -> bool:
    """Detect phrases like 'create a project for <customer>' where project_name is omitted."""
    return bool(
        re.search(
            r"\bcreate\s+(?:a\s+)?project\s+for\b",
            text.strip(),
            flags=re.IGNORECASE,
        )
    )


def extract_update_fallback(text: str) -> tuple[Optional[str], dict[str, str]]:
    """Fallback parser for rename ('X to Y') and single-field ('update ... <field> to <val>') commands."""
    cleaned = text.strip()
    updates: dict[str, str] = {}

    # Match rename phrasing while avoiding multi-'to' field-update sentences.
    rename_match = re.search(
        r"\b(?:update|rename)\s+(?:project\s+)?(?:named\s+)?(.+?)\s+(?:name\s+)?to\s+([A-Za-z0-9 _.-]+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if rename_match and " to " not in rename_match.group(1).lower():
        target = rename_match.group(1).strip()
        new_name = rename_match.group(2).strip()
        if target and new_name:
            updates["project_name"] = new_name
            return target, updates

    # Match single-field updates such as 'update project Alpha status to Active'.
    field_match = re.search(
        r"\bupdate\s+(?:project\s+([A-Za-z0-9 _.-]+?)\s+)?"
        r"(location|status|notes|customer|start[_\s]?date|name|project[_\s]?name)\s+to\s+(.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if field_match:
        target = field_match.group(1).strip() if field_match.group(1) else None
        raw_field = field_match.group(2).strip().lower().replace(" ", "_")
        val = field_match.group(3).strip()
        field_map = {
            "location": "location",
            "status": "status",
            "notes": "notes",
            "customer": "customer",
            "start_date": "start_date",
            "name": "project_name",
            "project_name": "project_name",
        }
        if raw_field in field_map and val:
            updates[field_map[raw_field]] = val
            return target, updates

    return None, updates


def _looks_like_synthesized_customer_project(
    name: str,
    customer: str,
    raw_text: str,
) -> bool:
    """Return True if `name` looks like a guessed '<Customer> Project' name not in `raw_text`."""
    if not name or not customer:
        return False

    normalized = re.sub(r"\s+", " ", name.strip().lower())
    cust_lower = re.sub(r"\s+", " ", customer.strip().lower())
    raw_lower = re.sub(r"\s+", " ", raw_text.strip().lower())

    synthesized_candidates = {
        f"{cust_lower}'s project",
        f"{cust_lower} project",
        f"project {cust_lower}",
    }
    return normalized in synthesized_candidates and normalized not in raw_lower


def collect_update_fields(
    extracted: IntentExtraction,
    fb_updates: dict[str, str],
    target_project_name: Optional[str],
) -> dict[str, str]:
    """Merge structured LLM fields and regex fallback updates into a clean update dict."""
    updates: dict[str, str] = {}
    for field in ("customer", "start_date", "location", "status", "notes"):
        val = getattr(extracted, field)
        if val and val.strip():
            updates[field] = val.strip()

    # For 'update' intents, `project_name` represents a rename to a new project name.
    if extracted.intent == "update" and extracted.project_name and extracted.project_name.strip():
        updates["project_name"] = extracted.project_name.strip()

    # Fallback regex values fill any fields the LLM missed.
    for key, val in fb_updates.items():
        updates.setdefault(key, val)

    # Drop no-op renames where the LLM echoed target_project_name as project_name.
    if (
        extracted.intent == "update"
        and target_project_name
        and updates.get("project_name", "").strip().lower() == target_project_name.lower()
        and "project_name" not in fb_updates
    ):
        updates.pop("project_name", None)

    return updates


def handle_pending_slot_input(user_text: str, pending: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    Process user input while a multi-turn project creation is awaiting required slots.

    Returns a state update dict to route next, or `None` if the user starts a new top-level
    command (allowing normal intent parsing to take over).
    """
    lowered = user_text.strip().lower()
    if lowered in CANCEL_WORDS:
        return transient_reset(
            intent="cancelled",
            pending_project=None,
        )

    # Let explicit commands like 'list', 'get ...', 'delete ...', or 'update ...' escape slot filling.
    if COMMAND_ESCAPE_RE.match(lowered):
        return None

    merged = dict(pending)
    missing_customer = not str(merged.get("customer") or "").strip()

    # Fill whichever required field is currently missing (customer first, then project_name).
    if missing_customer:
        raw_customer = extract_customer_fallback(user_text) or user_text
        valid_customer = _sanitize_slot_value(raw_customer)
        if not valid_customer:
            return transient_reset(
                intent="unclear_slot",
                project_data=merged,
                pending_project=merged,
            )
        merged["customer"] = valid_customer
    else:
        raw_name = extract_project_name_fallback(user_text) or user_text
        valid_name = _sanitize_slot_value(raw_name)
        if not valid_name:
            return transient_reset(
                intent="unclear_slot",
                project_data=merged,
                pending_project=merged,
            )
        merged["project_name"] = valid_name

    # Build a normalized record and route to 'create_project' (which will prompt again if
    # the other required slot is still missing).
    return transient_reset(
        intent="create",
        project_data=build_project_record(merged),
    )


def resolve_target_name(state: AgentState, *, allow_last_project: bool = False) -> str:
    """Determine the target project name from explicit state, extracted data, or session context."""
    explicit = (state.get("target_project_name") or "").strip()
    if explicit:
        return explicit

    # For non-update actions, `project_data.project_name` may hold a parsed project name.
    if state.get("intent") != "update":
        project_data = state.get("project_data") or {}
        fallback_name = str(project_data.get("project_name") or "").strip()
        if fallback_name and fallback_name != "Untitled Project":
            return fallback_name

    # Optionally fall back to the most recently referenced project in the session.
    if allow_last_project:
        return (state.get("last_project_name") or "").strip()

    return ""


def resolve_project_for_action(
    repo: ProjectRepository,
    raw_target: str,
    *,
    empty_msg: str,
    ambiguous_suffix: str = "Please specify the exact project name.",
) -> tuple[Optional[int], list[dict[str, Any]], Optional[str]]:
    """
    Load stored projects and resolve `raw_target` to a unique index.

    Returns `(index, projects, error_message)` where `error_message` is non-None if the
    repository is empty, no match is found, or multiple projects match.
    """
    projects = repo.load_all()
    if not projects:
        return None, [], empty_msg

    idx, ambiguous = repo.resolve_match(projects, raw_target)
    if ambiguous:
        options = ", ".join(f"'{name}'" for name in ambiguous)
        return (
            None,
            projects,
            f"'{raw_target}' matches multiple projects: {options}. {ambiguous_suffix}",
        )

    if idx is None:
        return None, projects, f"No project matching '{raw_target}' was found."

    return idx, projects, None

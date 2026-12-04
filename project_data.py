from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

DEFAULT_PROJECTS_FILE = "projects.json"


DEFAULT_OLLAMA_MODEL = "llama3.1"


DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"

# Fields that can be changed
ALLOWED_UPDATE_FIELDS = {
    "project_name",
    "customer",
    "start_date",
    "location",
    "status",
    "notes",
}

# Force exit commands
CANCEL_WORDS = {"cancel", "abort", "nevermind", "never mind", "stop"}

# Handling unclear answers
UNCLEAR_SLOT_ANSWERS = {
    "?",
    "idk",
    "i don't know",
    "i dont know",
    "not sure",
    "unsure",
    "dunno",
    "uh",
    "uhh",
    "umm",
    "hmm",
    "hm",
    "maybe",
    "whatever",
    "n/a",
    "na",
    "none",
}


COMMAND_ESCAPE_RE = re.compile(
    r"^(list(\s+projects)?|get\s+|delete\s+|remove\s+|update\s+|help$)",
    flags=re.IGNORECASE,
)


# Structured schema used with `with_structured_output(IntentExtraction)` so the LLM
# returns typed intent routing and extracted project fields rather than free-form text.
class IntentExtraction(BaseModel):
    intent: Literal["create", "list", "get", "update", "delete", "unknown"] = Field(
        description=(
            "The action the user wants to perform. Use 'create' to create a new project, "
            "'list' to view all projects, 'get' to inspect details of a specific project, "
            "'update' to modify fields or rename an existing project, "
            "'delete' to remove/delete an existing project, and 'unknown' for anything else."
        )
    )
    # Holds either a new project name ('create') or the replacement name when renaming ('update').
    project_name: Optional[str] = Field(
        default=None,
        description=(
            "Explicit project name when creating ('create') or new name when renaming ('update'). "
            "Leave null if the user only mentions a customer and does not state a project name "
            "(e.g., for 'create a project for customer Dan', project_name must be null)."
        ),
    )
    # Identifies an existing project to look up, modify, or remove.
    target_project_name: Optional[str] = Field(
        default=None,
        description=(
            "Existing project name to inspect ('get'), update/rename ('update'), "
            "or delete ('delete'). For example, in 'update project named Alpha to Anchor', "
            "target_project_name is 'Alpha'."
        ),
    )
    # Optional project metadata fields extracted only when explicitly stated by the user.
    customer: Optional[str] = Field(
        default=None,
        description="Client or customer name explicitly mentioned by the user.",
    )
    start_date: Optional[str] = Field(
        default=None,
        description="Project start date if explicitly provided.",
    )
    location: Optional[str] = Field(
        default=None,
        description="Project location if explicitly provided.",
    )
    status: Optional[str] = Field(
        default=None,
        description="Project status if explicitly provided.",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Project notes if explicitly provided.",
    )


# Shared state schema passed across LangGraph nodes and persisted per thread via the checkpointer.
class AgentState(TypedDict):
    user_input: str  # Raw text entered by the user on the current turn.
    intent: Optional[str]  # Resolved routing intent (including internal states like 'unclear_slot').
    target_project_name: Optional[str]  # Existing project name targeted by get/update/delete.
    last_project_name: Optional[str]  # Most recently created, viewed, or updated project in session.
    project_data: Optional[dict[str, Any]]  # Normalized candidate project fields for the current turn.
    pending_project: Optional[dict[str, Any]]  # Partial project held across turns during slot filling.
    update_fields: Optional[dict[str, str]]  # Field-name -> new-value pairs for an 'update' action.
    response: str  # Final console message produced for the user on the current turn.


def transient_reset(**extra: Any) -> dict[str, Any]:
    """Return a clean baseline for per-turn routing/extraction fields."""
    # Clear single-turn fields by default so stale values from a prior command don't leak,
    # while keeping multi-turn state like `pending_project` and `last_project_name` intact.
    return {
        "intent": None,
        "target_project_name": None,
        "project_data": None,
        "update_fields": {},
        **extra,
    }


def node_reply(response: str, **extra_updates: Any) -> dict[str, Any]:
    """Create a consistent response delta for a graph node."""
    # Standardize node outputs so every action/helper node sets `response` and any extra state keys.
    return {
        "response": response,
        **extra_updates,
    }


def build_project_record(
    raw: Optional[dict[str, Any]] = None,
    *,
    today: Optional[date] = None,
) -> dict[str, str]:
    """Build a normalized project record with default values."""
    source = raw or {}
    # Default missing or placeholder ("TBD") start dates to today's ISO date (YYYY-MM-DD).
    today_str = (today or date.today()).isoformat()
    start_val = str(source.get("start_date") or "").strip()
    if not start_val or start_val.upper() == "TBD":
        start_val = today_str

    # Trim whitespace and apply sensible defaults for required and optional fields.
    return {
        "project_name": str(source.get("project_name") or "").strip(),
        "customer": str(source.get("customer") or "").strip(),
        "start_date": start_val,
        "location": str(source.get("location") or "").strip() or "TBD",
        "status": str(source.get("status") or "").strip() or "Active",
        "notes": str(source.get("notes") or "").strip(),
    }


def format_project_details(project: dict[str, Any]) -> str:
    """Format a single project record for console display."""
    # Render empty notes as "None" and fall back to readable labels if fields are missing.
    notes = str(project.get("notes") or "").strip() or "None"
    return (
        f"Project: {project.get('project_name', 'Untitled Project')}\n"
        f"- Customer: {project.get('customer', 'Unassigned')}\n"
        f"- Start Date: {project.get('start_date', 'TBD')}\n"
        f"- Location: {project.get('location', 'TBD')}\n"
        f"- Status: {project.get('status', 'Active')}\n"
        f"- Notes: {notes}"
    )

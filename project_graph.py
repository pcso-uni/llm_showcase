from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from intent_parser import (
    INTENT_SYSTEM_PROMPT,
    _looks_like_synthesized_customer_project,
    collect_update_fields,
    create_intent_llm,
    extract_customer_fallback,
    extract_project_name_fallback,
    extract_update_fallback,
    handle_pending_slot_input,
    is_project_for_customer_without_name,
    resolve_project_for_action,
    resolve_target_name,
)
from project_data import (
    AgentState,
    IntentExtraction,
    build_project_record,
    format_project_details,
    node_reply,
    transient_reset,
)
from project_repository import ProjectRepository


def create_nodes(repo: ProjectRepository, intent_llm: Any):
    """Create graph node functions bound to a repository and structured LLM."""

    def parse_intent_node(state: AgentState) -> dict[str, Any]:
        #Classify user input, manage active slot-filling, and prepare extracted fields.
        user_text = (state.get("user_input") or "").strip()
        pending = dict(state.get("pending_project") or {})

        # Provide usage guidance when the user enters bare 'create' without an active draft.
        if user_text.lower() == "create" and not pending:
            return transient_reset(intent="create_help")

        # If a multi-turn creation is in progress, handle slot answers, 'cancel',
        # or command escapes before invoking the intent LLM.
        if pending:
            pending_result = handle_pending_slot_input(user_text, pending)
            if pending_result is not None:
                return pending_result

        # Run structured LLM extraction; route to `llm_error` if the model/API fails.
        try:
            extracted: IntentExtraction = intent_llm.invoke(
                [INTENT_SYSTEM_PROMPT, HumanMessage(content=user_text)]
            )
        except Exception:
            return transient_reset(intent="llm_error")

        intent = extracted.intent
        # Apply regex fallbacks for update/rename syntax and promote 'unknown' if updates match.
        fb_target, fb_updates = extract_update_fallback(user_text)
        if intent == "unknown" and fb_updates:
            intent = "update"

        target_project_name = (extracted.target_project_name or "").strip() or fb_target

        # Fill missing create fields with regex fallbacks when `intent == "create"`.
        resolved_create_name = (extracted.project_name or "").strip()
        if not resolved_create_name and intent == "create":
            resolved_create_name = (extract_project_name_fallback(user_text) or "").strip()

        customer_val = (extracted.customer or "").strip()
        if not customer_val and intent == "create":
            customer_val = (extract_customer_fallback(user_text) or "").strip()

        # Prevent inventing a project name when the user only asked to create a project for a customer.
        if intent == "create" and is_project_for_customer_without_name(user_text):
            resolved_create_name = ""

        # Discard synthetic names (e.g., "Dan's Project") that weren't explicitly stated.
        if intent == "create" and _looks_like_synthesized_customer_project(
            resolved_create_name, customer_val, user_text
        ):
            resolved_create_name = ""

        # Normalize candidate project fields and collect explicit update/rename changes.
        project_fields = build_project_record(
            {
                "project_name": resolved_create_name,
                "customer": customer_val,
                "start_date": extracted.start_date,
                "location": extracted.location,
                "status": extracted.status,
                "notes": extracted.notes,
            }
        )
        explicit_updates = collect_update_fields(extracted, fb_updates, target_project_name)

        return {
            "intent": intent,
            "target_project_name": target_project_name,
            "project_data": project_fields,
            "update_fields": explicit_updates,
        }

    def llm_error_node(state: AgentState) -> dict[str, Any]:
        #"""Inform the user when the LLM backend cannot be reached or fails."""
        return node_reply("Cannot handle your commands (LLM connection failed).")

    def cancelled_node(state: AgentState) -> dict[str, Any]:
        # Abort any active pending project creation and clear `pending_project`."""
        return node_reply("Cancelled the current action.", pending_project=None)

    def create_help_node(state: AgentState) -> dict[str, Any]:
        # Show an example command for creating a project.
        return node_reply(
            'Please type commands like "Create a project called Alpha for customer Acme".',
            pending_project=None,
        )

    def unclear_slot_node(state: AgentState) -> dict[str, Any]:
        # Re-prompt for whichever required slot (`customer` or `project_name`) is still missing.
        pending = dict(state.get("pending_project") or {})
        if not str(pending.get("customer") or "").strip():
            return node_reply(
                "That didn't sound like a valid customer name. Who is the customer? "
                "(Or type 'cancel' to stop creating this project.)",
                pending_project=pending,
            )
        return node_reply(
            "That didn't sound like a valid project name. What is the project name? "
            "(Or type 'cancel' to stop creating this project.)",
            pending_project=pending,
        )

    def create_project_node(state: AgentState) -> dict[str, Any]:
        #Validate required slots, prompt if incomplete, or persist the new project.
        candidate = build_project_record(state.get("project_data"))
        project_name = candidate["project_name"]
        customer = candidate["customer"]

        # Both required fields missing: show example help rather than starting an empty draft.
        if not project_name and not customer:
            return node_reply(
                'Please type commands like "Create a project called Alpha for customer Acme".',
                pending_project=None,
            )

        # Save partial progress in `pending_project` and ask for the missing field on the next turn.
        if not project_name:
            return node_reply("What is the project name?", pending_project=candidate)

        if not customer:
            return node_reply("Who is the customer?", pending_project=candidate)

        # Both required fields present: persist to JSON and record `last_project_name`.
        repo.add(candidate)
        return node_reply(
            f'Done. Created project "{project_name}" for customer {customer}.',
            pending_project=None,
            last_project_name=project_name,
        )

    def list_projects_node(state: AgentState) -> dict[str, Any]:
        # List all saved projects or explain that none exist yet."""
        projects = repo.load_all()
        if not projects:
            return node_reply(
                "No projects found. You don't have any saved projects yet—"
                "try creating one first (for example: 'Create a project called Alpha for customer Acme').",
                pending_project=None,
            )

        lines = [f"Here are your projects ({len(projects)}):"]
        for idx, proj in enumerate(projects, start=1):
            lines.append(
                f"{idx}. {proj.get('project_name', 'Untitled Project')} — "
                f"customer: {proj.get('customer', 'Unassigned')}"
            )
        return node_reply("\n".join(lines), pending_project=None)

    def get_project_node(state: AgentState) -> dict[str, Any]:
        # Look up a single project by name and display all of its fields.
        raw_target = resolve_target_name(state, allow_last_project=False)
        if not raw_target:
            return node_reply(
                "Please specify which project you want to view (e.g., 'Get project Beta').",
                pending_project=None,
            )

        idx, projects, error_msg = resolve_project_for_action(
            repo,
            raw_target,
            empty_msg=f"No projects exist yet, so '{raw_target}' could not be found.",
        )
        if error_msg or idx is None:
            return node_reply(
                error_msg or f"No project matching '{raw_target}' was found.",
                pending_project=None,
            )

        matched = projects[idx]
        return node_reply(
            format_project_details(matched),
            pending_project=None,
            last_project_name=matched.get("project_name"),
        )

    def update_project_node(state: AgentState) -> dict[str, Any]:
        # Update fields or rename an existing project (falling back to `last_project_name` if omitted).
        updates = state.get("update_fields") or {}
        raw_target = resolve_target_name(state, allow_last_project=True)

        if not raw_target:
            return node_reply(
                "Please specify which project to update (e.g., 'update project Alpha location to London').",
                pending_project=None,
            )

        idx, projects, error_msg = resolve_project_for_action(
            repo,
            raw_target,
            empty_msg="No projects exist to update.",
            ambiguous_suffix="Please specify the exact project name to update.",
        )
        if error_msg or idx is None:
            return node_reply(
                error_msg or f"No project matching '{raw_target}' was found.",
                pending_project=None,
            )

        if not updates:
            current_name = projects[idx].get("project_name", raw_target)
            return node_reply(
                f"No updates detected for '{current_name}'. "
                "Try 'update project Alpha location to London', 'update project Alpha customer to Anson', "
                "or 'update project named Alpha to Anchor'.",
                pending_project=None,
            )

        updated_proj = repo.update_at(idx, updates) or projects[idx]
        updated_name = updated_proj.get("project_name", "Untitled Project")
        changed_summary = ", ".join(f"{k} -> '{v}'" for k, v in updates.items())

        return node_reply(
            f'Done. Updated project "{updated_name}" ({changed_summary}).',
            pending_project=None,
            last_project_name=updated_name,
        )

    def delete_project_node(state: AgentState) -> dict[str, Any]:
        # Delete only exact case-insensitive project name matches; suggest partial matches without deleting.
        raw_target = resolve_target_name(state, allow_last_project=False)
        if not raw_target:
            return node_reply(
                "Please specify the exact project name to delete (e.g., 'delete project Alpha').",
                pending_project=None,
            )

        projects = repo.load_all()
        if not projects:
            return node_reply(
                f"Cannot delete '{raw_target}' because no projects exist.",
                pending_project=None,
            )

        deleted_count = repo.delete_exact_by_name(raw_target)
        if deleted_count == 0:
            partial_matches = repo.find_partial_matches(projects, raw_target)
            if partial_matches:
                suggestions = ", ".join(f"'{name}'" for name in partial_matches)
                return node_reply(
                    f"No project with exact name '{raw_target}' was found. "
                    f"Partial matches (not deleted): {suggestions}.",
                    pending_project=None,
                )
            return node_reply(
                f"No project with exact name '{raw_target}' was found.",
                pending_project=None,
            )

        return node_reply(
            f"Deleted {deleted_count} project(s) with exact name '{raw_target}'.",
            pending_project=None,
        )

    def handle_unknown_node(state: AgentState) -> dict[str, Any]:
        # Fallback response listing supported commands when intent is unrecognized.
        return node_reply(
            "I didn't recognize that command. Try:\n"
            "- 'Create a project called Alpha for customer Acme'\n"
            "- 'list projects'\n"
            "- 'Get project Alpha'\n"
            "- 'update project Alpha customer to Anson'\n"
            "- 'update project named Alpha to Anchor'\n"
            "- 'delete project Alpha'\n"
            "- 'quit' or 'exit'",
            pending_project=None,
        )

    # Return all registered graph nodes keyed by node name.
    return {
        "parse_intent": parse_intent_node,
        "llm_error": llm_error_node,
        "cancelled": cancelled_node,
        "create_help": create_help_node,
        "unclear_slot": unclear_slot_node,
        "create_project": create_project_node,
        "list_projects": list_projects_node,
        "get_project": get_project_node,
        "update_project": update_project_node,
        "delete_project": delete_project_node,
        "handle_unknown": handle_unknown_node,
    }


# Maps parsed/internal intents to target graph node names.
ROUTE_MAP: dict[str, str] = {
    "llm_error": "llm_error",
    "cancelled": "cancelled",
    "create_help": "create_help",
    "unclear_slot": "unclear_slot",
    "create": "create_project",
    "list": "list_projects",
    "get": "get_project",
    "update": "update_project",
    "delete": "delete_project",
    "unknown": "handle_unknown",
}


def route_intent(state: AgentState) -> str:
    """Conditional-edge router selecting the next node from `state['intent']`."""
    return ROUTE_MAP.get(state.get("intent") or "", "handle_unknown")


def build_graph(
    repo: Optional[ProjectRepository] = None,
    intent_llm: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
):
    """Assemble and compile the LangGraph state machine with repository, LLM, and checkpointer."""
    repository = repo or ProjectRepository()
    model = intent_llm if intent_llm is not None else create_intent_llm()
    nodes = create_nodes(repository, model)
    memory = checkpointer if checkpointer is not None else MemorySaver()

    builder = StateGraph(AgentState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)

    # Every turn starts at `parse_intent`, branches conditionally to a handler node,
    # and finishes at `END` so the CLI loop can prompt for the next user input.
    builder.add_edge(START, "parse_intent")
    builder.add_conditional_edges(
        "parse_intent",
        route_intent,
        {target: target for target in ROUTE_MAP.values()},
    )

    for node_name in nodes:
        if node_name != "parse_intent":
            builder.add_edge(node_name, END)

    return builder.compile(checkpointer=memory)

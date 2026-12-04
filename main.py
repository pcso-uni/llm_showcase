from __future__ import annotations

import uuid

# These module-level imports are re-exported / kept here in case external callers
# or tests import symbols from `main`; `main()` itself only calls `build_graph()`.
from intent_parser import (
    INTENT_SYSTEM_PROMPT,
    _is_unclear_slot_answer,
    _looks_like_synthesized_customer_project,
    _sanitize_slot_value,
    collect_update_fields,
    create_intent_llm,
    extract_customer_fallback,
    extract_project_name_fallback,
    extract_update_fallback,
    handle_pending_slot_input,
    resolve_project_for_action,
    resolve_target_name,
)
from project_data import (
    ALLOWED_UPDATE_FIELDS,
    CANCEL_WORDS,
    COMMAND_ESCAPE_RE,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROJECTS_FILE,
    UNCLEAR_SLOT_ANSWERS,
    AgentState,
    IntentExtraction,
    build_project_record,
    format_project_details,
    node_reply,
    transient_reset,
)
from project_graph import ROUTE_MAP, build_graph, create_nodes, route_intent
from project_repository import ProjectRepository


def main() -> None:
    """Run the interactive console loop backed by a stateful LangGraph workflow."""
    # Compile the LangGraph workflow (wired to repository, intent LLM, and checkpointer).
    # Catch ValueError early so missing API keys or invalid provider config fail cleanly.
    try:
        app_graph = build_graph()
    except ValueError as exc:
        print(f"\nConfiguration error: {exc}\n")
        return

    # Use a unique thread_id per console run so the checkpointer isolates conversation
    # state (such as pending slot-filling fields or last referenced project) to this session.
    config = {"configurable": {"thread_id": f"console-{uuid.uuid4()}"}}

    print("=" * 50)
    print(" Console Project Agent (Powered by LangGraph) ")
    print(" Type 'quit' or 'exit' to leave.")
    print("=" * 50)

    # Continuously read natural-language commands from stdin until the user exits.
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            # Handle Ctrl+D (EOF) or Ctrl+C gracefully instead of printing a traceback.
            print("\nGoodbye!")
            break

        # Ignore blank/whitespace-only lines so accidental Enters don't invoke the LLM.
        if not user_input:
            continue

        # Check explicit exit commands before sending anything to the graph.
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        # Pass only the new turn's `user_input`; LangGraph merges it with persisted
        # thread state, classifies intent, executes the action, and persists JSON changes.
        try:
            output_state = app_graph.invoke({"user_input": user_input}, config=config)
        except Exception as exc:
            # Keep the CLI alive if an unexpected runtime or serialization error occurs.
            print(f"\nAn unexpected error occurred while processing your request: {exc}\n")
            continue

        # Render the agent's reply from the resulting graph state.
        if output_state.get("response"):
            print(output_state["response"])


if __name__ == "__main__":
    main()

import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage, HumanMessage

from agents.recommendation_engine import get_next_step_recommendations
from agents.router import get_routing_decision
from api.models import ChatRequest, ChatResponse
from core.session_manager import get_session, save_session
from core.tool_registry import TOOL_REGISTRY
from llm.task_identifier_nodes import (
    handle_validation_node,
    identify_task_node,
    request_confirmation_node,
)
from state.graph_state import MLState

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Private helpers — each handles one phase of the conversation state machine
# ---------------------------------------------------------------------------

def _handle_onboarding(state: MLState, user_query: str) -> Dict[str, Any]:
    """First turn: identify the ML task and ask the user to confirm it."""
    state.input_message = user_query
    updates = identify_task_node(state)
    updates.update(request_confirmation_node(state.model_copy(update=updates)))
    return updates


def _handle_validation(state: MLState, user_query: str) -> Dict[str, Any]:
    """Second turn: validate the user's confirmation of the detected task."""
    updates = handle_validation_node(
        state.model_copy(update={"user_validation_response": user_query})
    )
    if "✅" in updates.get("last_output", ""):
        updates["user_validation_response"] = "validated"
    elif "Apologies" in updates.get("last_output", ""):
        updates["user_validation_response"] = None
    return updates


def _handle_tool_routing(state: MLState, user_query: str) -> Dict[str, Any]:
    """Main loop: route the query to the correct tool and execute it."""
    decision = get_routing_decision(user_query)
    if not decision or "tool_name" not in decision:
        return {"last_output": "I'm sorry, I couldn't understand that command."}

    tool_name = decision["tool_name"]
    tool_fn = TOOL_REGISTRY.get(tool_name)
    if not tool_fn:
        return {"last_output": f"Tool '{tool_name}' is not implemented."}

    return tool_fn.invoke({"state": state, "user_query": user_query})


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
def chat_with_agent(request: ChatRequest):
    """Main conversational endpoint — routes each message through the ML pipeline."""
    state = get_session(request.session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found.")

    user_query = request.user_query

    # State machine: onboarding → validation → tool routing
    if state.task is None:
        updates = _handle_onboarding(state, user_query)
    elif state.user_validation_response != "validated":
        updates = _handle_validation(state, user_query)
    else:
        updates = _handle_tool_routing(state, user_query)

    # Build full message history for context-aware recommendations
    last_output = updates.get("last_output", "An action was performed.")
    updated_messages = state.messages + [
        HumanMessage(content=user_query),
        AIMessage(content=last_output),
    ]

    temp_state = state.model_copy(update=updates)
    column_names = list(state.data.columns) if state.data is not None else []

    recommendations = get_next_step_recommendations(
        state=temp_state,
        last_tool_output=last_output,
        messages=updated_messages,
        column_names=column_names,
    )

    # Persist updated state
    updates["recommendations"] = recommendations
    updates["messages"] = updated_messages
    final_state = state.model_copy(update=updates)
    save_session(request.session_id, final_state)

    return ChatResponse(
        session_id=request.session_id,
        assistant_message=final_state.last_output,
        recommendations=final_state.recommendations,
    )

from typing import Dict, Optional

import pandas as pd

from state.graph_state import MLState

_sessions: Dict[str, MLState] = {}


def get_session(session_id: str) -> Optional[MLState]:
    """Retrieve an existing session by ID, or None if not found."""
    return _sessions.get(session_id)


def save_session(session_id: str, state: MLState) -> None:
    """Persist an updated state back to the session store."""
    _sessions[session_id] = state


def create_session(session_id: str, data: Optional[pd.DataFrame] = None) -> MLState:
    """Create a new session, optionally pre-loaded with a DataFrame."""
    state = MLState(input_message="", data=data)
    _sessions[session_id] = state
    return state

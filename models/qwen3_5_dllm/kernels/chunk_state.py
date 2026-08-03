from __future__ import annotations


def forward_chunk_states(**kwargs):
    """Return chunk starts, transformed values, and an optional final state."""
    from ._chunk_state_triton import forward_chunk_states as implementation

    return implementation(**kwargs)


def injected_chunk_state_backward(**kwargs):
    """Reverse chunk states from final-state and chunk-start VJPs."""
    from ._chunk_state_triton import injected_chunk_state_backward as implementation

    return implementation(**kwargs)


__all__ = ["forward_chunk_states", "injected_chunk_state_backward"]

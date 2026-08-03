from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import Any, Hashable

import torch


def _clone_state(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_state(item) for item in value)
    return deepcopy(value)


class StateManager:
    """Own stable recurrent-state slots independently from paged KV blocks."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("state capacity must be positive")
        self.capacity = capacity
        self._free_slots: deque[int] = deque(range(capacity))
        self._owner_to_slot: dict[Hashable, int] = {}
        self._slot_to_owner: dict[int, Hashable] = {}
        self._owner_objects: dict[Hashable, Any] = {}
        self._persistent: dict[int, Any] = {}

    @property
    def available_slots(self) -> int:
        return len(self._free_slots)

    def allocate(self, owner: Any, persistent_state: Any = None) -> int:
        owner_id, owner_object = self._owner(owner)
        if owner_id in self._owner_to_slot:
            slot = self._owner_to_slot[owner_id]
            if owner_object is not None:
                owner_object.state_slot = slot
                self._owner_objects[owner_id] = owner_object
            return slot
        if not self._free_slots:
            raise RuntimeError("no recurrent-state slots are available")

        slot = self._free_slots.popleft()
        self._owner_to_slot[owner_id] = slot
        self._slot_to_owner[slot] = owner_id
        self._persistent[slot] = _clone_state(persistent_state)
        if owner_object is not None:
            owner_object.state_slot = slot
            self._owner_objects[owner_id] = owner_object
        return slot

    def scratch(self, slot: int) -> Any:
        """Return a writable clone, never a view of persistent state."""

        self._require_slot(slot)
        return _clone_state(self._persistent[slot])

    def snapshot(self, slot: int) -> Any:
        """Return a defensive copy suitable for inspection."""

        self._require_slot(slot)
        return _clone_state(self._persistent[slot])

    def commit(self, slot: int, state: Any) -> None:
        self._require_slot(slot)
        self._persistent[slot] = _clone_state(state)

    def release(self, owner: Any) -> None:
        owner_id, owner_object = self._owner(owner)
        slot = self._owner_to_slot.pop(owner_id, None)
        if slot is None and isinstance(owner, int) and owner in self._slot_to_owner:
            slot = owner
            owner_id = self._slot_to_owner[slot]
            self._owner_to_slot.pop(owner_id, None)
        if slot is None:
            return

        self._slot_to_owner.pop(slot, None)
        self._persistent.pop(slot, None)
        tracked_owner = self._owner_objects.pop(owner_id, None)
        for candidate in (owner_object, tracked_owner):
            if candidate is not None:
                candidate.state_slot = None
        self._free_slots.appendleft(slot)

    @staticmethod
    def _owner(owner: Any) -> tuple[Hashable, Any | None]:
        if hasattr(owner, "seq_id"):
            return owner.seq_id, owner
        if not isinstance(owner, Hashable):
            raise TypeError("state owner must be hashable or expose seq_id")
        return owner, None

    def _require_slot(self, slot: int) -> None:
        if slot not in self._slot_to_owner:
            raise KeyError(f"state slot {slot} is not allocated")

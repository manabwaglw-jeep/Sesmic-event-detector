"""
state_machine.py
================
Defines detector lifecycle states for temporal earthquake detection.

States:
  - NORMAL: Baseline background noise regime (no earthquake detected).
  - POSSIBLE_EVENT: Single or tentative trigger detected, awaiting rule confirmation.
  - EARTHQUAKE_ACTIVE: Temporal confirmation rule satisfied; earthquake is actively ongoing.
  - EVENT_ENDED: Earthquake signal has subsided below threshold for N consecutive cooldown windows.
"""

from enum import Enum


class DetectorState(str, Enum):
    NORMAL = "NORMAL"
    POSSIBLE_EVENT = "POSSIBLE_EVENT"
    EARTHQUAKE_ACTIVE = "EARTHQUAKE_ACTIVE"
    EVENT_ENDED = "EVENT_ENDED"

    def __str__(self) -> str:
        return self.value

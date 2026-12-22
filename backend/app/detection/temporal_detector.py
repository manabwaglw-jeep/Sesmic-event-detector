"""
temporal_detector.py
====================
Configurable temporal detector implementation for continuous seismic inference.

Rules:
  - Rule A: 2 consecutive windows with P(EQ) >= threshold
  - Rule B: 2 of the last 3 windows with P(EQ) >= threshold
  - Rule C: 3 consecutive windows with P(EQ) >= threshold

States:
  - NORMAL
  - POSSIBLE_EVENT
  - EARTHQUAKE_ACTIVE
  - EVENT_ENDED

Exit rule (Event-End):
  - Requires N consecutive windows below threshold (default N=3, configurable).
"""

from collections import deque
from typing import Optional, Dict, Any, List

from .state_machine import DetectorState


class TemporalDetector:
    """Stateful temporal earthquake detector evaluating sequential probability windows."""

    VALID_RULES = ("A", "B", "C")

    def __init__(
        self,
        rule: str = "A",
        threshold: float = 0.5,
        cooldown_windows: int = 3,
    ) -> None:
        rule_upper = rule.upper()
        if rule_upper not in self.VALID_RULES:
            raise ValueError(f"Unknown rule '{rule}'. Must be one of {self.VALID_RULES}.")

        self.rule: str = rule_upper
        self.threshold: float = threshold
        self.cooldown_windows: int = cooldown_windows

        # State tracking
        self.state: DetectorState = DetectorState.NORMAL
        self.prob_history: deque = deque(maxlen=3)

        self.consecutive_above: int = 0
        self.consecutive_below: int = 0

        # Timing tracking
        self.first_crossing_time: Optional[float] = None
        self.detection_time: Optional[float] = None

        # Statistics
        self.total_detections: int = 0
        self.active_ended_flips: int = 0
        self.history_records: List[Dict[str, Any]] = []

    def reset(self) -> None:
        """Reset internal detector state for a new continuous recording."""
        self.state = DetectorState.NORMAL
        self.prob_history.clear()
        self.consecutive_above = 0
        self.consecutive_below = 0
        self.first_crossing_time = None
        self.detection_time = None
        self.total_detections = 0
        self.active_ended_flips = 0
        self.history_records = []

    def _rule_satisfied(self) -> bool:
        """Check whether the active confirmation rule is satisfied."""
        if self.rule == "A":
            return self.consecutive_above >= 2
        elif self.rule == "B":
            # 2 of the last 3 windows >= threshold
            count_above = sum(1 for p in self.prob_history if p >= self.threshold)
            return count_above >= 2
        elif self.rule == "C":
            return self.consecutive_above >= 3
        return False

    def process_window(
        self,
        prob: float,
        window_start: float,
        window_end: float,
    ) -> DetectorState:
        """Process a single incoming inference window and update the state machine.

        Args:
            prob: P(EQ) probability from frozen Random Forest.
            window_start: Start time of the window in seconds.
            window_end: End time of the window in seconds.

        Returns:
            Current DetectorState after processing.
        """
        self.prob_history.append(prob)
        is_above = (prob >= self.threshold)

        # -------------------------------------------------------------
        # 1. State: NORMAL
        # -------------------------------------------------------------
        if self.state == DetectorState.NORMAL:
            if is_above:
                self.consecutive_above = 1
                self.consecutive_below = 0
                if self.first_crossing_time is None:
                    self.first_crossing_time = window_end

                if self._rule_satisfied():
                    self.state = DetectorState.EARTHQUAKE_ACTIVE
                    if self.detection_time is None:
                        self.detection_time = window_end
                    self.total_detections += 1
                else:
                    self.state = DetectorState.POSSIBLE_EVENT
            else:
                self.consecutive_above = 0
                self.consecutive_below += 1
                # Still normal background noise

        # -------------------------------------------------------------
        # 2. State: POSSIBLE_EVENT
        # -------------------------------------------------------------
        elif self.state == DetectorState.POSSIBLE_EVENT:
            if is_above:
                self.consecutive_above += 1
                self.consecutive_below = 0

                if self._rule_satisfied():
                    self.state = DetectorState.EARTHQUAKE_ACTIVE
                    if self.detection_time is None:
                        self.detection_time = window_end
                    self.total_detections += 1
                else:
                    # e.g., Rule C after 2 consecutive windows: stays POSSIBLE_EVENT
                    self.state = DetectorState.POSSIBLE_EVENT
            else:
                self.consecutive_above = 0
                self.consecutive_below = 1

                if self.rule in ("A", "C"):
                    # Consecutive streak broken, revert to NORMAL
                    self.state = DetectorState.NORMAL
                    self.first_crossing_time = None
                elif self.rule == "B":
                    # For Rule B: check if an event is still possible in the next step.
                    # Recent history buffer has len <= 3. If any element in the last 2
                    # is >= threshold, the next window could still satisfy "2 of 3".
                    recent_last_2 = list(self.prob_history)[-2:]
                    can_still_trigger_next = any(p >= self.threshold for p in recent_last_2)
                    if can_still_trigger_next:
                        self.state = DetectorState.POSSIBLE_EVENT
                    else:
                        self.state = DetectorState.NORMAL
                        self.first_crossing_time = None

        # -------------------------------------------------------------
        # 3. State: EARTHQUAKE_ACTIVE
        # -------------------------------------------------------------
        elif self.state == DetectorState.EARTHQUAKE_ACTIVE:
            if is_above:
                self.consecutive_above += 1
                self.consecutive_below = 0
                # Continues active
            else:
                self.consecutive_above = 0
                self.consecutive_below += 1

                # Check event-end condition
                if self.consecutive_below >= self.cooldown_windows:
                    self.state = DetectorState.EVENT_ENDED
                    self.active_ended_flips += 1

        # -------------------------------------------------------------
        # 4. State: EVENT_ENDED
        # -------------------------------------------------------------
        elif self.state == DetectorState.EVENT_ENDED:
            if is_above:
                # Potential new event or coda resurgence
                self.consecutive_above = 1
                self.consecutive_below = 0
                self.first_crossing_time = window_end

                if self._rule_satisfied():
                    self.state = DetectorState.EARTHQUAKE_ACTIVE
                    self.total_detections += 1
                else:
                    self.state = DetectorState.POSSIBLE_EVENT
            else:
                self.consecutive_above = 0
                self.consecutive_below += 1
                self.state = DetectorState.NORMAL

        self.history_records.append({
            "window_start": window_start,
            "window_end": window_end,
            "probability": prob,
            "state": self.state.value,
        })

        return self.state

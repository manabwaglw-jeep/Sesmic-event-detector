"""
Detection module for Earthquake Guard.
Provides state machine definitions and temporal detection rules.
"""

from .state_machine import DetectorState
from .temporal_detector import TemporalDetector

__all__ = ["DetectorState", "TemporalDetector"]

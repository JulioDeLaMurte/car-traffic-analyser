from __future__ import annotations
from typing import Protocol, Optional, runtime_checkable, Tuple
import numpy as np
from domain.entities import DetectionEvent, TrafficLine
from domain.value_objects import Point


@runtime_checkable
class VideoSource(Protocol):
    """
    Provides raw frames from any video origin.
    Open/Closed: swap file, camera, or network stream without touching domain code.
    """
    def read_frame(self) -> Optional[np.ndarray]:
        """Returns the next frame, or None if the source is exhausted."""
        ...

    def release(self) -> None:
        """Frees underlying resources."""
        ...


@runtime_checkable
class VehicleDetector(Protocol):
    """
    Detects vehicles in a single frame.
    Liskov: DetrVehicleDetector and any future YOLODetector are substitutable.
    """
    def detect(self, frame: np.ndarray) -> DetectionEvent:
        """Detects vehicles in the frame and returns a DetectionEvent."""
        ...


@runtime_checkable
class TrafficLineRepository(Protocol):
    """
    Persists and retrieves the operator-configured traffic line.
    Interface Segregation: intentionally separate from VehicleDetector.
    """
    def save(self, line: TrafficLine) -> None:
        """Saves a traffic line to persistent storage."""
        ...

    def load(self) -> Optional[TrafficLine]:
        """Loads a traffic line from persistent storage, or None if not found."""
        ...


@runtime_checkable
class FrameRenderer(Protocol):
    """
    Renders domain objects onto a frame for display.
    Pure presentation — no domain logic.
    """
    def render_detections(self, frame: np.ndarray, event: DetectionEvent) -> np.ndarray:
        """Renders detected vehicles on the frame."""
        ...

    def render_traffic_line(self, frame: np.ndarray, line: TrafficLine) -> np.ndarray:
        """Renders the traffic line on the frame."""
        ...

    def show(self, frame: np.ndarray, window_name: str) -> bool:
        """Displays the frame. Returns False when the user presses 'q'."""
        ...


@runtime_checkable
class LineDrawingUI(Protocol):
    """
    A UI that lets the operator draw a line on a still image.
    Returns the two points or None if cancelled.
    """
    def draw_line(self, frame: np.ndarray) -> Optional[Tuple[Point, Point]]:
        """Displays a line-drawing UI and returns (start_point, end_point) or None."""
        ...

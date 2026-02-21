import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import List

from domain.value_objects import BoundingBox, Confidence, Point, VehicleClass


@dataclass
class Vehicle:
    """
    A vehicle detected in a single frame.
    Identity is a detection-event UUID — a car appearing across 100 frames
    produces 100 Vehicle detections (tracking/linking is a future concern).
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    vehicle_class: VehicleClass = VehicleClass.CAR
    bounding_box: BoundingBox = None
    confidence: Confidence = None


@dataclass
class TrafficLine:
    """
    The virtual counting line drawn by the operator.
    Identified by a user-supplied name (e.g. "entry_lane_1").
    """
    name: str
    start: Point
    end: Point


@dataclass
class DetectionEvent:
    """
    One complete snapshot: all vehicles found in one frame at one moment.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    vehicles: List[Vehicle] = field(default_factory=list)


@dataclass
class CountingSession:
    """
    Aggregate root for a complete monitoring run.
    Accumulates crossing events over time.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    traffic_line: TrafficLine = None
    events: List[DetectionEvent] = field(default_factory=list)
    vehicle_count: int = 0

    def record_event(self, event: DetectionEvent) -> None:
        """Records a detection event in the session."""
        self.events.append(event)

from dataclasses import dataclass
from enum import Enum


class VehicleClass(str, Enum):
    """Enumeration of traffic vehicle classes detected by the model."""
    CAR = "car"
    BUS = "bus"
    TRUCK = "truck"
    MOTORCYCLE = "motorcycle"
    BICYCLE = "bicycle"


@dataclass(frozen=True)
class Point:
    """A 2D point with integer coordinates."""
    x: int
    y: int


@dataclass(frozen=True)
class BoundingBox:
    """A bounding box defined by two corner points."""
    top_left: Point
    bottom_right: Point

    @property
    def center(self) -> Point:
        """Returns the center point of the bounding box."""
        return Point(
            x=(self.top_left.x + self.bottom_right.x) // 2,
            y=(self.top_left.y + self.bottom_right.y) // 2,
        )


@dataclass(frozen=True)
class Confidence:
    """A confidence score between 0.0 and 1.0."""
    value: float

    def __post_init__(self):
        if not (0.0 <= self.value <= 1.0):
            raise ValueError(f"Confidence must be in [0, 1], got {self.value}")

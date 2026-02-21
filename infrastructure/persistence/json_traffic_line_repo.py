import json
from pathlib import Path
from typing import Optional

from domain.entities import TrafficLine
from domain.value_objects import Point


class JsonTrafficLineRepository:
    """
    Implements TrafficLineRepository port using a local JSON file.
    """

    def __init__(self, file_path: str = "coordinates.json"):
        """Initialize with a path to a JSON file for persistence."""
        self._path = Path(file_path)

    def save(self, line: TrafficLine) -> None:
        """Save a traffic line to the JSON file."""
        data = {
            "name": line.name,
            "start": {"x": line.start.x, "y": line.start.y},
            "end": {"x": line.end.x, "y": line.end.y},
        }
        self._path.write_text(json.dumps(data, indent=2))

    def load(self) -> Optional[TrafficLine]:
        """Load a traffic line from the JSON file, or None if not found."""
        if not self._path.exists():
            return None
        try:
            raw = json.loads(self._path.read_text())
            return TrafficLine(
                name=raw.get("name", "default"),
                start=Point(raw["start"]["x"], raw["start"]["y"]),
                end=Point(raw["end"]["x"], raw["end"]["y"]),
            )
        except (json.JSONDecodeError, KeyError):
            return None

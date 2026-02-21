from typing import List

from domain.entities import DetectionEvent, TrafficLine, Vehicle
from domain.value_objects import Point


class LineIntersectionService:
    """
    Determines whether detected vehicles have crossed the configured traffic line.
    This is pure geometry — no I/O, no framework code.
    """

    def has_crossed(self, line: TrafficLine, event: DetectionEvent) -> List[Vehicle]:
        """
        Returns the list of Vehicle objects whose bounding box center
        lies on or past the traffic line in this frame.
        Uses cross-product sign test to determine which side of the line the point is on.
        """
        crossers = []
        for vehicle in event.vehicles:
            center = vehicle.bounding_box.center
            if self._point_on_line_side(line, center):
                crossers.append(vehicle)
        return crossers

    def _point_on_line_side(self, line: TrafficLine, point: Point) -> bool:
        """
        Determines if a point is on the positive side of the line
        using the cross-product (determinant) test.
        """
        dx = line.end.x - line.start.x
        dy = line.end.y - line.start.y
        cross = dx * (point.y - line.start.y) - dy * (point.x - line.start.x)
        return cross > 0

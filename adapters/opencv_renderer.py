import cv2
import numpy as np

from domain.entities import DetectionEvent, TrafficLine

_COLORS = {
    "car":        (255,   0,   0),
    "bus":        (  0, 255,   0),
    "truck":      (  0,   0, 255),
    "motorcycle": (255, 255,   0),
    "bicycle":    (  0, 255, 255),
}


class OpenCvFrameRenderer:
    """
    Implements FrameRenderer port using OpenCV drawing primitives.
    SRP: only knows how to put pixels on a frame.
    """

    def render_detections(self, frame: np.ndarray, event: DetectionEvent) -> np.ndarray:
        """Renders bounding boxes and labels for detected vehicles."""
        for vehicle in event.vehicles:
            color = _COLORS.get(vehicle.vehicle_class.value, (200, 200, 200))
            bb = vehicle.bounding_box
            cv2.rectangle(
                frame,
                (bb.top_left.x, bb.top_left.y),
                (bb.bottom_right.x, bb.bottom_right.y),
                color, 1,
            )
            cv2.putText(
                frame,
                f"{vehicle.vehicle_class.value} {vehicle.confidence.value:.2f}",
                (bb.top_left.x, bb.top_left.y - 4),
                cv2.FONT_HERSHEY_PLAIN, 1, color, 1, cv2.LINE_AA,
            )
        return frame

    def render_traffic_line(self, frame: np.ndarray, line: TrafficLine) -> np.ndarray:
        """Renders the traffic counting line."""
        cv2.line(
            frame,
            (line.start.x, line.start.y),
            (line.end.x, line.end.y),
            (0, 0, 240), 2,
        )
        return frame

    def show(self, frame: np.ndarray, window_name: str) -> bool:
        """Displays the frame and returns False if user pressed 'q'."""
        cv2.imshow(window_name, frame)
        return (cv2.waitKey(1) & 0xFF) != ord('q')

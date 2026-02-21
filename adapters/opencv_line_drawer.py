from typing import Optional, Tuple
import cv2
import numpy as np

from domain.value_objects import Point


class OpenCvLineDrawer:
    """
    Implements LineDrawingUI port.
    Extracted from original DrawLineWidget: GUI interaction only, no file I/O.
    File I/O is now the repository's job.
    """

    def draw_line(self, frame: np.ndarray) -> Optional[Tuple[Point, Point]]:
        """
        Displays an interactive GUI to draw a line on a frame.
        Left-click to start and end the line, right-click to clear, Enter to confirm.
        Returns (start_point, end_point) or None if cancelled.
        """
        state = {"start": None, "end": None, "canvas": frame.copy()}

        def on_mouse(event, x, y, flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["start"] = (x, y)
                state["end"] = None
            elif event == cv2.EVENT_LBUTTONUP and state["start"]:
                state["end"] = (x, y)
                cv2.line(state["canvas"], state["start"], state["end"], (36, 255, 12), 2)
            elif event == cv2.EVENT_RBUTTONDOWN:
                state["canvas"] = frame.copy()
                state["start"] = None
                state["end"] = None

        cv2.namedWindow("Draw Traffic Line")
        cv2.setMouseCallback("Draw Traffic Line", on_mouse)

        while True:
            cv2.imshow("Draw Traffic Line", state["canvas"])
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cv2.destroyWindow("Draw Traffic Line")
                return None
            if key == 13 and state["start"] and state["end"]:  # Enter confirms
                cv2.destroyWindow("Draw Traffic Line")
                return Point(*state["start"]), Point(*state["end"])

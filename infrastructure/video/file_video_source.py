from typing import Optional
import numpy as np
import cv2


class FileVideoSource:
    """Implements VideoSource port using a local video file."""

    def __init__(self, path: str):
        """Initialize with a path to a video file."""
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {path}")

    def read_frame(self) -> Optional[np.ndarray]:
        """Read the next frame from the video file."""
        ret, frame = self._cap.read()
        return frame if ret else None

    def release(self) -> None:
        """Release video capture resources."""
        self._cap.release()

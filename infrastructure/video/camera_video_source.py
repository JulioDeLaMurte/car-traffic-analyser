from typing import Optional
import numpy as np
import cv2


class CameraVideoSource:
    """Implements VideoSource port using a local camera."""

    def __init__(self, camera_index: int = 0):
        """Initialize with a camera device index."""
        self._cap = cv2.VideoCapture(camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera device: {camera_index}")

    def read_frame(self) -> Optional[np.ndarray]:
        """Read the next frame from the camera.""" 
        
        # read frames to reduce load
        for _ in range(25):
            self._cap.grab()  # grab frames without decoding to skip them
            
        ret, frame = self._cap.read()
        return frame if ret else None

    def release(self) -> None:
        """Release camera resources."""
        self._cap.release()

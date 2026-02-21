from PIL import Image
import torch
from transformers import DetrImageProcessor, DetrForObjectDetection
import numpy as np

from domain.entities import DetectionEvent, Vehicle
from domain.value_objects import BoundingBox, Confidence, Point, VehicleClass

_VEHICLE_LABELS = {c.value for c in VehicleClass}
_MODEL_NAME = "facebook/detr-resnet-50"
_THRESHOLD = 0.945


class VehicleDetector:
    """
    Implements VehicleDetector port using HuggingFace DETR ResNet-50.
    """

    def __init__(self, threshold: float = _THRESHOLD):
        """Initialize the DETR model and processor."""
        self._threshold = threshold
        self._processor = DetrImageProcessor.from_pretrained(
            _MODEL_NAME, revision="no_timm"
        )
        self._model = DetrForObjectDetection.from_pretrained(
            _MODEL_NAME, revision="no_timm"
        )

    def detect(self, frame: np.ndarray) -> DetectionEvent:
        """Detect vehicles in a frame and return a DetectionEvent."""
        image = Image.fromarray(frame)
        inputs = self._processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = self._model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        results = self._processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self._threshold
        )[0]

        vehicles = []
        for score, label, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            label_str = self._model.config.id2label[label.item()]
            if label_str not in _VEHICLE_LABELS:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            vehicle = Vehicle(
                vehicle_class=VehicleClass(label_str),
                bounding_box=BoundingBox(
                    top_left=Point(x1, y1),
                    bottom_right=Point(x2, y2),
                ),
                confidence=Confidence(round(score.item(), 3)),
            )
            vehicles.append(vehicle)

        return DetectionEvent(vehicles=vehicles)

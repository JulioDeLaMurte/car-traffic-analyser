import asyncio
from typing import Optional

from domain.entities import CountingSession, TrafficLine
from domain.ports import VideoSource, VehicleDetector, TrafficLineRepository, FrameRenderer, LineDrawingUI
from domain.services import LineIntersectionService


class SetupTrafficLineUseCase:
    """
    Lets the operator draw a counting line once before the session starts.
    SRP: this use case only knows about line setup, not detection.
    """
    def __init__(
        self,
        video_source: VideoSource,
        line_drawing_ui: LineDrawingUI,
        repository: TrafficLineRepository,
    ):
        self._source = video_source
        self._ui = line_drawing_ui
        self._repo = repository

    def execute(self, line_name: str) -> Optional[TrafficLine]:
        """
        Read a frame from the video source, open the line-drawing UI,
        and save the result if the user confirms.
        """
        frame = self._source.read_frame()
        if frame is None:
            return None
        result = self._ui.draw_line(frame)
        if result is None:
            return None
        start, end = result
        line = TrafficLine(name=line_name, start=start, end=end)
        self._repo.save(line)
        return line


class RunTrafficAnalysisUseCase:
    """
    The main real-time loop. Pure orchestration — no OpenCV, no torch here.
    """
    def __init__(
        self,
        video_source: VideoSource,
        detector: VehicleDetector,
        renderer: FrameRenderer,
        intersection_service: LineIntersectionService,
        traffic_line: Optional[TrafficLine] = None,
    ):
        self._source = video_source
        self._detector = detector
        self._renderer = renderer
        self._intersection = intersection_service
        self._line = traffic_line

    async def execute(self) -> CountingSession:
        """
        Run the main analysis loop, displaying frames and counting vehicles
        if a traffic line is configured.
        """
        session = CountingSession(traffic_line=self._line)

        while True:
            frame = self._source.read_frame()
            if frame is None:
                break

            # Run detection asynchronously on a background thread
            event = await asyncio.to_thread(self._detector.detect, frame)
            session.record_event(event)

            # Check for line crossings if traffic line is configured
            if self._line:
                crossers = self._intersection.has_crossed(self._line, event)
                session.vehicle_count += len(crossers)

            # Render and display
            frame = self._renderer.render_detections(frame, event)
            if self._line:
                frame = self._renderer.render_traffic_line(frame, self._line)

            should_continue = self._renderer.show(frame, "Traffic Analyser")
            if not should_continue:
                break

        return session

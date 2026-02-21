import asyncio
import cv2

from infrastructure.video.file_video_source import FileVideoSource
from infrastructure.detection.detr_detector import VehicleDetector
from infrastructure.persistence.json_traffic_line_repo import JsonTrafficLineRepository
from adapters.opencv_renderer import OpenCvFrameRenderer
from adapters.opencv_line_drawer import OpenCvLineDrawer
from domain.services import LineIntersectionService
from application.use_cases import SetupTrafficLineUseCase, RunTrafficAnalysisUseCase

VIDEO_PATH = "./Assets/car_traffic_highway.mp4"
COORD_PATH = "coordinates.json"


def main():
    # --- Build infrastructure components (the "wiring") ---
    video_source = FileVideoSource(VIDEO_PATH)
    detector     = VehicleDetector(threshold=0.945)
    repo         = JsonTrafficLineRepository(COORD_PATH)
    renderer     = OpenCvFrameRenderer()
    line_drawer  = OpenCvLineDrawer()
    intersection = LineIntersectionService()

    # --- Load or set up the traffic line ---
    traffic_line = repo.load()
    if traffic_line is None:
        print("Traffic line not found. Please draw a line on the first frame.")
        setup = SetupTrafficLineUseCase(
            video_source=video_source,
            line_drawing_ui=line_drawer,
            repository=repo,
        )
        traffic_line = setup.execute(line_name="main_line")
        if traffic_line is None:
            print("Line setup cancelled. Running without line counting.")

    # --- Run the analysis loop ---
    analysis = RunTrafficAnalysisUseCase(
        video_source=video_source,
        detector=detector,
        renderer=renderer,
        intersection_service=intersection,
        traffic_line=traffic_line,
    )
    session = asyncio.run(analysis.execute())

    print(f"\nSession complete. Total vehicles detected: {len(session.events)}")
    if traffic_line:
        print(f"Vehicles counted crossing line: {session.vehicle_count}")

    # --- Cleanup ---
    video_source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

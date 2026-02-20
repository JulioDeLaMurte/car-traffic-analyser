import json

import cv2
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
import asyncio
from PIL import Image
from coordinates import DrawLineWidget

CAM_NUMBER = 1


def extract_traffic_coordinates():
    # get the coordinates of the line from the user
    return json.load(open('coordinates.json', 'r'))['coordinates']


async def capture_and_detect(vid):
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
    # trafic_coordinates = extract_traffic_coordinates()

    while True:
        # Capture the video frame by frame
        ret, frame = vid.read()

        # detect objects in the frame
        result = await detect_objects_async(processor, model, frame)

        for key in result:
            for item in result[key]:
                x1, y1, x2, y2 = item["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
                cv2.putText(frame, key, (x1, y1), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 1, cv2.LINE_AA)

        # Draw the traffic line
        # cv2.line(frame, trafic_coordinates[0][0], trafic_coordinates[0][1], (0, 0, 240), 2)

        # Display the resulting frame
        cv2.imshow('frame', frame)

        # the 'q' button is set as the quitting button you may use any desired button of your choice
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


async def detect_objects_async(processor, model, frame):
    image = Image.fromarray(frame)
    inputs = processor(images=image, return_tensors="pt")
    outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.945)[0]

    output = {}
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        object_label = str(model.config.id2label[label.item()])
        box = [int(i) for i in box.tolist()]

        if object_label in ["car", "bus", "truck", "motorcycle", "bicycle"]:
            if str(object_label) not in output:
                output[str(object_label)] = []

            output[str(object_label)].append({"score": round(score.item(), 3), "box": box})

    return output


# Get the coordinates of the line from the user
def get_line_coordinates():
    # get the video capture object from the camera
    cam_input = cv2.VideoCapture(CAM_NUMBER)

    # Capture the video frame by frame
    frame = cam_input.read()[1]

    draw_line_widget = DrawLineWidget(frame)
    while True:
        cv2.imshow('image', draw_line_widget.show_image())
        key = cv2.waitKey(1)

        # Close program with keyboard 'q'
        if key == ord('q'):
            cv2.destroyAllWindows()
            exit(1)

if __name__ == '__main__':
    # Get the coordinates of the line from the user
    # get_line_coordinates()

    # define a video capture object
    # vid = cv2.VideoCapture(CAM_NUMBER)
    
    # load the vidéo from file
    vid = cv2.VideoCapture("./Assets/car_traffic_highway.mp4")
    
    # Run the capture and detection asynchronously
    asyncio.run(capture_and_detect(vid))

    # After the loop release the cap object
    vid.release()

    # Destroy all the windows
    cv2.destroyAllWindows()

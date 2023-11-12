# import the opencv library
import cv2
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image
import requests

CAM_NUMBER = 1


def capture_image():
    # define a video capture object
    vid = cv2.VideoCapture(CAM_NUMBER)

    while True:
        # Capture the video frame by frame
        ret, frame = vid.read()

        # detect objects in the frame
        result = detect_objects(frame)

        for key in result:
            for item in result[key]:
                h, x, w, y = item["box"]
                cv2.rectangle(frame, (x, y), (x + 10, y + 10), (255, 0, 0), 1)
                # cv2.putText(frame, key, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)


        # Display the resulting frame
        cv2.imshow('frame', frame)

        # the 'q' button is set as the quitting button you may use any desired button of your choice
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # After the loop release the cap object
    vid.release()

    # Destroy all the windows
    cv2.destroyAllWindows()


def detect_objects(image_input):
    # image_input = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = Image.fromarray(image_input)

    # you can specify the revision tag if you don't want the timm dependency
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm")

    inputs = processor(images=image, return_tensors="pt")
    outputs = model(**inputs)

    # convert outputs (bounding boxes and class logits) to COCO API
    # let's only keep detections with score > 0.9
    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.93)[0]

    output = {}
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        object_label = str(model.config.id2label[label.item()])
        box = [int(i) for i in box.tolist()]
        print(
            f"Detected {object_label} with confidence "
            f"{round(score.item(), 3)} at location {box}"
        )

        if object_label in ["car", "bus", "truck", "motorcycle", "bicycle"]:
            # Check if the output has the key
            if str(object_label) not in output:
                output[str(object_label)] = []

            output[str(object_label)].append({"score": round(score.item(), 3), "box": box})

    return output

if __name__ == '__main__':
    capture_image()
    # detect_objects("https://www.largus.fr/images/images/embouteillage_3.jpg")
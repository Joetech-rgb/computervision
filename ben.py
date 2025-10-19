import cv2
import numpy as np
import cvzone
from ultralytics import YOLO

cap = cv2.VideoCapture('joetech.mp4')
model = YOLO('yolov8n-pose.pt')  # use pose model if you want keypoints

while True:
    ret, frame = cap.read()
    if not ret:
        cap = cv2.VideoCapture('joetech.mp4')  # restart the video
        continue

    frame = cv2.resize(frame, (540, 460))
    height, width = frame.shape[:2]
    blank_image = np.zeros((height, width, 3), np.uint8)

    # run inference
    results = model(frame)  # returns a list of Results

    # take the first result
    result = results[0]

    # draw YOLO's default pose on frame
    frame = result.plot()

    # get keypoints safely
    if result.keypoints is not None:
        keypoints = result.keypoints.data.cpu().numpy()
        for person in keypoints:  # loop over detected people
            for x, y, conf in person:  # each keypoint
                if conf > 0.5:
                    cv2.circle(blank_image, (int(x), int(y)),radius= 5, color=(0, 255, 0), thickness=-1)
                    cv2.putText(blank_image, f'{int(x)},{int(y)}', (int(x), int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)


    connections=[
        (0, 1), (1, 2), (2, 3), (3, 4),      # Right arm
        (0, 5), (5, 6), (6, 7), (7, 8),      # Left arm
        (0, 9), (9, 10), (10, 11),           # Right leg
        (0, 12), (12, 13), (13, 14)          # Left leg
    ]

    for part_a, part_b in connections:
        for person in keypoints:
            x1, y1, conf1 = person[part_a]
            x2, y2, conf2 = person[part_b]
            if conf1 > 0.5 and conf2 > 0.5:
                cv2.line(blank_image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 2)
    output= cvzone.stackImages([frame, blank_image], 2, 1)
    cv2.imshow("Output", output)

    #cv2.imshow("Video", frame)
    #cv2.imshow("Blank", blank_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

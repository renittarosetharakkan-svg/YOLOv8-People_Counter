import cv2
from ultralytics import YOLO
import cvzone
import math
import os
from sort import *
import numpy as np

# 1. SETUP VIDEO PATH
video_path = r"  "# add your video path here
cap = cv2.VideoCapture(video_path)

# 2. LOAD STANDARD MODEL
model = YOLO("yolov8n.pt")# you van use any version of YOLO nano,small,large,medium

# 3. CLASS NAMES
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

#before you run the code you will have to mask some area in the video so that it makes the detection
# easier only in the required area. This can be done easily using canva.Just drag and drop your video
# and there use a rectangle element to cover the areas not needed.
mask = cv2.imread("mask 2.jpg")

# Tracking
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

# Escalator Line: is based on the area of the video based on that where exactly the lines have to be
# placed.Here these are the coordiates of both the lines
limitsUp= [150,400,450,400]
limitsDown = [550,400,850,400]

countUp =[]
countDown =[]
id_to_class = {}
#  4. MAIN LOOP
while True:
    success, img = cap.read()


    if not success:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    img=cv2.resize(img,(1280,720))
# 2. Force the mask to be the EXACT same width and height as the video frame
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

# 3. NOW we can safely overlap them without crashing!
    imgRegion = cv2.bitwise_and(img, mask)

# 4. Feed the masked region to the AI (not the original img!)
    results = model(imgRegion, stream=True)

    detections=np.empty((0, 5))
    current_frame_classes = []



    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            valid_target =["person"]

            if currentClass in valid_target and conf >0.15:
                cvzone.putTextRect(img, f'RAW:{currentClass} {conf}',
                                   (max(0, x1), max(35, y1)), scale=0.6, thickness=1, offset=3)
                current_frame_classes.append([x1,y1,currentClass])
                currentArray = np.array([x1, y1, x2, y2,conf])
                detections=np.vstack((detections, currentArray))

    resultsTracker = tracker.update(detections)

    # Draw the red and blue lines
    cv2.line(img, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 0, 255), 5)
    cv2.line(img, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (255, 0, 0), 5)

    for result in resultsTracker:
        x1, y1, x2, y2, Id = result
        x1, y1, x2, y2, Id = int(x1), int(y1), int(x2), int(y2), int(Id)
        w, h = x2 - x1, y2 - y1

        # Draw box and center dot
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 0))
        cvzone.putTextRect(img, f'Person {Id}', (max(0, x1), max(35, y1)), scale=1.5, thickness=2, offset=5)

        cx, cy = x1 + w // 2, y1 + h // 2
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        #  CHECK LEFT ESCALATOR (UP)
        if cx < 600 and limitsUp[1] - 35 < cy < limitsUp[1] + 35:
            if countUp.count(Id) == 0:
                countUp.append(Id)
                # Blinks green!
                cv2.line(img, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 255, 0), 5)

        # CHECK RIGHT ESCALATOR (DOWN)
        if cx > 600 and limitsDown[1] - 35 < cy < limitsDown[1] + 35:
            if countDown.count(Id) == 0:
                countDown.append(Id)
                # Blinks green!
                cv2.line(img, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (0, 255, 0), 5)

    # SCOREBOARDS MUST BE OUTSIDE THE TRACKER LOOP
    # Notice how these two lines are pushed all the way to the left to align with the 'for' loop!
    cvzone.putTextRect(img, f' Up: {len(countUp)} ', (50, 50), scale=2, thickness=2, colorR=(255, 0, 0))
    cvzone.putTextRect(img, f' Down: {len(countDown)} ', (50, 100), scale=2, thickness=2, colorR=(0, 165, 255))


    cv2.imshow("Image", img)
    cv2.imshow("ImageRegion", imgRegion)

    #  KEYBOARD CONTROLS
    key = cv2.waitKey(1) & 0xFF

    # Quit (q)
    if key == ord('q'):
        break

    # Pause (p)
    elif key == ord('p'):
        print("Paused. Press 'p' to resume.")
        while True:
            resume_key = cv2.waitKey(0) & 0xFF

            if resume_key == ord('p'):
                print("Resumed.")
                break
                # Still allow quitting while paused
            elif resume_key == ord('q'):
                exit()

    elif key == ord('f'):
        current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame +30)
        print('skipped forward 1 second')




    elif key == ord('b'):
        current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
        cap.set(cv2.CAP_PROP_POS_FRAMES,max(0, current_frame -30))
        print('skipped backward 1 second')


cap.release()
cv2.destroyAllWindows()
# YOLOv8-People_Counter
A computer vision script that counts people walking up and down an escalator using YOLOv8
# YOLOv8 Bidirectional People Counter 🚶‍♂️🚶‍♀️

A computer vision Python project that uses YOLOv8 and the SORT tracking algorithm to detect and count people moving in two different directions (e.g., up and down escalators).

## 📌 Features
* **YOLOv8 Nano:** Uses the lightweight `yolov8n.pt` model for fast, real-time processing.
* **SORT Tracking:** Assigns a unique ID to each detected person to prevent double-counting.
* **Bidirectional Counting:** Uses custom mathematical hitboxes to separately count people moving on the left and right sides of the screen.
* **Dynamic UI:** Real-time on-screen scoreboards and interactive crossing lines built with OpenCV and cvzone.

## 🛠️ Requirements
Make sure you have the following libraries installed:
* `ultralytics`
* `opencv-python`
* `cvzone`
* `numpy`
* `filterpy` (Required for the SORT tracker)

## 🚀 How to Run
1. Clone this repository or download the files.
2. Ensure you have the `sort.py` file in the same directory.
3. Update the `video_path` variable in the code to point to your test video.
4. Run the script! 

> **Note:** The line-crossing coordinates (`limitsUp` and `limitsDown`) are currently calibrated for my specific video. You may need to adjust the `[x1, y1, x2, y2]` coordinates to fit the escalators or walkways in your own video.

## 🙏 Acknowledgments
Base tracking architecture inspired by Murtaza's Workshop / cvzone, with custom modifications for bidirectional counting and UI enhancements.

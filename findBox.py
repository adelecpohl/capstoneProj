import cv2
import sys


def draw_timestamp_box(video_path, frame_number):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        sys.exit("Could not read that frame")

    print(f"Frame size: {frame.shape[1]} x {frame.shape[0]}")

    # Drag a rectangle around the timestamp, then press ENTER or SPACE.
    # Press C to cancel and redraw.
    box = cv2.selectROI("Select the timestamp, then press ENTER", frame, showCrosshair=False)
    cv2.destroyAllWindows()

    print(f"TIMESTAMP_BOX = {tuple(int(v) for v in box)}")

    # Save the crop so you can check it
    x, y, w, h = box
    cv2.imwrite("box_check.png", frame[y:y + h, x:x + w])
    return box

if __name__ == "__main__":
    video_path = sys.argv[1]
    frame_number = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    draw_timestamp_box(video_path, frame_number)
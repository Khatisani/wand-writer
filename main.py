import time
import cv2
import numpy as np

# Configuration
CAM_INDEX = 0
SMOOTHING_ALPHA = 0.35
STROKE_COLOR_BGR = (255, 225, 90)
STROKE_THICKNESS = 6
MIN_CONTOUR_AREA = 3500  


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAM_INDEX}.")

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=300,
        varThreshold=36,
        detectShadows=False,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    canvas = None
    prev_point = None
    smooth_x = None
    smooth_y = None
    show_mask = False
    save_counter = 1
    warmup_frames = 30

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            # Mirror horizontally so left/right movement feels natural
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            if canvas is None:
                canvas = np.zeros_like(frame)

            blurred = cv2.GaussianBlur(frame, (11, 11), 0)
            fg_mask = bg_subtractor.apply(blurred)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

            drawing = False
            if warmup_frames > 0:
                warmup_frames -= 1
                prev_point = None
                smooth_x = None
                smooth_y = None
            else:
                contours, _ = cv2.findContours(
                    fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                hand_contours = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]

                if hand_contours:
                    largest = max(hand_contours, key=cv2.contourArea)
                    # Highest point on the contour (smallest y = top of frame)
                    topmost = tuple(largest[largest[:, :, 1].argmin()][0])
                    raw_x, raw_y = float(topmost[0]), float(topmost[1])

                    if smooth_x is None or smooth_y is None:
                        smooth_x, smooth_y = raw_x, raw_y
                    else:
                        smooth_x = SMOOTHING_ALPHA * raw_x + (1.0 - SMOOTHING_ALPHA) * smooth_x
                        smooth_y = SMOOTHING_ALPHA * raw_y + (1.0 - SMOOTHING_ALPHA) * smooth_y

                    curr_point = (int(smooth_x), int(smooth_y))
                    drawing = True

                    if prev_point is not None:
                        cv2.line(canvas, prev_point, curr_point, STROKE_COLOR_BGR, STROKE_THICKNESS)
                    prev_point = curr_point

                    # Subtle marker at tracked tip
                    cv2.circle(frame, curr_point, 8, (255, 255, 255), 2)
                else:
                    prev_point = None
                    smooth_x = None
                    smooth_y = None

            # Layer soft glow plus crisp stroke onto live feed
            glow = cv2.GaussianBlur(canvas, (25, 25), 0)
            output = cv2.addWeighted(frame, 1.0, glow, 0.85, 0)
            output = cv2.addWeighted(output, 1.0, canvas, 1.0, 0)

            if warmup_frames > 0:
                status = "CALIBRATING BACKGROUND... Hold still"
            elif drawing:
                status = "MODE: DRAWING (Top contour point)"
            else:
                status = "MODE: IDLE (Raise hand/finger in frame)"

            cv2.putText(
                output,
                status,
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                "Keys: [c] Clear  [s] Save  [m] Mask  [r] Reset BG  [q] Quit",
                (16, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("Wand Writer (OpenCV Fallback)", output)
            if show_mask:
                cv2.imshow("Foreground Mask", fg_mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                canvas = np.zeros_like(frame)
                prev_point = None
            elif key == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow("Foreground Mask")
            elif key == ord("r"):
                bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                    history=300,
                    varThreshold=36,
                    detectShadows=False,
                )
                warmup_frames = 30
                prev_point = None
            elif key == ord("s"):
                filename = f"wand_drawing_{save_counter}_{int(time.time())}.png"
                cv2.imwrite(filename, output)
                print(f"Saved {filename}")
                save_counter += 1
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
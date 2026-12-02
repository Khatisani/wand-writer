import time
import cv2
import numpy as np

# Configuration
CAM_INDEX = 0
SMOOTHING_ALPHA = 0.35
STROKE_COLOR_BGR = (255, 225, 90)
STROKE_THICKNESS = 6
MIN_AREA = 800
MAX_STEP_PX = 140


LOWER_HSV = np.array([35, 90, 90], dtype=np.uint8)
UPPER_HSV = np.array([85, 255, 255], dtype=np.uint8)


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAM_INDEX}.")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    lower_hsv = LOWER_HSV.copy()
    upper_hsv = UPPER_HSV.copy()

    canvas = None
    prev_point = None
    smooth_x = None
    smooth_y = None
    show_mask = False
    save_counter = 1

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            if canvas is None:
                canvas = np.zeros_like(frame)

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.dilate(mask, kernel, iterations=2)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            valid = [c for c in contours if cv2.contourArea(c) > MIN_AREA]

            drawing = False
            if valid:
                largest = max(valid, key=cv2.contourArea)
                topmost = tuple(largest[largest[:, :, 1].argmin()][0])
                raw_x, raw_y = float(topmost[0]), float(topmost[1])

                if smooth_x is None or smooth_y is None:
                    smooth_x, smooth_y = raw_x, raw_y
                else:
                    smooth_x = SMOOTHING_ALPHA * raw_x + (1.0 - SMOOTHING_ALPHA) * smooth_x
                    smooth_y = SMOOTHING_ALPHA * raw_y + (1.0 - SMOOTHING_ALPHA) * smooth_y

                curr_point = (int(smooth_x), int(smooth_y))

                if prev_point is not None:
                    dist = np.hypot(curr_point[0] - prev_point[0], curr_point[1] - prev_point[1])
                    if dist <= MAX_STEP_PX:
                        cv2.line(canvas, prev_point, curr_point, STROKE_COLOR_BGR, STROKE_THICKNESS)
                        drawing = True
                    else:
                        prev_point = None
                if prev_point is None:
                    prev_point = curr_point

                cv2.circle(frame, curr_point, 8, (255, 255, 255), 2)
            else:
                prev_point = None
                smooth_x = None
                smooth_y = None

            # Small calibration box in center for pressing 't' to sample a color
            box_size = 28
            cx, cy = w // 2, h // 2
            x1, y1 = cx - box_size, cy - box_size
            x2, y2 = cx + box_size, cy + box_size
            cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 1)

            glow = cv2.GaussianBlur(canvas, (25, 25), 0)
            output = cv2.addWeighted(frame, 1.0, glow, 0.85, 0)
            output = cv2.addWeighted(output, 1.0, canvas, 1.0, 0)

            status = "MODE: DRAWING (Color tracked)" if drawing else "MODE: IDLE (Hold colored object in view)"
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
                "Keys: [t] Sample Center Box  [c] Clear  [m] Mask  [s] Save  [q] Quit",
                (16, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("Wand Writer (Color Tracker)", output)
            if show_mask:
                cv2.imshow("Color Mask", mask)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("t"):
                patch = hsv[y1:y2, x1:x2]
                med_h, med_s, med_v = np.median(patch.reshape(-1, 3), axis=0)
                h_low = max(0, int(med_h) - 12)
                h_high = min(179, int(med_h) + 12)
                s_low = max(50, int(med_s) - 60)
                v_low = max(50, int(med_v) - 60)
                lower_hsv = np.array([h_low, s_low, v_low], dtype=np.uint8)
                upper_hsv = np.array([h_high, 255, 255], dtype=np.uint8)
                print(f"Sampled HSV: lower={lower_hsv.tolist()}, upper={upper_hsv.tolist()}")
            elif key == ord("c"):
                canvas = np.zeros_like(frame)
                prev_point = None
            elif key == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow("Color Mask")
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
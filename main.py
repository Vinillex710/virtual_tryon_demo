import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "pose_landmarker_lite.task"

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False,
    num_poses=1
)
detector = vision.PoseLandmarker.create_from_options(options)

shirt = cv2.imread("shirts/tshirt.png", cv2.IMREAD_UNCHANGED)
shirt = cv2.flip(shirt, 0)

cap = cv2.VideoCapture(0)


class EMAFilter:
    """Exponential moving average filter for smoothing landmark coordinates."""
    def __init__(self, alpha=0.4):
        self.alpha = alpha   # lower = smoother but more lag, higher = snappier but more jitter
        self.value = None

    def update(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value


# One filter per coordinate (x, y) per landmark
filters = {
    "ls": (EMAFilter(), EMAFilter()),   # left shoulder
    "rs": (EMAFilter(), EMAFilter()),   # right shoulder
    "lh": (EMAFilter(), EMAFilter()),   # left hip
    "rh": (EMAFilter(), EMAFilter()),   # right hip
}


def overlay_image(background, overlay, x, y):
    bg_h, bg_w = background.shape[:2]
    ov_h, ov_w = overlay.shape[:2]

    x1_bg = max(x, 0)
    y1_bg = max(y, 0)
    x2_bg = min(x + ov_w, bg_w)
    y2_bg = min(y + ov_h, bg_h)

    if x2_bg <= x1_bg or y2_bg <= y1_bg:
        return background

    x1_ov = x1_bg - x
    y1_ov = y1_bg - y
    x2_ov = x1_ov + (x2_bg - x1_bg)
    y2_ov = y1_ov + (y2_bg - y1_bg)

    overlay_crop = overlay[y1_ov:y2_ov, x1_ov:x2_ov]
    alpha   = overlay_crop[:, :, 3:4] / 255.0
    bg_crop = background[y1_bg:y2_bg, x1_bg:x2_bg].astype(np.float32)
    ov_rgb  = overlay_crop[:, :, :3].astype(np.float32)

    background[y1_bg:y2_bg, x1_bg:x2_bg] = (alpha * ov_rgb + (1.0 - alpha) * bg_crop).astype(np.uint8)
    return background


def rotate_shirt(image, angle):
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2

    M        = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])

    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    M[0, 2] += new_w / 2 - cx
    M[1, 2] += new_h / 2 - cy

    return cv2.warpAffine(image, M, (new_w, new_h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0, 0))


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result   = detector.detect(mp_image)

    if result.pose_landmarks:
        lm = result.pose_landmarks[0]

        # Raw landmark coordinates
        x1_raw, y1_raw = lm[11].x * w, lm[11].y * h
        x2_raw, y2_raw = lm[12].x * w, lm[12].y * h
        hx1_raw, hy1_raw = lm[23].x * w, lm[23].y * h
        hx2_raw, hy2_raw = lm[24].x * w, lm[24].y * h

        # Apply EMA smoothing — jitter removed here
        x1,  y1  = filters["ls"][0].update(x1_raw),  filters["ls"][1].update(y1_raw)
        x2,  y2  = filters["rs"][0].update(x2_raw),  filters["rs"][1].update(y2_raw)
        hx1, hy1 = filters["lh"][0].update(hx1_raw), filters["lh"][1].update(hy1_raw)
        hx2, hy2 = filters["rh"][0].update(hx2_raw), filters["rh"][1].update(hy2_raw)

        # Cast to int after smoothing
        x1,  y1  = int(x1),  int(y1)
        x2,  y2  = int(x2),  int(y2)
        hx1, hy1 = int(hx1), int(hy1)
        hx2, hy2 = int(hx2), int(hy2)

        angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))

        shoulder_dist = int(np.linalg.norm([x2 - x1, y2 - y1]))
        shirt_w = int(shoulder_dist * 2.2)
        shirt_h = int(shirt_w * shirt.shape[0] / shirt.shape[1])

        if shirt_w > 10 and shirt_h > 10:
            resized_shirt = cv2.resize(shirt, (shirt_w, shirt_h))
            rotated_shirt = rotate_shirt(resized_shirt, angle)

            shoulder_cx = (x1 + x2) // 2
            shoulder_cy = (y1 + y2) // 2
            hip_cx      = (hx1 + hx2) // 2
            hip_cy      = (hy1 + hy2) // 2

            torso_cx = (shoulder_cx + hip_cx) // 2
            torso_cy = (shoulder_cy + hip_cy) // 2

            x = torso_cx - rotated_shirt.shape[1] // 2
            y = torso_cy - int(rotated_shirt.shape[0] * 0.55)

            frame = overlay_image(frame, rotated_shirt, x, y)

    cv2.imshow("Virtual Try-On", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
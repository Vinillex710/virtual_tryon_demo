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

cap = cv2.VideoCapture(0)
prev_tick = cv2.getTickCount()


class EMAFilter:
    """Exponential moving average filter for smoothing landmark coordinates."""
    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.value = None

    def update(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value


filters = {
    "ls":  (EMAFilter(), EMAFilter()),   # left shoulder
    "rs":  (EMAFilter(), EMAFilter()),   # right shoulder
    "lh":  (EMAFilter(), EMAFilter()),   # left hip
    "rh":  (EMAFilter(), EMAFilter()),   # right hip
}


def get_shirt_source_points(sh, sw):
    """
    Define semantic control points on the flat shirt (in shirt-image coords).
    """
    pts = np.float32([
        [sw * 0.38, sh * 0.02],   # 0  neck-left
        [sw * 0.62, sh * 0.02],   # 1  neck-right
        [sw * 0.04, sh * 0.12],   # 2  left-shoulder outer
        [sw * 0.96, sh * 0.12],   # 3  right-shoulder outer
        [sw * 0.10, sh * 0.38],   # 4  left-armpit
        [sw * 0.90, sh * 0.38],   # 5  right-armpit
        [sw * 0.15, sh * 0.75],   # 6  left-hip
        [sw * 0.85, sh * 0.75],   # 7  right-hip
        [sw * 0.20, sh * 0.98],   # 8  bottom-left
        [sw * 0.80, sh * 0.98],   # 9  bottom-right
        [sw * 0.50, sh * 0.02],   # 10 top-centre
        [sw * 0.50, sh * 0.38],   # 11 mid-centre
        [sw * 0.50, sh * 0.98],   # 12 bottom-centre
    ])
    return pts


def build_dest_points(ls, rs, lh, rh, torso_h):
    """
    Map shirt control points to body positions in frame coordinates.
    Shoulders are pushed outward (EXPAND) and the whole shirt lifted (LIFT).
    """
    lsx, lsy = ls
    rsx, rsy = rs
    lhx, lhy = lh
    rhx, rhy = rh

    shoulder_cx = (lsx + rsx) / 2.0
    shoulder_cy = (lsy + rsy) / 2.0
    hip_cx      = (lhx + rhx) / 2.0
    hip_cy      = (lhy + rhy) / 2.0

    # --- Vertical lift: move entire shirt up ---
    LIFT = torso_h * 0.25

    # --- Width: push each shoulder outward by EXPAND fraction of half-span ---
    half_sdx = (rsx - lsx) / 2.0
    half_sdy = (rsy - lsy) / 2.0
    EXPAND = 1.2

    lsx_e = lsx - half_sdx * EXPAND
    lsy_e = lsy - half_sdy * EXPAND
    rsx_e = rsx + half_sdx * EXPAND
    rsy_e = rsy + half_sdy * EXPAND

    sdx = rsx_e - lsx_e
    sdy = rsy_e - lsy_e

    # Neck
    neck_x = shoulder_cx
    neck_y = shoulder_cy - torso_h * 0.12 - LIFT

    # Armpit: along expanded shoulder → hip line
    arm_t = 0.30
    l_arm_x = lsx_e + (lhx - lsx_e) * arm_t
    l_arm_y = lsy_e + (lhy - lsy_e) * arm_t - LIFT * 0.4
    r_arm_x = rsx_e + (rhx - rsx_e) * arm_t
    r_arm_y = rsy_e + (rhy - rsy_e) * arm_t - LIFT * 0.4

    # Hip: expand to match shoulder width (EXPAND * 0.9 so slightly narrower)
    HIP_EXP = EXPAND * 0.9
    lhx_e = lhx - half_sdx * HIP_EXP
    lhy_e = lhy - half_sdy * HIP_EXP
    rhx_e = rhx + half_sdx * HIP_EXP
    rhy_e = rhy + half_sdy * HIP_EXP

    # Bottom hem: push further outward from hip edge (not relative to expanded shoulder)
    # Extend each hip point outward by half_sdx * OUTWARD_FRAC, and downward
    OUTWARD_FRAC = 0.20
    bot_drop = torso_h * 0.18   # how far below hip the hem drops
    l_bot_x = lhx_e - half_sdx * OUTWARD_FRAC
    l_bot_y = lhy_e + bot_drop
    r_bot_x = rhx_e + half_sdx * OUTWARD_FRAC
    r_bot_y = rhy_e + bot_drop

    hip_cx_e = (lhx_e + rhx_e) / 2.0
    hip_cy_e = (lhy_e + rhy_e) / 2.0

    mid_top_x = shoulder_cx
    mid_top_y = shoulder_cy - LIFT
    mid_mid_x = (shoulder_cx + hip_cx_e) / 2
    mid_mid_y = (shoulder_cy + hip_cy_e) / 2
    mid_bot_x = hip_cx_e
    mid_bot_y = hip_cy_e + bot_drop

    dst = np.float32([
        [neck_x - sdx * 0.12, neck_y - sdy * 0.12],   # 0  neck-left
        [neck_x + sdx * 0.12, neck_y + sdy * 0.12],   # 1  neck-right
        [lsx_e,               lsy_e - LIFT        ],   # 2  left-shoulder
        [rsx_e,               rsy_e - LIFT        ],   # 3  right-shoulder
        [l_arm_x,             l_arm_y             ],   # 4  left-armpit
        [r_arm_x,             r_arm_y             ],   # 5  right-armpit
        [lhx_e,               lhy_e               ],   # 6  left-hip
        [rhx_e,               rhy_e               ],   # 7  right-hip
        [l_bot_x,             l_bot_y             ],   # 8  bottom-left
        [r_bot_x,             r_bot_y             ],   # 9  bottom-right
        [mid_top_x,           mid_top_y           ],   # 10 top-centre
        [mid_mid_x,           mid_mid_y           ],   # 11 mid-centre
        [mid_bot_x,           mid_bot_y           ],   # 12 bottom-centre
    ])
    return dst


def warp_shirt_to_body(frame, shirt_img, src_pts, dst_pts):
    """
    Piecewise-affine warp via Delaunay triangulation on source points.
    """
    fh, fw = frame.shape[:2]
    sh, sw = shirt_img.shape[:2]

    PAD = 2
    rect = (-PAD, -PAD, sw + PAD * 2, sh + PAD * 2)
    subdiv = cv2.Subdiv2D(rect)
    for p in src_pts:
        px = float(np.clip(p[0], -PAD + 1, sw + PAD - 1))
        py = float(np.clip(p[1], -PAD + 1, sh + PAD - 1))
        subdiv.insert((px, py))

    triangles = subdiv.getTriangleList()
    frame_out = frame.copy()

    for tri in triangles:
        pts_src = np.float32([[tri[0], tri[1]],
                               [tri[2], tri[3]],
                               [tri[4], tri[5]]])

        # Map each triangle vertex to nearest control point index
        idx = [int(np.argmin(np.linalg.norm(src_pts - sp, axis=1))) for sp in pts_src]

        if len(set(idx)) < 3:
            continue

        pts_dst = dst_pts[idx]

        xd, yd, wd, hd = cv2.boundingRect(pts_dst)
        xs, ys, ws, hs = cv2.boundingRect(pts_src)

        if xd + wd <= 0 or yd + hd <= 0 or xd >= fw or yd >= fh:
            continue
        if ws <= 0 or hs <= 0 or wd <= 0 or hd <= 0:
            continue

        # Clamp source crop to shirt bounds
        xs_c = max(xs, 0);  ys_c = max(ys, 0)
        xe_c = min(xs + ws, sw);  ye_c = min(ys + hs, sh)
        if xe_c <= xs_c or ye_c <= ys_c:
            continue
        src_crop = shirt_img[ys_c:ye_c, xs_c:xe_c]
        if src_crop.size == 0:
            continue

        pts_src_local = pts_src - [xs, ys]
        pts_dst_local = pts_dst - [xd, yd]

        M = cv2.getAffineTransform(pts_src_local.astype(np.float32),
                                   pts_dst_local.astype(np.float32))

        # Re-crop src to clamped region
        src_full = np.zeros((hs, ws, shirt_img.shape[2]), dtype=shirt_img.dtype)
        ox = xs_c - xs;  oy = ys_c - ys
        src_full[oy:oy+(ye_c-ys_c), ox:ox+(xe_c-xs_c)] = src_crop

        warped = cv2.warpAffine(src_full, M, (wd, hd),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0, 0))

        mask_pts = pts_dst_local.astype(np.int32)
        tri_mask = np.zeros((hd, wd), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, mask_pts, 255)

        x1f = max(xd, 0);  y1f = max(yd, 0)
        x2f = min(xd + wd, fw);  y2f = min(yd + hd, fh)
        if x2f <= x1f or y2f <= y1f:
            continue

        ox2, oy2 = x1f - xd, y1f - yd
        wc, hc = x2f - x1f, y2f - y1f

        warped_crop = warped[oy2:oy2+hc, ox2:ox2+wc]
        mask_crop   = tri_mask[oy2:oy2+hc, ox2:ox2+wc]

        if warped_crop.shape[2] == 4:
            alpha_shirt = (warped_crop[:, :, 3] / 255.0) * (mask_crop / 255.0)
        else:
            alpha_shirt = mask_crop / 255.0

        alpha_3 = alpha_shirt[:, :, np.newaxis]
        bg = frame_out[y1f:y2f, x1f:x2f].astype(np.float32)
        fg = warped_crop[:, :, :3].astype(np.float32)
        frame_out[y1f:y2f, x1f:x2f] = (alpha_3 * fg + (1.0 - alpha_3) * bg).astype(np.uint8)

    return frame_out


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

        ls_raw = lm[11].x * w, lm[11].y * h
        rs_raw = lm[12].x * w, lm[12].y * h
        lh_raw = lm[23].x * w, lm[23].y * h
        rh_raw = lm[24].x * w, lm[24].y * h

        lsx = filters["ls"][0].update(ls_raw[0])
        lsy = filters["ls"][1].update(ls_raw[1])
        rsx = filters["rs"][0].update(rs_raw[0])
        rsy = filters["rs"][1].update(rs_raw[1])
        lhx = filters["lh"][0].update(lh_raw[0])
        lhy = filters["lh"][1].update(lh_raw[1])
        rhx = filters["rh"][0].update(rh_raw[0])
        rhy = filters["rh"][1].update(rh_raw[1])

        ls = (lsx, lsy); rs = (rsx, rsy)
        lh = (lhx, lhy); rh = (rhx, rhy)

        shoulder_dist = np.linalg.norm([rsx - lsx, rsy - lsy])
        torso_h = abs(((lhy + rhy) / 2) - ((lsy + rsy) / 2))

        if shoulder_dist < 10 or torso_h < 10:
            cv2.imshow("Virtual Try-On", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Shirt image size: width driven by expanded shoulder span
        shirt_w = int(shoulder_dist * 1.35 * (1 + 0.35))  # matches EXPAND=0.35
        shirt_h = int(shirt_w * shirt.shape[0] / shirt.shape[1])

        if shirt_w > 10 and shirt_h > 10:
            resized_shirt = cv2.resize(shirt, (shirt_w, shirt_h))
            sh_px, sw_px = resized_shirt.shape[:2]

            src_pts = get_shirt_source_points(sh_px, sw_px)
            dst_pts = build_dest_points(ls, rs, lh, rh, torso_h)

            frame = warp_shirt_to_body(frame, resized_shirt, src_pts, dst_pts)

    

    # --- Inside the while loop, right before cv2.imshow ---
    cur_tick = cv2.getTickCount()
    fps = cv2.getTickFrequency() / (cur_tick - prev_tick)
    prev_tick = cur_tick
    cv2.putText(frame, f"{fps:.1f}", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
    
    cv2.imshow("Virtual Try-On", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
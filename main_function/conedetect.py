import airsim
import cv2
import numpy as np

# =========================================================
# CAMERA PARAMETERS
# =========================================================

IMG_W = 1280
IMG_H = 720
Y_CUTOFF = int(IMG_H * 0.45)
HFOV = 90.0

FOCAL = IMG_W / (2 * np.tan(np.radians(HFOV / 2)))

CONE_HEIGHT = 0.35

# =========================================================
# HSV COLOR RANGES
# =========================================================

COLOR_RANGES = {

    "blue": [
        np.array([80, 40, 20]),
        np.array([150, 255, 255])
    ],

    "yellow": [
        np.array([5, 20, 80]),
        np.array([50, 180, 255])
    ]
}

# =========================================================
# FILTER PARAMETERS
# =========================================================

MIN_AREA = 20
MIN_ASPECT = 0.6
MAX_ASPECT = 10.0
MAX_AREA = 2000

# =========================================================
# MORPHOLOGY KERNELS
# =========================================================

OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

# =========================================================
# IMAGE ENHANCEMENT
# =========================================================

def enhance(frame):

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    sharpen = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)

    frame = cv2.filter2D(frame, -1, sharpen)

    return frame

# =========================================================
# DIAGNOSTIC — call this once to see what HSV values
# your cones actually have in the sim
# =========================================================

def diagnose_frame(image):
    """
    Saves the raw frame, HSV frame, and per-colour masks to disk
    so you can see exactly what the detector is working with.
    Also prints the HSV value at the image centre and at a 3x3
    grid of sample points so you can read off the cone colour.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    cv2.imwrite("debug_raw.png", image)
    cv2.imwrite("debug_hsv.png", hsv)

    # sample HSV at a grid of points
    h, w = image.shape[:2]
    print("\n[DIAG] HSV samples across frame:")
    for row_frac in [0.3, 0.5, 0.7]:
        for col_frac in [0.25, 0.5, 0.75]:
            py, px = int(h * row_frac), int(w * col_frac)
            print(f"  ({px},{py}) → HSV {hsv[py, px]}")

    for color, (lower, upper) in COLOR_RANGES.items():
        mask = cv2.inRange(hsv, lower, upper)
        nz = cv2.countNonZero(mask)
        print(f"[DIAG] {color} mask nonzero pixels: {nz}")
        cv2.imwrite(f"debug_mask_{color}.png", mask)

        # print contour info before any filtering
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"[DIAG] {color} raw contours found: {len(contours)}")
        for i, cnt in enumerate(contours[:5]):   # print first 5
            area = cv2.contourArea(cnt)
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect = ch / float(cw) if cw > 0 else 0
            print(f"  contour {i}: area={area:.0f}  bbox=({x},{y},{cw},{ch})  aspect={aspect:.2f}")

# =========================================================
# MAIN DETECTOR
# =========================================================

def detect_cones_frame(image):

    image = enhance(image)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    left_cones = []
    right_cones = []

    for color, (lower, upper) in COLOR_RANGES.items():

        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.inRange(hsv, lower, upper)

        # remove sky
        mask[:int(IMG_H * 0.25), :] = 0

        # remove car hood
        mask[int(IMG_H * 0.72):, :] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_KERNEL)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area < MIN_AREA or area > MAX_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            aspect = h / float(w)

            if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
                continue

            cx = x + w / 2
            cy = y + h / 2

            depth = (CONE_HEIGHT * FOCAL) / h

            if depth < 0.5 or depth > 30:
                continue

            angle = np.arctan((cx - IMG_W / 2) / FOCAL)
            lateral = depth * np.tan(angle)

            obs = (depth, lateral)

            if color == "blue":
                left_cones.append(obs)
            else:
                right_cones.append(obs)

            box_color = (255, 0, 0) if color == "blue" else (0, 255, 255)

            cv2.rectangle(image, (x, y), (x + w, y + h), box_color, 2)
            cv2.circle(image, (int(cx), int(cy)), 4, (0, 0, 255), -1)
            cv2.putText(image, f"{depth:.1f}m", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

    cv2.imshow("Cone Detection", image)
    cv2.waitKey(1)

    return left_cones, right_cones

# =========================================================
# AIRSIM INTERFACE
# =========================================================

# set to True for one frame of diagnostics, then flip to False
RUN_DIAGNOSTICS = True

def get_cone_observations(client):


    global RUN_DIAGNOSTICS

    try:
        requests = [airsim.ImageRequest("cam1", airsim.ImageType.Scene, False, False)]

        responses_raw = client.client.call(
            'simGetImages',
            [r.to_msgpack() for r in requests],
            ""
        )

        responses = [airsim.ImageResponse.from_msgpack(r) for r in responses_raw]

    except Exception as e:
        print(f"[VISION ERROR RPC] {e}")
        return [], []

    if not responses or responses[0].width == 0:
        print("[VISION] Empty response")
        return [], []

    response = responses[0]
    global IMG_W, IMG_H, FOCAL, Y_CUTOFF

    IMG_W = response.width
    IMG_H = response.height

    FOCAL = IMG_W / (2 * np.tan(np.radians(HFOV / 2)))

    Y_CUTOFF = int(IMG_H * 0.45)
    print(response.width, response.height)

    img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)

    img = img1d.reshape(response.height, response.width, 3)

    if RUN_DIAGNOSTICS:
        diagnose_frame(img.copy())
        RUN_DIAGNOSTICS = False  # only runs once

    left_cones, right_cones = detect_cones_frame(img)

    return left_cones, right_cones
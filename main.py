
import cv2
import numpy as np
import onnxruntime as ort
import requests
import time

from pathlib import Path
from datetime import datetime

# ==============================
# KONFIGURASI
# ==============================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.onnx"

API_URL = "http://127.0.0.1:8000/api/detections"

CAMERA_ID = 2
CAMERA_SOURCE = 0

IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
SEND_INTERVAL = 2

# Urutan kelas sesuai data.yaml training
CLASS_NAMES = [
    "eyeglasses",
    "glove",
    "helmet",
    "person",
    "vest"
]

REQUIRED_PPE = [
    "helmet",
    "vest",
    "glove",
    "eyeglasses"
]


# ==============================
# LOAD MODEL ONNX
# ==============================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("Model ONNX berhasil dimuat!")
print("Kelas:", CLASS_NAMES)


# ==============================
# PREPROCESSING / LETTERBOX
# ==============================

def preprocess(frame):

    h, w = frame.shape[:2]

    scale = min(IMG_SIZE / w, IMG_SIZE / h)

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(frame, (new_w, new_h))

    pad_w = IMG_SIZE - new_w
    pad_h = IMG_SIZE - new_h

    left = pad_w // 2
    right = pad_w - left

    top = pad_h // 2
    bottom = pad_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)

    return tensor, scale, left, top


# ==============================
# NON-MAXIMUM SUPPRESSION
# ==============================

def nms(boxes, scores):

    if len(boxes) == 0:
        return []

    boxes = np.asarray(boxes)
    scores = np.asarray(scores)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    )

    order = scores.argsort()[::-1]
    keep = []

    while len(order) > 0:

        current = order[0]
        keep.append(current)

        remaining = order[1:]

        if len(remaining) == 0:
            break

        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])

        inter_w = np.maximum(0, xx2 - xx1)
        inter_h = np.maximum(0, yy2 - yy1)

        intersection = inter_w * inter_h

        union = (
            areas[current] +
            areas[remaining] -
            intersection
        )

        iou = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection),
            where=union > 0
        )

        order = remaining[iou <= IOU_THRESHOLD]

    return keep


# ==============================
# YOLO DETECTION
# ==============================

def detect(frame):

    tensor, scale, left, top = preprocess(frame)

    outputs = session.run(
        None,
        {input_name: tensor}
    )

    predictions = np.squeeze(outputs[0]).T

    class_scores = predictions[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)

    valid = confidences >= CONF_THRESHOLD

    predictions = predictions[valid]
    class_ids = class_ids[valid]
    confidences = confidences[valid]

    if len(predictions) == 0:
        return []

    boxes = []

    h, w = frame.shape[:2]

    for cx, cy, bw, bh in predictions[:, :4]:

        x1 = (cx - bw / 2 - left) / scale
        y1 = (cy - bh / 2 - top) / scale
        x2 = (cx + bw / 2 - left) / scale
        y2 = (cy + bh / 2 - top) / scale

        x1 = np.clip(x1, 0, w - 1)
        y1 = np.clip(y1, 0, h - 1)
        x2 = np.clip(x2, 0, w - 1)
        y2 = np.clip(y2, 0, h - 1)

        boxes.append([x1, y1, x2, y2])

    boxes = np.asarray(boxes, dtype=np.float32)

    # NMS dilakukan terpisah untuk setiap kelas
    selected = []

    for class_id in np.unique(class_ids):

        indices = np.where(class_ids == class_id)[0]

        selected_local = nms(
            boxes[indices],
            confidences[indices]
        )

        selected.extend(
            indices[i] for i in selected_local
        )

    detections = []

    for i in selected:

        detections.append({
            "class_id": int(class_ids[i]),
            "class_name": CLASS_NAMES[int(class_ids[i])],
            "confidence": float(confidences[i]),
            "box": boxes[i]
        })

    return detections



# ==============================
# HITUNG PPE DAN STATUS
# ==============================

def calculate_status(detections):

    counts = {
        name: 0 for name in CLASS_NAMES
    }

    for detection in detections:
        name = detection["class_name"]
        counts[name] += 1

    # Perkiraan posisi PPE relatif terhadap person
    vertical_ranges = {
        "helmet": (-0.18, 0.38),
        "eyeglasses": (0.05, 0.48),
        "vest": (0.20, 0.85),
        "glove": (0.35, 1.15),
    }

    # Ambil seluruh person
    persons = []

    for detection in detections:
        if detection["class_name"] == "person":
            persons.append({
                "box": np.asarray(
                    detection["box"],
                    dtype=np.float32
                ),
                "ppe": set()
            })

    # Hubungkan objek PPE dengan person terdekat
    for detection in detections:

        class_name = detection["class_name"]

        if class_name not in REQUIRED_PPE:
            continue

        x1, y1, x2, y2 = map(
            float, detection["box"]
        )

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        ppe_area = max(0, x2 - x1) * max(0, y2 - y1)

        if ppe_area <= 0:
            continue

        min_y, max_y = vertical_ranges[class_name]

        best_person = None
        best_score = -1

        for person in persons:

            px1, py1, px2, py2 = person["box"]

            person_width = max(1, px2 - px1)
            person_height = max(1, py2 - py1)

            relative_y = (
                center_y - py1
            ) / person_height

            if not min_y <= relative_y <= max_y:
                continue

            ix1 = max(x1, px1)
            iy1 = max(y1, py1)
            ix2 = min(x2, px2)
            iy2 = min(y2, py2)

            intersection = (
                max(0, ix2 - ix1) *
                max(0, iy2 - iy1)
            )

            overlap = intersection / ppe_area

            center_inside = (
                px1 - 0.08 * person_width
                <= center_x
                <= px2 + 0.08 * person_width
                and
                py1 - 0.15 * person_height
                <= center_y
                <= py2 + 0.12 * person_height
            )

            if not center_inside and overlap < 0.25:
                continue

            person_center_x = (px1 + px2) / 2

            horizontal_distance = (
                abs(center_x - person_center_x)
                / person_width
            )

            score = (
                overlap
                + (0.20 if center_inside else 0)
                - min(horizontal_distance, 1.5) * 0.05
            )

            if score > best_score:
                best_score = score
                best_person = person

        if best_person is not None:
            best_person["ppe"].add(class_name)

    # Evaluasi setiap person
    person_results = []

    for index, person in enumerate(persons):

        detected_ppe = person["ppe"]

        missing_ppe = [
            item
            for item in REQUIRED_PPE
            if item not in detected_ppe
        ]

        person_status = (
            "SAFE"
            if not missing_ppe
            else "VIOLATION"
        )

        person_results.append({
            "person_number": index + 1,
            "box": person["box"],
            "status": person_status,
            "detected_ppe": sorted(detected_ppe),
            "missing_ppe": missing_ppe
        })

    # Status keseluruhan
    if not person_results:
        overall_status = "NO PERSON"

    elif all(
        person["status"] == "SAFE"
        for person in person_results
    ):
        overall_status = "SAFE"

    else:
        overall_status = "VIOLATION"

    return counts, overall_status, person_results



# ==============================
# KIRIM DATA KE LARAVEL
# ==============================
def send_to_laravel(detections, counts, status, person_results):

    # Detail seluruh objek YOLO
    details = []

    for detection in detections:

        x1, y1, x2, y2 = map(
            float, detection["box"]
        )

        details.append({
            "class_name": detection["class_name"],
            "confidence": round(detection["confidence"], 4),
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2)
        })

    # Hasil pemeriksaan setiap orang
    people = []

    for person in person_results:

        x1, y1, x2, y2 = map(
            float, person["box"]
        )

        people.append({
            "person_number": person["person_number"],
            "status": person["status"],
            "detected_ppe": person["detected_ppe"],
            "missing_ppe": person["missing_ppe"],
            "x1": round(x1, 2),
            "y1": round(y1, 2),
            "x2": round(x2, 2),
            "y2": round(y2, 2)
        })

    # Payload untuk Laravel
    payload = {
        "camera_id": CAMERA_ID,
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),

        "person_count": counts["person"],
        "helmet_count": counts["helmet"],
        "vest_count": counts["vest"],
        "glove_count": counts["glove"],
        "eyeglasses_count": counts["eyeglasses"],

        "status": status,
        "image_path": None,

        "details": details,
        "person_results": people
    }

    try:

        response = requests.post(
            API_URL,
            json=payload,
            timeout=5
        )

        if response.status_code == 201:
            print("Data berhasil dikirim:", status)

        else:
            print(
                "API Error:",
                response.status_code,
                response.text
            )

    except requests.RequestException as error:

        print("Gagal mengirim ke Laravel:", error)



# ==============================
# BUKA KAMERA
# ==============================

camera = cv2.VideoCapture(
    CAMERA_SOURCE,
    cv2.CAP_DSHOW
)

if not camera.isOpened():

    camera.release()
    camera = cv2.VideoCapture(CAMERA_SOURCE)

if not camera.isOpened():
    raise RuntimeError("Kamera tidak dapat dibuka!")


print("Kamera aktif. Tekan Q untuk keluar.")

last_send = 0

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Gagal membaca frame kamera.")
            break

        detections = detect(frame)

        counts, status, person_results = calculate_status(detections)

        # Gambar bounding box
        for detection in detections:

            x1, y1, x2, y2 = detection["box"]

            x1, y1, x2, y2 = map(
                int, [x1, y1, x2, y2]
            )

            label = (
                f"{detection['class_name']} "
                f"{detection['confidence']:.2f}"
            )

            color = (0, 255, 0)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )
        
        # Tampilkan status masing-masing person
        for person in person_results:

            px1, py1, px2, py2 = map(
                int, person["box"]
            )

            label = (
                f"Person {person['person_number']}: "
                f"{person['status']}"
            )

            if person["missing_ppe"]:
                label += " | Missing: " + ", ".join(
                    person["missing_ppe"]
                )

            person_color = (
                (0, 255, 0)
                if person["status"] == "SAFE"
                else (0, 0, 255)
            )

            cv2.putText(
                frame,
                label,
                (px1, min(frame.shape[0] - 10, py1 + 65)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                person_color,
                2
    )

        # Tampilan status
        color = (
            (0, 255, 0)
            if status == "SAFE"
            else (0, 0, 255)
        )

        cv2.putText(
            frame,
            f"STATUS: {status}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        cv2.imshow("PPE Detection - YOLO", frame)

        # Kirim data setiap 2 detik jika ada person
        now = time.time()

        if (
            counts["person"] > 0
            and now - last_send >= SEND_INTERVAL
        ):

            send_to_laravel(
                detections,
                counts,
                status,
                person_results
            )

            last_send = now

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("Program deteksi dihentikan.")

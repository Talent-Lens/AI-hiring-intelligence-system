import cv2
import os
import numpy as np


def _iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = float(aw * ah + bw * bh - inter)
    return inter / max(union, 1.0)


def _nms_faces(boxes, iou_thresh=0.25):
    if not boxes:
        return np.empty((0, 4), dtype=int)
    sorted_boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for box in sorted_boxes:
        bx, by, bw, bh = box
        b_area = float(max(bw * bh, 1))
        duplicate = False
        for px, py, pw, ph in kept:
            if _iou(box, (px, py, pw, ph)) > iou_thresh:
                duplicate = True
                break
            ix = max(0, min(bx + bw, px + pw) - max(bx, px))
            iy = max(0, min(by + bh, py + ph) - max(by, py))
            inter = float(ix * iy)
            if inter / b_area > 0.45:
                duplicate = True
                break
        if duplicate:
            continue
        # Drop tiny nested/spurious sub-boxes inside a primary face
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        inside_primary = False
        for px, py, pw, ph in kept:
            if px <= cx <= px + pw and py <= cy <= py + ph and (bw * bh) < 0.45 * (pw * ph):
                inside_primary = True
                break
        if not inside_primary:
            kept.append(box)
    return np.array(kept, dtype=int)


class FaceDetector:
    def __init__(self):
        base_path = os.path.dirname(__file__)

        face_path = os.path.join(base_path, "haarcascade_frontalface_default.xml")
        alt2_path = os.path.join(getattr(cv2.data, "haarcascades", base_path), "haarcascade_frontalface_alt2.xml")
        eye_path = os.path.join(base_path, "haarcascade_eye.xml")
        profile_path = os.path.join(getattr(cv2.data, "haarcascades", base_path), "haarcascade_profileface.xml")

        self.face_cascade = cv2.CascadeClassifier(face_path)
        self.alt2_cascade = (
            cv2.CascadeClassifier(alt2_path)
            if os.path.exists(alt2_path)
            else None
        )
        self.eye_cascade = cv2.CascadeClassifier(eye_path)
        self.profile_cascade = (
            cv2.CascadeClassifier(profile_path)
            if os.path.exists(profile_path)
            else None
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        eq = self._clahe.apply(gray)
        fh, fw = gray.shape[:2]

        candidates = []
        frontal = self.face_cascade.detectMultiScale(
            eq,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(40, 40),
        )
        for (x, y, w, h) in frontal:
            candidates.append((int(x), int(y), int(w), int(h)))

        if self.alt2_cascade is not None and not self.alt2_cascade.empty():
            alt2 = self.alt2_cascade.detectMultiScale(
                eq,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(40, 40),
            )
            for (x, y, w, h) in alt2:
                candidates.append((int(x), int(y), int(w), int(h)))

        # Also check profile cascades to catch a second person angled sideways
        if self.profile_cascade is not None and not self.profile_cascade.empty():
            prof_l = self.profile_cascade.detectMultiScale(
                eq,
                scaleFactor=1.18,
                minNeighbors=6,
                minSize=(52, 52),
            )
            for (x, y, w, h) in prof_l:
                candidates.append((int(x), int(y), int(w), int(h)))

            flipped = cv2.flip(eq, 1)
            prof_r = self.profile_cascade.detectMultiScale(
                flipped,
                scaleFactor=1.18,
                minNeighbors=6,
                minSize=(52, 52),
            )
            for (x, y, w, h) in prof_r:
                candidates.append((int(fw - x - w), int(y), int(w), int(h)))

        return _nms_faces(candidates), gray

    def detect_eyes(self, gray_face_region):
        if gray_face_region is None or gray_face_region.size == 0:
            return np.empty((0, 4), dtype=int)
        fh = gray_face_region.shape[0]
        upper_face = gray_face_region[: max(1, int(fh * 0.68)), :]
        eyes = self.eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(14, 14),
        )
        return eyes
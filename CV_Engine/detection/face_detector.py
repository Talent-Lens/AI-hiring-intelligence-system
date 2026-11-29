import os
import cv2
import numpy as np


_SHADOW_GAMMA_LUT = np.array(
    [min(255, int(((i / 255.0) ** (1.0 / 1.4)) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)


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


def _overlap_min_ratio(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = float(ix * iy)
    if inter <= 0:
        return 0.0
    min_area = float(max(min(aw * ah, bw * bh), 1))
    return inter / min_area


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
            if inter / b_area > 0.55:
                duplicate = True
                break
        if duplicate:
            continue

        # Drop spurious sub-boxes deeply nested inside a larger primary face box
        # while preserving distinct adjacent faces peeking near the outer boundary.
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        inside_primary = False
        for px, py, pw, ph in kept:
            ix = max(0, min(bx + bw, px + pw) - max(bx, px))
            iy = max(0, min(by + bh, py + ph) - max(by, py))
            inter = float(ix * iy)
            in_inner_x = (px + pw * 0.10) <= cx <= (px + pw * 0.90)
            in_inner_y = (py + ph * 0.10) <= cy <= (py + ph * 0.90)
            if in_inner_x and in_inner_y and (inter / b_area) > 0.65 and b_area < 0.45 * (pw * ph):
                inside_primary = True
                break
        if not inside_primary:
            kept.append(box)
    return np.array(kept, dtype=int)


def _cluster_detections(raw_hits):
    """Groups overlapping detections from multiple cascades into distinct candidate clusters."""
    clusters = []
    for (x, y, w, h, family) in raw_hits:
        box = (x, y, w, h)
        matched_cluster = None
        for cl in clusters:
            if _iou(box, cl["rep"]) >= 0.25 or _overlap_min_ratio(box, cl["rep"]) >= 0.45:
                matched_cluster = cl
                break
        if matched_cluster is None:
            clusters.append({
                "boxes": [box],
                "families": {family},
                "rep": box,
            })
        else:
            matched_cluster["boxes"].append(box)
            matched_cluster["families"].add(family)
            bs = matched_cluster["boxes"]
            matched_cluster["rep"] = (
                int(round(sum(b[0] for b in bs) / len(bs))),
                int(round(sum(b[1] for b in bs) / len(bs))),
                int(round(sum(b[2] for b in bs) / len(bs))),
                int(round(sum(b[3] for b in bs) / len(bs))),
            )
    return clusters


class FaceDetector:
    def __init__(self):
        base_path = os.path.dirname(__file__)
        cascade_dir = getattr(cv2.data, "haarcascades", base_path)

        face_path = os.path.join(base_path, "haarcascade_frontalface_default.xml")
        alt2_path = os.path.join(cascade_dir, "haarcascade_frontalface_alt2.xml")
        alt_path = os.path.join(cascade_dir, "haarcascade_frontalface_alt.xml")
        eye_path = os.path.join(base_path, "haarcascade_eye.xml")
        profile_path = os.path.join(cascade_dir, "haarcascade_profileface.xml")

        self.face_cascade = cv2.CascadeClassifier(face_path)
        self.alt2_cascade = (
            cv2.CascadeClassifier(alt2_path) if os.path.exists(alt2_path) else None
        )
        self.alt_cascade = (
            cv2.CascadeClassifier(alt_path) if os.path.exists(alt_path) else None
        )
        self.eye_cascade = cv2.CascadeClassifier(eye_path)
        self.profile_cascade = (
            cv2.CascadeClassifier(profile_path) if os.path.exists(profile_path) else None
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _run_cascades(self, img_gray, min_side=26, profile_min_side=30, min_neighbors=4):
        fh, fw = img_gray.shape[:2]
        hits = []
        frontal_models = [("default", self.face_cascade)]
        if self.alt2_cascade is not None and not self.alt2_cascade.empty():
            frontal_models.append(("alt2", self.alt2_cascade))
        if self.alt_cascade is not None and not self.alt_cascade.empty():
            frontal_models.append(("alt", self.alt_cascade))

        for tag, model in frontal_models:
            if model is None or model.empty():
                continue
            rects = model.detectMultiScale(
                img_gray,
                scaleFactor=1.08,
                minNeighbors=min_neighbors,
                minSize=(min_side, min_side),
            )
            for (x, y, w, h) in rects:
                hits.append((int(x), int(y), int(w), int(h), tag))

        if self.profile_cascade is not None and not self.profile_cascade.empty():
            prof_l = self.profile_cascade.detectMultiScale(
                img_gray,
                scaleFactor=1.10,
                minNeighbors=min_neighbors,
                minSize=(profile_min_side, profile_min_side),
            )
            for (x, y, w, h) in prof_l:
                hits.append((int(x), int(y), int(w), int(h), "profile_l"))

            flipped = cv2.flip(img_gray, 1)
            prof_r = self.profile_cascade.detectMultiScale(
                flipped,
                scaleFactor=1.10,
                minNeighbors=min_neighbors,
                minSize=(profile_min_side, profile_min_side),
            )
            for (x, y, w, h) in prof_r:
                hits.append((int(fw - x - w), int(y), int(w), int(h), "profile_r"))

        return hits

    def detect_faces(self, frame):
        if frame is None or not hasattr(frame, "shape") or frame.size == 0:
            return np.empty((0, 4), dtype=int), np.empty((0, 0), dtype=np.uint8)

        gray = frame.copy() if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fh, fw = gray.shape[:2]
        eq = self._clahe.apply(gray)

        # Pass 1: multi-cascade sweep on CLAHE-normalized image (catches frontal, tilted, & smaller faces)
        hits = self._run_cascades(eq, min_side=26, profile_min_side=30, min_neighbors=4)
        clusters = _cluster_detections(hits)

        # Pass 2: if <= 1 face found, mask detected face region & boost shadow contrast
        # so darker background or side helpers aren't drowned out by foreground lighting
        if len(clusters) <= 1:
            masked = gray.copy()
            median_val = int(np.median(gray)) if gray.size else 128
            for cl in clusters:
                rx, ry, rw, rh = cl["rep"]
                x0, y0 = max(0, rx), max(0, ry)
                x1, y1 = min(fw, rx + rw), min(fh, ry + rh)
                masked[y0:y1, x0:x1] = median_val
            lifted = cv2.LUT(masked, _SHADOW_GAMMA_LUT)
            boosted = cv2.equalizeHist(lifted)
            shadow_hits = self._run_cascades(
                boosted, min_side=24, profile_min_side=28, min_neighbors=4
            )
            if shadow_hits:
                hits.extend(shadow_hits)
                clusters = _cluster_detections(hits)

        accepted = []
        for cl in clusters:
            x, y, w, h = cl["rep"]
            if w < 24 or h < 24:
                continue
            if w > fw * 0.80 and h > fh * 0.80:
                continue
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(fw, x + w), min(fh, y + h)
            patch = gray[y0:y1, x0:x1]
            if patch.size == 0 or float(patch.std()) < 11.5:
                continue

            # Accept if corroborated by 2+ distinct cascade architectures, or backed by detected eye features
            if len(cl["families"]) >= 2:
                accepted.append((x, y, w, h))
            else:
                eyes = self.detect_eyes(patch)
                if len(eyes) >= 1 and float(patch.std()) >= 14.0:
                    accepted.append((x, y, w, h))

        return _nms_faces(accepted), gray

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

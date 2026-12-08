import cv2
import numpy as np
import time
import os
import importlib
from CV_Engine.detection.face_detector import FaceDetector


def get_eye_centers(eyes):
    centers = []
    for (ex, ey, ew, eh) in eyes:
        cx = ex + ew // 2
        cy = ey + eh // 2
        centers.append((cx, cy))
    return centers


def _try_load_mediapipe_face_mesh():
    try:
        mp = importlib.import_module("mediapipe")
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            return mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=3,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
    except Exception:
        pass
    return None


def _try_load_mediapipe_object_detector():
    model_path = (os.getenv("CV_OBJECT_DETECTOR_MODEL") or "").strip()
    if not model_path or not os.path.exists(model_path):
        return None
    try:
        mp = importlib.import_module("mediapipe")
        BaseOptions = mp.tasks.BaseOptions
        ObjectDetector = mp.tasks.vision.ObjectDetector
        ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
        RunningMode = mp.tasks.vision.RunningMode
        options = ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            max_results=5,
            score_threshold=0.45,
            category_allowlist=["cell phone"],
        )
        return ObjectDetector.create_from_options(options)
    except Exception:
        return None


def _analyze_frame_with_mediapipe(frame_rgb, face_mesh):
    """Returns (num_faces, is_eye_contact, is_forward, is_extreme_sideways, is_looking_down) using MediaPipe FaceMesh."""
    res = face_mesh.process(frame_rgb)
    if not res or not res.multi_face_landmarks:
        return 0, False, False, False, False

    num_faces = len(res.multi_face_landmarks)
    lm = res.multi_face_landmarks[0].landmark

    # Horizontal yaw: nose tip (1) relative to cheeks (234, 454)
    nose_x = lm[1].x
    left_x = lm[234].x
    right_x = lm[454].x
    span_x = max(abs(right_x - left_x), 1e-4)
    yaw_ratio = (nose_x - left_x) / span_x

    # Vertical pitch (phone / lap-notes check): nose (1) between forehead (10) and chin (152)
    forehead_y = lm[10].y
    chin_y = lm[152].y
    nose_y = lm[1].y
    span_y = max(abs(chin_y - forehead_y), 1e-4)
    pitch_ratio = (nose_y - forehead_y) / span_y  # ~0.52-0.62 normal; >0.74 indicates looking down at phone/desk
    is_looking_down = pitch_ratio > 0.74

    # Allow natural leftward/rightward thinking or prompt-reading gaze (0.24..0.76)
    is_forward = 0.24 <= yaw_ratio <= 0.76
    is_extreme_sideways = yaw_ratio < 0.16 or yaw_ratio > 0.84
    is_eye_contact = is_forward and (not is_looking_down)
    if len(lm) > 473 and is_eye_contact:
        l_iris_x = lm[468].x
        l_outer = lm[33].x
        l_inner = lm[133].x
        l_span = max(abs(l_inner - l_outer), 1e-4)
        l_pos = (l_iris_x - min(l_outer, l_inner)) / l_span
        is_eye_contact = 0.18 <= l_pos <= 0.82

    return num_faces, is_eye_contact, is_forward, is_extreme_sideways, is_looking_down


def detect_phone_with_evidence(frame, faces=None):
    """
    Detects an explicit handheld phone / rectangular screen device in the camera frame
    using edge + adaptive contour geometry (including rounded-corner phones), rotated
    rectangularity, and screen/bezel luminance contrast, excluding face overlaps.
    Returns (detected: bool, evidence: dict | None).
    """
    if frame is None or not hasattr(frame, "shape"):
        return False, None
    h, w = frame.shape[:2]
    frame_area = float(max(h * w, 1))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    canny_edges = cv2.Canny(blurred, 45, 145)
    adap = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    adap_edges = cv2.Canny(adap, 40, 120)
    combined = cv2.bitwise_or(canny_edges, adap_edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    face_boxes = list(faces) if faces is not None else []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * 0.012 or area > frame_area * 0.25:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if not (4 <= len(approx) <= 8):
            continue
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0 or (area / hull_area) < 0.84:
            continue

        bx, by, bw, bh = cv2.boundingRect(approx)
        if bh <= 0 or bw <= 0:
            continue
        # Ignore shapes touching the outer frame border (walls, doors, window frames)
        if bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2):
            continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw <= 0 or rh <= 0:
            continue
        short_s, long_s = min(rw, rh), max(rw, rh)
        rot_aspect = short_s / long_s
        box_aspect = bw / float(bh)
        is_portrait_phone = 0.40 <= box_aspect <= 0.72
        is_landscape_phone = 1.45 <= box_aspect <= 2.35
        is_tilted_phone = 0.40 <= rot_aspect <= 0.68
        if not (is_portrait_phone or is_landscape_phone or is_tilted_phone):
            continue

        rectangularity = area / float(max(rw * rh, 1.0))
        if rectangularity < 0.72:
            continue

        # Exclude regions that mostly overlap a detected face box
        overlaps_face = False
        for (fx, fy, fw, fh) in face_boxes:
            ix = max(0, min(bx + bw, fx + fw) - max(bx, fx))
            iy = max(0, min(by + bh, fy + fh) - max(by, fy))
            inter = ix * iy
            if inter > 0.45 * float(bw * bh):
                overlaps_face = True
                break
        if overlaps_face:
            continue

        # Sample pixels strictly inside the eroded contour (handles tilted phones & thick bezels)
        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        erode_r = max(2, min(int(short_s // 8), 14))
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
        inner_mask = cv2.erode(cnt_mask, erode_kernel, iterations=1)
        roi = gray[inner_mask > 0]
        if roi.size == 0:
            roi = gray[cnt_mask > 0]
        if roi.size == 0:
            continue
        mean_val = float(roi.mean())
        std_val = float(roi.std())

        # Phone signature: either a bright backlit screen or dark glossy/matte device slab with distinct border
        is_lit_screen = mean_val >= 165.0 and std_val >= 8.0
        is_dark_device = mean_val <= 78.0 and std_val <= 45.0
        if is_dark_device:
            # Verify crisp contrast against immediate surroundings to avoid clothing shadows
            m_pad = 6
            outer = gray[max(0, by - m_pad):min(h, by + bh + m_pad), max(0, bx - m_pad):min(w, bx + bw + m_pad)]
            if outer.size > roi.size and abs(float(outer.mean()) - mean_val) < 10.0 and std_val < 6.0:
                is_dark_device = False

        if is_lit_screen or is_dark_device:
            return True, {
                "signature": "lit_screen" if is_lit_screen else "dark_device",
                "bbox": [int(bx), int(by), int(bw), int(bh)],
                "area_pct": round((area / frame_area) * 100, 1),
            }

    return False, None


def detect_phone_in_frame(frame, faces=None):
    """Boolean wrapper around detect_phone_with_evidence."""
    detected, _ = detect_phone_with_evidence(frame, faces=faces)
    return detected


def _iter_video_frames(video_source, max_duration=2, max_samples=15):
    """Yields BGR frames from a video file, list of frame paths/arrays, or live webcam."""
    if isinstance(video_source, (list, tuple)):
        for item in list(video_source)[:max_samples]:
            if isinstance(item, str) and os.path.exists(item):
                img = cv2.imread(item)
                if img is not None:
                    yield img
            elif hasattr(item, "shape"):
                yield item
        return

    is_file = isinstance(video_source, str) and os.path.exists(video_source)
    if is_file:
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            return
        raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total_v_frames = int(raw_count) if raw_count and 0 < raw_count <= 1_000_000 else 0
        if total_v_frames == 0:
            # Browser-recorded .webm files often report negative/invalid CAP_PROP_FRAME_COUNT;
            # count frames via fast cap.grab() so we sample evenly across the full duration.
            while cap.grab():
                total_v_frames += 1
            cap.release()
            if total_v_frames == 0:
                return
            cap = cv2.VideoCapture(video_source)
            if not cap.isOpened():
                return

        if total_v_frames <= max_samples:
            target_indices = set(range(total_v_frames))
        else:
            target_indices = {
                int(i * (total_v_frames - 1) / max(max_samples - 1, 1))
                for i in range(max_samples)
            }

        idx = 0
        yielded = 0
        while yielded < len(target_indices) and idx < total_v_frames:
            if idx in target_indices:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                yield frame
                yielded += 1
            else:
                if not cap.grab():
                    break
            idx += 1
        cap.release()
        return

    cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
    if not cap.isOpened():
        cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    start_time = time.time()
    max_d = min(max_duration, 2) if max_duration else 2
    while time.time() - start_time <= max_d:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        yield frame
    cap.release()


def _resize_for_analysis(raw_frame, target_width=720):
    """Scales frame cleanly to target_width while preserving aspect ratio (avoids squashing 16:9 faces)."""
    h, w = raw_frame.shape[:2]
    if w <= 0 or h <= 0:
        return raw_frame
    scale = float(target_width) / float(w)
    new_h = max(240, int(round(h * scale)))
    return cv2.resize(raw_frame, (target_width, new_h))


def analyze_camera(duration=2, video_source=0, show_preview=False):
    """
    Analyzes recorded interview video (.webm/.mp4), sampled frame list, or live webcam
    for Eye Contact, Head Posture, Visual Confidence, and Anti-Cheating Proctoring Signals
    (multi-face, off-screen gaze, downward phone/notes gaze, and camera absence).
    """
    is_recorded_file = isinstance(video_source, str) and os.path.exists(video_source)
    is_frame_list = isinstance(video_source, (list, tuple))
    analysis_source = "recorded_video" if is_recorded_file else ("sampled_frames" if is_frame_list else "webcam")

    detector = FaceDetector()
    face_mesh = _try_load_mediapipe_face_mesh()
    obj_detector = _try_load_mediapipe_object_detector()

    total_frames = 0
    single_face_frames = 0
    any_face_frames = 0
    multi_face_frames = 0
    phone_detected_frames = 0
    mp_phone_frames = 0
    phone_signatures = []
    eye_contact_frames = 0
    downward_gaze_frames = 0
    extreme_sideways_frames = 0
    forward_count = 0
    natural_sideways_count = 0
    extreme_sideways_count = 0

    try:
        sample_budget = 36 if is_recorded_file else 24
        for raw_frame in _iter_video_frames(video_source, max_duration=duration, max_samples=sample_budget):
            frame = _resize_for_analysis(raw_frame, target_width=720)
            total_frames += 1

            faces, gray = detector.detect_faces(frame)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            phone_hit, phone_ev = False, None
            if obj_detector is not None:
                try:
                    mp = importlib.import_module("mediapipe")
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    det_res = obj_detector.detect(mp_img)
                    if det_res and getattr(det_res, "detections", None):
                        phone_hit = True
                        mp_phone_frames += 1
                        phone_ev = {"signature": "mediapipe_cell_phone"}
                except Exception:
                    pass
            if not phone_hit:
                phone_hit, phone_ev = detect_phone_with_evidence(frame, faces=faces)

            if phone_hit:
                phone_detected_frames += 1
                if phone_ev:
                    phone_signatures.append(phone_ev["signature"])

            if face_mesh is not None:
                n_faces, mp_eye, mp_fwd, mp_extreme_side, mp_down = _analyze_frame_with_mediapipe(frame_rgb, face_mesh)
                if n_faces >= 1:
                    effective_faces = max(n_faces, len(faces))
                    if effective_faces > 1:
                        multi_face_frames += 1
                    any_face_frames += 1
                    if effective_faces == 1:
                        single_face_frames += 1
                    if mp_down:
                        downward_gaze_frames += 1
                    if mp_extreme_side:
                        extreme_sideways_frames += 1
                        extreme_sideways_count += 1
                    elif mp_fwd and not mp_down:
                        forward_count += 1
                    else:
                        natural_sideways_count += 1
                    if mp_eye:
                        eye_contact_frames += 1
                    continue

            if len(faces) > 1:
                multi_face_frames += 1
            if len(faces) >= 1:
                any_face_frames += 1
            if len(faces) == 1:
                single_face_frames += 1

            eye_contact = False
            contact_count = 0
            for (x, y, w, h) in faces:
                face_gray = gray[y:y+h, x:x+w]
                eyes = detector.detect_eyes(face_gray)
                centers = get_eye_centers(eyes)

                if len(centers) >= 2:
                    eye_mid_x = (centers[0][0] + centers[1][0]) // 2
                    eye_mid_y = (centers[0][1] + centers[1][1]) // 2
                    diff = eye_mid_x - (w // 2)
                    # Allow natural slight leftward/rightward gaze (reading prompt / thinking)
                    natural_tol = max(28, int(w * 0.24))
                    extreme_tol = max(44, int(w * 0.36))
                    # Only count downward gaze when eyes are visibly low in the face box (not when glasses/lighting hide eyes)
                    if eye_mid_y > int(h * 0.63):
                        downward_gaze_frames += 1
                    if abs(diff) > extreme_tol:
                        extreme_sideways_count += 1
                        extreme_sideways_frames += 1
                    elif abs(diff) > natural_tol:
                        # Natural thinking glance sideways: valid visual posture, not cheating
                        natural_sideways_count += 1
                        eye_contact = True
                    else:
                        forward_count += 1
                        eye_contact = True
                elif len(faces) > 0:
                    # Face detected without both eyes cleanly found (e.g. glasses/blinking) — treat posture as neutral, NOT downward cheating
                    forward_count += 1

                for (ex, ey, ew, eh) in eyes:
                    eye_region = cv2.equalizeHist(face_gray[ey:ey+eh, ex:ex+ew])
                    blur = cv2.GaussianBlur(eye_region, (7, 7), 0)
                    _, thresh = cv2.threshold(blur, 40, 255, cv2.THRESH_BINARY_INV)
                    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest = max(contours, key=cv2.contourArea, default=None)
                        if largest is not None and 25 < cv2.contourArea(largest) < (ew * eh * 0.38):
                            (px, py, pw, ph) = cv2.boundingRect(largest)
                            if abs((px + pw // 2) - (ew // 2)) < ew * 0.38 and abs((py + ph // 2) - (eh // 2)) < eh * 0.34:
                                contact_count += 1

            if contact_count >= 1:
                eye_contact = True
            if eye_contact:
                eye_contact_frames += 1
    except Exception as exc:
        print(f"[CV_Engine] Frame analysis warning: {exc}")
    finally:
        if face_mesh is not None:
            try:
                face_mesh.close()
            except Exception:
                pass
        if obj_detector is not None:
            try:
                obj_detector.close()
            except Exception:
                pass

    min_multi_frames = 1 if total_frames <= 3 else 2
    multi_face_detected = multi_face_frames >= min_multi_frames
    raw_phone_threshold = 1 if total_frames <= 3 else max(2, int(total_frames * 0.20))
    if is_recorded_file:
        # In recorded videos, contour phone candidates require validated backing signals
        # (MediaPipe detector, gaze/multi-face anomaly, or >=40% persistent presence)
        has_corroboration = (
            mp_phone_frames > 0
            or downward_gaze_frames >= 2
            or multi_face_frames >= 2
            or extreme_sideways_frames >= 2
            or phone_detected_frames >= max(3, int(total_frames * 0.40))
        )
        phone_detected = (phone_detected_frames >= raw_phone_threshold) and has_corroboration
    else:
        phone_detected = phone_detected_frames >= raw_phone_threshold

    if total_frames == 0 or (any_face_frames == 0 and eye_contact_frames == 0 and forward_count == 0):
        early_flags = []
        proctoring_evidence = []
        if total_frames == 0:
            early_flags.append("Video stream unreadable or empty (0 frames decoded)")
            proctoring_evidence.append({
                "code": "unreadable_video",
                "severity": "warning",
                "frames_observed": 0,
                "total_frames": 0,
                "verified_reason": "No video frames could be decoded from the video stream.",
            })
        else:
            early_flags.append(f"Candidate left camera frame / No face detected (0/{total_frames} frames)")
            proctoring_evidence.append({
                "code": "no_face_detected",
                "severity": "critical",
                "frames_observed": total_frames,
                "total_frames": total_frames,
                "verified_reason": f"No face was detected across all {total_frames} analyzed frames.",
            })
        if phone_detected:
            sig_lbl = phone_signatures[0] if phone_signatures else "device_contour"
            early_flags.append(f"Mobile phone / secondary device detected on screen ({sig_lbl} in {phone_detected_frames}/{max(total_frames, 1)} frames)")
            proctoring_evidence.append({
                "code": "phone_detected",
                "severity": "critical",
                "frames_observed": phone_detected_frames,
                "total_frames": total_frames,
                "verified_reason": f"Rectangular mobile device ({sig_lbl}) detected outside face box in {phone_detected_frames}/{max(total_frames, 1)} frames.",
            })
        if multi_face_detected:
            early_flags.append(f"Multiple faces detected ({multi_face_frames}/{max(total_frames, 1)} frames; possible assistance)")
            proctoring_evidence.append({
                "code": "multi_face_detected",
                "severity": "critical",
                "frames_observed": multi_face_frames,
                "total_frames": total_frames,
                "verified_reason": f"2+ distinct faces detected in {multi_face_frames}/{max(total_frames, 1)} frames.",
            })
        early_flagged = total_frames > 0 or phone_detected or multi_face_detected
        early_status = "FLAGGED" if early_flagged else "REVIEW_RECOMMENDED"
        return {
            "eye_contact_score": 0.0,
            "head_posture_score": 0.0,
            "confidence_score": 0.0,
            "face_presence_pct": 0.0,
            "multi_face_detected": multi_face_detected,
            "multi_face_frames": multi_face_frames,
            "phone_detected": phone_detected,
            "phone_detected_frames": phone_detected_frames,
            "downward_gaze_pct": 0.0,
            "extreme_sideways_pct": 0.0,
            "integrity_status": early_status,
            "proctoring_flags": early_flags,
            "proctoring_evidence": proctoring_evidence,
            "analysis_source": analysis_source,
            "total_frames_analyzed": total_frames,
            "note": "No video frames decoded" if total_frames == 0 else "No face detected in uploaded video",
        }

    eye_contact_ratio = round((eye_contact_frames / total_frames) * 100, 1)
    total_posture = max(forward_count + natural_sideways_count + extreme_sideways_count, 1)
    # Natural sideways thinking glances receive 85% posture credit instead of being treated as cheating
    posture_ratio = round(((forward_count + 0.85 * natural_sideways_count) / total_posture) * 100, 1)
    face_presence_pct = round((single_face_frames / total_frames) * 100, 1)
    any_face_pct = round((any_face_frames / total_frames) * 100, 1)
    downward_gaze_pct = round((downward_gaze_frames / total_frames) * 100, 1)
    extreme_sideways_pct = round((extreme_sideways_frames / max(any_face_frames, 1)) * 100, 1)

    # Calibrated visual confidence: blends eye engagement, steady posture, and consistent camera presence
    confidence_score = round(
        min(100.0, (0.45 * eye_contact_ratio) + (0.35 * posture_ratio) + (0.20 * any_face_pct)),
        1,
    )

    proctoring_flags = []
    proctoring_evidence = []
    if multi_face_detected:
        msg = f"Multiple faces detected ({multi_face_frames}/{total_frames} frames; possible assistance)"
        proctoring_flags.append(msg)
        proctoring_evidence.append({
            "code": "multi_face_detected",
            "severity": "critical",
            "frames_observed": multi_face_frames,
            "total_frames": total_frames,
            "verified_reason": f"2+ distinct non-overlapping faces observed in {multi_face_frames} of {total_frames} frames.",
        })
    if phone_detected:
        sig_lbl = phone_signatures[0] if phone_signatures else "device_contour"
        msg = f"Mobile phone / secondary device detected on screen ({sig_lbl} in {phone_detected_frames}/{total_frames} frames)"
        proctoring_flags.append(msg)
        proctoring_evidence.append({
            "code": "phone_detected",
            "severity": "critical",
            "frames_observed": phone_detected_frames,
            "total_frames": total_frames,
            "verified_reason": f"Rectangular device ({sig_lbl}) detected outside face region in {phone_detected_frames} of {total_frames} frames.",
        })
    if any_face_pct < 60.0:
        msg = f"Candidate left camera frame frequently (face present in {any_face_pct}% of {total_frames} frames)"
        proctoring_flags.append(msg)
        proctoring_evidence.append({
            "code": "camera_absence",
            "severity": "critical" if any_face_pct < 40.0 else "warning",
            "frames_observed": total_frames - any_face_frames,
            "total_frames": total_frames,
            "verified_reason": f"No face detected in {total_frames - any_face_frames} of {total_frames} analyzed frames.",
        })
    if downward_gaze_pct >= 45.0 and total_frames >= 4:
        msg = f"Frequent downward gaze ({downward_gaze_pct}% of {total_frames} frames; possible phone/notes usage)"
        proctoring_flags.append(msg)
        proctoring_evidence.append({
            "code": "downward_gaze",
            "severity": "warning",
            "frames_observed": downward_gaze_frames,
            "total_frames": total_frames,
            "verified_reason": f"Eyes pitched strongly downward in {downward_gaze_frames} of {total_frames} frames ({downward_gaze_pct}%).",
        })
    # Natural sideways glances are ignored; only flag sustained extreme off-screen gaze across >=75% of face frames
    if extreme_sideways_pct >= 75.0 and eye_contact_ratio < 20.0 and total_frames >= 6:
        msg = f"Sustained extreme off-screen gaze ({extreme_sideways_pct}% of face frames; review recommended)"
        proctoring_flags.append(msg)
        proctoring_evidence.append({
            "code": "extreme_offscreen_gaze",
            "severity": "warning",
            "frames_observed": extreme_sideways_frames,
            "total_frames": total_frames,
            "verified_reason": f"Head/gaze turned beyond natural reading range in {extreme_sideways_frames} of {any_face_frames} face frames.",
        })

    if not proctoring_flags:
        proctoring_flags.append("Clean session")
        integrity_status = "VERIFIED"
    elif multi_face_detected or phone_detected or any_face_pct < 40.0:
        integrity_status = "FLAGGED"
    else:
        integrity_status = "REVIEW_RECOMMENDED"

    return {
        "eye_contact_score": eye_contact_ratio,
        "head_posture_score": posture_ratio,
        "confidence_score": confidence_score,
        "face_presence_pct": face_presence_pct,
        "multi_face_detected": multi_face_detected,
        "multi_face_frames": multi_face_frames,
        "phone_detected": phone_detected,
        "phone_detected_frames": phone_detected_frames,
        "downward_gaze_pct": downward_gaze_pct,
        "extreme_sideways_pct": extreme_sideways_pct,
        "integrity_status": integrity_status,
        "proctoring_flags": proctoring_flags,
        "proctoring_evidence": proctoring_evidence,
        "analysis_source": analysis_source,
        "total_frames_analyzed": total_frames,
    }


if __name__ == "__main__":
    result = analyze_camera(duration=5, show_preview=False)
    print("CV Analysis Result:", result)

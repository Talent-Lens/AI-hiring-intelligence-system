from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional
import uuid

import anyio
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

if "pytest" not in sys.modules and "PYTEST_CURRENT_TEST" not in os.environ:
    load_dotenv()

from Backend.auth import (
    create_access_token,
    create_password_reset_challenge,
    create_refresh_token,
    generate_interview_token,
    get_allowed_origins,
    hash_password,
    is_production_env,
    revoke_token,
    validate_production_security,
    verify_access_token,
    verify_password,
    verify_password_reset_challenge,
    verify_refresh_token,
)
from Backend.email_sender import (
    build_invite_email_html,
    build_invite_email_text,
    send_interview_invite_email,
    send_transactional_email,
)
from Backend.redis_client import get_async_redis, get_redis_url
from Backend.storage import get_storage_service
from Backend.upload_security import (
    ALLOWED_RESUME_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    UploadValidationError,
    get_max_resume_bytes,
    get_max_video_bytes,
    sanitize_filename,
    stream_upload_with_limit,
    validate_and_inspect_upload,
)
from CV_Engine.audio_transcriber import transcribe_audio_file
from CV_Engine.interview_evaluator import (
    calculate_multifactor_verdict,
    evaluate_spoken_answer,
    generate_interview_question,
    generate_interview_questions,
)
from CV_Engine.main import analyze_camera
from NLP_Engine.jobs.job_service import JobService
from main import process_resumes

job_service = JobService()

UPLOAD_FOLDER = "uploads"
RESUME_UPLOAD_FOLDER = os.getenv("RESUME_UPLOAD_FOLDER", os.path.join("uploads", "resumes"))
VIDEO_UPLOAD_FOLDER = os.getenv("VIDEO_UPLOAD_FOLDER", os.path.join("uploads", "recordings"))
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESUME_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIDEO_UPLOAD_FOLDER, exist_ok=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_production_security()
    get_storage_service().validate_config()

    if not os.getenv("PYTEST_CURRENT_TEST") and os.getenv("HV_SKIP_STARTUP_WARMUP") != "1":
        import threading

        def _bg_warm_and_reconcile():
            try:
                from NLP_Engine.model_singleton import get_model
                from NLP_Engine.skill_extractor import _ensure_nlp_and_matcher

                get_model()
                _ensure_nlp_and_matcher()
            except Exception as exc:
                print(f"[Startup Warmup] Non-fatal warning: {exc}")

            try:
                requeued = job_service.reconcile_interrupted_jobs()
                if requeued:
                    print(f"[Startup Reconcile] Resumed {len(requeued)} interrupted job(s).")
            except Exception as exc:
                print(f"[Startup Reconcile] Non-fatal warning: {exc}")

        threading.Thread(target=_bg_warm_and_reconcile, name="nlp-warmup", daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "ngrok-skip-browser-warning"],
)


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(_request: Request, exc: StarletteHTTPException):
    detail = exc.detail
    if isinstance(detail, dict):
        return JSONResponse(status_code=exc.status_code, content=detail)
    return JSONResponse(status_code=exc.status_code, content={"error": str(detail), "detail": detail})


@app.exception_handler(UploadValidationError)
async def _upload_validation_handler(_request: Request, exc: UploadValidationError):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.message, "detail": exc.message})


async def get_current_user(request: Request) -> Dict[str, Any]:
    auth_hdr = request.headers.get("Authorization", "")
    token = auth_hdr.replace("Bearer ", "", 1).strip() if auth_hdr.startswith("Bearer ") else ""
    payload = verify_access_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or missing authentication token.")
    return {
        "id": payload["uid"],
        "name": payload["name"],
        "email": payload["email"],
        "company": payload.get("company", ""),
        "token": token,
    }


def _require_job_owner(job_id: str, current_user: Dict[str, Any]) -> dict:
    job = job_service.store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    owner_id = job.get("owner_user_id")
    if owner_id and owner_id != current_user["id"]:
        raise HTTPException(status_code=403, detail="Access denied for this screening job.")
    return job


def _require_interview_owner(token: str, current_user: Dict[str, Any]) -> dict:
    rec = job_service.store.get_interview_by_token(token)
    if not rec:
        raise HTTPException(status_code=404, detail="Interview not found")
    owner_id = rec.get("owner_user_id")
    if owner_id and owner_id != current_user["id"]:
        raise HTTPException(status_code=403, detail="Access denied for this interview.")
    return rec


@app.get("/")
def serve_frontend():
    react_index = os.path.join("static", "app", "index.html")
    target = react_index if os.path.isfile(react_index) else "index.html"
    return FileResponse(
        target,
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.api_route("/health", methods=["GET", "HEAD"])
@app.api_route("/api/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok"}


# =============================================================================
# RECRUITER AUTHENTICATION API (PyJWT Access + Refresh + Revocation)
# =============================================================================

@app.post("/auth/signup")
async def auth_signup_endpoint(request: Request):
    data = await request.json()
    name = str(data.get("name") or "").strip()
    email = str(data.get("email") or "").strip().lower()
    company = str(data.get("company") or "").strip()
    password = str(data.get("password") or "")

    if not name or not email or "@" not in email or len(password) < 6:
        return JSONResponse(
            status_code=400,
            content={"error": "Valid name, email, and password (min 6 characters) are required."},
        )
    if await job_service.store.run_async(job_service.store.get_user_by_email, email):
        return JSONResponse(status_code=409, content={"error": "An account with this email already exists."})

    pw_hash, salt = hash_password(password)
    user = await job_service.store.run_async(
        job_service.store.create_user,
        user_id=f"usr_{uuid.uuid4().hex[:12]}",
        name=name,
        email=email,
        company=company,
        password_hash=pw_hash,
        salt=salt,
    )
    token = create_access_token(user)
    refresh_token = create_refresh_token(user)
    return {
        "token": token,
        "refresh_token": refresh_token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"], "company": user["company"]},
    }


@app.post("/auth/login")
async def auth_login_endpoint(request: Request):
    data = await request.json()
    email = str(data.get("email") or "").strip().lower()
    password = str(data.get("password") or "")

    user = await job_service.store.run_async(job_service.store.get_user_by_email, email) if email else None
    if not user or not verify_password(password, user["password_hash"], user["salt"]):
        return JSONResponse(status_code=401, content={"error": "Invalid email or password."})

    token = create_access_token(user)
    refresh_token = create_refresh_token(user)
    return {
        "token": token,
        "refresh_token": refresh_token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"], "company": user["company"]},
    }


@app.post("/auth/refresh")
async def auth_refresh_endpoint(request: Request):
    data = await request.json()
    refresh_tok = str(data.get("refresh_token") or "").strip()
    payload = verify_refresh_token(refresh_tok)
    if not payload:
        return JSONResponse(status_code=401, content={"error": "Invalid or expired refresh token."})

    user = await job_service.store.run_async(job_service.store.get_user_by_id, payload["uid"])
    if not user:
        return JSONResponse(status_code=401, content={"error": "Account no longer exists."})

    revoke_token(refresh_tok)
    new_access = create_access_token(user)
    new_refresh = create_refresh_token(user)
    return {"token": new_access, "refresh_token": new_refresh, "user": user}


@app.post("/auth/logout")
async def auth_logout_endpoint(request: Request, current_user: Dict[str, Any] = Depends(get_current_user)):
    revoke_token(current_user["token"])
    try:
        data = await request.json()
        if isinstance(data, dict) and data.get("refresh_token"):
            revoke_token(str(data["refresh_token"]))
    except Exception:
        pass
    return {"status": "logged_out"}


@app.get("/auth/me")
async def auth_me_endpoint(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {
        "user": {
            "id": current_user["id"],
            "name": current_user["name"],
            "email": current_user["email"],
            "company": current_user.get("company", ""),
        }
    }


@app.post("/auth/forgot-password")
async def auth_forgot_password_endpoint(request: Request):
    data = await request.json()
    email = str(data.get("email") or "").strip().lower()
    if not email or "@" not in email:
        return JSONResponse(status_code=400, content={"error": "Please enter a valid work email address."})

    user = await job_service.store.run_async(job_service.store.get_user_by_email, email)
    if not user:
        return {
            "status": "ok",
            "email_sent": False,
            "challenge_token": None,
            "message": "If an account exists for that email, reset instructions have been processed.",
        }

    code = f"{random.SystemRandom().randint(0, 999999):06d}"
    challenge_token = create_password_reset_challenge(email=email, code=code)
    email_res = await anyio.to_thread.run_sync(
        lambda: send_transactional_email(
            to_email=email,
            subject="HireVision Password Reset Code",
            body_text=(
                f"Hello {user.get('name') or 'Recruiter'},\n\n"
                f"Your HireVision password reset verification code is: {code}\n"
                f"This code expires in 15 minutes.\n\n"
                "If you did not request this, you can safely ignore this email."
            ),
            html_body=(
                f"<p>Hello {user.get('name') or 'Recruiter'},</p>"
                f"<p>Your HireVision password reset code is:</p>"
                f"<p style='font-size:24px;font-weight:bold;letter-spacing:4px;'>{code}</p>"
                "<p>This code expires in 15 minutes.</p>"
            ),
        )
    )

    client_host = (request.client.host if request.client else "") or ""
    is_local = client_host in ("127.0.0.1", "::1", "localhost", "testclient") and not is_production_env()
    resp: dict = {
        "status": "ok",
        "challenge_token": challenge_token,
        "email_sent": bool(email_res.get("sent")),
        "email_provider": email_res.get("provider", "none"),
    }
    if email_res.get("sent"):
        resp["message"] = f"Verification code sent to {email}."
    elif is_local:
        resp["dev_preview_code"] = code
        resp["message"] = "Local mode (email provider not configured): use the verification code shown below."
    else:
        resp["email_error"] = email_res.get("error")
        resp["message"] = "Email delivery is not configured on this server."
    return resp


@app.post("/auth/reset-password")
async def auth_reset_password_endpoint(request: Request):
    data = await request.json()
    email = str(data.get("email") or "").strip().lower()
    code = str(data.get("code") or "").strip()
    challenge_token = str(data.get("challenge_token") or "").strip()
    new_password = str(data.get("new_password") or "")

    if not email or not code or not challenge_token:
        return JSONResponse(status_code=400, content={"error": "Email, verification code, and reset session are required."})
    if len(new_password) < 6:
        return JSONResponse(status_code=400, content={"error": "New password must be at least 6 characters."})

    if not verify_password_reset_challenge(challenge_token, email, code):
        return JSONResponse(status_code=400, content={"error": "Invalid or expired verification code."})

    user = await job_service.store.run_async(job_service.store.get_user_by_email, email)
    if not user:
        return JSONResponse(status_code=404, content={"error": "Account not found."})

    pw_hash, salt = hash_password(new_password)
    updated = await job_service.store.run_async(job_service.store.update_user_password, email, pw_hash, salt) or user
    token = create_access_token(updated)
    refresh_token = create_refresh_token(updated)
    return {
        "status": "reset",
        "token": token,
        "refresh_token": refresh_token,
        "user": {"id": updated["id"], "name": updated["name"], "email": updated["email"], "company": updated.get("company", "")},
    }


os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# =============================================================================
# PRIVATE OBJECT STORAGE PRESIGN & FALLBACK UPLOAD ENDPOINTS
# =============================================================================

@app.post("/uploads/presign")
async def presign_upload_endpoint(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    data = await request.json()
    filename = str(data.get("filename") or "").strip()
    purpose = str(data.get("purpose") or "resume").strip().lower()
    size_bytes = int(data.get("size_bytes") or 0)

    if purpose not in ("resume", "recording"):
        return JSONResponse(status_code=400, content={"error": "purpose must be 'resume' or 'recording'."})

    allowed = ALLOWED_RESUME_EXTENSIONS if purpose == "resume" else ALLOWED_VIDEO_EXTENSIONS
    max_bytes = get_max_resume_bytes() if purpose == "resume" else get_max_video_bytes()
    safe_name = sanitize_filename(filename, allowed_extensions=allowed)
    if size_bytes > max_bytes:
        raise UploadValidationError(413, f"File exceeds maximum allowed size ({max_bytes} bytes).")

    from Backend.upload_security import EXT_TO_MIME

    ext = Path(safe_name).suffix.lower()
    content_type = EXT_TO_MIME[ext]
    storage = get_storage_service()
    key = storage.build_key(purpose=purpose, owner_scope=current_user["id"], filename=safe_name)
    base_url = str(request.base_url).rstrip("/")
    return storage.create_presigned_upload(key, content_type=content_type, base_url=base_url)


@app.post("/interviews/{token}/presign")
async def presign_candidate_recording_endpoint(token: str, request: Request):
    rec = await job_service.store.run_async(job_service.store.get_interview_by_token, token)
    if not rec:
        return JSONResponse(status_code=404, content={"error": "Interview invitation not found"})
    if rec.get("status") == "completed":
        return JSONResponse(status_code=409, content={"error": "Interview already submitted."})

    data = await request.json()
    filename = str(data.get("filename") or "answer.webm").strip()
    size_bytes = int(data.get("size_bytes") or 0)
    max_bytes = get_max_video_bytes()
    safe_name = sanitize_filename(filename, allowed_extensions=ALLOWED_VIDEO_EXTENSIONS)
    if size_bytes > max_bytes:
        raise UploadValidationError(413, f"Recording exceeds maximum allowed size ({max_bytes} bytes).")

    from Backend.upload_security import EXT_TO_MIME

    ext = Path(safe_name).suffix.lower()
    content_type = EXT_TO_MIME[ext]
    storage = get_storage_service()
    key = storage.build_key(purpose="recording", owner_scope=f"iv_{token[:12]}", filename=safe_name)
    base_url = str(request.base_url).rstrip("/")
    return storage.create_presigned_upload(key, content_type=content_type, base_url=base_url)


@app.put("/uploads/local-put")
async def local_signed_put_endpoint(request: Request, key: str, exp: int, sig: str):
    storage = get_storage_service()
    if not storage.verify_local_put(key, exp, sig):
        return JSONResponse(status_code=403, content={"error": "Invalid or expired upload signature."})

    kind = "video" if key.startswith("recordings/") else "resume"
    max_bytes = get_max_video_bytes() if kind == "video" else get_max_resume_bytes()
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise UploadValidationError(413, f"Upload exceeds maximum allowed size ({max_bytes} bytes).")

    data = bytes(buf)
    safe_name, mime = validate_and_inspect_upload(Path(key).name, data, kind=kind, max_bytes=max_bytes)
    storage.upload_bytes(key, data, content_type=mime)
    return {"status": "uploaded", "storage_key": key, "filename": safe_name}


# =============================================================================
# SYNC RESUME SCORING ENDPOINT (Authenticated + Validated + Isolated)
# =============================================================================

@app.post("/resume-scoring/")
@app.post("/process/")
@app.post("/process")
async def resume_endpoint(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    content_type = (request.headers.get("content-type") or "").lower()
    storage = get_storage_service()

    storage_keys: List[str] = []
    raw_files = []
    job_text = ""

    if "application/json" in content_type:
        body = await request.json()
        job_text = str(body.get("job_text") or "").strip()
        storage_keys = [str(k) for k in (body.get("storage_keys") or []) if k]
    else:
        form = await request.form()
        jt = form.get("job_text", "")
        if isinstance(jt, UploadFile):
            jt = ""
        job_text = str(jt or "").strip()
        sk_raw = form.get("storage_keys")
        if isinstance(sk_raw, str) and sk_raw.strip():
            try:
                storage_keys = [str(k) for k in json.loads(sk_raw) if k]
            except Exception:
                storage_keys = []
        raw_files = [v for _k, v in form.multi_items() if hasattr(v, "filename") and getattr(v, "filename", None)]

    if not job_text:
        return JSONResponse(status_code=400, content={"error": "Please enter a job description before scoring resumes."})

    session_dir = tempfile.mkdtemp(prefix=f"sync_{current_user['id']}_", dir=RESUME_UPLOAD_FOLDER)
    saved_paths: List[str] = []
    try:
        if storage_keys:
            for idx, sk in enumerate(storage_keys):
                if not storage.exists(sk):
                    return JSONResponse(status_code=404, content={"error": f"Uploaded object '{sk}' not found."})
                data = storage.download_bytes(sk)
                safe_name, _mime = validate_and_inspect_upload(Path(sk).name, data, kind="resume")
                dest = os.path.join(session_dir, f"{idx+1}_{safe_name}")
                with open(dest, "wb") as f_out:
                    f_out.write(data)
                saved_paths.append(dest)
        else:
            seen_hashes = set()
            max_bytes = get_max_resume_bytes()
            for idx, f_obj in enumerate(raw_files):
                fname = getattr(f_obj, "filename", None)
                if not fname:
                    continue
                file_bytes = await stream_upload_with_limit(f_obj, max_bytes=max_bytes)
                safe_name, _mime = validate_and_inspect_upload(fname, file_bytes, kind="resume", max_bytes=max_bytes)
                file_hash = (safe_name, hashlib.md5(file_bytes).hexdigest())
                if file_hash in seen_hashes:
                    continue
                seen_hashes.add(file_hash)
                dest = os.path.join(session_dir, f"{idx+1}_{safe_name}")
                with open(dest, "wb") as f_out:
                    f_out.write(file_bytes)
                saved_paths.append(dest)

        if not saved_paths:
            return JSONResponse(
                status_code=400,
                content={"error": "No resume files uploaded. Please select at least one PDF, DOCX, or TXT file."},
            )

        res_data = await anyio.to_thread.run_sync(lambda: process_resumes(job_text, saved_paths, return_pool=True))
    finally:
        shutil.rmtree(session_dir, ignore_errors=True)

    if isinstance(res_data, tuple):
        results, pool_obj = res_data
    else:
        results, pool_obj = res_data, {}

    if not results:
        if pool_obj and pool_obj.get("parse_failure_count", 0) > 0:
            return JSONResponse(
                status_code=200,
                content={
                    "results": [],
                    "ranked_candidates": [],
                    "top_candidate": None,
                    "total_candidates": 0,
                    "pool": pool_obj,
                    "parse_failures": pool_obj.get("parse_failures", []),
                    "message": "All uploaded files failed parsing.",
                },
            )
        return {"error": "Resume processing failed"}

    top_cand = results[0]
    domain = top_cand.get("summary", {}).get("domain", "Engineering")
    cand_skills = list(top_cand.get("demonstrated_skills", {}).keys()) or top_cand.get("matched_required", [])
    dynamic_q = await anyio.to_thread.run_sync(lambda: generate_interview_question(domain, cand_skills))

    payload = {
        "results": results,
        "ranked_candidates": results,
        "top_candidate": top_cand,
        "total_candidates": len(results),
        "nlp_analysis": top_cand,
        "question": dynamic_q,
    }
    if pool_obj:
        payload["pool"] = pool_obj
        if pool_obj.get("parse_failures"):
            payload["parse_failures"] = pool_obj["parse_failures"]
    return payload


# =============================================================================
# VIDEO / WRITTEN INTERVIEW EVALUATION
# =============================================================================

@app.post("/analyze-video-interview/")
async def analyze_video_interview_endpoint(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    form = await request.form()
    audio_file = form.get("audio")
    spoken_text = form.get("spoken_text", "")
    duration = int(form.get("duration", 15))
    resume_score = max(0.0, min(1.0, float(form.get("resume_score", 0.75))))
    question_text = str(form.get("question_text", "Describe a technical challenge you solved."))
    nlp_tier = form.get("nlp_tier")
    nlp_confidence_label = form.get("nlp_confidence_label")
    score_source = form.get("score_source")

    is_written_flag = form.get("is_written")
    interview_mode = form.get("interview_mode")
    if is_written_flag is not None:
        is_written_mode = str(is_written_flag).lower() in ("true", "1", "yes")
    elif interview_mode is not None:
        is_written_mode = str(interview_mode).lower() == "written"
    else:
        is_written_mode = bool(
            spoken_text and len(str(spoken_text).strip()) > 0 and audio_file is None and str(form.get("duration", "")) == "2"
        )

    audio_path = None
    if not is_written_mode:
        if not hasattr(audio_file, "file"):
            return JSONResponse(
                status_code=400,
                content={"error": "Recorded audio/video file is required when is_written=false (server webcam capture is disabled)."},
            )
        max_vid = get_max_video_bytes()
        raw_bytes = await stream_upload_with_limit(audio_file, max_bytes=max_vid)
        safe_name, _mime = validate_and_inspect_upload(
            getattr(audio_file, "filename", "candidate_interview.webm"),
            raw_bytes,
            kind="video",
            max_bytes=max_vid,
        )
        audio_path = os.path.join(VIDEO_UPLOAD_FOLDER, f"single_{uuid.uuid4().hex}_{safe_name}")
        with open(audio_path, "wb") as f_out:
            f_out.write(raw_bytes)

    try:
        if is_written_mode:
            cv_results = {
                "eye_contact_score": None,
                "head_posture_score": None,
                "confidence_score": 85.0,
                "face_presence_pct": None,
                "multi_face_detected": False,
                "phone_detected": False,
                "integrity_status": "VERIFIED",
                "proctoring_flags": ["Written response mode"],
                "proctoring_evidence": [],
                "analysis_source": "written",
            }
            words = str(spoken_text).strip().split()
            stt_results = {
                "transcript": str(spoken_text).strip(),
                "word_count": len(words),
                "wpm": 135.0,
                "pace_rating": "Written Candidate Response",
                "transcription_accuracy": 100.0,
            }
        else:
            cv_results = await anyio.to_thread.run_sync(
                lambda: analyze_camera(duration=duration, video_source=audio_path, show_preview=False)
            )
            stt_results = await anyio.to_thread.run_sync(
                lambda: transcribe_audio_file(audio_path, fallback_text=spoken_text)
            )
    finally:
        if audio_path and os.path.exists(audio_path):
            try:
                os.unlink(audio_path)
            except Exception:
                pass

    answer_eval = await anyio.to_thread.run_sync(lambda: evaluate_spoken_answer(question_text, stt_results["transcript"]))
    multifactor = calculate_multifactor_verdict(
        resume_nlp_score=resume_score,
        spoken_answer_score=answer_eval["spoken_answer_score"],
        visual_confidence_score=cv_results["confidence_score"],
        is_written_mode=is_written_mode,
        nlp_tier=nlp_tier,
        nlp_confidence_label=nlp_confidence_label,
        score_source=score_source,
        cv_metrics=cv_results,
    )

    return {
        "cv_analysis": cv_results,
        "speech_transcription": stt_results,
        "spoken_evaluation": answer_eval,
        "multifactor_verdict": multifactor,
    }


@app.post("/final-score/")
async def final_score(
    nlp_score: float,
    confidence_score: float,
    spoken_score: Optional[float] = 0.75,
    nlp_tier: Optional[str] = None,
    nlp_confidence_label: Optional[str] = None,
    score_source: Optional[str] = None,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    return calculate_multifactor_verdict(
        resume_nlp_score=max(0.0, min(1.0, float(nlp_score))),
        spoken_answer_score=spoken_score,
        visual_confidence_score=confidence_score,
        nlp_tier=nlp_tier,
        nlp_confidence_label=nlp_confidence_label,
        score_source=score_source,
    )


# =============================================================================
# ASYNC BULK SCREENING JOBS API (PostgreSQL + S3/MinIO + ARQ + SSE)
# =============================================================================

@app.post("/screen-jobs")
async def create_screen_job_endpoint(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    content_type = (request.headers.get("content-type") or "").lower()
    storage = get_storage_service()

    job_text = ""
    blind_mode = False
    hiring_brief = None
    storage_keys: List[str] = []
    storage_filenames: Dict[str, str] = {}
    raw_files = []

    if "application/json" in content_type:
        body = await request.json()
        job_text = str(body.get("job_text") or "").strip()
        blind_mode = bool(body.get("blind_mode", False))
        hb = body.get("hiring_brief")
        hiring_brief = hb if isinstance(hb, dict) else None
        for item in body.get("storage_keys") or []:
            if isinstance(item, dict) and item.get("storage_key"):
                sk = str(item["storage_key"])
                storage_keys.append(sk)
                storage_filenames[sk] = str(item.get("filename") or Path(sk).name)
            elif isinstance(item, str) and item:
                storage_keys.append(item)
                storage_filenames[item] = Path(item).name
    else:
        form = await request.form()
        jt = form.get("job_text", "")
        if isinstance(jt, UploadFile):
            jt = ""
        job_text = str(jt or "").strip()
        blind_mode = str(form.get("blind_mode", "false")).lower() in ("true", "1", "yes")
        hiring_brief_raw = form.get("hiring_brief")
        if hiring_brief_raw:
            try:
                hiring_brief = json.loads(hiring_brief_raw) if isinstance(hiring_brief_raw, str) else dict(hiring_brief_raw)
            except Exception:
                pass
        sk_raw = form.get("storage_keys")
        if isinstance(sk_raw, str) and sk_raw.strip():
            try:
                for item in json.loads(sk_raw):
                    if isinstance(item, dict) and item.get("storage_key"):
                        sk = str(item["storage_key"])
                        storage_keys.append(sk)
                        storage_filenames[sk] = str(item.get("filename") or Path(sk).name)
                    elif isinstance(item, str) and item:
                        storage_keys.append(item)
                        storage_filenames[item] = Path(item).name
            except Exception:
                pass
        raw_files = [v for _k, v in form.multi_items() if hasattr(v, "filename") and getattr(v, "filename", None)]

    if not job_text:
        return JSONResponse(status_code=400, content={"error": "Please enter a job description before scoring resumes."})

    storage_items: List[Dict[str, str]] = []
    if storage_keys:
        for sk in storage_keys:
            if not storage.exists(sk):
                return JSONResponse(status_code=404, content={"error": f"Uploaded object '{sk}' not found."})
            data = storage.download_bytes(sk)
            safe_name, _mime = validate_and_inspect_upload(storage_filenames.get(sk, Path(sk).name), data, kind="resume")
            storage_items.append({"storage_key": sk, "filename": safe_name})
    else:
        max_bytes = get_max_resume_bytes()
        for f_obj in raw_files:
            fname = getattr(f_obj, "filename", None)
            if not fname:
                continue
            file_bytes = await stream_upload_with_limit(f_obj, max_bytes=max_bytes)
            safe_name, mime = validate_and_inspect_upload(fname, file_bytes, kind="resume", max_bytes=max_bytes)
            key = storage.build_key(purpose="resume", owner_scope=current_user["id"], filename=safe_name)
            storage.upload_bytes(key, file_bytes, content_type=mime)
            storage_items.append({"storage_key": key, "filename": safe_name})

    if not storage_items:
        return JSONResponse(status_code=400, content={"error": "No resume files uploaded."})

    job_id = await job_service.store.run_async(
        job_service.create_screen_job,
        jd_text=job_text,
        storage_items=storage_items,
        hiring_brief=hiring_brief,
        blind_mode=blind_mode,
        owner_user_id=current_user["id"],
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "total_resumes": len(storage_items),
        "blind_mode": blind_mode,
    }


@app.get("/screen-jobs/{job_id}")
async def get_screen_job_status_endpoint(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    job = await job_service.store.run_async(_require_job_owner, job_id, current_user)
    return {
        "job_id": job["id"],
        "title": job.get("title", ""),
        "status": job["status"],
        "progress": job.get("progress", 0.0),
        "total_resumes": job.get("total_resumes", 0),
        "completed_resumes": job.get("completed_resumes", 0),
        "failed_resumes": job.get("failed_resumes", 0),
        "blind_mode": job.get("blind_mode", False),
        "quota_warning": job.get("quota_warning"),
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
    }


@app.get("/screen-jobs/{job_id}/events")
async def stream_screen_job_events_endpoint(
    job_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    job = await job_service.store.run_async(_require_job_owner, job_id, current_user)

    async def _event_stream():
        initial = {
            "event": "snapshot",
            "job_id": job["id"],
            "status": job["status"],
            "progress": job.get("progress", 0.0),
            "total_resumes": job.get("total_resumes", 0),
            "completed_resumes": job.get("completed_resumes", 0),
            "failed_resumes": job.get("failed_resumes", 0),
        }
        yield f"data: {json.dumps(initial)}\n\n"
        if job["status"] in ("completed", "cancelled", "failed"):
            return

        redis_async = get_async_redis()
        if redis_async is not None:
            pubsub = redis_async.pubsub()
            channel = f"job_events:{job_id}"
            await pubsub.subscribe(channel)
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if msg and msg.get("data"):
                        raw_data = msg["data"]
                        if isinstance(raw_data, bytes):
                            raw_data = raw_data.decode("utf-8")
                        yield f"data: {raw_data}\n\n"
                        try:
                            parsed = json.loads(raw_data)
                            if parsed.get("status") in ("completed", "cancelled", "failed") or parsed.get("event") == "job_completed":
                                break
                        except Exception:
                            pass
                    else:
                        cur = await job_service.store.run_async(job_service.store.get_job, job_id)
                        if not cur or cur["status"] in ("completed", "cancelled", "failed"):
                            done_ev = {
                                "event": "job_completed" if (cur and cur["status"] == "completed") else "status",
                                "job_id": job_id,
                                "status": cur["status"] if cur else "missing",
                                "progress": cur.get("progress", 1.0) if cur else 1.0,
                                "completed_resumes": cur.get("completed_resumes", 0) if cur else 0,
                                "failed_resumes": cur.get("failed_resumes", 0) if cur else 0,
                            }
                            yield f"data: {json.dumps(done_ev)}\n\n"
                            break
                        yield ": keep-alive\n\n"
            finally:
                try:
                    await pubsub.unsubscribe(channel)
                    await pubsub.aclose()
                except Exception:
                    pass
        else:
            import asyncio

            last_progress = None
            while True:
                if await request.is_disconnected():
                    break
                cur = await job_service.store.run_async(job_service.store.get_job, job_id)
                if not cur:
                    break
                snap = (cur["status"], cur.get("completed_resumes", 0), cur.get("failed_resumes", 0))
                if snap != last_progress:
                    last_progress = snap
                    ev = {
                        "event": "job_completed" if cur["status"] == "completed" else "progress",
                        "job_id": job_id,
                        "status": cur["status"],
                        "progress": cur.get("progress", 0.0),
                        "total_resumes": cur.get("total_resumes", 0),
                        "completed_resumes": cur.get("completed_resumes", 0),
                        "failed_resumes": cur.get("failed_resumes", 0),
                    }
                    yield f"data: {json.dumps(ev)}\n\n"
                if cur["status"] in ("completed", "cancelled", "failed"):
                    break
                await asyncio.sleep(0.5)

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/screen-jobs/{job_id}/results")
async def get_screen_job_results_endpoint(
    job_id: str,
    blind_mode: Optional[bool] = None,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_job_owner, job_id, current_user)
    results = await job_service.store.run_async(job_service.get_job_results, job_id, blind_mode)
    if "error" in results:
        return JSONResponse(status_code=404, content=results)
    return results


@app.post("/screen-jobs/{job_id}/cancel")
async def cancel_screen_job_endpoint(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_job_owner, job_id, current_user)
    await job_service.store.run_async(job_service.store.update_job_status, job_id, "cancelled")
    return {"job_id": job_id, "status": "cancelled"}


@app.get("/screen-jobs/{job_id}/criteria")
async def get_job_criteria_endpoint(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    job = await job_service.store.run_async(_require_job_owner, job_id, current_user)
    return {"job_id": job_id, "criteria": job.get("criteria", [])}


@app.put("/screen-jobs/{job_id}/criteria")
async def update_job_criteria_endpoint(
    job_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_job_owner, job_id, current_user)
    data = await request.json()
    updates = data.get("criteria", [])
    res = await job_service.store.run_async(job_service.reevaluate_criteria, job_id, updates)
    if "error" in res:
        return JSONResponse(status_code=404, content=res)
    return res


@app.post("/screen-jobs/{job_id}/actions")
async def save_recruiter_action_endpoint(
    job_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_job_owner, job_id, current_user)
    data = await request.json()
    candidate_id = data.get("candidate_id")
    action = data.get("action")
    reason_tag = data.get("reason_tag", "")
    notes = data.get("notes", "")

    if not candidate_id or not action:
        return JSONResponse(status_code=400, content={"error": "candidate_id and action required"})

    await job_service.store.run_async(
        job_service.store.save_action,
        job_id,
        candidate_id,
        action,
        reason_tag,
        notes,
        current_user["id"],
    )
    return {"status": "success", "job_id": job_id, "candidate_id": candidate_id, "action": action}


@app.get("/screen-jobs/{job_id}/export")
async def export_job_leaderboard_endpoint(
    job_id: str,
    blind_mode: bool = False,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_job_owner, job_id, current_user)
    csv_str = await job_service.store.run_async(job_service.export_leaderboard_csv, job_id, blind_mode)
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=leaderboard_{job_id}.csv"},
    )


@app.post("/screen-jobs/{job_id}/compare")
async def compare_candidates_endpoint(
    job_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_job_owner, job_id, current_user)
    data = await request.json()
    cids = data.get("candidate_ids", [])
    res = await job_service.store.run_async(job_service.compare_candidates, job_id, cids)
    if "error" in res:
        return JSONResponse(status_code=400, content=res)
    return res


@app.post("/screen-jobs/{job_id}/reevaluate")
async def reevaluate_pending_endpoint(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_job_owner, job_id, current_user)
    requeued = await job_service.store.run_async(job_service.reconcile_interrupted_jobs)
    return {
        "job_id": job_id,
        "status": "reevaluated",
        "requeued": job_id in requeued,
        "message": "Pending candidates re-dispatched; completed candidates reused.",
    }


# =============================================================================
# ASYNC AI INTERVIEW INVITATIONS & CANDIDATE PORTAL API
# =============================================================================

@app.post("/interviews/invite")
async def create_interview_invite_endpoint(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    data = await request.json()
    job_id = data.get("job_id") or "direct_session"
    candidate_id = str(data.get("candidate_id") or "cand_1")
    candidate_name = str(data.get("candidate_name") or "Candidate")
    candidate_email = data.get("candidate_email")
    role_title = str(data.get("role_title") or "Target Role")
    jd_text = str(data.get("jd_text") or "")
    deadline_hours = int(data.get("deadline_hours") or 72)
    nlp_result = data.get("nlp_result") or {}
    decision_dict = nlp_result.get("decision") if isinstance(nlp_result, dict) else {}

    questions = await anyio.to_thread.run_sync(
        lambda: generate_interview_questions(
            jd_text=jd_text,
            candidate_decision=decision_dict,
            resume_data=nlp_result,
            num_questions=int(data.get("num_questions") or 4),
        )
    )

    token = generate_interview_token()
    deadline_dt = datetime.now() + timedelta(hours=max(1, deadline_hours))
    deadline_iso = deadline_dt.strftime("%Y-%m-%d %H:%M")

    base_url = str(data.get("base_url") or str(request.base_url).rstrip("/")).rstrip("/")
    invite_url = f"{base_url}/?interview={token}"

    recruiter_notes = str(data.get("recruiter_notes") or nlp_result.get("convergence_notes") or "").strip()
    convergence_action = str(data.get("convergence_action") or nlp_result.get("convergence_action") or "").strip()
    nlp_snapshot = {
        "fit_score": nlp_result.get("fit_score"),
        "final_score": nlp_result.get("final_score"),
        "score_source": nlp_result.get("score_source"),
        "nlp_tier": nlp_result.get("nlp_tier") or (decision_dict or {}).get("recommendation"),
        "nlp_confidence_label": nlp_result.get("nlp_confidence_label") or (decision_dict or {}).get("confidence_label"),
        "total_experience": nlp_result.get("total_experience"),
        "strengths": (decision_dict or {}).get("strengths", []),
        "concerns": (decision_dict or {}).get("concerns", []),
        "convergence_notes": recruiter_notes,
        "convergence_action": convergence_action,
    }

    await job_service.store.run_async(
        job_service.store.create_interview,
        token=token,
        job_id=job_id,
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        candidate_email=candidate_email,
        role_title=role_title,
        jd_text=jd_text,
        questions=questions,
        deadline_iso=deadline_iso,
        nlp_snapshot=nlp_snapshot,
        recruiter_decision="shortlist" if convergence_action == "shortlist" else None,
        recruiter_notes=recruiter_notes or None,
        owner_user_id=current_user["id"],
    )

    email_body = build_invite_email_text(
        candidate_name=candidate_name,
        role_title=role_title,
        invite_url=invite_url,
        deadline_iso=deadline_iso,
        num_questions=len(questions),
    )
    email_html = build_invite_email_html(
        candidate_name=candidate_name,
        role_title=role_title,
        invite_url=invite_url,
        deadline_iso=deadline_iso,
        num_questions=len(questions),
    )
    email_status = await anyio.to_thread.run_sync(
        lambda: send_interview_invite_email(
            to_email=candidate_email,
            subject=f"Interview Invitation: {role_title}",
            body_text=email_body,
            html_body=email_html,
            interview_id=token[:8],
        )
    )
    delivery_status = (
        "sent"
        if email_status.get("sent")
        else ("skipped" if email_status.get("provider") == "none" else "failed")
    )
    await job_service.store.run_async(
        job_service.store.update_interview_email_status,
        token=token,
        email_status=delivery_status,
        email_provider=email_status.get("provider"),
        email_error=email_status.get("error"),
    )
    print(
        f"[Invite] token={token[:8]} email_status={delivery_status} "
        f"provider={email_status.get('provider')} error={email_status.get('error')}"
    )

    return {
        "status": "invited",
        "token": token,
        "invite_url": invite_url,
        "deadline_iso": deadline_iso,
        "questions": questions,
        "email_sent": email_status.get("sent", False),
        "email_status": delivery_status,
        "email_provider": email_status.get("provider", "none"),
        "email_error": email_status.get("error"),
        "email_preview": email_body,
    }


@app.get("/interviews/all")
async def list_all_interviews_endpoint(current_user: Dict[str, Any] = Depends(get_current_user)):
    items = await job_service.store.run_async(
        job_service.store.list_all_interviews, 50, current_user["id"]
    )
    return {"interviews": items}


@app.post("/interviews/seed-demo")
async def seed_demo_interviews_endpoint(current_user: Dict[str, Any] = Depends(get_current_user)):
    if is_production_env():
        return JSONResponse(status_code=403, content={"error": "Demo seeding is disabled in production."})
    inserted = await job_service.store.run_async(
        job_service.store.seed_demo_interviews_if_empty, True, current_user["id"]
    )
    items = await job_service.store.run_async(
        job_service.store.list_all_interviews, 50, current_user["id"]
    )
    return {"seeded": inserted, "interviews": items}


@app.get("/interviews/job/{job_id}")
async def list_job_interviews_endpoint(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    items = await job_service.store.run_async(
        job_service.store.list_interviews_for_job, job_id, current_user["id"]
    )
    return {"job_id": job_id, "interviews": items}


@app.get("/interviews/{token}")
async def get_candidate_interview_endpoint(token: str):
    rec = await job_service.store.run_async(job_service.store.get_interview_by_token, token)
    if not rec:
        return JSONResponse(status_code=404, content={"error": "Interview invitation not found"})

    try:
        dl = datetime.strptime(rec["deadline_iso"], "%Y-%m-%d %H:%M")
        if datetime.now() > dl and rec["status"] != "completed":
            return JSONResponse(status_code=410, content={"error": "Interview invitation has expired"})
    except Exception:
        pass

    await job_service.store.run_async(job_service.store.mark_interview_started, token)
    return {
        "token": rec["token"],
        "role_title": rec.get("role_title") or "Target Role",
        "candidate_name": rec.get("candidate_name") or "Candidate",
        "deadline_iso": rec["deadline_iso"],
        "status": rec["status"],
        "questions": rec.get("questions") or [],
    }


def process_interview_submission_from_storage(
    token: str,
    recording_keys: List[str],
    client_transcripts: List[str],
    is_written_mode: bool,
    proctoring_events: Dict[str, Any],
) -> Dict[str, Any]:
    rec = job_service.store.get_interview_by_token(token)
    if not rec:
        return {"status": "error", "error": "Interview invitation not found"}

    storage = get_storage_service()
    temp_paths: List[str] = []
    try:
        for key in recording_keys:
            if key and storage.exists(key):
                temp_paths.append(storage.download_to_temp_file(key, suffix=Path(key).suffix or ".webm"))
            else:
                temp_paths.append("")
        return _process_interview_submission(
            token=token,
            rec=rec,
            saved_video_paths=temp_paths,
            client_transcripts=client_transcripts,
            is_written_mode=is_written_mode,
            proctoring_events=proctoring_events,
            recording_keys=recording_keys,
        )
    finally:
        for p in temp_paths:
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except Exception:
                    pass


def _process_interview_submission(
    token: str,
    rec: dict,
    saved_video_paths: list,
    client_transcripts: list,
    is_written_mode: bool,
    proctoring_events: dict,
    recording_keys: Optional[list] = None,
):
    from concurrent.futures import ThreadPoolExecutor

    questions = rec.get("questions") or []

    def _eval_one(idx, q_obj):
        q_text = q_obj.get("question", "") if isinstance(q_obj, dict) else str(q_obj)
        q_comp = q_obj.get("target_competency") if isinstance(q_obj, dict) else None
        fallback_txt = str(client_transcripts[idx]) if idx < len(client_transcripts) else ""
        vpath = saved_video_paths[idx] if idx < len(saved_video_paths) else (saved_video_paths[0] if saved_video_paths else None)

        cv_res = None
        if vpath and not is_written_mode:
            cv_res = analyze_camera(duration=5, video_source=vpath, show_preview=False)
            stt_res = transcribe_audio_file(vpath, fallback_text=fallback_txt)
        else:
            stt_res = {
                "transcript": fallback_txt,
                "word_count": len(fallback_txt.split()),
                "wpm": 135.0 if fallback_txt else 0.0,
                "transcription_accuracy": 100.0,
            }

        ans_eval = evaluate_spoken_answer(q_text, stt_res.get("transcript", ""), target_competency=q_comp)
        resp_item = {
            "question_id": q_obj.get("id", f"q{idx+1}") if isinstance(q_obj, dict) else f"q{idx+1}",
            "type": q_obj.get("type", "role_scenario") if isinstance(q_obj, dict) else "role_scenario",
            "target_competency": q_comp,
            "question": q_text,
            "transcript": stt_res.get("transcript", ""),
            "wpm": stt_res.get("wpm", 0.0),
            **ans_eval,
        }
        return idx, cv_res, resp_item

    cv_results_list = []
    responses_eval = [None] * len(questions)
    if len(questions) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(questions))) as pool_exec:
            futs = [pool_exec.submit(_eval_one, i, q) for i, q in enumerate(questions)]
            for fut in futs:
                i, cv_r, resp_i = fut.result()
                responses_eval[i] = resp_i
                if cv_r is not None:
                    cv_results_list.append(cv_r)
    else:
        for i, q in enumerate(questions):
            _, cv_r, resp_i = _eval_one(i, q)
            responses_eval[i] = resp_i
            if cv_r is not None:
                cv_results_list.append(cv_r)

    if is_written_mode or not cv_results_list:
        agg_cv = {
            "eye_contact_score": None if is_written_mode else 0.0,
            "head_posture_score": None if is_written_mode else 0.0,
            "confidence_score": 85.0 if is_written_mode else 0.0,
            "face_presence_pct": None if is_written_mode else 0.0,
            "multi_face_detected": False,
            "integrity_status": "VERIFIED" if is_written_mode else "REVIEW_RECOMMENDED",
            "proctoring_flags": ["Written response mode"] if is_written_mode else ["No recorded video uploaded"],
            "analysis_source": "written" if is_written_mode else "fallback",
        }
    else:
        n_cv = len(cv_results_list)
        all_flags = []
        all_evidence = []
        seen_ev_codes = set()
        for c in cv_results_list:
            for fl in (c.get("proctoring_flags") or []):
                if fl != "Clean session" and fl not in all_flags:
                    all_flags.append(fl)
            for ev in (c.get("proctoring_evidence") or []):
                code = ev.get("code")
                if code and code not in seen_ev_codes:
                    seen_ev_codes.add(code)
                    all_evidence.append(ev)
        statuses = [c.get("integrity_status", "VERIFIED") for c in cv_results_list]
        integ = "FLAGGED" if "FLAGGED" in statuses else ("REVIEW_RECOMMENDED" if "REVIEW_RECOMMENDED" in statuses else "VERIFIED")
        agg_cv = {
            "eye_contact_score": round(sum(c.get("eye_contact_score", 0.0) for c in cv_results_list) / n_cv, 1),
            "head_posture_score": round(sum(c.get("head_posture_score", 0.0) for c in cv_results_list) / n_cv, 1),
            "confidence_score": round(sum(c.get("confidence_score", 0.0) for c in cv_results_list) / n_cv, 1),
            "face_presence_pct": round(sum(c.get("face_presence_pct", 0.0) for c in cv_results_list) / n_cv, 1),
            "downward_gaze_pct": round(sum(c.get("downward_gaze_pct", 0.0) for c in cv_results_list) / n_cv, 1),
            "multi_face_detected": any(c.get("multi_face_detected", False) for c in cv_results_list),
            "phone_detected": any(c.get("phone_detected", False) for c in cv_results_list),
            "integrity_status": integ,
            "proctoring_flags": all_flags or ["Clean session"],
            "proctoring_evidence": all_evidence,
            "analysis_source": "recorded_video",
        }

    avg_spoken = sum(r.get("spoken_answer_score", 0.0) for r in responses_eval) / max(len(responses_eval), 1)
    tab_switches = int(proctoring_events.get("tab_switches", 0) or 0)
    camera_drops = int(proctoring_events.get("camera_drops", 0) or 0)
    if tab_switches > 0:
        flags = [f for f in (agg_cv.get("proctoring_flags") or []) if f != "Clean session"]
        flags.append(f"Tab switch / window blur detected ({tab_switches}x)")
        agg_cv["proctoring_flags"] = flags
        agg_cv.setdefault("proctoring_evidence", []).append({
            "code": "tab_switches",
            "severity": "critical" if tab_switches >= 2 else "warning",
            "frames_observed": tab_switches,
            "total_frames": tab_switches,
            "verified_reason": f"Candidate left the interview tab/window {tab_switches} time(s) during the active session.",
        })
        if tab_switches >= 2:
            agg_cv["integrity_status"] = "FLAGGED"
        elif agg_cv.get("integrity_status") == "VERIFIED":
            agg_cv["integrity_status"] = "REVIEW_RECOMMENDED"
    if camera_drops > 0:
        flags = [f for f in (agg_cv.get("proctoring_flags") or []) if f != "Clean session"]
        flags.append(f"Camera interrupted ({camera_drops}x)")
        agg_cv["proctoring_flags"] = flags
        agg_cv.setdefault("proctoring_evidence", []).append({
            "code": "camera_drops",
            "severity": "critical",
            "frames_observed": camera_drops,
            "total_frames": camera_drops,
            "verified_reason": f"Live camera track stopped or disconnected {camera_drops} time(s) during the interview.",
        })
        agg_cv["integrity_status"] = "FLAGGED"
    agg_cv["tab_switches"] = tab_switches
    agg_cv["camera_drops"] = camera_drops
    agg_cv["mic_verified"] = bool(proctoring_events.get("mic_verified", False))

    nlp_snap = rec.get("nlp_snapshot") or {}
    nlp_norm = float(
        nlp_snap.get("final_score")
        if nlp_snap.get("final_score") is not None
        else (float(nlp_snap.get("fit_score") or 75.0) / 100.0)
    )

    final_verdict = calculate_multifactor_verdict(
        resume_nlp_score=max(0.0, min(1.0, nlp_norm)),
        spoken_answer_score=avg_spoken,
        visual_confidence_score=float(agg_cv.get("confidence_score") or 85.0),
        is_written_mode=is_written_mode,
        nlp_tier=nlp_snap.get("nlp_tier"),
        nlp_confidence_label=nlp_snap.get("nlp_confidence_label"),
        score_source=nlp_snap.get("score_source"),
        cv_metrics=agg_cv,
    )
    pre_pct = round(nlp_norm * 100, 1)
    final_verdict["pre_interview_nlp_score"] = pre_pct
    final_verdict["score_delta"] = round(final_verdict["final_hiring_score"] - pre_pct, 1)

    updated = job_service.store.save_interview_submission(
        token=token,
        responses=responses_eval,
        cv_metrics=agg_cv,
        final_verdict=final_verdict,
        recording_keys=recording_keys,
    )
    return {
        "status": "completed",
        "token": token,
        "candidate_name": rec.get("candidate_name"),
        "role_title": rec.get("role_title"),
        "responses": responses_eval,
        "cv_metrics": agg_cv,
        "final_verdict": final_verdict,
        "completed_at": updated.get("completed_at") if updated else None,
    }


@app.post("/interviews/{token}/submit")
async def submit_candidate_interview_endpoint(token: str, request: Request):
    rec = await job_service.store.run_async(job_service.store.get_interview_by_token, token)
    if not rec:
        return JSONResponse(status_code=404, content={"error": "Interview invitation not found"})
    if rec.get("status") == "completed":
        return JSONResponse(status_code=409, content={"error": "Interview already submitted."})

    try:
        dl = datetime.strptime(rec["deadline_iso"], "%Y-%m-%d %H:%M")
        if datetime.now() > dl:
            return JSONResponse(status_code=410, content={"error": "Interview invitation has expired"})
    except Exception:
        pass

    content_type = (request.headers.get("content-type") or "").lower()
    storage = get_storage_service()
    recording_keys: List[str] = []
    client_transcripts: List[str] = []
    is_written_mode = False
    proctoring_events: Dict[str, Any] = {}
    uploaded_videos = []

    if "application/json" in content_type:
        body = await request.json()
        client_transcripts = list(body.get("transcripts") or [])
        is_written_mode = bool(body.get("is_written", False))
        proctoring_events = dict(body.get("proctoring_events") or {})
        recording_keys = [str(k) for k in (body.get("recording_keys") or []) if k]
    else:
        form = await request.form()
        transcripts_raw = form.get("transcripts_json", "[]")
        try:
            client_transcripts = json.loads(transcripts_raw) if isinstance(transcripts_raw, str) else []
        except Exception:
            client_transcripts = []
        is_written_mode = str(form.get("is_written", "false")).lower() in ("true", "1", "yes")
        proctoring_raw = form.get("proctoring_events_json", "{}")
        try:
            proctoring_events = json.loads(proctoring_raw) if isinstance(proctoring_raw, str) else {}
        except Exception:
            proctoring_events = {}
        rk_raw = form.get("recording_keys_json", "[]")
        try:
            recording_keys = [str(k) for k in json.loads(rk_raw) if k]
        except Exception:
            recording_keys = []
        uploaded_videos = [v for _k, v in form.multi_items() if hasattr(v, "filename") and getattr(v, "filename", None)]

    if uploaded_videos and not is_written_mode:
        max_vid = get_max_video_bytes()
        for idx, vid in enumerate(uploaded_videos):
            fname = getattr(vid, "filename", None) or f"answer_{idx+1}.webm"
            vid_bytes = await stream_upload_with_limit(vid, max_bytes=max_vid)
            safe_name, mime = validate_and_inspect_upload(fname, vid_bytes, kind="video", max_bytes=max_vid)
            key = storage.build_key(purpose="recording", owner_scope=f"iv_{token[:12]}", filename=safe_name)
            storage.upload_bytes(key, vid_bytes, content_type=mime)
            recording_keys.append(key)

    if recording_keys and not is_written_mode:
        await job_service.store.run_async(job_service.store.mark_interview_processing, token, recording_keys)
        enqueued = False
        if get_redis_url() and os.getenv("DISABLE_ARQ_ENQUEUE", "").lower() not in ("1", "true", "yes"):
            try:
                from Backend.worker import enqueue_interview_submission_async

                enqueued = await enqueue_interview_submission_async(
                    token=token,
                    recording_keys=recording_keys,
                    client_transcripts=client_transcripts,
                    is_written_mode=is_written_mode,
                    proctoring_events=proctoring_events,
                )
            except Exception as exc:
                print(f"[Interview Submit] ARQ enqueue fallback: {exc}")

        if not enqueued:
            job_service.executor.submit(
                process_interview_submission_from_storage,
                token,
                recording_keys,
                client_transcripts,
                is_written_mode,
                proctoring_events,
            )
        return {
            "status": "processing",
            "token": token,
            "message": "Interview received and queued for AI + CV evaluation.",
        }

    return await anyio.to_thread.run_sync(
        lambda: _process_interview_submission(
            token, rec, [], client_transcripts, is_written_mode, proctoring_events, recording_keys
        )
    )


@app.post("/interviews/{token}/decision")
async def save_interview_decision_endpoint(
    token: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    await job_service.store.run_async(_require_interview_owner, token, current_user)
    data = await request.json()
    decision = str(data.get("decision") or "hold")
    notes = str(data.get("notes") or "")
    updated = await job_service.store.run_async(
        job_service.store.save_recruiter_interview_decision, token, decision, notes
    )
    return {"status": "saved", "token": token, "recruiter_decision": updated.get("recruiter_decision")}

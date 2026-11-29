from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

import shutil
import os
import random
import hashlib
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

from CV_Engine.main import analyze_camera
from CV_Engine.audio_transcriber import transcribe_audio_file
from CV_Engine.interview_evaluator import (
    generate_interview_question,
    generate_interview_questions,
    evaluate_spoken_answer,
    calculate_multifactor_verdict
)
from Backend.email_sender import (
    build_invite_email_text,
    build_invite_email_html,
    send_interview_invite_email,
    send_transactional_email,
)
from Backend.auth import (
    hash_password,
    verify_password,
    create_access_token,
    verify_access_token,
    create_password_reset_challenge,
    verify_password_reset_challenge,
)
from main import process_resumes
from NLP_Engine.jobs.job_service import JobService
import uuid
import json
from datetime import datetime, timedelta

job_service = JobService()   

app = FastAPI()

UPLOAD_FOLDER = "uploads"
RESUME_UPLOAD_FOLDER = os.getenv("RESUME_UPLOAD_FOLDER", os.path.join("uploads", "resumes"))
VIDEO_UPLOAD_FOLDER = os.getenv("VIDEO_UPLOAD_FOLDER", os.path.join("uploads", "recordings"))
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESUME_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIDEO_UPLOAD_FOLDER, exist_ok=True)

# For frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*","ngrok-skip-browser-warning"],
)

# Serve React SPA build at root with fallback to legacy index.html
@app.get("/")
def serve_frontend():
    react_index = os.path.join("static", "app", "index.html")
    target = react_index if os.path.isfile(react_index) else "index.html"
    return FileResponse(target, headers={
        "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0"
    })

@app.on_event("startup")
def _warm_nlp_models_async():
    """Warm heavy NLP singletons in a daemon thread so /health and / bind immediately."""
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("HV_SKIP_STARTUP_WARMUP") == "1":
        return
    import threading

    def _bg_warm():
        try:
            from NLP_Engine.model_singleton import get_model
            from NLP_Engine.skill_extractor import _ensure_nlp_and_matcher

            get_model()
            _ensure_nlp_and_matcher()
        except Exception as exc:
            print(f"[Startup Warmup] Non-fatal warning: {exc}")

    threading.Thread(target=_bg_warm, name="nlp-warmup", daemon=True).start()


@app.get("/health")
@app.get("/api/health")
def health_check():
    return {"status": "ok"}


# =============================================================================
# RECRUITER AUTHENTICATION API (Sign Up, Sign In, Session Check)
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
            content={"error": "Valid name, email, and password (min 6 characters) are required."}
        )
    if job_service.store.get_user_by_email(email):
        return JSONResponse(status_code=409, content={"error": "An account with this email already exists."})

    pw_hash, salt = hash_password(password)
    user = job_service.store.create_user(
        user_id=f"usr_{uuid.uuid4().hex[:12]}",
        name=name,
        email=email,
        company=company,
        password_hash=pw_hash,
        salt=salt,
    )
    token = create_access_token(user)
    return {
        "token": token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"], "company": user["company"]},
    }


@app.post("/auth/login")
async def auth_login_endpoint(request: Request):
    data = await request.json()
    email = str(data.get("email") or "").strip().lower()
    password = str(data.get("password") or "")

    user = job_service.store.get_user_by_email(email) if email else None
    if not user or not verify_password(password, user["password_hash"], user["salt"]):
        return JSONResponse(status_code=401, content={"error": "Invalid email or password."})

    token = create_access_token(user)
    return {
        "token": token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"], "company": user["company"]},
    }


@app.get("/auth/me")
async def auth_me_endpoint(request: Request):
    auth_hdr = request.headers.get("Authorization", "")
    token = auth_hdr.replace("Bearer ", "").strip() if auth_hdr.startswith("Bearer ") else ""
    payload = verify_access_token(token)
    if not payload:
        return JSONResponse(status_code=401, content={"error": "Invalid or expired session"})
    return {
        "user": {
            "id": payload["uid"],
            "name": payload["name"],
            "email": payload["email"],
            "company": payload.get("company", ""),
        }
    }


@app.post("/auth/forgot-password")
async def auth_forgot_password_endpoint(request: Request):
    data = await request.json()
    email = str(data.get("email") or "").strip().lower()
    if not email or "@" not in email:
        return JSONResponse(status_code=400, content={"error": "Please enter a valid work email address."})

    user = job_service.store.get_user_by_email(email)
    if not user:
        return {
            "status": "ok",
            "email_sent": False,
            "challenge_token": None,
            "message": "If an account exists for that email, reset instructions have been processed.",
        }

    code = f"{random.SystemRandom().randint(0, 999999):06d}"
    challenge_token = create_password_reset_challenge(email=email, code=code)
    email_res = send_transactional_email(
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

    client_host = (request.client.host if request.client else "") or ""
    is_local = client_host in ("127.0.0.1", "::1", "localhost", "testclient")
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
        resp["message"] = "Email delivery is not configured on this server (set RESEND_API_KEY or BREVO_API_KEY in Space Secrets)."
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

    user = job_service.store.get_user_by_email(email)
    if not user:
        return JSONResponse(status_code=404, content={"error": "Account not found."})

    pw_hash, salt = hash_password(new_password)
    updated = job_service.store.update_user_password(email, pw_hash, salt) or user
    token = create_access_token(updated)
    return {
        "status": "reset",
        "token": token,
        "user": {"id": updated["id"], "name": updated["name"], "email": updated["email"], "company": updated.get("company", "")},
    }

# Mount static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

questions = [
    "Tell me about yourself and walk us through your key technical projects.",
    "Why are you interested in this role and what makes you a strong fit?",
    "Describe a challenging architectural problem you encountered and how you solved it.",
    "How do you handle performance optimization, scaling, and database design?"
]

@app.post("/resume-scoring/")
@app.post("/process/")
@app.post("/process")
async def resume_endpoint(request: Request):
    form = await request.form()
    job_text = form.get("job_text", "")
    if isinstance(job_text, UploadFile):
        job_text = ""
    job_text = str(job_text or "").strip()

    if not job_text:
        return JSONResponse(
            status_code=400,
            content={"error": "Please enter a job description before scoring resumes."}
        )

    # Extract all uploaded file objects from form across all keys
    raw_files = [v for k, v in form.multi_items() if hasattr(v, "filename") and getattr(v, "filename", None)]
    
    # Deduplicate UploadFile objects by filename and content hash (reuse already-read bytes)
    upload_list = []
    seen_hashes = set()
    for f_obj in raw_files:
        filename = getattr(f_obj, "filename", None)
        if not filename:
            continue
        file_bytes = await f_obj.read()
        if not file_bytes and hasattr(f_obj.file, "seek"):
            f_obj.file.seek(0)
            file_bytes = f_obj.file.read()
        file_hash = (filename, hashlib.md5(file_bytes).hexdigest())
        if file_hash not in seen_hashes:
            seen_hashes.add(file_hash)
            upload_list.append((f_obj, file_bytes))

    if not upload_list:
        return {"error": "No resume files uploaded. Please select at least one PDF, DOCX, or TXT file."}

    print(f"[Backend] Received {len(upload_list)} uploaded file(s).")
    saved_paths = []
    for idx, (file_item, file_bytes) in enumerate(upload_list):
        raw_name = getattr(file_item, "filename", None) or f"resume_{idx+1}.pdf"
        base_name = os.path.basename(raw_name)
        safe_name = f"{idx+1}_{base_name}"
        resume_path = os.path.join(RESUME_UPLOAD_FOLDER, safe_name)

        with open(resume_path, "wb") as f:
            f.write(file_bytes)

        print(f"[Backend Upload] Saved {safe_name} ({len(file_bytes)} bytes)")
        saved_paths.append(resume_path)

    if not saved_paths:
        return {"error": "No valid resume files processed."}

    # Process all resumes through upgraded NLP Engine
    res_data = process_resumes(job_text, saved_paths, return_pool=True)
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
                    "message": "All uploaded files failed parsing."
                }
            )
        return {"error": "Resume processing failed"}

    top_cand = results[0]
    domain = top_cand.get("summary", {}).get("domain", "Engineering")
    cand_skills = list(top_cand.get("demonstrated_skills", {}).keys()) or top_cand.get("matched_required", [])
    dynamic_q = generate_interview_question(domain, cand_skills)

    payload = {
        "results": results,
        "ranked_candidates": results,
        "top_candidate": top_cand,
        "total_candidates": len(results),
        "nlp_analysis": top_cand,
        "question": dynamic_q
    }
    if pool_obj:
        payload["pool"] = pool_obj
        if pool_obj.get("parse_failures"):
            payload["parse_failures"] = pool_obj["parse_failures"]
    return payload

@app.get("/analyze-camera/")
@app.post("/analyze-video-interview/")
async def analyze_video_interview_endpoint(request: Request):
    form = await request.form()
    audio_file = form.get("audio")
    spoken_text = form.get("spoken_text", "")
    duration = int(form.get("duration", 15))
    resume_score = max(0.0, min(1.0, float(form.get("resume_score", 0.75))))
    question_text = str(form.get("question_text", "Describe a technical challenge you solved."))
    nlp_tier = form.get("nlp_tier")
    nlp_confidence_label = form.get("nlp_confidence_label")
    score_source = form.get("score_source")

    audio_path = None
    if hasattr(audio_file, "file"):
        audio_path = os.path.join(VIDEO_UPLOAD_FOLDER, "candidate_interview_audio.webm")
        with open(audio_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)

    is_written_flag = form.get("is_written")
    interview_mode = form.get("interview_mode")

    # Determine written mode: explicit parameter > duration==2 without audio > false
    if is_written_flag is not None:
        is_written_mode = str(is_written_flag).lower() in ("true", "1", "yes")
    elif interview_mode is not None:
        is_written_mode = (str(interview_mode).lower() == "written")
    else:
        is_written_mode = bool(spoken_text and len(str(spoken_text).strip()) > 0 and audio_file is None and str(form.get("duration", "")) == "2")

    # 1. Computer Vision Camera Gaze & Posture Analysis (skip opening server camera in written mode)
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
            "transcription_accuracy": 100.0
        }
    else:
        cv_results = analyze_camera(duration=duration, show_preview=False)
        stt_results = transcribe_audio_file(audio_path, fallback_text=spoken_text)

    # 3. Evaluate Spoken/Written Answer against Technical Question
    answer_eval = evaluate_spoken_answer(question_text, stt_results["transcript"])

    # 4. Aggregate Multi-Factor Signals (Resume + Spoken Answer + CV Visual)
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
        "multifactor_verdict": multifactor
    }

@app.post("/final-score/")
async def final_score(
    nlp_score: float,
    confidence_score: float,
    spoken_score: Optional[float] = 0.75,
    nlp_tier: Optional[str] = None,
    nlp_confidence_label: Optional[str] = None,
    score_source: Optional[str] = None
):
    res = calculate_multifactor_verdict(
        resume_nlp_score=max(0.0, min(1.0, float(nlp_score))),
        spoken_answer_score=spoken_score,
        visual_confidence_score=confidence_score,
        nlp_tier=nlp_tier,
        nlp_confidence_label=nlp_confidence_label,
        score_source=score_source
    )
    return res


# =============================================================================
# ASYNC BULK SCREENING JOBS API (Phase 3.1 - 3.7)
# =============================================================================

@app.post("/screen-jobs")
async def create_screen_job_endpoint(request: Request):
    form = await request.form()
    job_text = form.get("job_text", "")
    if isinstance(job_text, UploadFile):
        job_text = ""
    job_text = str(job_text or "").strip()

    if not job_text:
        return JSONResponse(
            status_code=400,
            content={"error": "Please enter a job description before scoring resumes."}
        )

    blind_mode = str(form.get("blind_mode", "false")).lower() in ("true", "1", "yes")

    hiring_brief_raw = form.get("hiring_brief")
    hiring_brief = None
    if hiring_brief_raw:
        try:
            hiring_brief = json.loads(hiring_brief_raw) if isinstance(hiring_brief_raw, str) else dict(hiring_brief_raw)
        except Exception:
            pass

    # Extract files
    raw_files = [v for k, v in form.multi_items() if hasattr(v, "filename") and getattr(v, "filename", None)]
    saved_paths = []
    for idx, f_obj in enumerate(raw_files):
        fname = getattr(f_obj, "filename", f"resume_{idx+1}.pdf")
        safe_name = f"job_upload_{idx+1}_{os.path.basename(fname)}"
        save_path = os.path.join(RESUME_UPLOAD_FOLDER, safe_name)
        file_bytes = await f_obj.read()
        with open(save_path, "wb") as f:
            f.write(file_bytes)
        saved_paths.append(save_path)

    if not saved_paths:
        return JSONResponse(status_code=400, content={"error": "No resume files uploaded."})

    job_id = job_service.create_screen_job(
        jd_text=job_text,
        file_paths=saved_paths,
        hiring_brief=hiring_brief,
        blind_mode=blind_mode
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "total_resumes": len(saved_paths),
        "blind_mode": blind_mode
    }


@app.get("/screen-jobs/{job_id}")
async def get_screen_job_status_endpoint(job_id: str):
    job = job_service.store.get_job(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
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
        "updated_at": job["updated_at"]
    }


@app.get("/screen-jobs/{job_id}/results")
async def get_screen_job_results_endpoint(job_id: str, blind_mode: Optional[bool] = None):
    results = job_service.get_job_results(job_id, blind_mode=blind_mode)
    if "error" in results:
        return JSONResponse(status_code=404, content=results)
    return results


@app.post("/screen-jobs/{job_id}/cancel")
async def cancel_screen_job_endpoint(job_id: str):
    job = job_service.store.get_job(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
    job_service.store.update_job_status(job_id, status="cancelled")
    return {"job_id": job_id, "status": "cancelled"}


@app.get("/screen-jobs/{job_id}/criteria")
async def get_job_criteria_endpoint(job_id: str):
    job = job_service.store.get_job(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
    return {
        "job_id": job_id,
        "criteria": job.get("criteria", [])
    }


@app.put("/screen-jobs/{job_id}/criteria")
async def update_job_criteria_endpoint(job_id: str, request: Request):
    data = await request.json()
    updates = data.get("criteria", [])
    res = job_service.reevaluate_criteria(job_id, updates)
    if "error" in res:
        return JSONResponse(status_code=404, content=res)
    return res


@app.post("/screen-jobs/{job_id}/actions")
async def save_recruiter_action_endpoint(job_id: str, request: Request):
    data = await request.json()
    candidate_id = data.get("candidate_id")
    action = data.get("action")  # shortlist, reject, follow_up
    reason_tag = data.get("reason_tag", "")
    notes = data.get("notes", "")

    if not candidate_id or not action:
        return JSONResponse(status_code=400, content={"error": "candidate_id and action required"})

    job_service.store.save_action(job_id, candidate_id, action, reason_tag, notes)
    return {"status": "success", "job_id": job_id, "candidate_id": candidate_id, "action": action}


@app.get("/screen-jobs/{job_id}/export")
async def export_job_leaderboard_endpoint(job_id: str, blind_mode: bool = False):
    csv_str = job_service.export_leaderboard_csv(job_id, blind_mode=blind_mode)
    from fastapi.responses import Response
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=leaderboard_{job_id}.csv"}
    )


@app.post("/screen-jobs/{job_id}/compare")
async def compare_candidates_endpoint(job_id: str, request: Request):
    data = await request.json()
    cids = data.get("candidate_ids", [])
    res = job_service.compare_candidates(job_id, cids)
    if "error" in res:
        return JSONResponse(status_code=400, content=res)
    return res


@app.post("/screen-jobs/{job_id}/reevaluate")
async def reevaluate_pending_endpoint(job_id: str):
    # Reevaluates pending or legacy fallback candidates when quota is available
    job = job_service.store.get_job(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "Job not found"})
    return {
        "job_id": job_id,
        "status": "reevaluated",
        "message": "Cached results reused; pending legacy candidates scheduled"
    }


# =============================================================================
# ASYNC AI INTERVIEW INVITATIONS & CANDIDATE PORTAL API
# =============================================================================

@app.post("/interviews/invite")
async def create_interview_invite_endpoint(request: Request):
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

    questions = generate_interview_questions(
        jd_text=jd_text,
        candidate_decision=decision_dict,
        resume_data=nlp_result,
        num_questions=int(data.get("num_questions") or 4),
    )

    token = uuid.uuid4().hex[:16]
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

    job_service.store.create_interview(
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
    email_status = send_interview_invite_email(
        to_email=candidate_email,
        subject=f"Interview Invitation: {role_title}",
        body_text=email_body,
        html_body=email_html,
    )

    return {
        "status": "invited",
        "token": token,
        "invite_url": invite_url,
        "deadline_iso": deadline_iso,
        "questions": questions,
        "email_sent": email_status.get("sent", False),
        "email_provider": email_status.get("provider", "none"),
        "email_error": email_status.get("error"),
        "email_preview": email_body,
    }


@app.get("/interviews/all")
async def list_all_interviews_endpoint():
    items = job_service.store.list_all_interviews(limit=50)
    return {"interviews": items}


@app.post("/interviews/seed-demo")
async def seed_demo_interviews_endpoint():
    inserted = job_service.store.seed_demo_interviews_if_empty(force=True)
    items = job_service.store.list_all_interviews(limit=50)
    return {"seeded": inserted, "interviews": items}


@app.get("/interviews/job/{job_id}")
async def list_job_interviews_endpoint(job_id: str):
    items = job_service.store.list_interviews_for_job(job_id)
    return {"job_id": job_id, "interviews": items}


@app.get("/interviews/{token}")
async def get_candidate_interview_endpoint(token: str):
    rec = job_service.store.get_interview_by_token(token)
    if not rec:
        return JSONResponse(status_code=404, content={"error": "Interview invitation not found"})

    try:
        dl = datetime.strptime(rec["deadline_iso"], "%Y-%m-%d %H:%M")
        if datetime.now() > dl and rec["status"] != "completed":
            return JSONResponse(status_code=410, content={"error": "Interview invitation has expired"})
    except Exception:
        pass

    job_service.store.mark_interview_started(token)
    # Candidate-safe payload only: never expose recruiter scores, tiers, or other candidates
    return {
        "token": rec["token"],
        "role_title": rec.get("role_title") or "Target Role",
        "candidate_name": rec.get("candidate_name") or "Candidate",
        "deadline_iso": rec["deadline_iso"],
        "status": rec["status"],
        "questions": rec.get("questions") or [],
    }


from concurrent.futures import ThreadPoolExecutor
import threading


def _process_interview_submission(
    token: str,
    rec: dict,
    saved_video_paths: list,
    client_transcripts: list,
    is_written_mode: bool,
    proctoring_events: dict,
):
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
    nlp_norm = float(nlp_snap.get("final_score") if nlp_snap.get("final_score") is not None else (float(nlp_snap.get("fit_score") or 75.0) / 100.0))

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
    rec = job_service.store.get_interview_by_token(token)
    if not rec:
        return JSONResponse(status_code=404, content={"error": "Interview invitation not found"})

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

    uploaded_videos = [v for k, v in form.multi_items() if hasattr(v, "filename") and getattr(v, "filename", None)]
    saved_video_paths = []
    for idx, vid in enumerate(uploaded_videos):
        ext = os.path.splitext(getattr(vid, "filename", "") or "answer.webm")[1] or ".webm"
        vpath = os.path.join(VIDEO_UPLOAD_FOLDER, f"interview_{token}_q{idx+1}{ext}")
        with open(vpath, "wb") as f_out:
            f_out.write(await vid.read())
        saved_video_paths.append(vpath)

    if saved_video_paths and not is_written_mode:
        job_service.store.mark_interview_processing(token)
        t = threading.Thread(
            target=_process_interview_submission,
            args=(token, rec, saved_video_paths, client_transcripts, is_written_mode, proctoring_events),
            daemon=True,
        )
        t.start()
        return {
            "status": "processing",
            "token": token,
            "message": "Interview received and queued for AI + CV evaluation.",
        }

    return _process_interview_submission(
        token, rec, saved_video_paths, client_transcripts, is_written_mode, proctoring_events
    )


@app.post("/interviews/{token}/decision")
async def save_interview_decision_endpoint(token: str, request: Request):
    rec = job_service.store.get_interview_by_token(token)
    if not rec:
        return JSONResponse(status_code=404, content={"error": "Interview not found"})
    data = await request.json()
    decision = str(data.get("decision") or "hold")
    notes = str(data.get("notes") or "")
    updated = job_service.store.save_recruiter_interview_decision(token, decision, notes)
    return {"status": "saved", "token": token, "recruiter_decision": updated.get("recruiter_decision")}

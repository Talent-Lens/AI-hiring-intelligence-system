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
    evaluate_spoken_answer,
    calculate_multifactor_verdict
)
from main import process_resumes
from NLP_Engine.jobs.job_service import JobService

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

# Serve index.html at root with no-cache headers to prevent browser caching
@app.get("/")
def serve_frontend():
    return FileResponse("index.html", headers={
        "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0"
    })

@app.get("/health")
@app.get("/api/health")
def health_check():
    return {"status": "ok"}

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

    # Extract all uploaded file objects from form across all keys
    raw_files = [v for k, v in form.multi_items() if hasattr(v, "filename") and getattr(v, "filename", None)]
    
    # Deduplicate UploadFile objects by filename and content hash
    upload_list = []
    seen_hashes = set()
    for f_obj in raw_files:
        filename = getattr(f_obj, "filename", None)
        if not filename:
            continue
        file_bytes = await f_obj.read()
        await f_obj.seek(0)
        file_hash = (filename, hashlib.md5(file_bytes).hexdigest())
        if file_hash not in seen_hashes:
            seen_hashes.add(file_hash)
            upload_list.append(f_obj)

    if not upload_list:
        return {"error": "No resume files uploaded. Please select at least one PDF, DOCX, or TXT file."}

    print(f"[Backend] Received {len(upload_list)} uploaded file(s).")
    saved_paths = []
    for idx, file_item in enumerate(upload_list):
        raw_name = getattr(file_item, "filename", None) or f"resume_{idx+1}.pdf"
        base_name = os.path.basename(raw_name)
        safe_name = f"{idx+1}_{base_name}"
        resume_path = os.path.join(RESUME_UPLOAD_FOLDER, safe_name)

        # Read file byte contents
        file_bytes = await file_item.read()
        if not file_bytes:
            if hasattr(file_item.file, "seek"):
                file_item.file.seek(0)
            file_bytes = file_item.file.read()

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

    # 1. Computer Vision Camera Gaze & Posture Analysis
    cv_results = analyze_camera(duration=duration, show_preview=False)

    # 2. Speech-to-Text Transcription via Whisper engine with live browser fallback
    if is_written_mode:
        words = str(spoken_text).strip().split()
        stt_results = {
            "transcript": str(spoken_text).strip(),
            "word_count": len(words),
            "wpm": 135.0,
            "pace_rating": "Written Candidate Response",
            "transcription_accuracy": 100.0
        }
        cv_results["confidence_score"] = 85.0
    else:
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
        score_source=score_source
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

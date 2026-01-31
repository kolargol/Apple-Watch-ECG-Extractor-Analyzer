#!/usr/bin/env python3
"""
ECG Analysis Web Application

A FastAPI-based web application for analyzing Apple Watch ECG PDFs.
Provides scientific-grade analysis using WFDB (PhysioNet) algorithms.
"""

import os
import sys
import uuid
import json
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from ecg_extractor import ECGExtractor, ECGData, save_to_json, save_to_csv, create_visualization
from ecg_analyzer import analyze_ecg, generate_report, ECGAnalysisResult, export_to_wfdb

# Configuration
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/tmp/ecg_uploads"))
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".pdf"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield
    # Shutdown
    pass


app = FastAPI(
    title="Apple Watch ECG Analyzer",
    description="Scientific ECG analysis for Apple Watch ECG PDF exports",
    version="1.0.0",
    lifespan=lifespan
)

# Static files and templates
WEBAPP_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=WEBAPP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=WEBAPP_DIR / "templates")


def validate_apple_watch_ecg(pdf_path: str) -> tuple[bool, str]:
    """
    Validate that the uploaded PDF is an Apple Watch ECG.
    
    Returns:
        Tuple of (is_valid, message)
    """
    try:
        import pymupdf
        doc = pymupdf.open(pdf_path)
        
        if len(doc) == 0:
            return False, "PDF has no pages"
        
        # Get text from first page
        text = doc[0].get_text().lower()
        doc.close()
        
        # Check for Apple Watch ECG indicators
        indicators = [
            ("mm/s" in text and "mm/mv" in text),  # ECG paper speed and amplitude
            ("hz" in text),  # Sampling frequency
            ("watch" in text or "apple" in text),  # Device reference
            ("bpm" in text),  # Heart rate
        ]
        
        # Check for ECG-related terms
        ecg_terms = ["ecg", "ekg", "electrocardiogram", "rhythm", "sinus", "bpm", 
                     "lead", "odprowadzenie", "rytm"]
        has_ecg_term = any(term in text for term in ecg_terms)
        
        if sum(indicators) >= 2 and has_ecg_term:
            return True, "Valid Apple Watch ECG detected"
        else:
            return False, "This does not appear to be an Apple Watch ECG PDF. Please upload an ECG PDF exported from the Apple Health app."
            
    except Exception as e:
        return False, f"Error validating PDF: {str(e)}"


def perform_analysis(pdf_path: str, output_dir: Path) -> Dict[str, Any]:
    """
    Perform complete ECG analysis.
    
    Args:
        pdf_path: Path to the uploaded PDF
        output_dir: Directory for output files
        
    Returns:
        Dictionary with analysis results
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Extract ECG data from PDF
    extractor = ECGExtractor(pdf_path)
    ecg_data = extractor.extract(resample=True)
    extractor.close()
    
    # Step 2: Save intermediate files
    base_name = "ecg"
    csv_path = output_dir / f"{base_name}.csv"
    json_path = output_dir / f"{base_name}.json"
    viz_path = output_dir / f"{base_name}.png"
    
    save_to_csv(ecg_data, str(csv_path))
    save_to_json(ecg_data, str(json_path))
    create_visualization(ecg_data, str(viz_path))
    
    # Step 3: Perform WFDB analysis
    import numpy as np
    time_s = np.array(ecg_data.time_seconds)
    voltage_mv = np.array(ecg_data.voltage_mv)
    
    analysis_result = analyze_ecg(
        time_s=time_s,
        voltage_mv=voltage_mv,
        patient_name=ecg_data.metadata.patient_name,
        recording_date=ecg_data.metadata.recording_date,
        device_rhythm=ecg_data.metadata.rhythm_classification,
        device_bpm=ecg_data.metadata.average_bpm,
        sampling_rate=ecg_data.metadata.sampling_rate_hz,
        lead=ecg_data.metadata.lead
    )
    
    # Step 4: Generate report
    report_text = generate_report(analysis_result)
    report_path = output_dir / "report.txt"
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    # Step 5: Export to WFDB format
    try:
        wfdb_path = output_dir / "ecg_wfdb"
        export_to_wfdb(time_s, voltage_mv, str(wfdb_path),
                      patient_name=ecg_data.metadata.patient_name,
                      sampling_rate=ecg_data.metadata.sampling_rate_hz)
        wfdb_available = True
    except Exception:
        wfdb_available = False
    
    # Build response
    return {
        "success": True,
        "metadata": {
            "patient_name": ecg_data.metadata.patient_name,
            "recording_date": ecg_data.metadata.recording_date,
            "device": ecg_data.metadata.device,
            "lead": ecg_data.metadata.lead,
            "sampling_rate_hz": ecg_data.metadata.sampling_rate_hz,
        },
        "recording": {
            "duration_seconds": ecg_data.duration_seconds,
            "num_samples": ecg_data.num_samples,
            "device_rhythm": ecg_data.metadata.rhythm_classification,
            "device_bpm": ecg_data.metadata.average_bpm,
        },
        "analysis": {
            "calculated_bpm": analysis_result.calculated_bpm,
            "num_beats": analysis_result.num_beats,
            "rhythm_regularity": analysis_result.rhythm_regularity,
            "rhythm_assessment": analysis_result.rhythm_assessment,
            "premature_beats": analysis_result.premature_beats,
        },
        "hrv": {
            "rr_mean_ms": analysis_result.rr_mean_ms,
            "rr_min_ms": analysis_result.rr_min_ms,
            "rr_max_ms": analysis_result.rr_max_ms,
            "sdnn_ms": analysis_result.hrv_sdnn_ms,
            "rmssd_ms": analysis_result.hrv_rmssd_ms,
            "pnn50": analysis_result.hrv_pnn50,
        },
        "signal_quality": {
            "quality": analysis_result.signal_quality,
            "baseline_wander": analysis_result.baseline_wander,
            "noise_level": analysis_result.noise_level,
        },
        "waveform": {
            "avg_qrs_amplitude_mv": analysis_result.avg_qrs_amplitude_mv,
            "avg_rr_interval_ms": analysis_result.avg_rr_interval_ms,
            "rr_intervals_ms": analysis_result.rr_intervals_ms[:20],  # First 20 for display
        },
        "clinical": {
            "flags": analysis_result.clinical_flags,
            "recommendations": analysis_result.recommendations,
        },
        "neurokit": {
            "ecg_quality": analysis_result.neurokit.ecg_quality if analysis_result.neurokit else 0.0,
            "quality_label": analysis_result.neurokit.quality_label if analysis_result.neurokit else "",
            "rpeaks_count": analysis_result.neurokit.rpeaks_count if analysis_result.neurokit else 0,
            "hr_mean": analysis_result.neurokit.hr_mean if analysis_result.neurokit else 0.0,
            "hr_std": analysis_result.neurokit.hr_std if analysis_result.neurokit else 0.0,
            "hr_min": analysis_result.neurokit.hr_min if analysis_result.neurokit else 0.0,
            "hr_max": analysis_result.neurokit.hr_max if analysis_result.neurokit else 0.0,
            "hrv_sdnn": analysis_result.neurokit.hrv_sdnn if analysis_result.neurokit else 0.0,
            "hrv_rmssd": analysis_result.neurokit.hrv_rmssd if analysis_result.neurokit else 0.0,
            "hrv_pnn50": analysis_result.neurokit.hrv_pnn50 if analysis_result.neurokit else 0.0,
            "hrv_lf": analysis_result.neurokit.hrv_lf if analysis_result.neurokit else 0.0,
            "hrv_hf": analysis_result.neurokit.hrv_hf if analysis_result.neurokit else 0.0,
            "hrv_lf_hf_ratio": analysis_result.neurokit.hrv_lf_hf_ratio if analysis_result.neurokit else 0.0,
            "hrv_vlf": analysis_result.neurokit.hrv_vlf if analysis_result.neurokit else 0.0,
            "p_wave_count": analysis_result.neurokit.p_wave_count if analysis_result.neurokit else 0,
            "t_wave_count": analysis_result.neurokit.t_wave_count if analysis_result.neurokit else 0,
            "analysis_summary": analysis_result.neurokit.analysis_summary if analysis_result.neurokit else "",
        } if analysis_result.neurokit else None,
        "files": {
            "visualization": "ecg.png",
            "csv": "ecg.csv",
            "json": "ecg.json",
            "report": "report.txt",
            "wfdb_available": wfdb_available,
        },
        "report_text": report_text,
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main page."""
    return templates.TemplateResponse(request, "index.html")


@app.post("/api/analyze")
async def analyze_ecg_upload(file: UploadFile = File(...)):
    """
    Upload and analyze an Apple Watch ECG PDF.
    
    Returns complete analysis results including:
    - Heart rate and rhythm analysis
    - HRV metrics (SDNN, RMSSD, pNN50)
    - Signal quality assessment
    - Clinical findings and recommendations
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid file type. Only PDF files are accepted."
        )
    
    # Check file size
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)} MB."
        )
    
    # Create unique analysis directory
    analysis_id = str(uuid.uuid4())
    analysis_dir = UPLOAD_DIR / analysis_id
    analysis_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Save uploaded file
        pdf_path = analysis_dir / "upload.pdf"
        with open(pdf_path, "wb") as f:
            f.write(contents)
        
        # Validate it's an Apple Watch ECG
        is_valid, message = validate_apple_watch_ecg(str(pdf_path))
        if not is_valid:
            shutil.rmtree(analysis_dir)
            raise HTTPException(status_code=400, detail=message)
        
        # Perform analysis
        results = perform_analysis(str(pdf_path), analysis_dir)
        results["analysis_id"] = analysis_id
        
        return JSONResponse(content=results)
        
    except HTTPException:
        raise
    except Exception as e:
        # Clean up on error
        if analysis_dir.exists():
            shutil.rmtree(analysis_dir)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/api/files/{analysis_id}/{filename}")
async def get_analysis_file(analysis_id: str, filename: str):
    """Download an analysis file."""
    # Validate analysis_id format (UUID)
    try:
        uuid.UUID(analysis_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid analysis ID")
    
    # Validate filename
    allowed_files = {"ecg.png", "ecg.csv", "ecg.json", "report.txt", 
                     "ecg_wfdb.dat", "ecg_wfdb.hea"}
    if filename not in allowed_files:
        raise HTTPException(status_code=400, detail="Invalid filename")
    
    file_path = UPLOAD_DIR / analysis_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    # Determine media type
    media_types = {
        ".png": "image/png",
        ".csv": "text/csv",
        ".json": "application/json",
        ".txt": "text/plain",
        ".dat": "application/octet-stream",
        ".hea": "text/plain",
    }
    media_type = media_types.get(Path(filename).suffix, "application/octet-stream")
    
    return FileResponse(file_path, media_type=media_type, filename=filename)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

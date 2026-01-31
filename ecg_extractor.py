#!/usr/bin/env python3
"""
ECG Data Extractor for Apple Watch ECG PDFs

This tool extracts ECG waveform data from Apple Watch ECG PDF exports,
converting the vector graphics into usable time-series data for automated
analysis by systems like LLMs.

Features:
- Extracts raw ECG signal from PDF vector graphics
- Reconstructs time-series data at original 512 Hz sampling rate
- Exports data in multiple formats (CSV, JSON, NumPy)
- Generates visualization for verification
- Creates LLM-friendly analysis summary
"""

import json
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional
import numpy as np

try:
    import pymupdf
except ImportError:
    print("Please install pymupdf: pip install pymupdf")
    exit(1)


@dataclass
class ECGMetadata:
    """Metadata extracted from ECG PDF"""
    patient_name: str = ""
    birth_date: str = ""
    recording_date: str = ""
    rhythm_classification: str = ""
    average_bpm: int = 0
    sampling_rate_hz: int = 512
    paper_speed_mm_s: float = 25.0
    amplitude_mm_mv: float = 10.0
    lead: str = "I"
    device: str = ""
    ios_version: str = ""
    watchos_version: str = ""
    algorithm_version: str = ""
    notes: str = ""


@dataclass
class ECGData:
    """Complete ECG data structure"""
    metadata: ECGMetadata
    time_seconds: List[float]
    voltage_mv: List[float]
    raw_points: List[Tuple[float, float]]  # (x, y) coordinates from PDF
    duration_seconds: float = 0.0
    num_samples: int = 0


class ECGExtractor:
    """Extracts ECG data from Apple Watch PDF exports"""
    
    # Apple Watch ECG PDFs use a specific red color for the trace
    ECG_COLOR_THRESHOLD = 0.1
    ECG_RED_TARGET = (0.804, 0.039, 0.125)  # RGB values for ECG trace
    
    def __init__(self, pdf_path: str):
        self.pdf_path = Path(pdf_path)
        self.doc = pymupdf.open(str(self.pdf_path))
        self.page = self.doc[0]
        self._point_baselines = {}  # Will be populated during extraction
        
    def _parse_metadata(self) -> ECGMetadata:
        """Extract metadata from PDF text content"""
        text = self.page.get_text()
        lines = text.strip().split('\n')
        
        metadata = ECGMetadata()
        
        # Parse the text content
        for i, line in enumerate(lines):
            line = line.strip()
            
            # First line is usually patient name
            if i == 0:
                metadata.patient_name = line
                
            # Look for birth date
            if "Data urodzenia:" in line or "Date of Birth:" in line or "DOB:" in line:
                metadata.birth_date = line.split(":")[-1].strip() if ":" in line else ""
                
            # Look for recording date
            if "Zarejestrowano" in line or "Recorded" in line:
                metadata.recording_date = line
                
            # Look for rhythm classification
            if "Rytm zatokowy" in line or "Sinus Rhythm" in line:
                metadata.rhythm_classification = "Sinus Rhythm"
            elif "migotanie przedsionków" in line or "AFib" in line or "atrial fibrillation" in line.lower():
                metadata.rhythm_classification = "Atrial Fibrillation"
            elif "Inconclusive" in line or "Niejednoznaczny" in line:
                metadata.rhythm_classification = "Inconclusive"
                
            # Look for BPM (handle both "BPM 59" and "59 BPM" formats)
            if "BPM" in line:
                import re
                # Try "BPM XX" format first (Polish)
                bpm_match = re.search(r'BPM\s*(\d+)', line)
                if not bpm_match:
                    # Try "XX BPM" format (English)
                    bpm_match = re.search(r'(\d+)\s*BPM', line)
                if bpm_match:
                    metadata.average_bpm = int(bpm_match.group(1))
                    
            # Look for technical parameters
            if "mm/s" in line and "mm/mV" in line:
                # Parse line like: "25 mm/s, 10 mm/mV, Odprowadzenie I, 512 Hz, iOS 26.2, watchOS 26.2, Watch7,1"
                parts = line.split(',')
                for part in parts:
                    part = part.strip()
                    if "mm/s" in part:
                        try:
                            metadata.paper_speed_mm_s = float(part.replace("mm/s", "").strip())
                        except:
                            pass
                    elif "mm/mV" in part:
                        try:
                            metadata.amplitude_mm_mv = float(part.replace("mm/mV", "").strip())
                        except:
                            pass
                    elif "Hz" in part:
                        try:
                            metadata.sampling_rate_hz = int(part.replace("Hz", "").strip())
                        except:
                            pass
                    elif "iOS" in part:
                        metadata.ios_version = part.strip()
                    elif "watchOS" in part:
                        metadata.watchos_version = part.strip()
                    elif "Watch" in part:
                        metadata.device = part.strip()
                    elif "Odprowadzenie" in part or "Lead" in part:
                        metadata.lead = part.replace("Odprowadzenie", "").replace("Lead", "").strip()
                    elif "Wersja algorytmu" in part or "Algorithm" in part:
                        metadata.algorithm_version = part.strip()
                        
            # Capture additional notes
            if "Ten zapis" in line or "This recording" in line:
                metadata.notes = line
                
        return metadata
    
    def _is_ecg_color(self, color: Tuple[float, ...]) -> bool:
        """Check if the color matches the ECG trace color (red)"""
        if len(color) < 3:
            return False
        
        # Check if it's close to the target red color
        r, g, b = color[0], color[1], color[2]
        target_r, target_g, target_b = self.ECG_RED_TARGET
        
        distance = ((r - target_r)**2 + (g - target_g)**2 + (b - target_b)**2) ** 0.5
        return distance < self.ECG_COLOR_THRESHOLD
    
    def _extract_ecg_points(self) -> List[Tuple[float, float]]:
        """Extract raw ECG trace points from PDF vector graphics, handling multiple rows"""
        drawings = self.page.get_drawings()
        
        # First pass: collect all ECG drawing points with their raw coordinates
        all_ecg_points = []
        for drawing in drawings:
            color = drawing.get('color', (0, 0, 0))
            if not self._is_ecg_color(color):
                continue
            
            # Extract all points from this drawing
            items = drawing.get('items', [])
            for item in items:
                if item[0] == 'l':  # Line segment
                    start_point = item[1]
                    end_point = item[2]
                    all_ecg_points.append((float(start_point.x), float(start_point.y)))
                    all_ecg_points.append((float(end_point.x), float(end_point.y)))
        
        if not all_ecg_points:
            return []
        
        # Remove duplicates
        all_ecg_points = list(set(all_ecg_points))
        
        # Find row boundaries by looking for gaps in Y coordinates
        y_values = sorted(set([round(p[1], 0) for p in all_ecg_points]))
        
        # Find gaps > 30 points (row boundaries)
        row_boundaries = [y_values[0] - 1]  # Start before first Y
        for i in range(len(y_values) - 1):
            if y_values[i+1] - y_values[i] > 30:
                row_boundaries.append((y_values[i] + y_values[i+1]) / 2)
        row_boundaries.append(y_values[-1] + 1)  # End after last Y
        
        # Assign each point to a row based on Y coordinate
        def get_row_id(y):
            for i in range(len(row_boundaries) - 1):
                if row_boundaries[i] < y <= row_boundaries[i+1]:
                    return i
            return len(row_boundaries) - 2
        
        # Group points by row
        rows = {}
        for x, y in all_ecg_points:
            row_id = get_row_id(y)
            if row_id not in rows:
                rows[row_id] = []
            rows[row_id].append((x, y))
        
        if not rows:
            return []
        
        # Sort row IDs
        sorted_row_ids = sorted(rows.keys())
        
        # Process each row
        processed_points = []
        cumulative_time_offset = 0.0
        
        # Points per second: 70 (2.8 points/mm * 25 mm/s)
        POINTS_PER_SECOND = 70.0
        
        for row_id in sorted_row_ids:
            row_points = rows[row_id]
            
            # Sort by X within row
            row_points = sorted(row_points, key=lambda p: p[0])
            
            if not row_points:
                continue
            
            x_min = min(p[0] for p in row_points)
            x_max = max(p[0] for p in row_points)
            
            # Calculate baseline Y for this row (median Y - the isoelectric line)
            y_baseline = np.median([p[1] for p in row_points])
            
            # Row duration in seconds
            row_duration = (x_max - x_min) / POINTS_PER_SECOND
            
            for x, y in row_points:
                # Convert X to time within this row
                time_in_row = (x - x_min) / POINTS_PER_SECOND
                total_time = cumulative_time_offset + time_in_row
                
                # Store with baseline for voltage conversion
                processed_points.append((total_time, y, y_baseline))
            
            # Move to next row
            cumulative_time_offset += row_duration
        
        # Sort by time
        processed_points.sort(key=lambda p: p[0])
        
        # Remove time duplicates (keep first)
        seen_times = set()
        unique_points = []
        for t, y, baseline in processed_points:
            t_key = round(t, 4)
            if t_key not in seen_times:
                seen_times.add(t_key)
                unique_points.append((t, y, baseline))
        
        # Store baselines for voltage conversion
        self._point_baselines = {round(p[0], 4): p[2] for p in unique_points}
        
        # Return (time, y) pairs - time is already in seconds
        return [(p[0], p[1]) for p in unique_points]
    
    def _convert_to_time_voltage(self, raw_points: List[Tuple[float, float]], 
                                  metadata: ECGMetadata) -> Tuple[List[float], List[float]]:
        """
        Convert PDF coordinates to time (seconds) and voltage (mV)
        
        The raw_points now contain (time_seconds, y_pdf_coordinate) pairs
        where time is already calculated during extraction.
        
        Y to voltage conversion:
        - PDF Y is inverted (increases downward)
        - 1 mV = 10 mm = 28.35 points (standard ECG calibration)
        """
        if not raw_points:
            return [], []
        
        # Points per mV: 10mm * 2.835 points/mm = 28.35 points
        POINTS_PER_MV = 28.35
        
        time_seconds = []
        voltage_mv = []
        
        for t, y in raw_points:
            # Get per-point baseline (stored during extraction)
            t_key = round(t, 4)
            y_baseline = self._point_baselines.get(t_key, np.median([p[1] for p in raw_points]))
            
            # Y to voltage: distance from baseline, inverted, scaled
            # Note: PDF Y increases downward, ECG voltage increases upward
            voltage = -(y - y_baseline) / POINTS_PER_MV
            
            time_seconds.append(round(t, 6))
            voltage_mv.append(round(voltage, 6))
            
        return time_seconds, voltage_mv
    
    def _resample_to_uniform(self, time_seconds: List[float], voltage_mv: List[float],
                             target_hz: int) -> Tuple[List[float], List[float]]:
        """Resample to uniform time intervals at the specified sampling rate"""
        if not time_seconds or len(time_seconds) < 2:
            return [], []
            
        from scipy import interpolate
        
        # Remove duplicate time points (keep first occurrence)
        unique_times = []
        unique_voltages = []
        last_time = None
        for t, v in zip(time_seconds, voltage_mv):
            if last_time is None or t > last_time + 1e-9:
                unique_times.append(t)
                unique_voltages.append(v)
                last_time = t
        
        if len(unique_times) < 2:
            return time_seconds, voltage_mv
        
        # Create interpolation function
        f = interpolate.interp1d(unique_times, unique_voltages, kind='linear', 
                                  fill_value='extrapolate')
        
        # Generate uniform time points
        duration = max(unique_times) - min(unique_times)
        num_samples = int(duration * target_hz)
        
        uniform_time = np.linspace(min(unique_times), max(unique_times), num_samples)
        uniform_voltage = f(uniform_time)
        
        return uniform_time.tolist(), uniform_voltage.tolist()
    
    def extract(self, resample: bool = True) -> ECGData:
        """Extract complete ECG data from the PDF"""
        # Get metadata
        metadata = self._parse_metadata()
        
        # Extract raw points
        raw_points = self._extract_ecg_points()
        
        # Convert to time and voltage
        time_seconds, voltage_mv = self._convert_to_time_voltage(raw_points, metadata)
        
        # Optionally resample to uniform intervals
        if resample and time_seconds:
            time_seconds, voltage_mv = self._resample_to_uniform(
                time_seconds, voltage_mv, metadata.sampling_rate_hz
            )
        
        # Calculate duration
        duration = max(time_seconds) - min(time_seconds) if time_seconds else 0
        
        return ECGData(
            metadata=metadata,
            time_seconds=time_seconds,
            voltage_mv=voltage_mv,
            raw_points=raw_points,
            duration_seconds=round(duration, 3),
            num_samples=len(time_seconds)
        )
    
    def close(self):
        """Close the PDF document"""
        self.doc.close()


def save_to_csv(ecg_data: ECGData, output_path: str):
    """Save ECG data to CSV format"""
    with open(output_path, 'w') as f:
        # Write metadata as comments
        f.write(f"# Patient: {ecg_data.metadata.patient_name}\n")
        f.write(f"# Recording Date: {ecg_data.metadata.recording_date}\n")
        f.write(f"# Rhythm: {ecg_data.metadata.rhythm_classification}\n")
        f.write(f"# Average BPM: {ecg_data.metadata.average_bpm}\n")
        f.write(f"# Sampling Rate: {ecg_data.metadata.sampling_rate_hz} Hz\n")
        f.write(f"# Duration: {ecg_data.duration_seconds} seconds\n")
        f.write(f"# Samples: {ecg_data.num_samples}\n")
        f.write(f"# Lead: {ecg_data.metadata.lead}\n")
        f.write("#\n")
        f.write("time_seconds,voltage_mv\n")
        
        for t, v in zip(ecg_data.time_seconds, ecg_data.voltage_mv):
            f.write(f"{t:.6f},{v:.6f}\n")


def save_to_json(ecg_data: ECGData, output_path: str, include_raw: bool = False):
    """Save ECG data to JSON format (LLM-friendly)"""
    
    # Detect R-peaks and calculate HRV
    voltage = np.array(ecg_data.voltage_mv)
    time = np.array(ecg_data.time_seconds)
    r_peaks, hr_stats = detect_r_peaks(voltage, ecg_data.metadata.sampling_rate_hz)
    
    data = {
        "metadata": asdict(ecg_data.metadata),
        "signal": {
            "duration_seconds": ecg_data.duration_seconds,
            "num_samples": ecg_data.num_samples,
            "sampling_rate_hz": ecg_data.metadata.sampling_rate_hz,
            "time_seconds": ecg_data.time_seconds,
            "voltage_mv": ecg_data.voltage_mv,
        },
        "detected_features": {
            "r_peak_indices": r_peaks.tolist() if len(r_peaks) > 0 else [],
            "r_peak_times_s": [round(time[i], 4) for i in r_peaks] if len(r_peaks) > 0 else [],
            "heart_rate_stats": hr_stats,
        },
        "analysis_hints": {
            "description": "ECG Lead I recording from Apple Watch",
            "voltage_unit": "millivolts (mV)",
            "time_unit": "seconds",
            "normal_ranges": {
                "heart_rate_bpm": "60-100",
                "pr_interval_ms": "120-200",
                "qrs_duration_ms": "80-120",
                "qt_interval_ms": "350-450",
            },
            "what_to_look_for": [
                "P waves (atrial depolarization) - should precede each QRS",
                "QRS complexes (ventricular depolarization) - should be narrow and regular",
                "T waves (ventricular repolarization) - should follow QRS",
                "R-R interval regularity - irregular may indicate arrhythmia",
                "ST segment - elevation/depression may indicate ischemia",
                "Baseline wandering or noise",
                "Premature beats (PACs, PVCs)",
            ]
        }
    }
    
    if include_raw:
        data["raw_points"] = ecg_data.raw_points
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)


def save_to_numpy(ecg_data: ECGData, output_path: str):
    """Save ECG data to NumPy format"""
    np.savez(output_path,
             time_seconds=np.array(ecg_data.time_seconds),
             voltage_mv=np.array(ecg_data.voltage_mv),
             sampling_rate=ecg_data.metadata.sampling_rate_hz,
             duration=ecg_data.duration_seconds)


def detect_r_peaks(voltage: np.ndarray, sampling_rate: int) -> Tuple[np.ndarray, dict]:
    """
    R-peak detection using adaptive threshold and refractory period.
    Returns peak indices and heart rate statistics.
    """
    from scipy.signal import find_peaks
    from scipy.ndimage import uniform_filter1d
    
    # Smooth the signal slightly to reduce noise
    smoothed = uniform_filter1d(voltage, size=5)
    
    # Use a higher threshold for R peaks (they are the tallest peaks)
    # R peaks are typically > mean + 2.5 * std
    threshold = np.mean(smoothed) + 2.5 * np.std(smoothed)
    
    # Minimum distance between R peaks: physiological minimum is ~200ms (300 BPM)
    # Use 400ms (150 BPM max) for better accuracy with Apple Watch data
    min_distance = int(0.4 * sampling_rate)
    
    # First pass: find all candidate peaks above threshold
    peaks, properties = find_peaks(smoothed, height=threshold, distance=min_distance, prominence=0.1)
    
    if len(peaks) < 2:
        # Try with lower threshold if no peaks found
        threshold = np.mean(smoothed) + 1.5 * np.std(smoothed)
        peaks, properties = find_peaks(smoothed, height=threshold, distance=min_distance, prominence=0.05)
    
    if len(peaks) < 2:
        return peaks, {"heart_rate_bpm": 0, "rr_intervals_ms": [], "hrv_sdnn_ms": 0, "num_beats": len(peaks)}
    
    # Second pass: refine by keeping only the tallest peaks within each cardiac cycle
    # Expected R-R interval for 40-150 BPM is 400-1500ms
    refined_peaks = []
    i = 0
    while i < len(peaks):
        current_peak = peaks[i]
        current_height = smoothed[current_peak]
        
        # Look ahead within a 600ms window to see if there's a taller peak
        window_end = current_peak + int(0.6 * sampling_rate)
        candidates = [current_peak]
        heights = [current_height]
        
        j = i + 1
        while j < len(peaks) and peaks[j] < window_end:
            candidates.append(peaks[j])
            heights.append(smoothed[peaks[j]])
            j += 1
        
        # Keep the tallest peak in this window
        best_idx = np.argmax(heights)
        refined_peaks.append(candidates[best_idx])
        
        # Move to next window
        i = j if j > i else i + 1
    
    peaks = np.array(refined_peaks)
    
    if len(peaks) < 2:
        return peaks, {"heart_rate_bpm": 0, "rr_intervals_ms": [], "hrv_sdnn_ms": 0, "num_beats": len(peaks)}
    
    # Calculate R-R intervals
    rr_intervals = np.diff(peaks) / sampling_rate * 1000  # in ms
    
    # Filter out physiologically implausible intervals (< 300ms or > 2000ms)
    valid_rr = rr_intervals[(rr_intervals >= 300) & (rr_intervals <= 2000)]
    
    if len(valid_rr) == 0:
        valid_rr = rr_intervals
    
    # Calculate heart rate statistics
    mean_rr = np.mean(valid_rr)
    hr_bpm = 60000 / mean_rr if mean_rr > 0 else 0
    
    # HRV metrics
    sdnn = np.std(valid_rr)  # Standard deviation of RR intervals
    rmssd = np.sqrt(np.mean(np.diff(valid_rr)**2)) if len(valid_rr) > 1 else 0
    
    stats = {
        "num_beats": len(peaks),
        "heart_rate_bpm": round(hr_bpm, 1),
        "rr_intervals_ms": [round(rr, 1) for rr in rr_intervals.tolist()],
        "rr_mean_ms": round(mean_rr, 1),
        "rr_min_ms": round(np.min(valid_rr), 1),
        "rr_max_ms": round(np.max(valid_rr), 1),
        "hrv_sdnn_ms": round(sdnn, 1),
        "hrv_rmssd_ms": round(rmssd, 1),
        "rhythm_regularity": "regular" if sdnn < 50 else ("slightly irregular" if sdnn < 100 else "irregular")
    }
    
    return peaks, stats


def create_visualization(ecg_data: ECGData, output_path: str):
    """Create a visualization of the ECG waveform"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available for visualization")
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 8))
    
    # Full ECG trace
    ax1 = axes[0]
    ax1.plot(ecg_data.time_seconds, ecg_data.voltage_mv, 'r-', linewidth=0.8)
    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('Voltage (mV)')
    ax1.set_title(f'ECG Recording - {ecg_data.metadata.patient_name}\n'
                  f'Rhythm: {ecg_data.metadata.rhythm_classification}, '
                  f'BPM: {ecg_data.metadata.average_bpm}')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    
    # First 5 seconds zoomed
    ax2 = axes[1]
    mask = [t <= 5.0 for t in ecg_data.time_seconds]
    time_5s = [t for t, m in zip(ecg_data.time_seconds, mask) if m]
    voltage_5s = [v for v, m in zip(ecg_data.voltage_mv, mask) if m]
    
    if time_5s:
        ax2.plot(time_5s, voltage_5s, 'r-', linewidth=1.0)
        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('Voltage (mV)')
        ax2.set_title('First 5 seconds (zoomed)')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_llm_analysis_prompt(ecg_data: ECGData) -> str:
    """Generate a prompt for LLM-based ECG analysis"""
    
    # Calculate some basic statistics
    voltage = np.array(ecg_data.voltage_mv)
    time = np.array(ecg_data.time_seconds)
    
    # Detect R-peaks and get HRV stats
    r_peaks, hr_stats = detect_r_peaks(voltage, ecg_data.metadata.sampling_rate_hz)
    r_peak_times = [round(time[i], 3) for i in r_peaks] if len(r_peaks) > 0 else []
    
    # Basic statistics
    stats = {
        "mean_voltage": round(float(np.mean(voltage)), 4),
        "std_voltage": round(float(np.std(voltage)), 4),
        "min_voltage": round(float(np.min(voltage)), 4),
        "max_voltage": round(float(np.max(voltage)), 4),
        "voltage_range": round(float(np.max(voltage) - np.min(voltage)), 4),
    }
    
    # Create subsampled data for visualization (every Nth point to get ~500 points)
    subsample_factor = max(1, len(voltage) // 500)
    subsampled_time = time[::subsample_factor].tolist()
    subsampled_voltage = voltage[::subsample_factor].tolist()
    
    # Create beat-by-beat data (3 beats for detailed analysis)
    beat_segments = []
    if len(r_peaks) >= 4:
        for i in range(min(3, len(r_peaks) - 1)):
            start_idx = max(0, r_peaks[i] - int(0.1 * ecg_data.metadata.sampling_rate_hz))
            end_idx = min(len(voltage), r_peaks[i+1] + int(0.1 * ecg_data.metadata.sampling_rate_hz))
            beat_time = (time[start_idx:end_idx] - time[r_peaks[i]]).tolist()
            beat_voltage = voltage[start_idx:end_idx].tolist()
            beat_segments.append({
                "beat_number": i + 1,
                "r_peak_time": round(time[r_peaks[i]], 3),
                "time_relative_to_r_ms": [round(t * 1000, 1) for t in beat_time],
                "voltage_mv": [round(v, 4) for v in beat_voltage]
            })
    
    prompt = f"""# ECG Analysis Request

## Patient Information
- Name: {ecg_data.metadata.patient_name}
- Recording Date: {ecg_data.metadata.recording_date}
- Device: Apple Watch ({ecg_data.metadata.device})

## Recording Parameters
- Lead: {ecg_data.metadata.lead}
- Sampling Rate: {ecg_data.metadata.sampling_rate_hz} Hz
- Duration: {ecg_data.duration_seconds} seconds
- Total Samples: {ecg_data.num_samples}

## Device Classification
- Rhythm: {ecg_data.metadata.rhythm_classification}
- Average Heart Rate: {ecg_data.metadata.average_bpm} BPM

## Automated Detection Results
### R-Peak Detection
- Number of beats detected: {hr_stats.get('num_beats', 0)}
- Calculated heart rate: {hr_stats.get('heart_rate_bpm', 0)} BPM
- R-peak times (seconds): {json.dumps(r_peak_times[:10])}{'...' if len(r_peak_times) > 10 else ''}

### Heart Rate Variability (HRV)
- Mean R-R interval: {hr_stats.get('rr_mean_ms', 0)} ms
- R-R interval range: {hr_stats.get('rr_min_ms', 0)} - {hr_stats.get('rr_max_ms', 0)} ms
- SDNN (standard deviation): {hr_stats.get('hrv_sdnn_ms', 0)} ms
- RMSSD: {hr_stats.get('hrv_rmssd_ms', 0)} ms
- Rhythm regularity assessment: {hr_stats.get('rhythm_regularity', 'unknown')}

### R-R Intervals (first 10)
{json.dumps(hr_stats.get('rr_intervals_ms', [])[:10])} ms

## Signal Statistics
- Mean Voltage: {stats['mean_voltage']} mV
- Std Deviation: {stats['std_voltage']} mV
- Min Voltage: {stats['min_voltage']} mV
- Max Voltage: {stats['max_voltage']} mV
- Voltage Range: {stats['voltage_range']} mV

## Individual Beat Data (first 3 beats)
{json.dumps(beat_segments, indent=2) if beat_segments else 'No beat segments available'}

## Full ECG Signal (subsampled to ~{len(subsampled_time)} points for overview)
Time (seconds): {json.dumps([round(t, 4) for t in subsampled_time])}
Voltage (mV): {json.dumps([round(v, 4) for v in subsampled_voltage])}

## Analysis Instructions
Please analyze this ECG recording for:

1. **Rhythm Analysis**: 
   - Confirm or dispute the device's rhythm classification ({ecg_data.metadata.rhythm_classification})
   - Evaluate P wave presence and morphology before each QRS
   - Check for regularity of the rhythm

2. **Rate Analysis**: 
   - Compare device-reported ({ecg_data.metadata.average_bpm} BPM) vs calculated ({hr_stats.get('heart_rate_bpm', 0)} BPM)
   - Evaluate heart rate variability findings (SDNN: {hr_stats.get('hrv_sdnn_ms', 0)} ms)

3. **Waveform Analysis**: 
   - P waves: presence, morphology, consistency
   - QRS complexes: width, morphology, amplitude
   - T waves: morphology, relationship to QRS
   - ST segments: any elevation or depression

4. **Interval Analysis**: 
   - Estimate PR interval (normal: 120-200 ms)
   - QRS duration (normal: 80-120 ms)
   - QT/QTc interval (normal: <450 ms)

5. **Abnormality Detection**:
   - Arrhythmias (PACs, PVCs, atrial fibrillation, flutter)
   - Conduction abnormalities (bundle branch blocks)
   - Signs of ischemia (ST changes)
   - Electrolyte abnormalities (T wave changes)

6. **Quality Assessment**:
   - Signal quality and noise level
   - Baseline stability
   - Any artifacts

7. **Clinical Summary**:
   - Key findings
   - Clinical significance
   - Recommended follow-up if any

Note: This is a single-lead (Lead I) recording from a consumer device (Apple Watch). 
Findings should be interpreted in clinical context and may require confirmation with a 12-lead ECG.
"""
    return prompt


def main():
    parser = argparse.ArgumentParser(
        description='Extract ECG data from Apple Watch PDF exports',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ecg_extractor.py ecg.pdf
  python ecg_extractor.py ecg.pdf --output-dir ./output --format all
  python ecg_extractor.py ecg.pdf --format json --no-resample
        """
    )
    
    parser.add_argument('pdf_path', help='Path to the ECG PDF file')
    parser.add_argument('--output-dir', '-o', default='.', 
                        help='Output directory (default: current directory)')
    parser.add_argument('--format', '-f', choices=['csv', 'json', 'numpy', 'all'],
                        default='all', help='Output format (default: all)')
    parser.add_argument('--no-resample', action='store_true',
                        help='Do not resample to uniform intervals')
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='Create visualization plot')
    parser.add_argument('--llm-prompt', '-l', action='store_true',
                        help='Generate LLM analysis prompt')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress output messages')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract ECG data
    if not args.quiet:
        print(f"Extracting ECG data from: {args.pdf_path}")
    
    extractor = ECGExtractor(args.pdf_path)
    ecg_data = extractor.extract(resample=not args.no_resample)
    extractor.close()
    
    if not args.quiet:
        print(f"  Patient: {ecg_data.metadata.patient_name}")
        print(f"  Rhythm: {ecg_data.metadata.rhythm_classification}")
        print(f"  BPM: {ecg_data.metadata.average_bpm}")
        print(f"  Duration: {ecg_data.duration_seconds} seconds")
        print(f"  Samples: {ecg_data.num_samples}")
    
    # Determine base filename
    base_name = Path(args.pdf_path).stem
    
    # Save in requested formats
    if args.format in ['csv', 'all']:
        csv_path = output_dir / f"{base_name}_ecg.csv"
        save_to_csv(ecg_data, str(csv_path))
        if not args.quiet:
            print(f"  Saved CSV: {csv_path}")
    
    if args.format in ['json', 'all']:
        json_path = output_dir / f"{base_name}_ecg.json"
        save_to_json(ecg_data, str(json_path))
        if not args.quiet:
            print(f"  Saved JSON: {json_path}")
    
    if args.format in ['numpy', 'all']:
        npz_path = output_dir / f"{base_name}_ecg.npz"
        save_to_numpy(ecg_data, str(npz_path))
        if not args.quiet:
            print(f"  Saved NumPy: {npz_path}")
    
    if args.visualize or args.format == 'all':
        viz_path = output_dir / f"{base_name}_ecg.png"
        create_visualization(ecg_data, str(viz_path))
        if not args.quiet:
            print(f"  Saved visualization: {viz_path}")
    
    if args.llm_prompt or args.format == 'all':
        prompt = generate_llm_analysis_prompt(ecg_data)
        prompt_path = output_dir / f"{base_name}_analysis_prompt.md"
        with open(prompt_path, 'w') as f:
            f.write(prompt)
        if not args.quiet:
            print(f"  Saved LLM prompt: {prompt_path}")
    
    if not args.quiet:
        print("\nExtraction complete!")


if __name__ == '__main__':
    main()

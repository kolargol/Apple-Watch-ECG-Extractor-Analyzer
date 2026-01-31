#!/usr/bin/env python3
"""
ECG Analyzer - WFDB and NeuroKit2-based analysis for Apple Watch ECG data

Uses PhysioNet's WFDB library and NeuroKit2 for professional-grade ECG analysis,
producing user-readable clinical reports.

Features:
- Export to WFDB (PhysioNet) format
- QRS detection using WFDB algorithms
- NeuroKit2 comprehensive ECG analysis
- Heart rate and HRV analysis
- Signal quality assessment
- User-friendly clinical report generation
"""

import os
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from datetime import datetime
import numpy as np

try:
    import wfdb
    from wfdb import processing
    WFDB_AVAILABLE = True
except ImportError:
    WFDB_AVAILABLE = False
    print("Warning: wfdb not available. Install with: pip install wfdb")

try:
    import neurokit2 as nk
    NEUROKIT_AVAILABLE = True
except ImportError:
    NEUROKIT_AVAILABLE = False
    print("Warning: neurokit2 not available. Install with: pip install neurokit2")

try:
    from scipy import signal as scipy_signal
    from scipy.ndimage import uniform_filter1d
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


@dataclass
class NeuroKitAnalysis:
    """NeuroKit2 analysis results"""
    # ECG Quality
    ecg_quality: float = 0.0
    quality_label: str = "unknown"
    
    # R-peaks
    rpeaks_count: int = 0
    
    # Heart Rate
    hr_mean: float = 0.0
    hr_std: float = 0.0
    hr_min: float = 0.0
    hr_max: float = 0.0
    
    # HRV Time Domain
    hrv_meannn: float = 0.0
    hrv_sdnn: float = 0.0
    hrv_rmssd: float = 0.0
    hrv_pnn50: float = 0.0
    hrv_cvnn: float = 0.0
    hrv_cvsd: float = 0.0
    hrv_median_nn: float = 0.0
    hrv_mad_nn: float = 0.0
    
    # HRV Frequency Domain (if available)
    hrv_lf: float = 0.0  # Low frequency power
    hrv_hf: float = 0.0  # High frequency power
    hrv_lf_hf_ratio: float = 0.0
    hrv_vlf: float = 0.0  # Very low frequency
    
    # Waveform analysis
    p_wave_count: int = 0
    t_wave_count: int = 0
    
    # Summary
    analysis_summary: str = ""


@dataclass
class ECGAnalysisResult:
    """Complete ECG analysis results"""
    # Basic info
    patient_name: str
    recording_date: str
    duration_seconds: float
    sampling_rate: int
    num_samples: int
    lead: str
    device_rhythm: str
    device_bpm: int
    
    # Detected features
    num_beats: int
    calculated_bpm: float
    r_peak_indices: List[int]
    r_peak_times: List[float]
    rr_intervals_ms: List[float]
    
    # HRV metrics
    rr_mean_ms: float
    rr_std_ms: float
    rr_min_ms: float
    rr_max_ms: float
    hrv_sdnn_ms: float
    hrv_rmssd_ms: float
    hrv_pnn50: float
    
    # Signal quality
    signal_quality: str
    baseline_wander: str
    noise_level: str
    
    # Rhythm analysis
    rhythm_regularity: str
    rhythm_assessment: str
    premature_beats: int
    
    # Waveform measurements (estimated)
    avg_qrs_amplitude_mv: float
    avg_rr_interval_ms: float
    
    # Clinical flags
    clinical_flags: List[str]
    recommendations: List[str]
    
    # NeuroKit2 analysis (optional)
    neurokit: Optional[NeuroKitAnalysis] = None


def analyze_with_neurokit(voltage_mv: np.ndarray, sampling_rate: int = 512) -> NeuroKitAnalysis:
    """
    Perform comprehensive ECG analysis using NeuroKit2.
    
    Args:
        voltage_mv: ECG signal in millivolts
        sampling_rate: Sampling rate in Hz
    
    Returns:
        NeuroKitAnalysis with comprehensive metrics
    """
    if not NEUROKIT_AVAILABLE:
        return NeuroKitAnalysis(analysis_summary="NeuroKit2 not available")
    
    try:
        # Clean the ECG signal
        ecg_cleaned = nk.ecg_clean(voltage_mv, sampling_rate=sampling_rate)
        
        # Find R-peaks
        _, rpeaks = nk.ecg_peaks(ecg_cleaned, sampling_rate=sampling_rate)
        r_peak_indices = rpeaks.get('ECG_R_Peaks', [])
        
        if len(r_peak_indices) < 3:
            return NeuroKitAnalysis(
                rpeaks_count=len(r_peak_indices),
                analysis_summary="Insufficient R-peaks for full analysis"
            )
        
        # ECG Quality assessment
        try:
            quality = nk.ecg_quality(ecg_cleaned, rpeaks=r_peak_indices, sampling_rate=sampling_rate)
            ecg_quality = float(np.mean(quality))
            if ecg_quality > 0.8:
                quality_label = "Excellent"
            elif ecg_quality > 0.6:
                quality_label = "Good"
            elif ecg_quality > 0.4:
                quality_label = "Acceptable"
            else:
                quality_label = "Poor"
        except:
            ecg_quality = 0.0
            quality_label = "Unknown"
        
        # Calculate heart rate
        hr = nk.ecg_rate(r_peak_indices, sampling_rate=sampling_rate, desired_length=len(voltage_mv))
        hr_valid = hr[hr > 0]  # Filter out zeros
        
        # HRV analysis
        try:
            # Time domain is generally valid for short recordings
            hrv_time = nk.hrv_time(r_peak_indices, sampling_rate=sampling_rate, show=False)
            
            # Frequency domain requires longer recordings for validity
            # VLF requires > 5 min, LF requires > 2 min recommended
            # We will calculate it but flag it if recording is short
            duration_sec = len(voltage_mv) / sampling_rate
            if duration_sec >= 60:
                hrv_freq = nk.hrv_frequency(r_peak_indices, sampling_rate=sampling_rate, show=False)
            else:
                # For short recordings, frequency domain is unreliable
                # We'll still calculate it for "scientific interest" but it should be interpreted with caution
                # NeuroKit might warn or fail on very short segments
                try:
                    hrv_freq = nk.hrv_frequency(r_peak_indices, sampling_rate=sampling_rate, show=False)
                except:
                    hrv_freq = {}
        except:
            hrv_time = {}
            hrv_freq = {}
        
        # Delineate ECG waves (P, Q, R, S, T)
        try:
            _, waves = nk.ecg_delineate(ecg_cleaned, rpeaks=r_peak_indices, 
                                        sampling_rate=sampling_rate, method="dwt")
            p_peaks = waves.get('ECG_P_Peaks', [])
            t_peaks = waves.get('ECG_T_Peaks', [])
            p_wave_count = len([p for p in p_peaks if not np.isnan(p)])
            t_wave_count = len([t for t in t_peaks if not np.isnan(t)])
        except:
            p_wave_count = 0
            t_wave_count = 0
        
        # Build summary
        summary_parts = []
        summary_parts.append(f"Signal quality: {quality_label} ({ecg_quality:.2f})")
        summary_parts.append(f"Detected {len(r_peak_indices)} R-peaks")
        
        if len(hr_valid) > 0:
            summary_parts.append(f"Heart rate: {np.mean(hr_valid):.0f} ± {np.std(hr_valid):.0f} BPM")
        
        # Get HRV values safely
        def get_hrv_val(df, key, default=0.0):
            try:
                if hasattr(df, 'get'):
                    return float(df.get(key, [default])[0])
                elif key in df.columns:
                    return float(df[key].iloc[0])
            except:
                pass
            return default
        
        sdnn = get_hrv_val(hrv_time, 'HRV_SDNN')
        rmssd = get_hrv_val(hrv_time, 'HRV_RMSSD')
        
        if sdnn > 0:
            if sdnn > 100:
                summary_parts.append(f"HRV (SDNN): {sdnn:.1f} ms - Excellent variability")
            elif sdnn > 50:
                summary_parts.append(f"HRV (SDNN): {sdnn:.1f} ms - Good variability")
            else:
                summary_parts.append(f"HRV (SDNN): {sdnn:.1f} ms - Reduced variability")
        
        if p_wave_count > 0:
            p_ratio = p_wave_count / len(r_peak_indices) * 100
            summary_parts.append(f"P-waves detected: {p_wave_count} ({p_ratio:.0f}% of beats)")
        
        return NeuroKitAnalysis(
            ecg_quality=round(ecg_quality, 3),
            quality_label=quality_label,
            rpeaks_count=len(r_peak_indices),
            hr_mean=round(float(np.mean(hr_valid)), 1) if len(hr_valid) > 0 else 0,
            hr_std=round(float(np.std(hr_valid)), 1) if len(hr_valid) > 0 else 0,
            hr_min=round(float(np.min(hr_valid)), 1) if len(hr_valid) > 0 else 0,
            hr_max=round(float(np.max(hr_valid)), 1) if len(hr_valid) > 0 else 0,
            hrv_meannn=get_hrv_val(hrv_time, 'HRV_MeanNN'),
            hrv_sdnn=sdnn,
            hrv_rmssd=rmssd,
            hrv_pnn50=get_hrv_val(hrv_time, 'HRV_pNN50'),
            hrv_cvnn=get_hrv_val(hrv_time, 'HRV_CVNN'),
            hrv_cvsd=get_hrv_val(hrv_time, 'HRV_CVSD'),
            hrv_median_nn=get_hrv_val(hrv_time, 'HRV_MedianNN'),
            hrv_mad_nn=get_hrv_val(hrv_time, 'HRV_MADNN'),
            hrv_lf=get_hrv_val(hrv_freq, 'HRV_LF'),
            hrv_hf=get_hrv_val(hrv_freq, 'HRV_HF'),
            hrv_lf_hf_ratio=get_hrv_val(hrv_freq, 'HRV_LFHF'),
            hrv_vlf=get_hrv_val(hrv_freq, 'HRV_VLF'),
            p_wave_count=p_wave_count,
            t_wave_count=t_wave_count,
            analysis_summary=" | ".join(summary_parts)
        )
        
    except Exception as e:
        return NeuroKitAnalysis(analysis_summary=f"Analysis error: {str(e)}")


def export_to_wfdb(time_s: np.ndarray, voltage_mv: np.ndarray, 
                   output_path: str, patient_name: str = "", 
                   sampling_rate: int = 512, units: str = 'mV') -> str:
    """
    Export ECG data to WFDB format (PhysioNet compatible).
    
    Args:
        time_s: Time array in seconds
        voltage_mv: Voltage array in millivolts
        output_path: Base path for output files (without extension)
        patient_name: Patient name for record info
        sampling_rate: Sampling rate in Hz
        units: Units for the signal (default: mV)
    
    Returns:
        Path to the created record
    """
    if not WFDB_AVAILABLE:
        raise ImportError("wfdb library not available")
    
    # Ensure output directory exists
    output_path = Path(output_path)
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert to format expected by WFDB (samples x channels)
    signal = voltage_mv.reshape(-1, 1).astype(np.float64)
    
    # Create record name (just the stem, no path)
    record_name = output_path.stem
    
    # Change to output directory for WFDB (it writes relative to cwd)
    original_cwd = os.getcwd()
    try:
        os.chdir(output_dir)
        
        # Write the record
        wfdb.wrsamp(
            record_name=record_name,
            fs=sampling_rate,
            units=[units],
            sig_name=['I'],  # Lead I
            p_signal=signal,
            comments=[f'Apple Watch ECG - {patient_name}',
                      f'Recording date: {datetime.now().isoformat()}']
        )
    finally:
        os.chdir(original_cwd)
    
    return str(output_path)


def detect_qrs_wfdb(voltage_mv: np.ndarray, sampling_rate: int = 512) -> Tuple[np.ndarray, Dict]:
    """
    Detect QRS complexes using WFDB's XQRS algorithm.
    
    Args:
        voltage_mv: ECG signal in millivolts
        sampling_rate: Sampling rate in Hz
    
    Returns:
        Tuple of (QRS indices, detection stats)
    """
    if not WFDB_AVAILABLE:
        raise ImportError("wfdb library not available")
    
    # WFDB expects signal in physical units (mV)
    # XQRS detector
    try:
        xqrs = processing.XQRS(sig=voltage_mv, fs=sampling_rate)
        xqrs.detect()
        qrs_indices = xqrs.qrs_inds
    except Exception as e:
        # Fallback to gqrs if xqrs fails
        try:
            qrs_indices = processing.gqrs_detect(voltage_mv, fs=sampling_rate)
        except:
            qrs_indices = np.array([])
    
    stats = {
        'algorithm': 'XQRS (WFDB)',
        'num_detections': len(qrs_indices)
    }
    
    return np.array(qrs_indices), stats


def calculate_hrv_metrics(rr_intervals_ms: np.ndarray) -> Dict:
    """
    Calculate comprehensive HRV (Heart Rate Variability) metrics.
    
    Args:
        rr_intervals_ms: R-R intervals in milliseconds
    
    Returns:
        Dictionary of HRV metrics
    """
    if len(rr_intervals_ms) < 2:
        return {
            'sdnn_ms': 0, 'rmssd_ms': 0, 'pnn50': 0,
            'mean_ms': 0, 'min_ms': 0, 'max_ms': 0
        }
    
    # Filter physiologically plausible intervals (300-2000 ms = 30-200 BPM)
    valid_rr = rr_intervals_ms[(rr_intervals_ms >= 300) & (rr_intervals_ms <= 2000)]
    
    if len(valid_rr) < 2:
        valid_rr = rr_intervals_ms
    
    # Time-domain metrics
    mean_rr = np.mean(valid_rr)
    std_rr = np.std(valid_rr)  # SDNN
    min_rr = np.min(valid_rr)
    max_rr = np.max(valid_rr)
    
    # RMSSD (root mean square of successive differences)
    successive_diffs = np.diff(valid_rr)
    rmssd = np.sqrt(np.mean(successive_diffs ** 2))
    
    # pNN50 (percentage of successive differences > 50ms)
    nn50 = np.sum(np.abs(successive_diffs) > 50)
    pnn50 = (nn50 / len(successive_diffs)) * 100 if len(successive_diffs) > 0 else 0
    
    # CV (coefficient of variation)
    cv = (std_rr / mean_rr) * 100 if mean_rr > 0 else 0
    
    return {
        'sdnn_ms': round(std_rr, 1),
        'rmssd_ms': round(rmssd, 1),
        'pnn50': round(pnn50, 1),
        'mean_ms': round(mean_rr, 1),
        'min_ms': round(min_rr, 1),
        'max_ms': round(max_rr, 1),
        'cv_percent': round(cv, 1),
        'range_ms': round(max_rr - min_rr, 1)
    }


def assess_signal_quality(voltage_mv: np.ndarray, sampling_rate: int = 512) -> Dict:
    """
    Assess ECG signal quality.
    
    Args:
        voltage_mv: ECG signal in millivolts
        sampling_rate: Sampling rate in Hz
    
    Returns:
        Dictionary with quality assessment
    """
    if not SCIPY_AVAILABLE:
        return {'quality': 'unknown', 'baseline_wander': 'unknown', 'noise_level': 'unknown'}
    
    # Baseline wander assessment (low frequency content < 0.5 Hz)
    nyq = sampling_rate / 2
    low_cutoff = 0.5 / nyq
    
    if low_cutoff < 1:
        b, a = scipy_signal.butter(2, low_cutoff, btype='low')
        baseline = scipy_signal.filtfilt(b, a, voltage_mv)
        baseline_variation = np.std(baseline)
        
        if baseline_variation < 0.05:
            baseline_wander = 'minimal'
        elif baseline_variation < 0.15:
            baseline_wander = 'mild'
        elif baseline_variation < 0.3:
            baseline_wander = 'moderate'
        else:
            baseline_wander = 'significant'
    else:
        baseline_wander = 'unknown'
    
    # High frequency noise assessment (> 40 Hz)
    high_cutoff = min(40 / nyq, 0.99)
    b, a = scipy_signal.butter(2, high_cutoff, btype='high')
    noise = scipy_signal.filtfilt(b, a, voltage_mv)
    noise_power = np.std(noise)
    
    if noise_power < 0.02:
        noise_level = 'low'
    elif noise_power < 0.05:
        noise_level = 'moderate'
    else:
        noise_level = 'high'
    
    # Overall quality assessment
    signal_range = np.max(voltage_mv) - np.min(voltage_mv)
    snr = signal_range / (noise_power + 0.001)
    
    if snr > 20 and baseline_wander in ['minimal', 'mild']:
        quality = 'excellent'
    elif snr > 10 and baseline_wander not in ['significant']:
        quality = 'good'
    elif snr > 5:
        quality = 'acceptable'
    else:
        quality = 'poor'
    
    return {
        'quality': quality,
        'baseline_wander': baseline_wander,
        'noise_level': noise_level,
        'signal_to_noise_ratio': round(snr, 1)
    }


def detect_premature_beats(rr_intervals_ms: np.ndarray) -> Dict:
    """
    Detect premature beats based on R-R interval analysis.
    
    A premature beat typically has:
    - Shorter preceding R-R interval (< 85% of mean)
    - Longer following R-R interval (compensatory pause)
    """
    if len(rr_intervals_ms) < 3:
        return {'count': 0, 'indices': [], 'percentage': 0}
    
    mean_rr = np.mean(rr_intervals_ms)
    premature_indices = []
    
    for i in range(len(rr_intervals_ms) - 1):
        # Check for short interval followed by longer one
        if rr_intervals_ms[i] < 0.85 * mean_rr:
            if i + 1 < len(rr_intervals_ms) and rr_intervals_ms[i + 1] > 1.1 * mean_rr:
                premature_indices.append(i)
    
    percentage = (len(premature_indices) / len(rr_intervals_ms)) * 100
    
    return {
        'count': len(premature_indices),
        'indices': premature_indices,
        'percentage': round(percentage, 1)
    }


def assess_rhythm(rr_intervals_ms: np.ndarray, detected_bpm: float, device_bpm: int) -> Dict:
    """
    Assess rhythm characteristics.
    """
    if len(rr_intervals_ms) < 2:
        return {
            'regularity': 'insufficient_data',
            'assessment': 'Insufficient data for rhythm analysis',
            'variation_percent': 0
        }
    
    mean_rr = np.mean(rr_intervals_ms)
    std_rr = np.std(rr_intervals_ms)
    cv = (std_rr / mean_rr) * 100 if mean_rr > 0 else 0
    
    # Regularity assessment
    if cv < 5:
        regularity = 'very regular'
    elif cv < 10:
        regularity = 'regular'
    elif cv < 15:
        regularity = 'slightly irregular'
    elif cv < 25:
        regularity = 'moderately irregular'
    else:
        regularity = 'irregular'
    
    # Rhythm assessment
    assessments = []
    
    if 60 <= detected_bpm <= 100:
        assessments.append("Normal heart rate")
    elif detected_bpm < 60:
        assessments.append(f"Bradycardia (heart rate {detected_bpm:.0f} BPM < 60)")
    else:
        assessments.append(f"Tachycardia (heart rate {detected_bpm:.0f} BPM > 100)")
    
    if regularity in ['very regular', 'regular']:
        assessments.append("Regular rhythm consistent with sinus rhythm")
    elif regularity == 'slightly irregular':
        assessments.append("Slight irregularity (may be normal respiratory variation)")
    else:
        assessments.append(f"{regularity.capitalize()} rhythm - further evaluation recommended")
    
    # Compare with device
    bpm_diff = abs(detected_bpm - device_bpm)
    if bpm_diff <= 2:
        assessments.append("Heart rate matches device reading")
    elif bpm_diff <= 5:
        assessments.append(f"Heart rate close to device ({detected_bpm:.0f} vs {device_bpm} BPM)")
    else:
        assessments.append(f"Heart rate differs from device ({detected_bpm:.0f} vs {device_bpm} BPM)")
    
    return {
        'regularity': regularity,
        'assessment': '; '.join(assessments),
        'variation_percent': round(cv, 1)
    }


def analyze_ecg(time_s: np.ndarray, voltage_mv: np.ndarray,
                patient_name: str = "", recording_date: str = "",
                device_rhythm: str = "", device_bpm: int = 0,
                sampling_rate: int = 512, lead: str = "I") -> ECGAnalysisResult:
    """
    Perform comprehensive ECG analysis.
    
    Args:
        time_s: Time array in seconds
        voltage_mv: Voltage array in millivolts
        patient_name: Patient name
        recording_date: Recording date string
        device_rhythm: Device's rhythm classification
        device_bpm: Device's BPM reading
        sampling_rate: Sampling rate in Hz
        lead: Lead name
    
    Returns:
        ECGAnalysisResult with all analysis results
    """
    # Ensure numpy arrays
    time_s = np.array(time_s)
    voltage_mv = np.array(voltage_mv)
    
    # Basic measurements
    duration = float(time_s[-1] - time_s[0]) if len(time_s) > 1 else 0
    num_samples = len(voltage_mv)
    
    # QRS detection
    if WFDB_AVAILABLE:
        try:
            qrs_indices, _ = detect_qrs_wfdb(voltage_mv, sampling_rate)
        except Exception:
            # Fallback to scipy-based detection
            qrs_indices = _detect_peaks_scipy(voltage_mv, sampling_rate)
    else:
        qrs_indices = _detect_peaks_scipy(voltage_mv, sampling_rate)
    
    # Calculate R-R intervals
    if len(qrs_indices) >= 2:
        rr_samples = np.diff(qrs_indices)
        rr_intervals_ms = (rr_samples / sampling_rate) * 1000
        mean_rr = np.mean(rr_intervals_ms)
        calculated_bpm = 60000 / mean_rr if mean_rr > 0 else 0
    else:
        rr_intervals_ms = np.array([])
        calculated_bpm = 0
    
    # HRV metrics
    hrv = calculate_hrv_metrics(rr_intervals_ms)
    
    # Signal quality
    quality = assess_signal_quality(voltage_mv, sampling_rate)
    
    # Premature beats
    premature = detect_premature_beats(rr_intervals_ms)
    
    # Rhythm assessment
    rhythm = assess_rhythm(rr_intervals_ms, calculated_bpm, device_bpm)
    
    # QRS amplitude
    if len(qrs_indices) > 0:
        r_amplitudes = voltage_mv[qrs_indices]
        avg_qrs_amplitude = float(np.mean(np.abs(r_amplitudes)))
    else:
        avg_qrs_amplitude = 0
    
    # Generate clinical flags
    clinical_flags = []
    recommendations = []
    
    if calculated_bpm < 50:
        clinical_flags.append("⚠️ Marked bradycardia (<50 BPM)")
        recommendations.append("Consider evaluation if symptomatic")
    elif calculated_bpm < 60:
        clinical_flags.append("ℹ️ Mild bradycardia (50-60 BPM)")
    elif calculated_bpm > 100:
        clinical_flags.append("⚠️ Tachycardia (>100 BPM)")
        recommendations.append("Evaluate for underlying causes if persistent")
    
    if rhythm['regularity'] in ['moderately irregular', 'irregular']:
        clinical_flags.append("⚠️ Irregular rhythm detected")
        recommendations.append("Consider evaluation for arrhythmia")
    
    if premature['count'] > 0:
        clinical_flags.append(f"ℹ️ {premature['count']} possible premature beat(s) detected")
        if premature['percentage'] > 5:
            recommendations.append("Frequent ectopy - consider Holter monitoring")
    
    if quality['quality'] in ['acceptable', 'poor']:
        clinical_flags.append(f"⚠️ Signal quality: {quality['quality']}")
        recommendations.append("Consider repeat recording for better quality")
    
    if hrv['sdnn_ms'] < 20 and len(rr_intervals_ms) > 10:
        clinical_flags.append("ℹ️ Low heart rate variability")
    
    if not clinical_flags:
        clinical_flags.append("✓ No significant abnormalities detected")
    
    if not recommendations:
        recommendations.append("Routine follow-up as clinically indicated")
    
    # R-peak times
    r_peak_times = [float(time_s[i]) for i in qrs_indices] if len(qrs_indices) > 0 else []
    
    return ECGAnalysisResult(
        patient_name=patient_name,
        recording_date=recording_date,
        duration_seconds=round(duration, 1),
        sampling_rate=sampling_rate,
        num_samples=num_samples,
        lead=lead,
        device_rhythm=device_rhythm,
        device_bpm=device_bpm,
        num_beats=len(qrs_indices),
        calculated_bpm=round(calculated_bpm, 1),
        r_peak_indices=qrs_indices.tolist() if isinstance(qrs_indices, np.ndarray) else qrs_indices,
        r_peak_times=r_peak_times,
        rr_intervals_ms=[round(rr, 1) for rr in rr_intervals_ms.tolist()],
        rr_mean_ms=hrv['mean_ms'],
        rr_std_ms=hrv['sdnn_ms'],
        rr_min_ms=hrv['min_ms'],
        rr_max_ms=hrv['max_ms'],
        hrv_sdnn_ms=hrv['sdnn_ms'],
        hrv_rmssd_ms=hrv['rmssd_ms'],
        hrv_pnn50=hrv['pnn50'],
        signal_quality=quality['quality'],
        baseline_wander=quality['baseline_wander'],
        noise_level=quality['noise_level'],
        rhythm_regularity=rhythm['regularity'],
        rhythm_assessment=rhythm['assessment'],
        premature_beats=premature['count'],
        avg_qrs_amplitude_mv=round(avg_qrs_amplitude, 3),
        avg_rr_interval_ms=hrv['mean_ms'],
        clinical_flags=clinical_flags,
        recommendations=recommendations,
        neurokit=analyze_with_neurokit(voltage_mv, sampling_rate) if NEUROKIT_AVAILABLE else None
    )


def _detect_peaks_scipy(voltage_mv: np.ndarray, sampling_rate: int) -> np.ndarray:
    """Fallback peak detection using scipy."""
    if not SCIPY_AVAILABLE:
        return np.array([])
    
    from scipy.signal import find_peaks
    
    # Smooth slightly
    smoothed = uniform_filter1d(voltage_mv, size=5)
    
    # Dynamic threshold
    threshold = np.mean(smoothed) + 2.5 * np.std(smoothed)
    min_distance = int(0.4 * sampling_rate)
    
    peaks, _ = find_peaks(smoothed, height=threshold, distance=min_distance, prominence=0.1)
    
    if len(peaks) < 2:
        threshold = np.mean(smoothed) + 1.5 * np.std(smoothed)
        peaks, _ = find_peaks(smoothed, height=threshold, distance=min_distance, prominence=0.05)
    
    return peaks


def generate_report(result: ECGAnalysisResult) -> str:
    """
    Generate a user-friendly clinical report.
    
    Args:
        result: ECGAnalysisResult from analyze_ecg()
    
    Returns:
        Formatted string report
    """
    report = []
    
    # Header
    report.append("=" * 70)
    report.append("                    ECG ANALYSIS REPORT")
    report.append("                    Apple Watch ECG Recording")
    report.append("=" * 70)
    report.append("")
    
    # Patient info
    report.append("PATIENT INFORMATION")
    report.append("-" * 40)
    report.append(f"  Name:            {result.patient_name or 'Not specified'}")
    report.append(f"  Recording Date:  {result.recording_date or 'Not specified'}")
    report.append(f"  Lead:            {result.lead}")
    report.append("")
    
    # Recording details
    report.append("RECORDING DETAILS")
    report.append("-" * 40)
    report.append(f"  Duration:        {result.duration_seconds} seconds")
    report.append(f"  Sampling Rate:   {result.sampling_rate} Hz")
    report.append(f"  Total Samples:   {result.num_samples:,}")
    report.append(f"  Signal Quality:  {result.signal_quality.upper()}")
    report.append(f"  Baseline:        {result.baseline_wander}")
    report.append(f"  Noise Level:     {result.noise_level}")
    report.append("")
    
    # Heart rate analysis
    report.append("HEART RATE ANALYSIS")
    report.append("-" * 40)
    report.append(f"  Device Reading:  {result.device_bpm} BPM")
    report.append(f"  Calculated:      {result.calculated_bpm} BPM")
    report.append(f"  Beats Detected:  {result.num_beats}")
    report.append(f"  Device Rhythm:   {result.device_rhythm or 'Not specified'}")
    report.append("")
    
    # Rhythm analysis
    report.append("RHYTHM ANALYSIS")
    report.append("-" * 40)
    report.append(f"  Regularity:      {result.rhythm_regularity}")
    for line in result.rhythm_assessment.split('; '):
        report.append(f"  • {line}")
    if result.premature_beats > 0:
        report.append(f"  Premature Beats: {result.premature_beats} detected")
    report.append("")
    
    # HRV metrics
    report.append("HEART RATE VARIABILITY (HRV)")
    report.append("-" * 40)
    report.append(f"  Mean R-R:        {result.rr_mean_ms} ms")
    report.append(f"  R-R Range:       {result.rr_min_ms} - {result.rr_max_ms} ms")
    report.append(f"  SDNN:            {result.hrv_sdnn_ms} ms")
    report.append(f"  RMSSD:           {result.hrv_rmssd_ms} ms")
    report.append(f"  pNN50:           {result.hrv_pnn50}%")
    report.append("")
    
    # HRV interpretation
    report.append("  Interpretation:")
    if result.hrv_sdnn_ms > 100:
        report.append("    • SDNN indicates excellent heart rate variability")
    elif result.hrv_sdnn_ms > 50:
        report.append("    • SDNN indicates good heart rate variability")
    elif result.hrv_sdnn_ms > 20:
        report.append("    • SDNN indicates reduced heart rate variability")
    else:
        report.append("    • SDNN indicates low heart rate variability")
    
    if result.hrv_rmssd_ms > 40:
        report.append("    • RMSSD suggests good parasympathetic activity")
    elif result.hrv_rmssd_ms > 20:
        report.append("    • RMSSD within normal range")
    else:
        report.append("    • RMSSD suggests reduced parasympathetic activity")
    report.append("")
    
    # Waveform measurements
    report.append("WAVEFORM MEASUREMENTS")
    report.append("-" * 40)
    report.append(f"  Avg R-wave Amp:  {result.avg_qrs_amplitude_mv} mV")
    report.append(f"  Avg R-R Int:     {result.avg_rr_interval_ms} ms")
    report.append("")
    
    # NeuroKit2 Analysis
    if result.neurokit and result.neurokit.analysis_summary:
        report.append("NEUROKIT2 ANALYSIS (Complementary)")
        report.append("-" * 40)
        report.append(f"  Signal Quality:  {result.neurokit.quality_label} ({result.neurokit.ecg_quality:.2f})")
        report.append(f"  R-peaks Found:   {result.neurokit.rpeaks_count}")
        if result.neurokit.hr_mean > 0:
            report.append(f"  Heart Rate:      {result.neurokit.hr_mean:.0f} ± {result.neurokit.hr_std:.0f} BPM")
            report.append(f"  HR Range:        {result.neurokit.hr_min:.0f} - {result.neurokit.hr_max:.0f} BPM")
        report.append("")
        report.append("  HRV Time Domain:")
        if result.neurokit.hrv_sdnn > 0:
            report.append(f"    SDNN:          {result.neurokit.hrv_sdnn:.1f} ms")
            report.append(f"    RMSSD:         {result.neurokit.hrv_rmssd:.1f} ms")
            report.append(f"    pNN50:         {result.neurokit.hrv_pnn50:.1f}%")
            report.append(f"    MeanNN:        {result.neurokit.hrv_meannn:.1f} ms")
            report.append(f"    MedianNN:      {result.neurokit.hrv_median_nn:.1f} ms")
        report.append("")
        if result.neurokit.hrv_lf > 0 or result.neurokit.hrv_hf > 0:
            report.append("  HRV Frequency Domain:")
            if result.duration_seconds < 300:
                report.append("    ⚠️ Note: Recording < 5 min. Frequency domain metrics are estimates only.")
            report.append(f"    VLF Power:     {result.neurokit.hrv_vlf:.4f} ms²")
            report.append(f"    LF Power:      {result.neurokit.hrv_lf:.4f} ms²")
            report.append(f"    HF Power:      {result.neurokit.hrv_hf:.4f} ms²")
            report.append(f"    LF/HF Ratio:   {result.neurokit.hrv_lf_hf_ratio:.2f}")
            report.append("")
        if result.neurokit.p_wave_count > 0:
            report.append("  Wave Detection:")
            report.append(f"    P-waves:       {result.neurokit.p_wave_count} detected")
            report.append(f"    T-waves:       {result.neurokit.t_wave_count} detected")
            report.append("")
        report.append(f"  Summary: {result.neurokit.analysis_summary}")
        report.append("")
    
    # Clinical summary
    report.append("CLINICAL SUMMARY")
    report.append("-" * 40)
    report.append("  Findings:")
    for flag in result.clinical_flags:
        report.append(f"    {flag}")
    report.append("")
    report.append("  Recommendations:")
    for rec in result.recommendations:
        report.append(f"    • {rec}")
    report.append("")
    
    # Disclaimer
    report.append("=" * 70)
    report.append("DISCLAIMER")
    report.append("-" * 40)
    report.append("  This analysis is from a single-lead (Lead I) consumer device")
    report.append("  recording and is intended for informational purposes only.")
    report.append("  It should NOT be used as a substitute for professional medical")
    report.append("  advice, diagnosis, or treatment. Always consult a qualified")
    report.append("  healthcare provider for interpretation of ECG findings.")
    report.append("=" * 70)
    report.append("")
    report.append(f"  Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"  Analysis engine:  WFDB (PhysioNet) + Custom algorithms")
    report.append("")
    
    return '\n'.join(report)


def analyze_from_json(json_path: str, output_dir: str = None) -> Tuple[ECGAnalysisResult, str]:
    """
    Analyze ECG data from a JSON file produced by ecg_extractor.py
    
    Args:
        json_path: Path to the JSON file
        output_dir: Optional output directory for files
    
    Returns:
        Tuple of (ECGAnalysisResult, report_string)
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Extract data from JSON
    metadata = data.get('metadata', {})
    signal_data = data.get('signal', {})
    
    time_s = np.array(signal_data.get('time_seconds', []))
    voltage_mv = np.array(signal_data.get('voltage_mv', []))
    
    # Run analysis
    result = analyze_ecg(
        time_s=time_s,
        voltage_mv=voltage_mv,
        patient_name=metadata.get('patient_name', ''),
        recording_date=metadata.get('recording_date', ''),
        device_rhythm=metadata.get('rhythm_classification', ''),
        device_bpm=metadata.get('average_bpm', 0),
        sampling_rate=signal_data.get('sampling_rate_hz', 512),
        lead=metadata.get('lead', 'I')
    )
    
    # Generate report
    report = generate_report(result)
    
    # Save outputs if directory specified
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        base_name = Path(json_path).stem.replace('_ecg', '')
        
        # Save report
        report_path = output_dir / f"{base_name}_analysis_report.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        # Save WFDB format if available
        if WFDB_AVAILABLE:
            try:
                wfdb_path = output_dir / f"{base_name}_wfdb"
                export_to_wfdb(time_s, voltage_mv, str(wfdb_path),
                              patient_name=metadata.get('patient_name', ''),
                              sampling_rate=signal_data.get('sampling_rate_hz', 512))
            except Exception as e:
                print(f"Warning: Could not create WFDB files: {e}")
        
        # Save analysis result as JSON
        result_path = output_dir / f"{base_name}_analysis_result.json"
        with open(result_path, 'w') as f:
            json.dump({
                'patient_name': result.patient_name,
                'recording_date': result.recording_date,
                'duration_seconds': result.duration_seconds,
                'sampling_rate': result.sampling_rate,
                'num_samples': result.num_samples,
                'lead': result.lead,
                'device_rhythm': result.device_rhythm,
                'device_bpm': result.device_bpm,
                'num_beats': result.num_beats,
                'calculated_bpm': result.calculated_bpm,
                'rr_intervals_ms': result.rr_intervals_ms,
                'hrv': {
                    'mean_ms': result.rr_mean_ms,
                    'std_ms': result.rr_std_ms,
                    'min_ms': result.rr_min_ms,
                    'max_ms': result.rr_max_ms,
                    'sdnn_ms': result.hrv_sdnn_ms,
                    'rmssd_ms': result.hrv_rmssd_ms,
                    'pnn50': result.hrv_pnn50
                },
                'signal_quality': result.signal_quality,
                'baseline_wander': result.baseline_wander,
                'noise_level': result.noise_level,
                'rhythm_regularity': result.rhythm_regularity,
                'rhythm_assessment': result.rhythm_assessment,
                'premature_beats': result.premature_beats,
                'avg_qrs_amplitude_mv': result.avg_qrs_amplitude_mv,
                'clinical_flags': result.clinical_flags,
                'recommendations': result.recommendations
            }, f, indent=2)
    
    return result, report


def main():
    parser = argparse.ArgumentParser(
        description='Analyze ECG data using WFDB (PhysioNet) algorithms',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ecg_analyzer.py ecg_ecg.json
  python ecg_analyzer.py ecg_ecg.json --output-dir ./analysis
  python ecg_analyzer.py ecg_ecg.json --wfdb
        """
    )
    
    parser.add_argument('json_path', help='Path to the ECG JSON file (from ecg_extractor.py)')
    parser.add_argument('--output-dir', '-o', default=None,
                        help='Output directory for analysis files')
    parser.add_argument('--wfdb', '-w', action='store_true',
                        help='Export to WFDB (PhysioNet) format')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress output (only save files)')
    
    args = parser.parse_args()
    
    # Check if WFDB is available
    if args.wfdb and not WFDB_AVAILABLE:
        print("Error: wfdb library not available. Install with: pip install wfdb")
        return 1
    
    # Set output directory
    output_dir = args.output_dir
    if output_dir is None and args.wfdb:
        output_dir = Path(args.json_path).parent
    
    # Run analysis
    result, report = analyze_from_json(args.json_path, output_dir)
    
    # Print report
    if not args.quiet:
        print(report)
    
    if output_dir and not args.quiet:
        print(f"\nFiles saved to: {output_dir}")
    
    return 0


if __name__ == '__main__':
    exit(main())

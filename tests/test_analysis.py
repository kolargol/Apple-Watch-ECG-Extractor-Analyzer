"""
ECG Analyzer Tests

Comprehensive test suite for the ECG extraction and analysis pipeline.
"""

import pytest
import numpy as np
import json
from pathlib import Path


class TestECGExtractor:
    """Tests for ECG PDF extraction."""
    
    def test_extractor_import(self):
        """Test that extractor module can be imported."""
        from ecg_extractor import ECGExtractor, ECGData, ECGMetadata
        assert ECGExtractor is not None
        assert ECGData is not None
        assert ECGMetadata is not None
    
    def test_metadata_dataclass(self):
        """Test ECGMetadata dataclass."""
        from ecg_extractor import ECGMetadata
        
        meta = ECGMetadata(
            patient_name="Test Patient",
            average_bpm=72,
            sampling_rate_hz=512
        )
        
        assert meta.patient_name == "Test Patient"
        assert meta.average_bpm == 72
        assert meta.sampling_rate_hz == 512
        assert meta.lead == "I"  # Default value
    
    def test_ecg_data_dataclass(self):
        """Test ECGData dataclass."""
        from ecg_extractor import ECGData, ECGMetadata
        
        meta = ECGMetadata(patient_name="Test")
        data = ECGData(
            metadata=meta,
            time_seconds=[0.0, 0.1, 0.2],
            voltage_mv=[0.1, 0.5, 0.2],
            raw_points=[(0, 0), (1, 1)],
            duration_seconds=0.2,
            num_samples=3
        )
        
        assert data.num_samples == 3
        assert data.duration_seconds == 0.2
        assert len(data.time_seconds) == 3


class TestECGAnalyzer:
    """Tests for ECG analysis functions."""
    
    def test_analyzer_import(self):
        """Test that analyzer module can be imported."""
        from ecg_analyzer import (
            analyze_ecg, generate_report, ECGAnalysisResult,
            calculate_hrv_metrics, assess_signal_quality
        )
        assert analyze_ecg is not None
        assert generate_report is not None
    
    def test_hrv_calculation(self):
        """Test HRV metrics calculation."""
        from ecg_analyzer import calculate_hrv_metrics
        
        # Simulate regular R-R intervals (1000 ms = 60 BPM)
        rr_intervals = np.array([1000, 1010, 990, 1005, 995, 1000, 1008, 992])
        
        hrv = calculate_hrv_metrics(rr_intervals)
        
        assert 'sdnn_ms' in hrv
        assert 'rmssd_ms' in hrv
        assert 'pnn50' in hrv
        assert 'mean_ms' in hrv
        
        # Mean should be close to 1000
        assert 990 < hrv['mean_ms'] < 1010
        
        # SDNN should be small for regular intervals
        assert hrv['sdnn_ms'] < 20
    
    def test_hrv_with_irregular_intervals(self):
        """Test HRV with irregular intervals."""
        from ecg_analyzer import calculate_hrv_metrics
        
        # Irregular R-R intervals
        rr_intervals = np.array([800, 1200, 850, 1150, 900, 1100, 950, 1050])
        
        hrv = calculate_hrv_metrics(rr_intervals)
        
        # SDNN should be larger for irregular intervals
        assert hrv['sdnn_ms'] > 50
        
        # pNN50 should be higher with large variations
        assert hrv['pnn50'] > 0
    
    def test_signal_quality_assessment(self):
        """Test signal quality assessment."""
        from ecg_analyzer import assess_signal_quality
        
        # Generate clean sine wave (simulating clean ECG)
        t = np.linspace(0, 10, 5120)  # 10 seconds at 512 Hz
        clean_signal = np.sin(2 * np.pi * 1 * t)  # 1 Hz sine wave
        
        quality = assess_signal_quality(clean_signal, 512)
        
        assert 'quality' in quality
        assert 'baseline_wander' in quality
        assert 'noise_level' in quality
    
    def test_analysis_result_dataclass(self):
        """Test ECGAnalysisResult dataclass."""
        from ecg_analyzer import ECGAnalysisResult
        
        result = ECGAnalysisResult(
            patient_name="Test",
            recording_date="2025-01-01",
            duration_seconds=30.0,
            sampling_rate=512,
            num_samples=15360,
            lead="I",
            device_rhythm="Sinus Rhythm",
            device_bpm=72,
            num_beats=36,
            calculated_bpm=72.0,
            r_peak_indices=[100, 612, 1124],
            r_peak_times=[0.2, 1.2, 2.2],
            rr_intervals_ms=[1000.0, 1000.0],
            rr_mean_ms=1000.0,
            rr_std_ms=10.0,
            rr_min_ms=990.0,
            rr_max_ms=1010.0,
            hrv_sdnn_ms=10.0,
            hrv_rmssd_ms=8.0,
            hrv_pnn50=5.0,
            signal_quality="good",
            baseline_wander="minimal",
            noise_level="low",
            rhythm_regularity="regular",
            rhythm_assessment="Normal sinus rhythm",
            premature_beats=0,
            avg_qrs_amplitude_mv=1.0,
            avg_rr_interval_ms=1000.0,
            clinical_flags=["No abnormalities detected"],
            recommendations=["Routine follow-up"]
        )
        
        assert result.calculated_bpm == 72.0
        assert result.num_beats == 36
    
    def test_generate_report(self):
        """Test report generation."""
        from ecg_analyzer import ECGAnalysisResult, generate_report
        
        result = ECGAnalysisResult(
            patient_name="Test Patient",
            recording_date="2025-01-01",
            duration_seconds=30.0,
            sampling_rate=512,
            num_samples=15360,
            lead="I",
            device_rhythm="Sinus Rhythm",
            device_bpm=72,
            num_beats=36,
            calculated_bpm=72.0,
            r_peak_indices=[],
            r_peak_times=[],
            rr_intervals_ms=[],
            rr_mean_ms=833.0,
            rr_std_ms=10.0,
            rr_min_ms=820.0,
            rr_max_ms=850.0,
            hrv_sdnn_ms=10.0,
            hrv_rmssd_ms=8.0,
            hrv_pnn50=5.0,
            signal_quality="good",
            baseline_wander="minimal",
            noise_level="low",
            rhythm_regularity="regular",
            rhythm_assessment="Normal sinus rhythm",
            premature_beats=0,
            avg_qrs_amplitude_mv=1.0,
            avg_rr_interval_ms=833.0,
            clinical_flags=["No abnormalities"],
            recommendations=["Routine follow-up"]
        )
        
        report = generate_report(result)
        
        assert "ECG ANALYSIS REPORT" in report
        assert "Test Patient" in report
        assert "72" in report  # BPM
        assert "HRV" in report
        assert "DISCLAIMER" in report
    
    def test_analyze_ecg_function(self):
        """Test the main analyze_ecg function."""
        from ecg_analyzer import analyze_ecg
        
        # Generate synthetic ECG-like signal
        fs = 512
        duration = 10
        t = np.linspace(0, duration, fs * duration)
        
        # Simulate ECG with R peaks every ~833ms (72 BPM)
        signal = np.zeros_like(t)
        rr_interval = 833 / 1000  # seconds
        for i in range(12):  # 12 beats in 10 seconds
            peak_time = i * rr_interval
            idx = int(peak_time * fs)
            if idx < len(signal):
                # Add R peak
                signal[idx] = 1.0
                # Add some surrounding waveform
                if idx > 0:
                    signal[idx-1] = 0.3
                if idx < len(signal) - 1:
                    signal[idx+1] = 0.3
        
        result = analyze_ecg(
            time_s=t,
            voltage_mv=signal,
            patient_name="Test",
            recording_date="2025-01-01",
            device_rhythm="Sinus Rhythm",
            device_bpm=72,
            sampling_rate=fs
        )
        
        assert result.duration_seconds == pytest.approx(10.0, rel=0.1)
        assert result.sampling_rate == 512


class TestWFDBExport:
    """Tests for WFDB export functionality."""
    
    def test_wfdb_import(self):
        """Test that WFDB is available."""
        import wfdb
        assert wfdb is not None
    
    def test_wfdb_export_function(self):
        """Test WFDB export function exists."""
        from ecg_analyzer import export_to_wfdb, WFDB_AVAILABLE
        assert export_to_wfdb is not None
        assert WFDB_AVAILABLE is True


class TestPeakDetection:
    """Tests for R-peak detection."""
    
    def test_scipy_peak_detection(self):
        """Test scipy-based peak detection fallback."""
        from ecg_analyzer import _detect_peaks_scipy
        
        # Create signal with clear peaks
        fs = 512
        t = np.linspace(0, 5, fs * 5)
        signal = np.zeros_like(t)
        
        # Add peaks every 512 samples (1 second)
        for i in range(5):
            idx = i * fs + fs // 2
            if idx < len(signal):
                signal[idx] = 1.0
        
        peaks = _detect_peaks_scipy(signal, fs)
        
        # Should detect approximately 5 peaks
        assert len(peaks) >= 3
    
    def test_peak_detection_with_noise(self):
        """Test peak detection with noisy signal."""
        from ecg_analyzer import _detect_peaks_scipy
        
        fs = 512
        t = np.linspace(0, 5, fs * 5)
        
        # Clean signal with peaks
        signal = np.zeros_like(t)
        for i in range(5):
            idx = i * fs + fs // 2
            if idx < len(signal):
                signal[idx] = 1.0
        
        # Add noise
        np.random.seed(42)
        noise = np.random.normal(0, 0.1, len(signal))
        noisy_signal = signal + noise
        
        peaks = _detect_peaks_scipy(noisy_signal, fs)
        
        # Should still detect peaks despite noise
        assert len(peaks) >= 3


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_rr_intervals(self):
        """Test HRV calculation with empty intervals."""
        from ecg_analyzer import calculate_hrv_metrics
        
        hrv = calculate_hrv_metrics(np.array([]))
        
        assert hrv['sdnn_ms'] == 0
        assert hrv['rmssd_ms'] == 0
    
    def test_single_rr_interval(self):
        """Test HRV calculation with single interval."""
        from ecg_analyzer import calculate_hrv_metrics
        
        hrv = calculate_hrv_metrics(np.array([1000]))
        
        # Should handle gracefully
        assert 'mean_ms' in hrv
    
    def test_extreme_values(self):
        """Test with extreme R-R interval values."""
        from ecg_analyzer import calculate_hrv_metrics
        
        # Very short intervals (tachycardia)
        short_rr = np.array([400, 410, 390, 405])  # ~150 BPM
        hrv_short = calculate_hrv_metrics(short_rr)
        assert hrv_short['mean_ms'] == pytest.approx(400, rel=0.1)
        
        # Very long intervals (bradycardia)
        long_rr = np.array([1500, 1520, 1480, 1510])  # ~40 BPM
        hrv_long = calculate_hrv_metrics(long_rr)
        assert hrv_long['mean_ms'] == pytest.approx(1500, rel=0.1)

# Apple Watch ECG Extractor & Analyzer

A Python toolkit to extract ECG waveform data from Apple Watch ECG PDF exports and analyze it using professional-grade algorithms, including WFDB (PhysioNet). Includes both CLI tools and a web application.

## Features

### ECG Extractor (`ecg_extractor.py`)
- **PDF Vector Graphics Extraction**: Extracts the actual ECG waveform data from the PDF's vector graphics (not image processing)
- **Multi-row Support**: Properly handles the multi-row layout of Apple Watch ECG PDFs
- **Accurate Time/Voltage Conversion**: Converts PDF coordinates to real time (seconds) and voltage (mV)
- **R-Peak Detection**: Automatically detects R-peaks and calculates heart rate statistics
- **HRV Analysis**: Computes Heart Rate Variability metrics (SDNN, RMSSD)
- **Multiple Output Formats**: CSV, JSON, NumPy, and visualization
- **LLM-Ready Analysis Prompt**: Generates a detailed prompt for LLM-based ECG analysis

### ECG Analyzer (`ecg_analyzer.py`)
- **WFDB Integration**: Uses PhysioNet's WFDB library for professional QRS detection
- **Signal Quality Assessment**: Evaluates signal quality, baseline wander, and noise
- **Comprehensive HRV Metrics**: SDNN, RMSSD, pNN50, and more
- **Rhythm Analysis**: Regularity assessment and premature beat detection
- **PhysioNet Export**: Export to WFDB format for use with PhysioNet tools
- **Clinical Reports**: Generates user-friendly clinical analysis reports

### Web Application
- **Docker-based**: Easy deployment with Docker and docker-compose
- **Upload & Analyze**: Simple drag-and-drop PDF upload interface
- **Scientific Analysis**: Full WFDB-powered analysis displayed in browser
- **Downloadable Reports**: Export analysis results in multiple formats

## Screenshots

| Upload Interface | Analysis Results |
|:---:|:---:|
| ![Upload Interface](assets/1-demo.png) | ![Analysis Results](assets/2-demo.png) |

## Quick Start with Docker

```bash
# Build and run the web application
./run.sh build
./run.sh start

# Open http://localhost:8000 in your browser

# Run tests
./run.sh test

# Stop the application
./run.sh stop
```

Or use docker-compose:
```bash
docker-compose up -d
# Open http://localhost:8000
```

## CLI Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install pymupdf scipy numpy matplotlib wfdb
```

## CLI Usage

### Step 1: Extract ECG Data

```bash
python ecg_extractor.py ecg.pdf --output-dir ./output
```

This will generate:
- `ecg_ecg.csv` - Time-series data in CSV format
- `ecg_ecg.json` - Complete data with metadata and detected features
- `ecg_ecg.npz` - NumPy format for efficient loading
- `ecg_ecg.png` - Visualization plot
- `ecg_analysis_prompt.md` - LLM-ready analysis prompt

### Step 2: Analyze with WFDB

```bash
python ecg_analyzer.py output/ecg_ecg.json --output-dir ./output
```

This will generate:
- `ecg_analysis_report.txt` - Human-readable clinical report
- `ecg_analysis_result.json` - Structured analysis results
- `ecg_wfdb.dat` / `ecg_wfdb.hea` - PhysioNet-compatible WFDB format

### Example Analysis Report

```
======================================================================
                    ECG ANALYSIS REPORT
                    Apple Watch ECG Recording
======================================================================

PATIENT INFORMATION
----------------------------------------
  Name:            John Doe
  Recording Date:  22 Dec 2025
  Lead:            I

RECORDING DETAILS
----------------------------------------
  Duration:        30.0 seconds
  Sampling Rate:   512 Hz
  Signal Quality:  EXCELLENT

HEART RATE ANALYSIS
----------------------------------------
  Device Reading:  59 BPM
  Calculated:      58.4 BPM
  Device Rhythm:   Sinus Rhythm

RHYTHM ANALYSIS
----------------------------------------
  Regularity:      regular
  • Regular rhythm consistent with sinus rhythm

HEART RATE VARIABILITY (HRV)
----------------------------------------
  Mean R-R:        1026.8 ms
  SDNN:            72.2 ms
  RMSSD:           38.0 ms
  pNN50:           23.1%

CLINICAL SUMMARY
----------------------------------------
  Findings:
    ℹ️ Mild bradycardia (50-60 BPM)
  
  Recommendations:
    • Routine follow-up as clinically indicated
======================================================================
```

### Extractor Options

```bash
python ecg_extractor.py ecg.pdf --output-dir ./output  # Custom output directory
python ecg_extractor.py ecg.pdf --format json          # Only JSON output
python ecg_extractor.py ecg.pdf --format csv           # Only CSV output
python ecg_extractor.py ecg.pdf --no-resample          # Don't resample to 512Hz
```

### Analyzer Options

```bash
python ecg_analyzer.py data.json                    # Analyze and print report
python ecg_analyzer.py data.json -o ./analysis      # Save files to directory
python ecg_analyzer.py data.json --wfdb             # Force WFDB export
python ecg_analyzer.py data.json -q                 # Quiet mode (files only)
```

## Output Formats

### CSV Format

```csv
# Patient: John Doe
# Recording Date: 22 Dec 2025
# Rhythm: Sinus Rhythm
# Average BPM: 59
# Sampling Rate: 512 Hz
time_seconds,voltage_mv
0.000000,0.023456
0.001953,0.034567
...
```

### JSON Format

```json
{
  "metadata": {
    "patient_name": "John Doe",
    "recording_date": "22 Dec 2025",
    "rhythm_classification": "Sinus Rhythm",
    "average_bpm": 59,
    "sampling_rate_hz": 512,
    "lead": "I"
  },
  "signal": {
    "duration_seconds": 30.0,
    "num_samples": 15360,
    "time_seconds": [...],
    "voltage_mv": [...]
  },
  "detected_features": {
    "r_peak_indices": [...],
    "r_peak_times_s": [...],
    "heart_rate_stats": {
      "num_beats": 29,
      "heart_rate_bpm": 58.5,
      "rr_mean_ms": 1026.3,
      "hrv_sdnn_ms": 70.9,
      "hrv_rmssd_ms": 37.1
    }
  }
}
```

## Using with LLMs for Analysis

The tool generates an LLM-ready analysis prompt (`*_analysis_prompt.md`) that includes:

1. Patient and recording information
2. Automated R-peak detection results
3. Heart rate variability metrics
4. Individual beat waveform data
5. Full signal data (subsampled for context limits)
6. Detailed analysis instructions

You can use this prompt with any LLM capable of time-series analysis:

```python
with open('ecg_analysis_prompt.md') as f:
    prompt = f.read()

# Send to your LLM of choice
response = llm.analyze(prompt)
```

## Technical Details

### Extraction Process

1. **PDF Parsing**: Uses PyMuPDF to extract vector graphics from the PDF
2. **Color Detection**: Identifies ECG trace by its characteristic red color (RGB: 0.804, 0.039, 0.125)
3. **Row Detection**: Finds gaps in Y-coordinates to identify separate ECG rows
4. **Time Reconstruction**: Converts X-coordinates to time using paper speed (25 mm/s)
5. **Voltage Calibration**: Converts Y-coordinates to voltage using amplitude scale (10 mm/mV)
6. **Resampling**: Interpolates to uniform 512 Hz sampling rate

### R-Peak Detection Algorithm

- Uses scipy's `find_peaks` with adaptive threshold
- Minimum distance constraint (400ms) to avoid false positives
- Prominence-based filtering to distinguish R-peaks from T-waves
- Post-processing to remove spurious detections

### HRV Metrics

- **SDNN**: Standard deviation of R-R intervals (ms) - overall HRV indicator
- **RMSSD**: Root mean square of successive R-R differences (ms) - parasympathetic activity
- **pNN50**: Percentage of successive R-R intervals differing by >50ms
- **Rhythm Regularity**: Classified as regular (<50ms SDNN), slightly irregular (50-100ms), or irregular (>100ms)

### WFDB Format

The analyzer exports to PhysioNet's WFDB format, which can be used with:
- PhysioNet tools (rdsamp, rdann, etc.)
- WFDB Python library
- Any PhysioNet-compatible analysis software

## Limitations

- Only works with Apple Watch ECG PDF exports (Lead I only)
- Single-lead analysis has limitations compared to 12-lead ECG
- R-peak detection may be affected by noise or artifacts
- HRV metrics are simplified; clinical HRV analysis requires longer recordings
- **This tool is for educational/research purposes only - not for clinical diagnosis**

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

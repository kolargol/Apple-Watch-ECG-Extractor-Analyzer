/**
 * ECG Analyzer Web Application JavaScript
 */

// DOM Elements
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const fileInfo = document.getElementById('file-info');
const fileName = document.getElementById('file-name');
const clearFileBtn = document.getElementById('clear-file');
const analyzeBtn = document.getElementById('analyze-btn');
const progress = document.getElementById('progress');
const errorMessage = document.getElementById('error-message');
const uploadSection = document.getElementById('upload-section');
const resultsSection = document.getElementById('results-section');
const newAnalysisBtn = document.getElementById('new-analysis');

let selectedFile = null;
let analysisId = null;

// File Selection - only trigger click if not clicking on the label or input
uploadArea.addEventListener('click', (e) => {
    // Don't trigger if clicking on the label (it has its own for="file-input")
    if (e.target.tagName === 'LABEL' || e.target.tagName === 'INPUT') {
        return;
    }
    fileInput.click();
});

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

clearFileBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearFile();
});

analyzeBtn.addEventListener('click', analyzeECG);

newAnalysisBtn.addEventListener('click', resetToUpload);

function handleFileSelect(file) {
    // Validate file type
    if (!file.name.toLowerCase().endsWith('.pdf')) {
        showError('Please select a PDF file.');
        return;
    }
    
    // Validate file size (10 MB)
    if (file.size > 10 * 1024 * 1024) {
        showError('File is too large. Maximum size is 10 MB.');
        return;
    }
    
    selectedFile = file;
    fileName.textContent = file.name;
    fileInfo.classList.remove('hidden');
    uploadArea.classList.add('hidden');
    analyzeBtn.disabled = false;
    hideError();
}

function clearFile() {
    selectedFile = null;
    fileInput.value = '';
    fileInfo.classList.add('hidden');
    uploadArea.classList.remove('hidden');
    analyzeBtn.disabled = true;
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.classList.remove('hidden');
}

function hideError() {
    errorMessage.classList.add('hidden');
}

function showProgress() {
    progress.classList.remove('hidden');
    analyzeBtn.disabled = true;
}

function hideProgress() {
    progress.classList.add('hidden');
}

async function analyzeECG() {
    if (!selectedFile) return;
    
    hideError();
    showProgress();
    
    const formData = new FormData();
    formData.append('file', selectedFile);
    
    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.detail || 'Analysis failed');
        }
        
        analysisId = data.analysis_id;
        displayResults(data);
        
    } catch (error) {
        showError(error.message);
        analyzeBtn.disabled = false;
    } finally {
        hideProgress();
    }
}

function displayResults(data) {
    // Hide upload, show results
    uploadSection.classList.add('hidden');
    resultsSection.classList.remove('hidden');
    
    // Recording Information
    document.getElementById('patient-name').textContent = data.metadata.patient_name || 'Not specified';
    document.getElementById('recording-date').textContent = data.metadata.recording_date || 'Not specified';
    document.getElementById('duration').textContent = `${data.recording.duration_seconds} seconds`;
    document.getElementById('lead').textContent = `Lead ${data.metadata.lead}`;
    document.getElementById('sampling-rate').textContent = `${data.metadata.sampling_rate_hz} Hz`;
    
    // Signal Quality
    const qualityBadge = document.getElementById('signal-quality');
    qualityBadge.textContent = data.signal_quality.quality.toUpperCase();
    qualityBadge.className = `badge ${data.signal_quality.quality}`;
    
    // ECG Image
    document.getElementById('ecg-image').src = `/api/files/${analysisId}/ecg.png`;
    
    // Heart Rate
    document.getElementById('heart-rate').textContent = data.analysis.calculated_bpm;
    document.getElementById('device-bpm').textContent = data.recording.device_bpm;
    document.getElementById('num-beats').textContent = data.analysis.num_beats;
    document.getElementById('device-rhythm').textContent = data.recording.device_rhythm || 'Not specified';
    
    // Rhythm Analysis
    const regularityBadge = document.getElementById('rhythm-regularity');
    const regularity = data.analysis.rhythm_regularity;
    regularityBadge.textContent = regularity.replace(/-/g, ' ');
    regularityBadge.className = `badge ${regularity.replace(/\s+/g, '-')}`;
    
    document.getElementById('premature-beats').textContent = data.analysis.premature_beats;
    document.getElementById('rhythm-assessment').textContent = data.analysis.rhythm_assessment;
    
    // HRV Metrics
    document.getElementById('hrv-sdnn').textContent = data.hrv.sdnn_ms;
    document.getElementById('hrv-rmssd').textContent = data.hrv.rmssd_ms;
    document.getElementById('hrv-pnn50').textContent = data.hrv.pnn50;
    document.getElementById('hrv-mean-rr').textContent = data.hrv.rr_mean_ms;
    document.getElementById('rr-min').textContent = data.hrv.rr_min_ms;
    document.getElementById('rr-max').textContent = data.hrv.rr_max_ms;
    
    // R-R Intervals Chart
    renderRRChart(data.waveform.rr_intervals_ms);
    
    // NeuroKit2 Analysis
    if (data.neurokit && data.neurokit.analysis_summary) {
        const nkSection = document.getElementById('neurokit-section');
        nkSection.style.display = 'block';
        
        document.getElementById('nk-quality').textContent = data.neurokit.ecg_quality.toFixed(2);
        document.getElementById('nk-quality-label').textContent = data.neurokit.quality_label;
        document.getElementById('nk-rpeaks').textContent = data.neurokit.rpeaks_count;
        
        if (data.neurokit.hr_mean > 0) {
            document.getElementById('nk-hr').textContent = `${data.neurokit.hr_mean.toFixed(0)} ± ${data.neurokit.hr_std.toFixed(0)}`;
            document.getElementById('nk-hr-range').textContent = `${data.neurokit.hr_min.toFixed(0)}-${data.neurokit.hr_max.toFixed(0)} BPM`;
        }
        
        document.getElementById('nk-pwaves').textContent = data.neurokit.p_wave_count;
        
        // Frequency domain (if available)
        if (data.neurokit.hrv_lf > 0 || data.neurokit.hrv_hf > 0) {
            document.getElementById('nk-freq-domain').style.display = 'block';
            
            // Helper to format values or show N/A
            const fmt = (val, prec) => val > 0 ? val.toFixed(prec) : 'N/A';
            
            document.getElementById('nk-lf').textContent = fmt(data.neurokit.hrv_lf, 4);
            document.getElementById('nk-hf').textContent = fmt(data.neurokit.hrv_hf, 4);
            document.getElementById('nk-lf-hf').textContent = fmt(data.neurokit.hrv_lf_hf_ratio, 2);
            document.getElementById('nk-vlf').textContent = fmt(data.neurokit.hrv_vlf, 4);
            
            // Add warning for short recordings if needed
            const duration = data.recording.duration_seconds;
            const freqTitle = document.querySelector('#nk-freq-domain h4');
            if (duration < 300) { // Less than 5 minutes
                if (!document.getElementById('freq-warning')) {
                    const warning = document.createElement('span');
                    warning.id = 'freq-warning';
                    warning.style.fontSize = '0.8em';
                    warning.style.color = '#e67e22';
                    warning.style.marginLeft = '10px';
                    warning.title = 'Frequency domain HRV requires > 5 min for full validity (especially VLF/LF)';
                    warning.textContent = '⚠️ Short recording (estimates only)';
                    freqTitle.appendChild(warning);
                }
            }
        }
        
        document.getElementById('nk-summary').textContent = data.neurokit.analysis_summary;
    }
    
    // Clinical Summary
    const flagsList = document.getElementById('clinical-flags');
    flagsList.innerHTML = '';
    data.clinical.flags.forEach(flag => {
        const li = document.createElement('li');
        li.textContent = flag;
        flagsList.appendChild(li);
    });
    
    const recsList = document.getElementById('recommendations');
    recsList.innerHTML = '';
    data.clinical.recommendations.forEach(rec => {
        const li = document.createElement('li');
        li.textContent = rec;
        recsList.appendChild(li);
    });
    
    // Download Links
    document.getElementById('download-report').href = `/api/files/${analysisId}/report.txt`;
    document.getElementById('download-csv').href = `/api/files/${analysisId}/ecg.csv`;
    document.getElementById('download-json').href = `/api/files/${analysisId}/ecg.json`;
    document.getElementById('download-png').href = `/api/files/${analysisId}/ecg.png`;
}

function renderRRChart(intervals) {
    const chart = document.getElementById('rr-chart');
    chart.innerHTML = '';
    
    if (!intervals || intervals.length === 0) {
        chart.innerHTML = '<p style="text-align: center; color: #666;">No R-R intervals available</p>';
        return;
    }
    
    // Normalize intervals for chart height
    const maxRR = Math.max(...intervals);
    const minRR = Math.min(...intervals);
    const range = maxRR - minRR || 1;
    
    intervals.forEach((rr, i) => {
        const bar = document.createElement('div');
        bar.className = 'rr-bar';
        // Height between 20% and 100%
        const heightPercent = 20 + ((rr - minRR) / range) * 80;
        bar.style.height = `${heightPercent}%`;
        bar.title = `Beat ${i + 1}: ${rr} ms`;
        chart.appendChild(bar);
    });
}

function resetToUpload() {
    resultsSection.classList.add('hidden');
    uploadSection.classList.remove('hidden');
    clearFile();
    analysisId = null;
}

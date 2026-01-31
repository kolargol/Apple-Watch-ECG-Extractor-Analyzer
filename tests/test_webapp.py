"""
Web API Tests

Tests for the FastAPI web application endpoints.
"""

import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest_asyncio
from httpx import AsyncClient, ASGITransport


# Get API URL from environment or use default
API_URL = os.getenv("TEST_API_URL", "http://localhost:8000")


class TestWebAppLocal:
    """Tests that run against the local app (unit tests)."""
    
    @pytest.fixture
    def app(self):
        """Create test app instance."""
        from webapp.app import app
        return app
    
    @pytest_asyncio.fixture
    async def client(self, app):
        """Create async test client."""
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    
    @pytest.mark.asyncio
    async def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
    
    @pytest.mark.asyncio
    async def test_home_page(self, client):
        """Test home page returns HTML."""
        response = await client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "ECG Analyzer" in response.text
    
    @pytest.mark.asyncio
    async def test_upload_no_file(self, client):
        """Test upload endpoint without file."""
        response = await client.post("/api/analyze")
        assert response.status_code == 422  # Validation error
    
    @pytest.mark.asyncio
    async def test_upload_invalid_file_type(self, client):
        """Test upload with non-PDF file."""
        files = {"file": ("test.txt", b"not a pdf", "text/plain")}
        response = await client.post("/api/analyze", files=files)
        assert response.status_code == 400
        assert "PDF" in response.json()["detail"]
    
    @pytest.mark.asyncio
    async def test_upload_invalid_pdf(self, client):
        """Test upload with invalid PDF content."""
        # Create a fake PDF that's not an Apple Watch ECG
        fake_pdf = b"%PDF-1.4\n1 0 obj\n<</Type/Catalog>>\nendobj\ntrailer\n<</Root 1 0 R>>\n%%EOF"
        files = {"file": ("test.pdf", fake_pdf, "application/pdf")}
        response = await client.post("/api/analyze", files=files)
        # Should fail validation
        assert response.status_code in [400, 500]
    
    @pytest.mark.asyncio
    async def test_get_file_invalid_analysis_id(self, client):
        """Test file download with invalid analysis ID."""
        response = await client.get("/api/files/invalid-id/ecg.png")
        assert response.status_code == 400
        assert "Invalid analysis ID" in response.json()["detail"]
    
    @pytest.mark.asyncio
    async def test_get_file_invalid_filename(self, client):
        """Test file download with invalid filename."""
        response = await client.get("/api/files/12345678-1234-1234-1234-123456789012/malicious.exe")
        assert response.status_code == 400
        assert "Invalid filename" in response.json()["detail"]
    
    @pytest.mark.asyncio
    async def test_get_file_not_found(self, client):
        """Test file download when file doesn't exist."""
        response = await client.get("/api/files/12345678-1234-1234-1234-123456789012/ecg.png")
        assert response.status_code == 404


class TestValidation:
    """Tests for input validation functions."""
    
    def test_validate_apple_watch_ecg_import(self):
        """Test validation function can be imported."""
        from webapp.app import validate_apple_watch_ecg
        assert validate_apple_watch_ecg is not None
    
    def test_perform_analysis_import(self):
        """Test analysis function can be imported."""
        from webapp.app import perform_analysis
        assert perform_analysis is not None


class TestStaticFiles:
    """Tests for static file serving."""
    
    @pytest.fixture
    def app(self):
        from webapp.app import app
        return app
    
    @pytest_asyncio.fixture
    async def client(self, app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    
    @pytest.mark.asyncio
    async def test_css_file(self, client):
        """Test CSS file is served."""
        response = await client.get("/static/style.css")
        assert response.status_code == 200
        assert "text/css" in response.headers["content-type"]
    
    @pytest.mark.asyncio
    async def test_js_file(self, client):
        """Test JavaScript file is served."""
        response = await client.get("/static/app.js")
        assert response.status_code == 200
        assert "javascript" in response.headers["content-type"]


class TestIntegration:
    """Integration tests (require actual PDF file)."""
    
    @pytest.fixture
    def sample_pdf_path(self):
        """Get path to sample ECG PDF if available."""
        paths = [
            Path("/app/ecg.pdf"),
            Path("ecg.pdf"),
            Path("../ecg.pdf"),
        ]
        for p in paths:
            if p.exists():
                return p
        pytest.skip("No sample ECG PDF available for integration tests")
    
    @pytest.fixture
    def app(self):
        from webapp.app import app
        return app
    
    @pytest_asyncio.fixture
    async def client(self, app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    
    @pytest.mark.asyncio
    async def test_full_analysis_workflow(self, client, sample_pdf_path):
        """Test complete upload and analysis workflow."""
        with open(sample_pdf_path, "rb") as f:
            pdf_content = f.read()
        
        files = {"file": ("ecg.pdf", pdf_content, "application/pdf")}
        response = await client.post("/api/analyze", files=files)
        
        assert response.status_code == 200
        data = response.json()
        
        # Check response structure
        assert data["success"] is True
        assert "analysis_id" in data
        assert "metadata" in data
        assert "analysis" in data
        assert "hrv" in data
        assert "clinical" in data
        
        # Check analysis results
        assert data["analysis"]["num_beats"] > 0
        assert data["analysis"]["calculated_bpm"] > 0
        assert data["hrv"]["sdnn_ms"] >= 0
        
        # Check files are accessible
        analysis_id = data["analysis_id"]
        
        # Check PNG
        png_response = await client.get(f"/api/files/{analysis_id}/ecg.png")
        assert png_response.status_code == 200
        assert "image/png" in png_response.headers["content-type"]
        
        # Check CSV
        csv_response = await client.get(f"/api/files/{analysis_id}/ecg.csv")
        assert csv_response.status_code == 200
        
        # Check report
        report_response = await client.get(f"/api/files/{analysis_id}/report.txt")
        assert report_response.status_code == 200
        assert "ECG ANALYSIS REPORT" in report_response.text

"""Verify frontend API endpoint selection without a live server."""
import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"


class TestFrontendAPIConfiguration(unittest.TestCase):
    def assert_endpoint(self, environ, expected):
        ui = MagicMock()
        ui.text_area.return_value = "Synthetic message."
        ui.selectbox.return_value = "Singapore"
        ui.checkbox.return_value = False
        ui.form_submit_button.return_value = True

        requests = MagicMock()
        requests.post.return_value.status_code = 503

        with (
            patch.dict(os.environ, environ, clear=True),
            patch.dict(sys.modules, {"streamlit": ui, "requests": requests}),
        ):
            runpy.run_path(str(APP_PATH))

        requests.post.assert_called_once_with(
            expected,
            json={
                "message": "Synthetic message.",
                "jurisdiction": "Singapore",
                "external_processing_consent": False,
            },
            timeout=150,
        )

    def test_default_local_endpoint(self):
        self.assert_endpoint(
            {},
            "http://127.0.0.1:8000/api/v1/analyse/message",
        )

    def test_container_endpoint_override(self):
        endpoint = "http://backend:8000/api/v1/analyse/message"
        self.assert_endpoint({"FINSAFE_API_URL": endpoint}, endpoint)

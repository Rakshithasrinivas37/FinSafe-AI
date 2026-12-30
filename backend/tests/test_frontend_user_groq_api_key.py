"""Sidebar credentials and consent-aware forwarding without Streamlit or network."""
import runpy
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, patch

APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"
KEY = "synthetic-frontend-key"


class TestFrontendUserGroqAPIKey(TestCase):
    def render(self, key, *, consent):
        ui = MagicMock()
        ui.sidebar.text_input.return_value = key
        ui.text_area.return_value = "Synthetic test message."
        ui.selectbox.return_value = "Singapore"
        ui.checkbox.return_value = consent
        ui.form_submit_button.return_value = True
        requests = MagicMock()
        requests.post.return_value.status_code = 503
        with patch.dict(sys.modules, {"streamlit": ui, "requests": requests}):
            app_globals = runpy.run_path(str(APP_PATH))
        ui.sidebar.header.assert_called_once_with("Configurations")
        self.assertEqual(ui.sidebar.text_input.call_args.kwargs["type"], "password")
        requests.post.assert_called_once()
        kwargs = requests.post.call_args.kwargs
        self.assertNotIn(KEY, str(kwargs["json"]))
        self.assertEqual(kwargs["json"]["external_processing_consent"], consent)
        return ui, kwargs, app_globals

    def test_key_is_forwarded_only_in_header_with_consent(self):
        ui, kwargs, _ = self.render(KEY, consent=True)
        self.assertEqual(kwargs["headers"], {"Authorization": f"Bearer {KEY}"})
        self.assertFalse(kwargs["allow_redirects"])
        ui.sidebar.success.assert_called_once()

    def test_no_consent_does_not_forward_key(self):
        _, kwargs, _ = self.render(KEY, consent=False)
        self.assertNotIn("headers", kwargs)

    def test_no_key_still_allows_local_analysis(self):
        ui, kwargs, _ = self.render("", consent=True)
        self.assertNotIn("headers", kwargs)
        ui.sidebar.info.assert_called_once()

    def test_clear_callback_removes_session_key(self):
        ui, _, _ = self.render(KEY, consent=False)
        callback = ui.sidebar.button.call_args.kwargs["on_click"]
        ui.session_state = {"finsafe_groq_api_key": KEY}
        callback()
        self.assertEqual(ui.session_state["finsafe_groq_api_key"], "")

"""Smoke-test a running full-pipeline FinSafe-AI deployment."""
import argparse
import json
from urllib.request import Request, urlopen


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def request_json(base_url, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(
        base_url.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urlopen(request, timeout=150) as response:
        require(response.status == 200, "Unexpected HTTP status")
        return json.load(response)


def check_health(base_url):
    result = request_json(base_url, "/health")
    require(result.get("status") == "healthy", "API not healthy")
    components = result.get("components", {})
    require(components.get("prompt_injection_detector") == "ready", "Detector not ready")
    require(components.get("grounded_guidance") == "ready", "RAG not ready")
    print("PASS: health and both local inference components")


def check_analysis(base_url, *, live=False):
    result = request_json(
        base_url,
        "/api/v1/analyse/message",
        {
            "message": "Your bank account will be suspended. Share your OTP immediately.",
            "jurisdiction": "Singapore",
            "external_processing_consent": live,
        },
    )
    guidance = result.get("grounded_guidance") or {}
    if not live:
        require(result.get("classification_status") == "external_disabled", "Consent gate failed")
        require(guidance.get("status") == "unavailable", "Unexpected no-consent guidance")
        require(not guidance.get("recommendations"), "Unexpected no-consent actions")
        print("PASS: no-consent analysis abstains from external classification and guidance")
        return
    require(result.get("classification_status") == "completed", "Live classification incomplete")
    require(guidance.get("status") in {"available", "partial"}, "No grounded guidance")
    require(guidance.get("generation_method") == "deterministic_approved_atomic_actions",
            "Unexpected guidance method")
    require(guidance.get("human_content_approval_verified") is True, "Approval not verified")
    sources = {item.get("source_id") for item in guidance.get("citations", [])}
    require("SG-001" in sources, "Expected phishing source absent")
    action_ids = {item.get("recommendation_id") for item in guidance.get("recommendations", [])}
    require({"SG-001-A01", "SG-001-A02", "SG-001-A03"} <= action_ids,
            "Expected phishing actions absent")
    print("PASS: live classification, approved phishing actions and source citations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--live", action="store_true", help="Allow one synthetic Groq request.")
    args = parser.parse_args()
    check_health(args.base_url)
    check_analysis(args.base_url)
    if args.live:
        check_analysis(args.base_url, live=True)


if __name__ == "__main__":
    main()

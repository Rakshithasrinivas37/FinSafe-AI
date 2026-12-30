import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request

from backend.app.schemas.message import MessageAnalysisRequest, MessageAnalysisResponse
from backend.app.services.message_service import analyze_message
from backend.app.services.prompt_injection_service import PromptInjectionDetector
from backend.app.services.retrieval.guidance_runtime import GuidanceRuntime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()

    app.state.prompt_injection_detector = (
        PromptInjectionDetector()
    )

    runtime = GuidanceRuntime.from_environment()
    app.state.grounded_guidance_runtime = runtime
    try:
        runtime.start()
        yield
    finally:
        runtime.close()
        del app.state.grounded_guidance_runtime
        del app.state.prompt_injection_detector

app = FastAPI(lifespan=lifespan)

@app.get("/")
async def root():
    return {
        "application": "FinSafe AI",
        "message": "Welcome to FinSafe AI API",
        "version": "0.1.0",
    }


@app.get("/health")
async def health_check(request: Request):
    detector = getattr(
        request.app.state,
        "prompt_injection_detector",
        None,
    )

    runtime = getattr(request.app.state, "grounded_guidance_runtime", None)

    detector_ready = (
        detector is not None
        and detector.is_ready is True
    )

    return {
        "status": (
            "healthy" if detector_ready else "degraded"
        ),
        "application": "FinSafe AI",
        "components": {
            "prompt_injection_detector": (
                "ready" if detector_ready else "unavailable"
            ),
            "grounded_guidance": runtime.status if runtime is not None else "disabled",
        },
    }


@app.get("/api/v1/info")
async def application_info():
    return {
        "name": "FinSafe AI",
        "description": "GenAI-powered personal financial safety assistant",
        "version": "0.1.0",
        "status": "development",
    }

def request_groq_api_key(http_request: Request) -> str | None:
    """Read one well-formed bearer credential without exposing it in validation errors."""
    values = http_request.headers.getlist("authorization")
    if len(values) != 1:
        return None
    scheme, separator, key = values[0].partition(" ")
    if (
        scheme.lower() != "bearer"
        or not separator
        or not 1 <= len(key) <= 512
        or not all(33 <= ord(char) <= 126 for char in key)
        or "," in key
    ):
        return None
    return key


@app.post(
    "/api/v1/analyse/message",
    response_model=MessageAnalysisResponse,
)
def analyse_user_message(
    request: MessageAnalysisRequest,
    http_request: Request,
):
    detector = http_request.app.state.prompt_injection_detector

    runtime = getattr(http_request.app.state, "grounded_guidance_runtime", None)

    # A public request must never inherit a deployment or developer's key.
    api_key = (
        request_groq_api_key(http_request)
        if request.external_processing_consent
        else None
    )
    return analyze_message(
        request,
        detector=detector,
        guidance_runtime=runtime if runtime is not None and runtime.enabled else None,
        groq_api_key=api_key,
        use_environment_key=False,
    )

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from backend.app.schemas.message import MessageAnalysisRequest, MessageAnalysisResponse
from backend.app.services.message_service import analyze_message
from backend.app.services.prompt_injection_service import PromptInjectionDetector


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.prompt_injection_detector = PromptInjectionDetector()

    try:
        yield
    finally:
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
async def health_check():
    return {
        "status": "healthy",
        "application": "FinSafe AI",
    }

@app.get("/api/v1/info")
async def application_info():
    return {
        "name": "FinSafe AI",
        "description": "GenAI-powered personal financial safety assistant",
        "version": "0.1.0",
        "status": "development",
    }

@app.post(
    "/api/v1/analyse/message",
    response_model=MessageAnalysisResponse,
)
def analyse_user_message(
    request: MessageAnalysisRequest,
    http_request: Request,
):
    detector = http_request.app.state.prompt_injection_detector

    return analyze_message(
        request,
        detector=detector,
    )
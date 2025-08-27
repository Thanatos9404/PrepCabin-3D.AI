# backend/main.py
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import os
from .config import config
from .api.upload import router as upload_router
from .api.enhanced_websocket import handle_enhanced_websocket_connection

app = FastAPI(
    title="3D Interview AI Backend",
    description="AI-powered interview simulation platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(config.UPLOAD_DIR, exist_ok=True)
os.makedirs(config.MODELS_DIR, exist_ok=True)

app.include_router(upload_router, prefix="/api", tags=["upload"])

@app.websocket("/ws/interview/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await handle_enhanced_websocket_connection(websocket, session_id)

@app.get("/")
async def root():
    return {"message": "3D Interview AI Backend is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}


@app.post("/api/generate-questions")
async def generate_interview_questions(request: dict):
    from .services.question_generator import question_generator
    from .models.user import UserProfile

    profile = UserProfile(**request.get("profile"))
    company = request.get("company")
    cv_data = request.get("cv_data")

    questions = question_generator.generate_questions(
        user_profile=profile,
        cv_data=cv_data,
        company=company
    )

    return {
        "questions": [q.__dict__ for q in questions],
        "total_duration": sum(q.expected_duration for q in questions),
        "quality_metrics": question_generator.test_question_quality(questions, profile)
    }


app = FastAPI(
    title="3D Interview AI Backend - Enhanced",
    description="AI-powered interview simulation with Mozilla TTS, audio quality detection, profanity filtering, and intelligent caching",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(config.UPLOAD_DIR, exist_ok=True)
os.makedirs(config.MODELS_DIR, exist_ok=True)

app.include_router(upload_router, prefix="/api", tags=["upload"])

@app.websocket("/ws/enhanced-interview/{session_id}")
async def enhanced_websocket_endpoint(websocket: WebSocket, session_id: str):
    await handle_enhanced_websocket_connection(websocket, session_id)

@app.get("/")
async def root():
    return {
        "message": "3D Interview AI Backend - Enhanced Version",
        "features": [
            "Mozilla TTS with Indian English support",
            "Audio quality detection and validation",
            "Profanity filtering and content moderation",
            "Context-aware follow-up questions",
            "Multi-level response caching",
            "Comprehensive interview analytics"
        ]
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "2.0.0", "enhancements": "active"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)

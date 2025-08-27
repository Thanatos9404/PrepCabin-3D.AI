from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import os
import uuid
from ..config import config
from ..services.cv_parser import cv_parser
from ..models.user import UserProfile

router = APIRouter()


@router.post("/upload-cv")
async def upload_cv(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    if file.size > config.MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size too large")

    try:
        os.makedirs(config.UPLOAD_DIR, exist_ok=True)

        file_id = str(uuid.uuid4())
        file_path = config.UPLOAD_DIR / f"{file_id}.pdf"

        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        cv_text = cv_parser.extract_text_from_pdf(str(file_path))
        cv_data = cv_parser.parse_cv_content(cv_text)

        os.remove(file_path)

        return JSONResponse({
            "status": "success",
            "file_id": file_id,
            "cv_data": cv_data.dict()
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing CV: {str(e)}")


@router.post("/create-profile")
async def create_profile(profile_data: dict):
    try:
        profile = UserProfile(**profile_data)
        session_id = str(uuid.uuid4())

        return JSONResponse({
            "status": "success",
            "session_id": session_id,
            "profile": profile.dict()
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid profile data: {str(e)}")

from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime
from dataclasses import dataclass, field

class UserProfile(BaseModel):
    name: str
    email: str
    phone: Optional[str] = None
    education_level: str
    field_of_study: str
    years_experience: int
    target_role: str
    target_company: Optional[str] = None
    skills: List[str]
    career_goals: str
    preferred_location: Optional[str] = None
    salary_expectation: Optional[str] = None
    availability: Optional[str] = None
    additional_info: Optional[str] = None

class CVData(BaseModel):
    raw_text: str
    structured_data: Dict
    skills_extracted: List[str]
    experience_years: int
    education_details: List[Dict]
    work_history: List[Dict]

class InterviewSession(BaseModel):
    session_id: str
    user_profile: UserProfile
    cv_data: Optional[CVData] = None
    questions: List[Dict] = field(default_factory=list)
    responses: List[Dict] = field(default_factory=list)
    current_question_index: int = 0
    start_time: datetime
    end_time: Optional[datetime] = None
    mode: str = "text"
    status: str = "active"

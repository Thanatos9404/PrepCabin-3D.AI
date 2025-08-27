# backend/models/interview.py
from pydantic import BaseModel, Field
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from datetime import datetime


@dataclass
class Question:
    id: int
    question_text: str
    category: str  # behavioral, technical, situational, company_specific
    difficulty_level: str  # easy, medium, hard
    expected_duration: int  # in seconds
    follow_up_questions: List[str] = field(default_factory=list)
    evaluation_criteria: List[str] = field(default_factory=list)


@dataclass
class InterviewState:
    session_id: str
    current_question_index: int = 0
    questions: List[Question] = None
    answered_questions: List[Dict] = None
    is_asking_followup: bool = False
    current_followup_index: int = 0
    start_time: datetime = None
    user_profile: Dict = None

    def __post_init__(self):
        if self.questions is None:
            self.questions = []
        if self.answered_questions is None:
            self.answered_questions = []
        if self.start_time is None:
            self.start_time = datetime.now()


# Add InterviewSession as an alias to InterviewState for compatibility
InterviewSession = InterviewState


class Response(BaseModel):
    question_id: int
    response_text: str
    response_audio_path: Optional[str] = None
    timestamp: datetime
    duration: float
    confidence_score: Optional[float] = None


class InterviewScore(BaseModel):
    technical_skills: float
    communication: float
    problem_solving: float
    cultural_fit: float
    overall_score: float
    detailed_feedback: Dict
    recommendations: List[str]
    strengths: List[str]
    areas_for_improvement: List[str]


class InterviewReport(BaseModel):
    session_id: str
    user_name: str
    interview_date: datetime
    duration_minutes: int
    questions_answered: int
    score: InterviewScore
    question_breakdown: List[Dict]
    final_verdict: str
    next_steps: List[str]



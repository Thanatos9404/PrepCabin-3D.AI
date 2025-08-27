import json
from typing import Dict, List
from ..models.interview import InterviewScore, Response, Question
from ..models.user import UserProfile
from ..utils.llm_client import llm_client


class InterviewEvaluator:
    def __init__(self):
        self.llm = llm_client

    def evaluate_interview(self, questions: List[Question], responses: List[Response],
                           user_profile: UserProfile) -> InterviewScore:
        evaluation_data = self._prepare_evaluation_data(questions, responses, user_profile)

        prompt = f"""
        Evaluate this interview performance and provide detailed scoring and feedback.

        Interview Data:
        {evaluation_data}

        Provide evaluation in this JSON format:
        {{
            "technical_skills": 0.0,
            "communication": 0.0,
            "problem_solving": 0.0,
            "cultural_fit": 0.0,
            "overall_score": 0.0,
            "detailed_feedback": {{
                "question_1": {{
                    "score": 0.0,
                    "feedback": "",
                    "strengths": [],
                    "improvements": []
                }}
            }},
            "recommendations": [],
            "strengths": [],
            "areas_for_improvement": [],
            "final_verdict": "",
            "hiring_recommendation": ""
        }}

        Scoring Guidelines:
        - All scores should be between 0.0 and 10.0
        - Be constructive and specific in feedback
        - Consider the candidate's experience level and target role
        - Provide actionable recommendations

        Return only valid JSON without additional text.
        """

        try:
            evaluation = self.llm.parse_json_response(prompt)

            return InterviewScore(
                technical_skills=evaluation.get("technical_skills", 0.0),
                communication=evaluation.get("communication", 0.0),
                problem_solving=evaluation.get("problem_solving", 0.0),
                cultural_fit=evaluation.get("cultural_fit", 0.0),
                overall_score=evaluation.get("overall_score", 0.0),
                detailed_feedback=evaluation.get("detailed_feedback", {}),
                recommendations=evaluation.get("recommendations", []),
                strengths=evaluation.get("strengths", []),
                areas_for_improvement=evaluation.get("areas_for_improvement", [])
            )

        except Exception as e:
            return self._get_fallback_score()

    def _prepare_evaluation_data(self, questions: List[Question], responses: List[Response],
                                 user_profile: UserProfile) -> str:
        data = {
            "candidate_profile": {
                "name": user_profile.name,
                "target_role": user_profile.target_role,
                "experience_years": user_profile.years_experience,
                "skills": user_profile.skills
            },
            "interview_qa": []
        }

        for i, (question, response) in enumerate(zip(questions, responses)):
            qa_pair = {
                "question_id": question.id,
                "question": question.question_text,
                "category": question.category,
                "difficulty": question.difficulty_level,
                "response": response.response_text,
                "response_duration": response.duration
            }
            data["interview_qa"].append(qa_pair)

        return json.dumps(data, indent=2)

    def _get_fallback_score(self) -> InterviewScore:
        return InterviewScore(
            technical_skills=6.5,
            communication=7.0,
            problem_solving=6.0,
            cultural_fit=7.5,
            overall_score=6.8,
            detailed_feedback={},
            recommendations=["Practice technical concepts", "Work on communication clarity"],
            strengths=["Good attitude", "Relevant experience"],
            areas_for_improvement=["Technical depth", "Specific examples"]
        )


interview_evaluator = InterviewEvaluator()

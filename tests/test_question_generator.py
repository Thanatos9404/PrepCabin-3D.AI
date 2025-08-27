# backend/tests/test_question_generator.py
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.services.question_generator import question_generator
from backend.models.user import UserProfile, CVData
import json


def test_question_generator():
    """Test the question generator with various profiles."""

    # Test Profile 1: Junior Developer
    junior_profile = UserProfile(
        name="John Doe",
        email="john@example.com",
        target_role="Software Engineer",
        years_experience=1,
        education_level="Bachelor's",
        field_of_study="Computer Science",
        skills=["Python", "JavaScript", "React", "Node.js"],
        career_goals="Become a full-stack developer at a tech company"
    )

    # Test Profile 2: Senior Engineer
    senior_profile = UserProfile(
        name="Jane Smith",
        email="jane@example.com",
        target_role="Senior AI Engineer",
        years_experience=7,
        education_level="Master's",
        field_of_study="Machine Learning",
        skills=["Python", "TensorFlow", "PyTorch", "AWS", "Docker", "Kubernetes"],
        career_goals="Lead AI initiatives and mentor junior developers"
    )

    # Test with different scenarios
    test_cases = [
        {
            "name": "Junior Developer - No Company",
            "profile": junior_profile,
            "company": None
        },
        {
            "name": "Junior Developer - Google",
            "profile": junior_profile,
            "company": "Google"
        },
        {
            "name": "Senior Engineer - Microsoft",
            "profile": senior_profile,
            "company": "Microsoft"
        }
    ]

    for test_case in test_cases:
        print(f"\n{'=' * 50}")
        print(f"Testing: {test_case['name']}")
        print(f"{'=' * 50}")

        # Generate questions
        questions = question_generator.generate_questions(
            user_profile=test_case['profile'],
            company=test_case['company']
        )

        # Display results
        print(f"Generated {len(questions)} questions:")
        for i, q in enumerate(questions, 1):
            print(f"\n{i}. [{q.category.upper()}] {q.question_text}")
            print(f"   Difficulty: {q.difficulty_level} | Duration: {q.expected_duration}s")
            if q.follow_up_questions:
                print(f"   Follow-ups: {q.follow_up_questions[:2]}")

        # Test quality
        quality_scores = question_generator.test_question_quality(questions, test_case['profile'])
        print(f"\nQuality Scores:")
        for metric, score in quality_scores.items():
            print(f"  {metric}: {score:.2f}")

        # Calculate overall score
        overall_score = sum(quality_scores.values()) / len(quality_scores)
        print(f"  Overall Quality: {overall_score:.2f}")


if __name__ == "__main__":
    test_question_generator()

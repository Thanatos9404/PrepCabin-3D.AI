# backend/services/question_generator.py
import json
import random
import re
from typing import List, Dict, Optional
from ..models.user import UserProfile, CVData
from ..models.interview import Question
from ..utils.llm_client import llm_client
from ..config import config


class QuestionGenerator:
    def __init__(self):
        self.llm = llm_client
        self.max_retries = 2

    def generate_questions(
            self,
            user_profile: UserProfile,
            cv_data: CVData = None,
            company: str = None,
            difficulty_preference: str = "balanced"
    ) -> List[Question]:
        context = self._build_enhanced_context(user_profile, cv_data, company)
        distribution = self._get_question_distribution(user_profile, difficulty_preference)

        for attempt in range(self.max_retries):
            try:
                questions = self._generate_with_llm(context, distribution, company, user_profile)
                if questions and len(questions) >= config.MAX_QUESTIONS - 2:
                    return questions
            except Exception as e:
                print(f"LLM generation attempt {attempt + 1} failed: {e}")
                continue

        return self._get_smart_fallback_questions(user_profile, company)

    def _generate_with_llm(self, context: str, distribution: Dict[str, int], company: str, user_profile: UserProfile) -> \
    List[Question]:
        prompt = self._create_enhanced_prompt(context, distribution, company, user_profile)

        try:
            response_text = self.llm.generate_completion(
                prompt,
                model=config.DEFAULT_LLM_MODEL,
                max_tokens=3000
            )

            cleaned_json = self._extract_and_clean_json(response_text)
            response_data = json.loads(cleaned_json)
            questions = self._parse_questions_response(response_data)
            questions = self._validate_and_enhance_questions(questions, user_profile)

            return questions

        except Exception as e:
            print(f"LLM parsing error: {e}")
            raise e

    def _create_enhanced_prompt(self, context: str, distribution: Dict[str, int], company: str,
                                user_profile: UserProfile) -> str:
        skills_list = ', '.join(user_profile.skills[:5])

        prompt = f"""You are an expert technical recruiter. Create {config.MAX_QUESTIONS} highly personalized interview questions.

        CANDIDATE PROFILE:
        {context}
        
        QUESTION DISTRIBUTION:
        - Behavioral: {distribution.get('behavioral', 4)} questions (past experiences, motivations, teamwork)
        - Technical: {distribution.get('technical', 3)} questions (specific to: {skills_list})
        - Situational: {distribution.get('situational', 2)} questions (problem-solving scenarios)
        - Company: {distribution.get('company_specific', 1)} questions{f' about {company}' if company else ''}
        
        PERSONALIZATION REQUIREMENTS:
        1. Reference their specific skills: {skills_list}
        2. Mention their role: {user_profile.target_role}
        3. Consider {user_profile.years_experience} years experience level
        4. Include field context: {user_profile.field_of_study}
        5. Reference their goal: {user_profile.career_goals}
        
        QUALITY STANDARDS:
        - Each question must be specific to this candidate
        - Progressive difficulty (start easy, build complexity)
        - Include realistic follow-up questions
        - Professional, realistic interview style
        
        OUTPUT FORMAT (JSON ONLY):
        {{
          "questions": [
            {{
              "id": 1,
              "question_text": "As a {user_profile.target_role} with {user_profile.years_experience} year(s) of experience, describe a project where you used {user_profile.skills[0] if user_profile.skills else 'your primary skill'}. What role did you play in [specific aspect]?",
              "category": "behavioral",
              "difficulty_level": "easy",
              "expected_duration": 120,
              "follow_up_questions": ["How did you collaborate with teammates on this project?", "What feedback did you incorporate?"]
            }}
          ]
        }}
        
        Return ONLY the JSON object with no additional text, formatting, or explanations."""

        return prompt


    def _extract_and_clean_json(self, response_text: str) -> str:
        response_text = response_text.strip()

        if response_text.startswith('```'):
            response_text = response_text[7:]
        elif response_text.startswith('```'):
            response_text = response_text[3:]

        if response_text.endswith('```'):
            response_text = response_text[:-3]

        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1

        if start_idx == -1 or end_idx == 0:
            raise ValueError("No JSON found in response")

        json_text = response_text[start_idx:end_idx]

        json_text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', json_text)
        json_text = re.sub(r'\\n', ' ', json_text)
        json_text = re.sub(r'\\t', ' ', json_text)
        json_text = re.sub(r',(\s*[}$$])', r'\1', json_text)
        json_text = json_text.replace('\\"', '"')

        return json_text


    def _build_enhanced_context(self, user_profile: UserProfile, cv_data: CVData, company: str) -> str:
        context = f"""Name: {user_profile.name}
        Target Role: {user_profile.target_role}
        Experience: {user_profile.years_experience} years
        Education: {user_profile.education_level} in {user_profile.field_of_study}
        Key Skills: {', '.join(user_profile.skills[:8])}
        Career Goals: {user_profile.career_goals}"""

        if company:
            context += f"\nTarget Company: {company}"

        if cv_data and cv_data.structured_data:
            projects = cv_data.structured_data.get('projects', [])
            work_history = cv_data.work_history or []

            if projects:
                context += f"\nRecent Projects: {len(projects)} projects completed"

            if work_history:
                recent_role = work_history.get('title', 'Previous role')
                context += f"\nMost Recent Role: {recent_role}"

        return context


    def _get_question_distribution(self, user_profile: UserProfile, difficulty_preference: str) -> Dict[str, int]:
        experience = user_profile.years_experience
        total = config.MAX_QUESTIONS

        if experience <= 2:
            return {"behavioral": 4, "technical": 3, "situational": 2, "company_specific": 1}
        elif experience <= 5:
            return {"behavioral": 3, "technical": 4, "situational": 2, "company_specific": 1}
        else:
            return {"behavioral": 2, "technical": 4, "situational": 3, "company_specific": 1}


    def _parse_questions_response(self, response: Dict) -> List[Question]:
        questions = []

        for i, q_data in enumerate(response.get("questions", [])):
            if not q_data.get("question_text", "").strip():
                continue

            question = Question(
                id=q_data.get("id", i + 1),
                question_text=q_data.get("question_text", "").strip(),
                category=q_data.get("category", "behavioral"),
                difficulty_level=q_data.get("difficulty_level", "medium"),
                expected_duration=q_data.get("expected_duration", 120),
                follow_up_questions=q_data.get("follow_up_questions", [])
            )
            questions.append(question)

        return questions


    def _validate_and_enhance_questions(self, questions: List[Question], user_profile: UserProfile) -> List[Question]:
        enhanced = []

        for question in questions[:config.MAX_QUESTIONS]:
            if not question.question_text.strip():
                continue

            if not question.follow_up_questions:
                question.follow_up_questions = self._get_default_followups(question.category)

            if question.expected_duration < 60 or question.expected_duration > 300:
                question.expected_duration = 120

            if not question.question_text.endswith('?'):
                question.question_text += '?'

            enhanced.append(question)

        return enhanced


    def _get_default_followups(self, category: str) -> List[str]:
        defaults = {
            "behavioral": [
                "What was your specific role in this situation?",
                "How did you measure the success of your approach?"
            ],
            "technical": [
                "How would you optimize this solution?",
                "What edge cases would you consider?"
            ],
            "situational": [
                "What factors would influence your decision?",
                "How would you communicate this to stakeholders?"
            ],
            "company_specific": [
                "How does this align with our company values?",
                "What excites you most about this opportunity?"
            ]
        }
        return defaults.get(category, ["Could you elaborate on that?"])

    def _get_smart_fallback_questions(self, user_profile: UserProfile, company: str = None) -> List[Question]:
        questions = []
        skills = user_profile.skills
        role = user_profile.target_role
        experience = user_profile.years_experience
        field = user_profile.field_of_study

        questions.append(Question(
            id=1,
            question_text=f"Tell me about your background and why you're interested in the {role} role.",
            category="behavioral",
            difficulty_level="easy",
            expected_duration=120,
            follow_up_questions=["What attracts you to this field?", "How did you develop these interests?"]
        ))

        if skills:
            primary_skill = skills
            questions.append(Question(
                id=2,
                question_text=f"Describe a challenging project where you used {primary_skill}. What obstacles did you face?",
                category="technical",
                difficulty_level="medium",
                expected_duration=180,
                follow_up_questions=[f"How did you learn {primary_skill}?",
                                     "What would you improve about your approach?"]
            ))

        if experience <= 2:
            questions.append(Question(
                id=3,
                question_text="Describe a time when you had to learn something completely new for a project. How did you approach it?",
                category="situational",
                difficulty_level="medium",
                expected_duration=180,
                follow_up_questions=["What resources did you use?", "How do you typically learn new concepts?"]
            ))
        else:
            questions.append(Question(
                id=3,
                question_text="Tell me about a time you had to make a technical decision with limited information. What was your process?",
                category="situational",
                difficulty_level="hard",
                expected_duration=200,
                follow_up_questions=["How did you validate your decision?", "What would you do differently?"]
            ))

        questions.append(Question(
            id=4,
            question_text=f"How would you approach designing a {field.lower()} system that needs to scale to handle thousands of users?",
            category="technical",
            difficulty_level="medium",
            expected_duration=240,
            follow_up_questions=["What would be your biggest concerns?", "How would you handle data consistency?"]
        ))

        if company:
            company_questions = {
                'google': "If you could improve any Google product, which would you choose and what changes would you make?",
                'microsoft': "Microsoft values collaboration and growth mindset. Tell me about a time you helped a colleague grow professionally.",
                'amazon': "Describe a time when you had to work backwards from a customer need to design a solution.",
                'meta': "How would you approach building a feature that needs to work for billions of users worldwide?"
            }

            company_question = company_questions.get(company.lower(),
                                                     f"What do you know about {company} and why do you want to work there?")

            questions.append(Question(
                id=5,
                question_text=company_question,
                category="company_specific",
                difficulty_level="medium",
                expected_duration=180,
                follow_up_questions=["How would you measure success?", "What challenges do you anticipate?"]
            ))
        else:
            questions.append(Question(
                id=5,
                question_text="Where do you see yourself in the next 3-5 years, and how does this role fit into those plans?",
                category="behavioral",
                difficulty_level="easy",
                expected_duration=120,
                follow_up_questions=["What skills do you want to develop?", "What kind of projects excite you most?"]
            ))

        return questions[:config.MAX_QUESTIONS]


    def test_question_quality(self, questions: List[Question], user_profile: UserProfile) -> Dict[str, float]:
        scores = {
            'personalization': 0.0,
            'difficulty_progression': 0.0,
            'category_distribution': 0.0,
            'question_relevance': 0.0
        }

        if not questions:
            return scores

        profile_keywords = set([
            user_profile.target_role.lower(),
            user_profile.field_of_study.lower(),
            *[skill.lower() for skill in user_profile.skills[:5]]
        ])

        personalized_count = 0
        for question in questions:
            question_text = question.question_text.lower()
            if any(keyword in question_text for keyword in profile_keywords if len(keyword) > 2):
                personalized_count += 1

        scores['personalization'] = min(personalized_count / len(questions), 1.0)

        difficulties = {'easy': 1, 'medium': 2, 'hard': 3}
        first_half = questions[:len(questions) // 2]
        second_half = questions[len(questions) // 2:]

        first_avg = sum(difficulties.get(q.difficulty_level, 2) for q in first_half) / len(first_half)
        second_avg = sum(difficulties.get(q.difficulty_level, 2) for q in second_half) / len(second_half)

        scores['difficulty_progression'] = 1.0 if second_avg >= first_avg else 0.5

        categories = set(q.category for q in questions)
        ideal_categories = {'behavioral', 'technical', 'situational'}
        scores['category_distribution'] = len(categories.intersection(ideal_categories)) / len(ideal_categories)

        relevant_count = sum(1 for q in questions
                             if 8 <= len(q.question_text.split()) <= 50
                             and q.question_text.endswith('?'))
        scores['question_relevance'] = relevant_count / len(questions)

        return scores


question_generator = QuestionGenerator()

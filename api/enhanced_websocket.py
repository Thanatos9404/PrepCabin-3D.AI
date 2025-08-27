# backend/api/enhanced_websocket.py
import json
import base64
import asyncio
from datetime import datetime
from typing import Dict, List
from fastapi import WebSocket, WebSocketDisconnect

from ..services.enhanced_voice_handler import enhanced_voice_handler
from ..services.question_generator import question_generator
from ..models.interview import InterviewState, Question
from ..models.user import UserProfile


class EnhancedInterviewManager:
    def __init__(self):
        self.active_sessions = {}

    async def start_enhanced_interview(self, websocket: WebSocket, session_id: str, profile_data: Dict):
        """Start interview with all enhancements."""
        try:
            profile = UserProfile(**profile_data.get("profile", {}))
            questions = question_generator.generate_questions(
                user_profile=profile,
                company=profile_data.get("company")
            )

            session_state = InterviewState(
                session_id=session_id,
                questions=questions,
                user_profile=profile_data
            )

            self.active_sessions[session_id] = session_state

            # Enhanced welcome with Mozilla TTS
            welcome_message = f"Hello {profile.name}! Welcome to your AI-powered interview. I'm using advanced voice synthesis to ensure clear communication. We'll go through {len(questions)} personalized questions together. Please speak clearly and let me know if you need me to repeat anything. Let's begin!"

            welcome_audio = await enhanced_voice_handler.convert_question_to_speech(
                welcome_message,
                context={'category': 'introduction', 'session_start': True}
            )

            await websocket.send_json({
                "type": "enhanced_welcome",
                "data": {
                    "message": welcome_message,
                    "audio_data": base64.b64encode(welcome_audio).decode() if welcome_audio else None,
                    "total_questions": len(questions),
                    "features_enabled": [
                        "Mozilla TTS for natural voice",
                        "Audio quality detection",
                        "Profanity filtering",
                        "Context-aware follow-ups",
                        "Response caching for speed"
                    ]
                }
            })

            await asyncio.sleep(3)
            await self.send_next_question(websocket, session_id)

        except Exception as e:
            await websocket.send_json({
                "type": "error",
                "message": f"Failed to start enhanced interview: {str(e)}"
            })

    async def send_next_question(self, websocket: WebSocket, session_id: str):
        """Send question with enhanced TTS."""
        session = self.active_sessions.get(session_id)
        if not session or session.current_question_index >= len(session.questions):
            await self.end_interview(websocket, session_id)
            return

        current_question = session.questions[session.current_question_index]

        # Enhanced TTS with context
        context = {
            'category': current_question.category,
            'difficulty': current_question.difficulty_level,
            'question_number': session.current_question_index + 1
        }

        question_audio = await enhanced_voice_handler.convert_question_to_speech(
            current_question.question_text,
            context=context
        )

        await websocket.send_json({
            "type": "enhanced_question",
            "data": {
                "question_id": current_question.id,
                "question_text": current_question.question_text,
                "category": current_question.category,
                "difficulty": current_question.difficulty_level,
                "expected_duration": current_question.expected_duration,
                "question_number": session.current_question_index + 1,
                "total_questions": len(session.questions),
                "audio_data": base64.b64encode(question_audio).decode() if question_audio else None,
                "recording_tips": [
                    "Speak clearly and at normal pace",
                    "Stay close to your microphone",
                    "Avoid background noise",
                    "Take your time to think before responding"
                ]
            }
        })

    async def process_enhanced_voice_answer(self, websocket: WebSocket, session_id: str, audio_data: str):
        """Process voice with all quality checks and filtering."""
        session = self.active_sessions.get(session_id)
        if not session:
            return

        try:
            audio_bytes = base64.b64decode(audio_data)

            # 1. Audio Quality Check
            print("🔍 Checking audio quality...")
            quality_analysis = enhanced_voice_handler.analyze_audio_quality(audio_bytes)

            if not quality_analysis['is_acceptable']:
                await self.request_audio_rerecording(websocket, quality_analysis)
                return

            # 2. Speech to Text
            print("🎤 Converting speech to text...")
            answer_text = enhanced_voice_handler.convert_speech_to_text(audio_bytes)

            if not answer_text or len(answer_text.split()) < 3:
                retry_message = "I didn't catch that clearly. The audio quality seems good, but I couldn't understand the words. Please speak a bit more clearly and try again."
                retry_audio = await enhanced_voice_handler.convert_question_to_speech(retry_message)

                await websocket.send_json({
                    "type": "speech_unclear",
                    "data": {
                        "message": retry_message,
                        "audio_data": base64.b64encode(retry_audio).decode() if retry_audio else None,
                        "quality_metrics": quality_analysis['metrics']
                    }
                })
                return

            # 3. Profanity Check
            print("🛡️ Checking for inappropriate content...")
            profanity_check = enhanced_voice_handler.filter_profanity(answer_text)

            if not profanity_check['is_clean']:
                await self.handle_inappropriate_content(websocket, profanity_check)
                return

            # 4. Enhanced Analysis with Context
            print("🧠 Analyzing answer with context...")
            current_question = session.questions[session.current_question_index]
            session_context = {
                'session_id': session_id,
                'question_number': session.current_question_index + 1,
                'previous_answers': session.answered_questions
            }

            analysis = enhanced_voice_handler.analyze_answer_with_context(
                current_question, answer_text, session_context
            )

            # 5. Generate Contextual Response
            interviewer_response = await enhanced_voice_handler.generate_interviewer_response(
                current_question, answer_text, analysis, session_context
            )

            response_audio = await enhanced_voice_handler.convert_question_to_speech(
                interviewer_response,
                context={'type': 'feedback', 'score': analysis['score']}
            )

            # Store comprehensive answer data
            session.answered_questions.append({
                "question_id": current_question.id,
                "question_text": current_question.question_text,
                "answer_text": answer_text,
                "analysis": analysis,
                "interviewer_response": interviewer_response,
                "audio_quality": quality_analysis,
                "profanity_check": profanity_check,
                "timestamp": datetime.now().isoformat(),
                "processing_time": "enhanced_pipeline"
            })

            # Send comprehensive response
            await websocket.send_json({
                "type": "enhanced_response",
                "data": {
                    "response_text": interviewer_response,
                    "audio_data": base64.b64encode(response_audio).decode() if response_audio else None,
                    "analysis": {
                        "quality": analysis.get("quality", "adequate"),
                        "score": analysis.get("score", 5),
                        "feedback": analysis.get("feedback", ""),
                        "key_points": analysis.get("key_points", []),
                        "technical_depth": analysis.get("technical_depth", 0)
                    },
                    "transcribed_text": answer_text,
                    "audio_quality_score": quality_analysis.get('overall_score', 0.5),
                    "context_followups": analysis.get('context_based_followups', [])
                }
            })

            # Enhanced follow-up logic
            await asyncio.sleep(2)
            await self.handle_enhanced_followups(websocket, session_id, current_question, answer_text, analysis)

        except Exception as e:
            print(f"❌ Enhanced processing error: {e}")
            error_msg = "I encountered an issue processing your response. Please try again."
            error_audio = await enhanced_voice_handler.convert_question_to_speech(error_msg)

            await websocket.send_json({
                "type": "processing_error",
                "data": {
                    "message": error_msg,
                    "audio_data": base64.b64encode(error_audio).decode() if error_audio else None,
                    "error_details": str(e)
                }
            })

    async def request_audio_rerecording(self, websocket: WebSocket, quality_analysis: Dict):
        """Request rerecording with specific feedback."""
        issues = quality_analysis.get('issues', [])
        recommendations = quality_analysis.get('recommendations', [])

        message = f"I'd like you to record that again. I detected some audio issues: {', '.join(issues)}. "
        message += f"Please try: {', '.join(recommendations[:2])}."

        rerecord_audio = await enhanced_voice_handler.convert_question_to_speech(message)

        await websocket.send_json({
            "type": "audio_quality_issue",
            "data": {
                "message": message,
                "audio_data": base64.b64encode(rerecord_audio).decode() if rerecord_audio else None,
                "quality_issues": issues,
                "recommendations": recommendations,
                "metrics": quality_analysis.get('metrics', {})
            }
        })

    async def handle_inappropriate_content(self, websocket: WebSocket, profanity_check: Dict):
        """Handle inappropriate content professionally."""
        message = "I'd prefer to keep our conversation professional. Could you please rephrase your response in a more appropriate way?"

        warning_audio = await enhanced_voice_handler.convert_question_to_speech(message)

        await websocket.send_json({
            "type": "content_warning",
            "data": {
                "message": message,
                "audio_data": base64.b64encode(warning_audio).decode() if warning_audio else None,
                "action_required": "rephrase_response"
            }
        })

    async def handle_enhanced_followups(self, websocket: WebSocket, session_id: str,
                                        question: Question, answer_text: str, analysis: Dict):
        """Handle context-aware follow-ups."""
        session = self.active_sessions.get(session_id)
        if not session:
            return

        # Check if follow-up is appropriate
        should_followup = (
                analysis.get('score', 5) >= 6 and
                len(answer_text.split()) >= 15 and
                len(answer_text.split()) < 100 and
                not session.is_asking_followup
        )

        if should_followup:
            # Get context-based follow-up
            context_followups = analysis.get('context_based_followups', [])

            if context_followups:
                followup_text = context_followups[0]
                session.is_asking_followup = True

                followup_audio = await enhanced_voice_handler.convert_question_to_speech(
                    followup_text,
                    context={'type': 'followup', 'contextual': True}
                )

                await websocket.send_json({
                    "type": "context_followup",
                    "data": {
                        "question_text": followup_text,
                        "audio_data": base64.b64encode(followup_audio).decode() if followup_audio else None,
                        "is_contextual": True,
                        "context_type": "conversation_aware"
                    }
                })
                return

            # Fallback to standard follow-up
            elif question.follow_up_questions:
                followup_text = question.follow_up_questions[0]
                session.is_asking_followup = True

                followup_audio = await enhanced_voice_handler.convert_question_to_speech(followup_text)

                await websocket.send_json({
                    "type": "standard_followup",
                    "data": {
                        "question_text": followup_text,
                        "audio_data": base64.b64encode(followup_audio).decode() if followup_audio else None,
                        "is_contextual": False
                    }
                })
                return

        # Move to next question
        session.current_question_index += 1
        session.is_asking_followup = False

        await asyncio.sleep(3)
        await self.send_next_question(websocket, session_id)

    async def end_interview(self, websocket: WebSocket, session_id: str):
        """End interview with comprehensive summary."""
        session = self.active_sessions.get(session_id)
        if not session:
            return

        answers = session.answered_questions
        if not answers:
            return

        # Calculate comprehensive metrics
        avg_score = sum(a["analysis"]["score"] for a in answers) / len(answers)
        avg_audio_quality = sum(a.get("audio_quality", {}).get("overall_score", 0.5) for a in answers) / len(answers)

        # Generate personalized conclusion
        conclusion = self.generate_personalized_conclusion(answers, avg_score, avg_audio_quality)

        final_audio = await enhanced_voice_handler.convert_question_to_speech(
            conclusion,
            context={'type': 'conclusion', 'score': avg_score}
        )

        await websocket.send_json({
            "type": "enhanced_interview_complete",
            "data": {
                "conclusion": conclusion,
                "audio_data": base64.b64encode(final_audio).decode() if final_audio else None,
                "comprehensive_summary": {
                    "total_questions": len(answers),
                    "average_score": round(avg_score, 1),
                    "average_audio_quality": round(avg_audio_quality, 2),
                    "technical_depth": sum(a["analysis"].get("technical_depth", 0) for a in answers),
                    "key_strengths": self.extract_key_strengths(answers),
                    "improvement_areas": self.extract_improvement_areas(answers),
                    "standout_responses": [a for a in answers if a["analysis"]["score"] >= 8]
                }
            }
        })

        # Cleanup
        if session_id in enhanced_voice_handler.conversation_context:
            del enhanced_voice_handler.conversation_context[session_id]
        del self.active_sessions[session_id]

    def generate_personalized_conclusion(self, answers: List[Dict], avg_score: float, audio_quality: float) -> str:
        """Generate personalized interview conclusion."""

        # Check for standout projects
        bharatvaani_mentioned = any("Bharatvaani" in a["answer_text"] for a in answers)

        if bharatvaani_mentioned and avg_score >= 7:
            return f"Excellent interview! Your work on Bharatvaani demonstrates exceptional innovation and technical skill. With an average score of {avg_score:.1f}/10, you've shown strong expertise across multiple areas. Your clear communication and detailed technical examples make you a standout candidate."
        elif avg_score >= 8:
            return f"Outstanding performance! You achieved an impressive average score of {avg_score:.1f}/10. Your technical expertise, clear communication, and detailed examples demonstrate exactly the kind of skills we're looking for."
        elif avg_score >= 6:
            return f"Strong interview! You scored an average of {avg_score:.1f}/10, showing solid technical knowledge and good communication skills. Your practical experience comes through clearly."
        else:
            return f"Thank you for the interview. Your average score was {avg_score:.1f}/10. Focus on providing more specific technical examples and details about your project experiences for future interviews."

    def extract_key_strengths(self, answers: List[Dict]) -> List[str]:
        """Extract key strengths from interview."""
        strengths = []

        high_scores = [a for a in answers if a["analysis"]["score"] >= 8]
        if len(high_scores) >= len(answers) * 0.6:
            strengths.append("Consistently high-quality responses")

        technical_depth = sum(a["analysis"].get("technical_depth", 0) for a in answers)
        if technical_depth >= 15:
            strengths.append("Strong technical expertise")

        if any("Bharatvaani" in a["answer_text"] for a in answers):
            strengths.append("Innovative project experience")

        return strengths or ["Clear communication"]

    def extract_improvement_areas(self, answers: List[Dict]) -> List[str]:
        """Extract areas for improvement."""
        improvements = []

        low_scores = [a for a in answers if a["analysis"]["score"] < 5]
        if len(low_scores) >= len(answers) * 0.4:
            improvements.append("Provide more detailed technical examples")

        short_answers = [a for a in answers if len(a["answer_text"].split()) < 30]
        if len(short_answers) >= len(answers) * 0.5:
            improvements.append("Elaborate more on experiences and specific challenges")

        return improvements or ["Continue developing technical communication skills"]


enhanced_interview_manager = EnhancedInterviewManager()


async def handle_enhanced_websocket_connection(websocket: WebSocket, session_id: str):
    """Enhanced WebSocket handler with all features."""
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_json()
            message_type = data.get("type")

            if message_type == "start_enhanced_interview":
                await enhanced_interview_manager.start_enhanced_interview(
                    websocket, session_id, data.get("data", {})
                )

            elif message_type == "enhanced_voice_answer":
                await enhanced_interview_manager.process_enhanced_voice_answer(
                    websocket, session_id, data.get("audio_data", "")
                )

            elif message_type == "ready_for_next":
                await enhanced_interview_manager.send_next_question(websocket, session_id)

            elif message_type == "skip_question":
                session = enhanced_interview_manager.active_sessions.get(session_id)
                if session:
                    session.current_question_index += 1
                    await enhanced_interview_manager.send_next_question(websocket, session_id)

            else:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Unknown message type: {message_type}"
                })

    except WebSocketDisconnect:
        print(f"Enhanced WebSocket disconnected for session: {session_id}")
    except Exception as e:
        print(f"Enhanced WebSocket error for session {session_id}: {e}")
    finally:
        # Cleanup
        if session_id in enhanced_interview_manager.active_sessions:
            del enhanced_interview_manager.active_sessions[session_id]

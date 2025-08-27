# backend/tests/test_real_voice_interview.py
import asyncio
import base64
import sys
import os
import io
import pyaudio
import wave
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from backend.services.enhanced_voice_handler import voice_handler
from backend.services.question_generator import question_generator
from backend.models.user import UserProfile
from backend.models.interview import InterviewState


class RealVoiceInterviewTester:
    def __init__(self):
        self.session_state = None
        self.audio_format = pyaudio.paInt16
        self.channels = 1
        self.sample_rate = 16000
        self.chunk_size = 1024

    def record_audio(self, duration_seconds: int = 15) -> bytes:
        """Record audio optimized for speed."""
        print(f"🎤 Recording for {duration_seconds} seconds... Speak now!")

        audio = pyaudio.PyAudio()

        stream = audio.open(
            format=self.audio_format,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )

        frames = []
        for i in range(int(self.sample_rate / self.chunk_size * duration_seconds)):
            try:
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                frames.append(data)
            except Exception as e:
                break

        stream.stop_stream()
        stream.close()
        audio.terminate()

        print("🔴 Recording stopped!")

        # Convert to WAV
        wav_data = io.BytesIO()
        with wave.open(wav_data, 'wb') as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(audio.get_sample_size(self.audio_format))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(frames))

        return wav_data.getvalue()

    async def run_real_voice_interview(self):
        """Fast interview test with accurate analysis."""
        print("🎙️ Fast & Accurate Voice Interview Test")
        print("=" * 50)
        print("⚡ Optimized for speed and real analysis!")

        profile = UserProfile(
            name="Test User",
            email="test@example.com",
            target_role="Senior Software Engineer",
            years_experience=5,
            education_level="Master's",
            field_of_study="Computer Science",
            skills=["Python", "React", "AWS", "AI"],
            career_goals="Lead technical teams"
        )

        print("📝 Generating questions...")
        questions = question_generator.generate_questions(
            user_profile=profile,
            company="Google"
        )

        print(f"✅ Generated {len(questions)} questions")

        self.session_state = InterviewState(
            session_id="fast-test",
            questions=questions,
            user_profile=profile.__dict__
        )

        welcome_msg = "Hello! This is a fast, accurate voice interview test. I'll analyze your responses properly based on content quality."
        welcome_audio = await voice_handler.convert_question_to_speech(welcome_msg)

        if welcome_audio:
            with open("fast_welcome.mp3", "wb") as f:
                f.write(welcome_audio)
            print("🗣️ Welcome: fast_welcome.mp3")

        input("\nPress Enter to start...")

        for i, question in enumerate(questions[:2]):
            start_time = datetime.now()
            await self.test_fast_question(question, i + 1)
            end_time = datetime.now()
            print(f"⏱️ Question {i + 1} completed in {(end_time - start_time).total_seconds():.1f} seconds")

            if i < 1:
                input("\nPress Enter for next question...")

        self.show_results()

    async def test_fast_question(self, question, question_num: int):
        """Fast question testing with accurate analysis."""
        print(f"\n🔤 Question {question_num}: {question.category.upper()}")
        print(f"📝 {question.question_text}")

        # Quick TTS
        question_audio = await voice_handler.convert_question_to_speech(question.question_text)
        if question_audio:
            filename = f"fast_q{question_num}.mp3"
            with open(filename, "wb") as f:
                f.write(question_audio)
            print(f"💾 Audio: {filename}")

        input("Press Enter to record your answer...")

        try:
            # Record answer
            audio_data = self.record_audio(duration_seconds=15)

            debug_file = f"recorded_{question_num}.wav"
            with open(debug_file, "wb") as f:
                f.write(audio_data)
            print(f"💾 Recording: {debug_file}")

            # Fast STT
            print("🔍 Transcribing...")
            transcribed_text = voice_handler.convert_speech_to_text(audio_data)

            if not transcribed_text:
                print("❌ No speech detected. Check microphone.")
                return

            print(f"📝 You said: '{transcribed_text}'")

            # Fast, accurate analysis
            print("🧠 Analyzing content...")
            analysis = voice_handler.analyze_answer_quality(question, transcribed_text)

            print(f"\n📊 REAL ANALYSIS:")
            print(f"   Quality: {analysis['quality']}")
            print(f"   Score: {analysis['score']}/10")
            print(f"   Key Points: {', '.join(analysis['key_points'])}")
            print(f"   Technical Depth: {analysis.get('technical_depth', 0)}")
            print(f"   Negative Indicators: {analysis.get('negative_indicators', 0)}")
            print(f"   Feedback: {analysis['feedback']}")

            # Generate response
            interviewer_response = voice_handler.generate_interviewer_response(
                question, transcribed_text, analysis
            )
            print(f"🎙️ Interviewer: {interviewer_response}")

            # TTS response
            response_audio = await voice_handler.convert_question_to_speech(interviewer_response)
            if response_audio:
                response_file = f"response_{question_num}.mp3"
                with open(response_file, "wb") as f:
                    f.write(response_audio)
                print(f"💾 Response: {response_file}")

            # Store results
            self.session_state.answered_questions.append({
                "question_id": question.id,
                "question_text": question.question_text,
                "answer_text": transcribed_text,
                "analysis": analysis,
                "interviewer_response": interviewer_response,
                "timestamp": datetime.now().isoformat(),
                "word_count": len(transcribed_text.split())
            })

            # Smart follow-up
            if voice_handler.should_ask_followup(question, transcribed_text, analysis):
                followup = voice_handler.get_next_followup_question(question)
                if not followup:
                    followup = voice_handler.generate_smart_followup(transcribed_text, analysis)

                if followup:
                    print(f"➡️ Follow-up: {followup}")
                    followup_audio = await voice_handler.convert_question_to_speech(followup)
                    if followup_audio:
                        with open(f"followup_{question_num}.mp3", "wb") as f:
                            f.write(followup_audio)

        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()

    def show_results(self):
        """Show accurate results."""
        print("\n🎯 FAST INTERVIEW COMPLETE!")
        print("=" * 50)

        if not self.session_state.answered_questions:
            print("❌ No answers processed.")
            return

        answers = self.session_state.answered_questions
        scores = [a["analysis"]["score"] for a in answers]
        avg_score = sum(scores) / len(scores)

        print(f"📈 Questions: {len(answers)}")
        print(f"📊 Average Score: {avg_score:.1f}/10")
        print(f"📊 Score Range: {min(scores)}-{max(scores)}")

        print(f"\n📋 DETAILED BREAKDOWN:")
        for i, answer in enumerate(answers, 1):
            analysis = answer["analysis"]
            print(f"\n{i}. {analysis['quality'].upper()} ({analysis['score']}/10)")
            print(f"   Said: {answer['answer_text'][:60]}...")
            print(f"   Key Points: {', '.join(analysis['key_points'])}")
            print(f"   Feedback: {analysis['feedback'][:80]}...")
            if analysis.get('negative_indicators', 0) > 0:
                print(f"   ⚠️ Negative indicators: {analysis['negative_indicators']}")

        print(f"\n🎧 Files: fast_q*.mp3, response_*.mp3, recorded_*.wav")


async def main():
    """Fast main function."""
    try:
        import pyaudio
        print("✅ PyAudio ready")
    except ImportError:
        print("❌ Install PyAudio: pip install pyaudio")
        return

    print("🚀 Fast & Accurate Voice Interview System")
    print("• Optimized Whisper small.en model")
    print("• Rule-based accurate analysis")
    print("• No LLM dependency for speed")
    print("• Real scoring based on content")

    tester = RealVoiceInterviewTester()
    await tester.run_real_voice_interview()

    print("\n✨ Fast test complete!")
    print("🎯 Now shows REAL analysis - bad answers get low scores!")


if __name__ == "__main__":
    asyncio.run(main())

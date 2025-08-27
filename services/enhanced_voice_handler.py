# backend/services/enhanced_voice_handler.py
import asyncio
import io
import base64
import json
import re
import hashlib
import time
import tempfile
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import requests_cache
import redis
import librosa
import numpy as np
from better_profanity import profanity
from faster_whisper import WhisperModel

# Fast TTS imports
from gtts import gTTS
import edge_tts

from ..config import config
from ..models.interview import InterviewState, Question


class EnhancedVoiceHandler:
    def __init__(self):
        # Initialize fast STT
        self.whisper_model = WhisperModel("small.en", device="cpu", compute_type="int8")

        # TTS Configuration - Prioritize speed and Indian accent
        self.tts_engines = {
            'gtts': {'priority': 1, 'available': True, 'supports_ssml': False},
            'edge': {'priority': 2, 'available': True, 'supports_ssml': True}
        }

        # Initialize profanity filter
        profanity.load_censor_words()
        print("✅ Profanity filter loaded")

        # Setup caching system
        self.setup_caching()

        # Audio quality thresholds
        self.audio_quality_threshold = {
            'min_volume': 0.01,
            'max_noise_ratio': 0.3,
            'min_speech_ratio': 0.4,
            'min_clarity_score': 0.6
        }

        # Question context storage
        self.conversation_context = {}

        print("🚀 Enhanced Voice Handler initialized with fast TTS!")

    def setup_caching(self):
        """Setup multi-level caching system."""
        try:
            self.redis_client = redis.Redis(
                host='localhost',
                port=6379,
                decode_responses=True,
                socket_timeout=1
            )
            self.redis_client.ping()
            self.use_redis = True
            print("✅ Redis cache connected")
        except:
            self.use_redis = False
            print("⚠️ Redis not available, using memory cache")

        requests_cache.install_cache('voice_interview_cache', expire_after=3600)
        self.memory_cache = {}
        self.cache_ttl = 1800

    async def convert_question_to_speech(self, question_text: str, context: Dict = None) -> bytes:
        """Fast TTS conversion with engine-specific text processing."""

        # Check cache first
        cache_key = self.generate_cache_key("tts", question_text)
        cached_audio = self.get_from_cache(cache_key)
        if cached_audio:
            print("🎯 Using cached TTS audio")
            return base64.b64decode(cached_audio.encode())

        print(f"🎙️ Generating speech with fast TTS...")
        start_time = time.time()

        # Try TTS engines in priority order
        audio_bytes = None

        # Method 1: gTTS (Primary - Fast Indian accent)
        try:
            # Clean text for gTTS (no SSML)
            gtts_text = self.enhance_text_for_gtts(question_text, context)
            audio_bytes = await self._generate_gtts_audio(gtts_text)
            if audio_bytes:
                print("✅ Generated with gTTS (Indian accent)")
        except Exception as e:
            print(f"⚠️ gTTS failed: {e}")

        # Method 2: Edge TTS (Fallback - Supports SSML)
        if not audio_bytes:
            try:
                # Enhanced text with SSML for Edge TTS
                edge_text = self.enhance_text_for_edge(question_text, context)
                audio_bytes = await self._generate_edge_audio(edge_text)
                if audio_bytes:
                    print("✅ Generated with Edge TTS")
            except Exception as e:
                print(f"⚠️ Edge TTS failed: {e}")

        if not audio_bytes:
            print("❌ All TTS methods failed")
            return b""

        generation_time = time.time() - start_time
        print(f"✅ TTS generated in {generation_time:.2f}s")

        # Cache the result
        self.set_cache(cache_key, base64.b64encode(audio_bytes).decode(), ttl=7200)

        return audio_bytes

    def enhance_text_for_gtts(self, text: str, context: Dict = None) -> str:
        """Clean text enhancement for gTTS (NO SSML markup)."""

        # Remove extra punctuation
        text = re.sub(r'[?]{2,}', '?', text)
        text = re.sub(r'[.]{2,}', '.', text)

        # Add natural pauses using punctuation (gTTS respects these)
        if context and context.get('category'):
            category = context['category'].lower()
            if category == 'technical':
                # More pauses for technical questions using periods
                text = text.replace(',', ', ')
                text = text.replace('?', '? ')
            elif category == 'behavioral':
                # Natural conversational pace
                text = text.replace(',', ', ')
                text = text.replace('?', '? ')

        # Improve pronunciation for Indian English (gTTS friendly)
        tech_replacements = {
            'API': 'A P I',
            'AWS': 'A W S',
            'CI/CD': 'C I C D',
            'JavaScript': 'Java Script',
            'Node.js': 'Node dot J S',
            'React': 'React',
            'Python': 'Python',
            'AI': 'A I',
            'ML': 'M L',
            'UI': 'U I',
            'UX': 'U X',
            'CSS': 'C S S',
            'HTML': 'H T M L'
        }

        for original, replacement in tech_replacements.items():
            text = text.replace(original, replacement)

        # Clean up any leftover markup
        text = re.sub(r'<[^>]+>', '', text)

        return text

    def enhance_text_for_edge(self, text: str, context: Dict = None) -> str:
        """Enhanced text with SSML for Edge TTS (supports markup)."""

        # Remove extra punctuation
        text = re.sub(r'[?]{2,}', '?', text)
        text = re.sub(r'[.]{2,}', '.', text)

        # Add SSML pauses for Edge TTS
        if context and context.get('category'):
            category = context['category'].lower()
            if category == 'technical':
                # Slower pace for technical questions
                text = text.replace(',', ', <break time="400ms"/>')
                text = text.replace('.', '. <break time="600ms"/>')
                text = text.replace('?', '? <break time="800ms"/>')
            elif category == 'behavioral':
                # Natural conversational pace
                text = text.replace(',', ', <break time="300ms"/>')
                text = text.replace('.', '. <break time="500ms"/>')
                text = text.replace('?', '? <break time="700ms"/>')
        else:
            # Default pauses
            text = text.replace(',', ', <break time="250ms"/>')
            text = text.replace('.', '. <break time="400ms"/>')
            text = text.replace('?', '? <break time="600ms"/>')

        # Improve pronunciation with SSML phonemes if needed
        tech_replacements = {
            'API': '<phoneme alphabet="ipa" ph="eɪ piː aɪ">API</phoneme>',
            'AWS': '<say-as interpret-as="spell-out">AWS</say-as>',
            'JavaScript': '<emphasis level="moderate">JavaScript</emphasis>',
            'React': '<emphasis level="moderate">React</emphasis>',
        }

        # Use simpler replacements for Edge TTS
        simple_replacements = {
            'API': 'A P I',
            'AWS': 'A W S',
            'CI/CD': 'C I C D',
            'JavaScript': 'Java Script',
            'Node.js': 'Node dot J S',
            'Python': 'Python',
            'AI': 'A I',
            'ML': 'M L'
        }

        for original, replacement in simple_replacements.items():
            text = text.replace(original, replacement)

        return text

    async def _generate_gtts_audio(self, text: str) -> bytes:
        """Generate audio using Google TTS with Indian accent."""

        def _sync_gtts():
            # Use Indian English accent
            tts = gTTS(
                text=text,
                lang='en',
                tld='co.in',  # Indian accent
                slow=False
            )

            # Save to temporary file
            with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp_file:
                temp_path = tmp_file.name

            tts.save(temp_path)

            # Read audio data
            with open(temp_path, 'rb') as f:
                audio_data = f.read()

            # Cleanup
            os.unlink(temp_path)
            return audio_data

        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _sync_gtts)

    async def _generate_edge_audio(self, text: str) -> bytes:
        """Generate audio using Microsoft Edge TTS with SSML support."""
        # Use Indian English voice
        voice = "en-IN-NeerjaNeural"  # Indian female voice
        # Alternative: "en-IN-PrabhatNeural" for male voice

        communicate = edge_tts.Communicate(text, voice)
        audio_data = b""

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]

        return audio_data

    def convert_speech_to_text(self, audio_data: bytes) -> str:
        """Enhanced STT with quality validation."""

        if not audio_data or len(audio_data) < 1000:
            return ""

        try:
            # Save temporarily for analysis
            temp_file = "temp_audio_analysis.wav"
            with open(temp_file, "wb") as f:
                f.write(audio_data)

            # Enhanced Whisper transcription with Indian accent support
            segments, info = self.whisper_model.transcribe(
                temp_file,
                language="en",
                beam_size=5,
                best_of=5,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt="Professional interview response about technology, software engineering, Python, React, AI, and career experiences. The speaker has an Indian accent and discusses technical projects like Bharatvaani clearly."
            )

            # Collect transcription
            text_parts = []
            for segment in segments:
                clean_text = segment.text.strip()
                if clean_text:
                    text_parts.append(clean_text)

            final_text = " ".join(text_parts).strip()

            # Post-processing corrections for Indian English and tech terms
            final_text = self.post_process_indian_english(final_text)

            # Cleanup temp file
            try:
                os.remove(temp_file)
            except:
                pass

            print(f"🔍 STT Result: '{final_text}'")
            return final_text

        except Exception as e:
            print(f"❌ STT Error: {e}")
            return ""

    def post_process_indian_english(self, text: str) -> str:
        """Post-process for Indian English pronunciations and common tech terms."""

        corrections = {
            # Indian name corrections
            r"bharat\s+varney": "Bharatvaani",
            r"bharat\s+vani": "Bharatvaani",
            r"bharat\s+wani": "Bharatvaani",
            r"para?t\s*wani": "Bharatvaani",

            # Tech term corrections
            r"\bapi\b": "API",
            r"\bai\b": "AI",
            r"\bml\b": "ML",
            r"\baws\b": "AWS",
            r"react js": "React",
            r"node js": "Node.js",
            r"java script": "JavaScript",

            # Common transcription fixes
            r"astornity": "Astronomy",
            r"user friendly user friendly": "user friendly",
        }

        corrected_text = text
        for pattern, replacement in corrections.items():
            corrected_text = re.sub(pattern, replacement, corrected_text, flags=re.IGNORECASE)

        return corrected_text

    def analyze_audio_quality(self, audio_data: bytes) -> Dict:
        """Fast audio quality analysis."""

        try:
            # Load audio for analysis
            temp_file = "temp_quality_check.wav"
            with open(temp_file, "wb") as f:
                f.write(audio_data)

            # Load with librosa
            y, sr = librosa.load(temp_file, sr=16000)

            # Quick quality metrics
            quality_results = {
                'is_acceptable': True,
                'issues': [],
                'metrics': {},
                'recommendations': []
            }

            # Volume Analysis
            rms_volume = np.sqrt(np.mean(y ** 2))
            quality_results['metrics']['volume'] = float(rms_volume)

            if rms_volume < self.audio_quality_threshold['min_volume']:
                quality_results['is_acceptable'] = False
                quality_results['issues'].append('Volume too low')
                quality_results['recommendations'].append('Speak louder or move closer to microphone')

            # Silence Detection (more lenient for natural speech)
            silence_threshold = 0.005  # More sensitive threshold
            speech_frames = np.sum(np.abs(y) > silence_threshold)
            total_frames = len(y)
            speech_ratio = speech_frames / total_frames if total_frames > 0 else 0
            quality_results['metrics']['speech_ratio'] = float(speech_ratio)

            # More lenient silence check
            if speech_ratio < 0.3:  # Reduced from 0.4
                quality_results['is_acceptable'] = False
                quality_results['issues'].append('Too much silence')
                quality_results['recommendations'].append('Speak more continuously during recording')

            # Overall quality score
            quality_results['overall_score'] = (
                    min(rms_volume / self.audio_quality_threshold['min_volume'], 1.0) * 0.6 +
                    min(speech_ratio / 0.3, 1.0) * 0.4  # Use adjusted threshold
            )

            # Cleanup
            try:
                os.remove(temp_file)
            except:
                pass

            return quality_results

        except Exception as e:
            print(f"❌ Audio quality analysis error: {e}")
            return {
                'is_acceptable': True,  # Default to acceptable on error
                'issues': [],
                'metrics': {'error': str(e)},
                'overall_score': 0.5
            }

    def filter_profanity(self, text: str) -> Dict:
        """Enhanced profanity filtering using better-profanity."""

        try:
            # Check for profanity using better-profanity
            has_profanity = profanity.contains_profanity(text)

            if has_profanity:
                # Get censored version
                censored_text = profanity.censor(text)

                return {
                    'is_clean': False,
                    'original_text': text,
                    'censored_text': censored_text,
                    'severity': 'moderate',
                    'action': 'request_rephrase'
                }
            else:
                return {
                    'is_clean': True,
                    'original_text': text,
                    'censored_text': text,
                    'severity': 'none',
                    'action': 'proceed'
                }

        except Exception as e:
            print(f"❌ Profanity filter error: {e}")
            return {
                'is_clean': True,  # Default to clean on error
                'original_text': text,
                'censored_text': text,
                'severity': 'unknown',
                'action': 'proceed'
            }

    # [Rest of the methods remain the same...]
    # Including: analyze_answer_with_context, fast_content_analysis,
    # generate_context_followups, generate_interviewer_response, etc.

    def analyze_answer_with_context(self, question: Question, answer_text: str, session_context: Dict) -> Dict:
        """Enhanced analysis with conversation context."""

        # Get session context
        session_id = session_context.get('session_id', 'default')

        # Store conversation context for follow-ups
        if session_id not in self.conversation_context:
            self.conversation_context[session_id] = {
                'questions': [],
                'topics_discussed': set(),
                'technical_terms_used': set(),
                'projects_mentioned': []
            }

        context = self.conversation_context[session_id]

        # Basic quality analysis
        analysis = self.fast_content_analysis(question, answer_text)

        # Enhanced context-aware analysis
        self.update_conversation_context(context, question, answer_text, analysis)

        # Generate context-aware follow-up suggestions
        analysis['context_based_followups'] = self.generate_context_followups(
            question, answer_text, context, analysis
        )

        return analysis

    def fast_content_analysis(self, question: Question, answer_text: str) -> Dict:
        """Fast, accurate answer analysis without LLM dependency."""
        word_count = len(answer_text.split())
        answer_lower = answer_text.lower()

        # Detect negative/problematic responses
        negative_indicators = [
            "don't know", "never used", "haven't", "no experience",
            "not familiar", "not sure", "no idea", "bad student",
            "cheated", "didn't do", "never done", "can't"
        ]

        strong_negative = sum(1 for neg in negative_indicators if neg in answer_lower)

        # Detect positive technical content
        tech_keywords = {
            "python": 2, "react": 2, "javascript": 2, "ai": 2, "api": 1,
            "project": 2, "developed": 2, "built": 2, "created": 2,
            "bharatvaani": 3, "interface": 2, "optimization": 2,
            "implemented": 2, "designed": 2, "framework": 1, "library": 1,
            "complex": 1, "user": 1, "experience": 1, "frontend": 2,
            "google": 1, "product": 2, "approach": 1
        }

        tech_score = sum(weight for word, weight in tech_keywords.items() if word in answer_lower)

        # Calculate realistic score
        if strong_negative >= 2:  # Multiple negative indicators
            base_score = max(1, min(3, word_count // 10))
            quality = "poor"
            feedback = "I appreciate your honesty, but this role requires experience with these technologies. Can you tell me about any related projects or learning experiences?"
        elif strong_negative >= 1 and tech_score == 0:  # Some negativity, no tech content
            base_score = max(2, min(4, word_count // 8))
            quality = "honest_but_lacking"
            feedback = "Thanks for being honest. What steps are you taking to learn these technologies?"
        else:
            # Normal scoring for positive responses
            length_score = min(4, word_count // 8)
            tech_bonus = min(4, tech_score)

            base_score = min(10, length_score + tech_bonus)

            if base_score >= 8:
                quality = "comprehensive"
                feedback = "Excellent response! Your technical experience and specific examples demonstrate strong expertise."
            elif base_score >= 6:
                quality = "adequate"
                feedback = "Good response! I can see you have relevant experience. Your technical background comes through clearly."
            elif base_score >= 4:
                quality = "brief"
                feedback = "That's a good start. Could you provide more specific technical details or examples?"
            else:
                quality = "incomplete"
                feedback = "I'd like to hear more details. Can you walk me through a specific technical example?"

        # Extract key points
        key_points = []
        if "bharatvaani" in answer_lower:
            key_points.append("Mentioned Bharatvaani project")
        if "react" in answer_lower:
            key_points.append("React development experience")
        if "complex" in answer_lower and "interface" in answer_lower:
            key_points.append("Complex UI development")
        if "google" in answer_lower and "product" in answer_lower:
            key_points.append("Google product development")
        if "optimization" in answer_lower:
            key_points.append("Performance optimization")
        if strong_negative > 0:
            key_points.append("Admitted limitations/challenges")

        if not key_points:
            key_points = ["General response provided"]

        return {
            "quality": quality,
            "score": base_score,
            "feedback": feedback,
            "is_relevant": True,
            "content_summary": answer_text[:100] + ("..." if len(answer_text) > 100 else ""),
            "key_points": key_points,
            "technical_depth": tech_score,
            "negative_indicators": strong_negative,
            "suggestions": self.get_suggestions(base_score, tech_score, strong_negative)
        }

    def get_suggestions(self, score: int, tech_score: int, negative_count: int) -> List[str]:
        """Generate relevant suggestions based on analysis."""
        if negative_count >= 2:
            return [
                "Focus on describing any related experience you do have",
                "Explain how you would approach learning these technologies",
                "Discuss transferable skills from other projects"
            ]
        elif score >= 8:
            return [
                "Excellent technical depth",
                "Strong specific examples",
                "Clear communication"
            ]
        elif score >= 6:
            return [
                "Good technical foundation",
                "Consider adding more specific metrics",
                "Mention specific challenges overcome"
            ]
        else:
            return [
                "Provide more technical details",
                "Include specific examples",
                "Explain your role more clearly"
            ]

    def update_conversation_context(self, context: Dict, question: Question, answer_text: str, analysis: Dict):
        """Update conversation context for better follow-ups."""

        # Add question to history
        context['questions'].append({
            'id': question.id,
            'category': question.category,
            'text': question.question_text,
            'answer': answer_text,
            'score': analysis.get('score', 5)
        })

        # Extract technical terms
        tech_terms = re.findall(r'\b(python|react|javascript|node|api|aws|docker|kubernetes|ai|ml)\b',
                                answer_text.lower())
        context['technical_terms_used'].update(tech_terms)

    def generate_context_followups(self, question: Question, answer_text: str,
                                   context: Dict, analysis: Dict) -> List[str]:
        """Generate intelligent context-aware follow-ups."""

        followups = []

        # Project-specific follow-ups based on what they mentioned
        if 'react' in answer_text.lower() and 'complex' in answer_text.lower():
            followups.extend([
                "What specific React patterns did you use for managing the complex state in this UI?",
                "How did you handle performance optimization for the complex interface components?",
                "What was the most challenging aspect of building this complex React interface?"
            ])

        return followups[:3]  # Return top 3 suggestions

    async def generate_interviewer_response(self, question: Question, answer_text: str,
                                            analysis: Dict, session_context: Dict) -> str:
        """Generate contextual responses with caching."""

        # Create cache key based on context
        context_key = f"response:{question.category}:{analysis['quality']}:{analysis['score']}"
        cached_response = self.get_from_cache(context_key)

        if cached_response and not any(
                kp in analysis.get('key_points', []) for kp in ['React development', 'Complex UI']):
            return cached_response

        # Generate response
        score = analysis.get('score', 5)
        key_points = analysis.get('key_points', [])

        if "React development experience" in key_points and "Complex UI development" in key_points:
            response = "Great! Your experience with React for complex UIs is exactly what we need. I can see you understand the challenges of building scalable user interfaces."
        elif "React development experience" in key_points:
            response = "Excellent! Your React experience is valuable. The approach you described shows good understanding of frontend development principles."
        elif score >= 8:
            response = "Outstanding response! Your detailed technical experience and specific examples demonstrate exceptional expertise in this area."
        elif score >= 6:
            response = "Excellent! I can clearly see your hands-on experience and technical understanding. Your practical approach is exactly what we look for."
        else:
            response = "That's good foundational knowledge. Could you walk me through a specific technical challenge you've encountered and how you solved it?"

        # Cache generic responses
        if "React" not in response:
            self.set_cache(context_key, response)

        return response

    def should_ask_followup(self, question: Question, answer_text: str, analysis: Dict) -> bool:
        """Enhanced follow-up decision logic."""
        score = analysis.get('score', 5)
        is_relevant = analysis.get('is_relevant', True)
        word_count = len(answer_text.split())
        quality = analysis.get('quality', 'brief')

        # Ask follow-up for good, relevant responses that aren't too long
        return (
                is_relevant and
                score >= 6 and
                word_count < 100 and
                len(analysis.get('context_based_followups', [])) > 0 and
                quality in ["adequate", "comprehensive"]
        )

    def get_next_followup_question(self, question: Question) -> Optional[str]:
        """Get contextual follow-up question."""
        if question.follow_up_questions:
            return question.follow_up_questions[0]
        return None

    # Caching methods
    def generate_cache_key(self, prefix: str, content: str) -> str:
        """Generate cache key from content."""
        content_hash = hashlib.md5(content.encode()).hexdigest()
        return f"{prefix}:{content_hash}"

    def get_from_cache(self, key: str) -> Optional[str]:
        """Get from multi-level cache."""
        # Try memory cache first
        if key in self.memory_cache:
            data, expiry = self.memory_cache[key]
            if datetime.now() < expiry:
                return data
            else:
                del self.memory_cache[key]

        # Try Redis cache
        if self.use_redis:
            try:
                return self.redis_client.get(key)
            except:
                pass

        return None

    def set_cache(self, key: str, value: str, ttl: int = 1800):
        """Set in multi-level cache."""
        # Memory cache
        expiry = datetime.now() + timedelta(seconds=ttl)
        self.memory_cache[key] = (value, expiry)

        # Redis cache
        if self.use_redis:
            try:
                self.redis_client.setex(key, ttl, value)
            except:
                pass


# Create singleton instance
enhanced_voice_handler = EnhancedVoiceHandler()

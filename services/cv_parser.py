import fitz
import re
import json
import logging
from typing import Dict, List, Optional, Union, Tuple
from datetime import datetime
from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta
import unicodedata
from pathlib import Path

from ..utils.llm_client import llm_client
from ..models.user import CVData

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CVParsingError(Exception):
    """Custom exception for CV parsing errors"""
    pass


class EnhancedCVParser:
    """
    Generic CV parser that extracts structured data from PDF resumes.

    This parser is designed to work with various CV formats and layouts,
    using pattern matching, keyword detection, and optional LLM enhancement.
    """

    def __init__(self, llm_client=None, use_llm: bool = True):
        """
        Initialize the CV parser.

        Args:
            llm_client: Optional LLM client for skill enhancement
            use_llm: Whether to use LLM for enhancement (default: True)
        """
        self.llm = llm_client or llm_client
        self.use_llm = use_llm
        self.skills_keywords = self._load_skills_database()
        self.education_keywords = self._load_education_keywords()
        self.experience_keywords = self._load_experience_keywords()

        # Compile regex patterns once for performance
        self._compile_patterns()

    def _load_skills_database(self) -> Dict[str, List[str]]:
        """Load comprehensive skills database organized by category."""
        return {
            'programming_languages': [
                'python', 'javascript', 'java', 'c++', 'c#', 'go', 'rust', 'typescript',
                'kotlin', 'swift', 'php', 'ruby', 'scala', 'r', 'matlab', 'sql',
                'html', 'css', 'dart', 'c', 'perl', 'shell', 'bash', 'powershell'
            ],
            'ai_ml': [
                'machine learning', 'deep learning', 'artificial intelligence', 'neural networks',
                'tensorflow', 'pytorch', 'scikit-learn', 'keras', 'opencv', 'nltk', 'spacy',
                'pandas', 'numpy', 'matplotlib', 'seaborn', 'jupyter', 'huggingface',
                'transformers', 'langchain', 'openai', 'gemini', 'computer vision', 'nlp',
                'natural language processing', 'dlib', 'pyttsx3', 'gtts', 'openrouter',
                'newsapi', 'tts', 'bert', 'gpt', 'llm', 'rag', 'embedding'
            ],
            'web_development': [
                'react', 'angular', 'vue', 'nodejs', 'express', 'django', 'flask', 'fastapi',
                'spring', 'laravel', 'bootstrap', 'tailwind', 'streamlit', 'html5', 'css3',
                'sass', 'less', 'webpack', 'babel', 'rest api', 'graphql', 'nextjs', 'nuxtjs'
            ],
            'databases': [
                'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'firebase',
                'sqlite', 'oracle', 'sql server', 'cassandra', 'dynamodb', 'neo4j', 'influxdb'
            ],
            'cloud_devops': [
                'aws', 'azure', 'google cloud', 'gcp', 'docker', 'kubernetes', 'jenkins',
                'git', 'github', 'gitlab', 'ci/cd', 'terraform', 'ansible', 'vagrant',
                'helm', 'istio', 'prometheus', 'grafana'
            ],
            'tools': [
                'git', 'github', 'gitlab', 'jira', 'slack', 'figma', 'photoshop', 'canva',
                'vs code', 'pycharm', 'intellij', 'eclipse', 'postman', 'swagger',
                'davinci resolve', 'filmora', 'notion', 'confluence'
            ]
        }

    def _load_education_keywords(self) -> List[str]:
        """Load education-related keywords."""
        return [
            'bachelor', 'master', 'phd', 'diploma', 'degree', 'bca', 'btech', 'mca',
            'mtech', 'bsc', 'msc', 'mba', 'certificate', 'certification', 'course',
            'university', 'college', 'institute', 'school', 'academy'
        ]

    def _load_experience_keywords(self) -> List[str]:
        """Load experience-related keywords."""
        return [
            'intern', 'engineer', 'developer', 'analyst', 'manager', 'coordinator',
            'lead', 'specialist', 'consultant', 'architect', 'director', 'senior',
            'junior', 'associate', 'principal', 'staff', 'freelancer', 'contractor'
        ]

    def _compile_patterns(self) -> None:
        """Compile frequently used regex patterns for performance."""
        self.patterns = {
            'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            'phone': re.compile(r'(?:\+\d{1,3}[-.\s]?)?\(?(?:\d{1,4}\)?[-.\s]?)?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}'),
            'date_range': re.compile(r'(\w+\s+\d{4})\s*[-–—]\s*(\w+\s+\d{4}|present)', re.IGNORECASE),
            'section_header': re.compile(r'^([A-Z][A-Z\s&]+):?\s*$', re.MULTILINE),
            'location_marker': re.compile(r'[📍🏠🏢]|location|address|based\s+in', re.IGNORECASE),
            'name_pattern': re.compile(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+$'),
            'grade_pattern': re.compile(r'(?:cgpa|gpa|grade|score|percentage)[:\s]*([0-9.]+|[A-Z][+-]?)', re.IGNORECASE)
        }

    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text content from PDF file.

        Args:
            file_path: Path to the PDF file

        Returns:
            Extracted text content

        Raises:
            CVParsingError: If PDF cannot be read
        """
        try:
            if not Path(file_path).exists():
                raise CVParsingError(f"PDF file not found: {file_path}")

            doc = fitz.open(file_path)
            text = ""

            for page_num in range(doc.page_count):
                page = doc[page_num]
                text += page.get_text()

            doc.close()

            # Normalize unicode characters
            text = unicodedata.normalize('NFKD', text)
            return text.strip()

        except Exception as e:
            logger.exception("Failed to extract text from PDF: %s", file_path)
            raise CVParsingError(f"PDF extraction failed: {str(e)}")

    def parse_cv_content(self, cv_text: str) -> CVData:
        """
        Parse CV text and extract structured data.

        Args:
            cv_text: Raw text content from CV

        Returns:
            CVData object with structured information
        """
        try:
            # Split CV into sections for better parsing
            sections = self._split_into_sections(cv_text)

            # Extract different components
            personal_info = self._extract_personal_info(cv_text, sections)
            skills = self._extract_skills(cv_text, sections)
            education = self._extract_education(cv_text, sections)
            work_experience = self._extract_work_experience(cv_text, sections)
            projects = self._extract_projects(cv_text, sections)
            certifications = self._extract_certifications(cv_text, sections)
            languages = self._extract_languages(cv_text, sections)

            # Calculate experience years
            experience_years = self._calculate_experience_years(work_experience)

            structured_data = {
                "personal_info": personal_info,
                "skills": skills,
                "experience_years": experience_years,
                "education": education,
                "work_experience": work_experience,
                "projects": projects,
                "certifications": certifications,
                "languages": languages
            }

            # LLM enhancement (optional)
            if self.use_llm and self.llm:
                try:
                    llm_enhanced = self._enhance_with_llm(cv_text, structured_data)
                    structured_data = self._merge_extracted_data(structured_data, llm_enhanced)
                except Exception as e:
                    logger.warning("LLM enhancement failed: %s", str(e))

            return CVData(
                raw_text=cv_text,
                structured_data=structured_data,
                skills_extracted=skills,
                experience_years=experience_years,
                education_details=education,
                work_history=work_experience
            )

        except Exception as e:
            logger.exception("CV parsing failed")
            raise CVParsingError(f"Parsing failed: {str(e)}")

    def _split_into_sections(self, text: str) -> Dict[str, str]:
        """
        Split CV text into logical sections based on headers.

        Args:
            text: Raw CV text

        Returns:
            Dictionary mapping section names to content
        """
        sections = {}
        lines = text.split('\n')
        current_section = 'header'
        current_content = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if this line is a section header
            if self._is_section_header(line):
                # Save previous section
                if current_content:
                    sections[current_section] = '\n'.join(current_content)

                # Start new section
                current_section = self._normalize_section_name(line)
                current_content = []
            else:
                current_content.append(line)

        # Save last section
        if current_content:
            sections[current_section] = '\n'.join(current_content)

        return sections

    def _is_section_header(self, line: str) -> bool:
        """Check if a line is likely a section header."""
        # Common section headers
        common_headers = [
            'experience', 'education', 'skills', 'projects', 'certifications',
            'achievements', 'languages', 'interests', 'hobbies', 'references',
            'summary', 'objective', 'profile', 'about', 'contact', 'personal'
        ]

        line_lower = line.lower().strip(':')

        # Check if it matches common headers
        if any(header in line_lower for header in common_headers):
            return True

        # Check if it's all caps (likely a header)
        if line.isupper() and len(line) > 3:
            return True

        # Check pattern-based detection
        if self.patterns['section_header'].match(line):
            return True

        return False

    def _normalize_section_name(self, header: str) -> str:
        """Normalize section header to standard name."""
        header_lower = header.lower().strip(':').strip()

        # Map variations to standard names
        mapping = {
            'work experience': 'experience',
            'professional experience': 'experience',
            'employment': 'experience',
            'career': 'experience',
            'job history': 'experience',

            'educational qualification': 'education',
            'academic background': 'education',
            'qualifications': 'education',

            'technical skills': 'skills',
            'core competencies': 'skills',
            'expertise': 'skills',

            'personal projects': 'projects',
            'key projects': 'projects',

            'certifications & achievements': 'certifications',
            'awards': 'certifications',

            'personal information': 'personal',
            'contact details': 'personal'
        }

        return mapping.get(header_lower, header_lower)

    def _extract_personal_info(self, text: str, sections: Dict[str, str]) -> Dict[str, str]:
        """
        Extract personal information using generic patterns.

        Args:
            text: Full CV text
            sections: Parsed sections

        Returns:
            Dictionary with personal information
        """
        info = {}

        # Extract name (first substantial text that looks like a name)
        name = self._extract_name(text)
        if name:
            info['name'] = name

        # Extract email
        email_match = self.patterns['email'].search(text)
        if email_match:
            info['email'] = email_match.group()

        # Extract phone
        phone = self._extract_phone(text)
        if phone:
            info['phone'] = phone

        # Extract location
        location = self._extract_location(text)
        if location:
            info['location'] = location

        return info

    def _extract_name(self, text: str) -> Optional[str]:
        """Extract candidate name from CV text."""
        lines = text.split('\n')[:20]  # Check first 20 lines

        for line in lines:
            line = line.strip()
            if not line or len(line) < 3:
                continue

            # Skip lines with symbols, emails, phones
            if any(char in line for char in ['@', '+', '📍', '🔗', '•', '-', '|']):
                continue

            # Check if it looks like a name
            if self.patterns['name_pattern'].match(line):
                return line

            # Check for all caps name (common in CVs)
            if line.isupper() and 2 <= len(line.split()) <= 4:
                # Make sure it's not a section header
                if not self._is_section_header(line):
                    return line

        return None

    def _extract_phone(self, text: str) -> Optional[str]:
        """Extract phone number from text."""
        phone_matches = self.patterns['phone'].findall(text)

        for phone in phone_matches:
            # Clean and validate phone number
            clean_phone = re.sub(r'[^\d+]', '', phone)
            if 7 <= len(clean_phone) <= 15:  # Valid phone length
                return phone.strip()

        return None

    def _extract_location(self, text: str) -> Optional[str]:
        """Extract location from text."""
        # Look for location markers
        location_match = self.patterns['location_marker'].search(text)
        if location_match:
            # Extract text around the marker
            start = max(0, location_match.start() - 50)
            end = min(len(text), location_match.end() + 100)
            context = text[start:end]

            # Find the actual location (usually after marker)
            lines = context.split('\n')
            for line in lines:
                line = line.strip()
                if location_match.group().lower() in line.lower():
                    # Extract location part
                    location = re.sub(r'[📍🏠🏢]|location[:\s]*|address[:\s]*', '', line, flags=re.IGNORECASE)
                    location = location.strip('|').strip()
                    if location and len(location) > 2:
                        return location

        return None

    def _extract_skills(self, text: str, sections: Dict[str, str]) -> List[str]:
        """
        Extract skills using multiple approaches.

        Args:
            text: Full CV text
            sections: Parsed sections

        Returns:
            List of extracted skills
        """
        skills_found = set()
        text_lower = text.lower()

        # Method 1: Extract from dedicated skills section
        skills_section = self._find_skills_section(sections)
        if skills_section:
            section_skills = self._parse_skills_section(skills_section)
            skills_found.update(section_skills)

        # Method 2: Keyword matching throughout text
        keyword_skills = self._find_skills_by_keywords(text_lower)
        skills_found.update(keyword_skills)

        # Method 3: Context-based extraction (technologies mentioned in projects/experience)
        context_skills = self._extract_skills_from_context(text, sections)
        skills_found.update(context_skills)

        return list(skills_found)

    def _find_skills_section(self, sections: Dict[str, str]) -> Optional[str]:
        """Find the skills section from parsed sections."""
        skill_keywords = ['skills', 'technical skills', 'core competencies', 'expertise', 'technologies']

        for section_name, content in sections.items():
            if any(keyword in section_name.lower() for keyword in skill_keywords):
                return content

        return None

    def _parse_skills_section(self, skills_text: str) -> List[str]:
        """Parse skills from a dedicated skills section."""
        skills = []

        # Split by common delimiters
        items = re.split(r'[,;|\n•·]', skills_text)

        for item in items:
            item = item.strip().strip('•-').strip()
            if item and len(item) > 1 and not item.lower() in ['and', 'or', 'with', '&']:
                skills.append(item)

        return skills

    def _find_skills_by_keywords(self, text_lower: str) -> List[str]:
        """Find skills by matching against keyword database."""
        found_skills = []

        for category, skill_list in self.skills_keywords.items():
            for skill in skill_list:
                if skill.lower() in text_lower:
                    # Preserve original case for certain skills
                    if skill.lower() in ['c++', 'c#', 'r', 'go']:
                        found_skills.append(skill.upper() if skill in ['r', 'go'] else skill)
                    else:
                        found_skills.append(skill.title())

        return found_skills

    def _extract_skills_from_context(self, text: str, sections: Dict[str, str]) -> List[str]:
        """Extract skills mentioned in project descriptions and experience."""
        skills = []

        # Look in projects and experience sections
        relevant_sections = ['projects', 'experience', 'work', 'employment']

        for section_name, content in sections.items():
            if any(keyword in section_name.lower() for keyword in relevant_sections):
                # Extract technologies mentioned in this section
                section_skills = self._find_skills_by_keywords(content.lower())
                skills.extend(section_skills)

        return skills

    def _extract_education(self, text: str, sections: Dict[str, str]) -> List[Dict[str, str]]:
        """
        Extract education information.

        Args:
            text: Full CV text
            sections: Parsed sections

        Returns:
            List of education entries
        """
        education_list = []

        # Find education section
        education_section = self._find_education_section(sections)
        if education_section:
            education_list = self._parse_education_section(education_section)

        # Fallback: search entire text for education entries
        if not education_list:
            education_list = self._extract_education_from_text(text)

        return education_list

    def _find_education_section(self, sections: Dict[str, str]) -> Optional[str]:
        """Find education section from parsed sections."""
        education_keywords = ['education', 'academic', 'qualification', 'university', 'college']

        for section_name, content in sections.items():
            if any(keyword in section_name.lower() for keyword in education_keywords):
                return content

        return None

    def _parse_education_section(self, education_text: str) -> List[Dict[str, str]]:
        """Parse education entries from education section."""
        education_list = []

        # Split into potential education entries
        entries = re.split(r'\n(?=\d{4}|\w+\s+\d{4}|[A-Z][^a-z]*(?:University|College|Institute|School))',
                           education_text)

        for entry in entries:
            if len(entry.strip()) < 10:  # Skip very short entries
                continue

            education_entry = self._parse_single_education_entry(entry)
            if education_entry:
                education_list.append(education_entry)

        return education_list

    def _parse_single_education_entry(self, entry_text: str) -> Optional[Dict[str, str]]:
        """Parse a single education entry."""
        entry = {}
        lines = [line.strip() for line in entry_text.split('\n') if line.strip()]

        for line in lines:
            # Check for degree
            if any(keyword in line.lower() for keyword in self.education_keywords[:7]):  # degree keywords
                entry['degree'] = line

            # Check for institution
            elif any(keyword in line.lower() for keyword in self.education_keywords[7:]):  # institution keywords
                entry['institution'] = line

            # Check for grade/GPA
            elif self.patterns['grade_pattern'].search(line):
                entry['grade'] = line

            # Check for year
            elif re.search(r'\b(19|20)\d{2}\b', line):
                entry['year'] = line

        return entry if len(entry) >= 2 else None  # At least degree and institution

    def _extract_education_from_text(self, text: str) -> List[Dict[str, str]]:
        """Fallback method to extract education from entire text."""
        education_list = []

        # Look for common degree patterns
        degree_patterns = [
            r'(Bachelor[^,\n]*|Master[^,\n]*|PhD[^,\n]*|[A-Z]+\.?[A-Z]+\.?)\s*[,\n]\s*([^,\n]*(?:University|College|Institute)[^,\n]*)',
            r'([^,\n]*(?:University|College|Institute)[^,\n]*)\s*[,\n]\s*(Bachelor[^,\n]*|Master[^,\n]*|PhD[^,\n]*|[A-Z]+\.?[A-Z]+\.?)'
        ]

        for pattern in degree_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entry = {
                    'degree': match.group(1).strip(),
                    'institution': match.group(2).strip()
                }
                education_list.append(entry)

        return education_list

    def _extract_work_experience(self, text: str, sections: Dict[str, str]) -> List[Dict[str, str]]:
        """
        Extract work experience information.

        Args:
            text: Full CV text
            sections: Parsed sections

        Returns:
            List of work experience entries
        """
        experience_list = []

        # Find experience section
        experience_section = self._find_experience_section(sections)
        if experience_section:
            experience_list = self._parse_experience_section(experience_section)

        # Also check for experience scattered throughout text
        scattered_exp = self._extract_experience_from_text(text)
        experience_list.extend(scattered_exp)

        # Remove duplicates
        experience_list = self._deduplicate_experience(experience_list)

        return experience_list

    def _find_experience_section(self, sections: Dict[str, str]) -> Optional[str]:
        """Find experience section from parsed sections."""
        experience_keywords = ['experience', 'work', 'employment', 'career', 'professional']

        for section_name, content in sections.items():
            if any(keyword in section_name.lower() for keyword in experience_keywords):
                return content

        return None

    def _parse_experience_section(self, experience_text: str) -> List[Dict[str, str]]:
        """Parse experience entries from experience section."""
        experience_list = []

        # Find all date ranges in the text
        date_matches = list(self.patterns['date_range'].finditer(experience_text))

        for i, date_match in enumerate(date_matches):
            # Get text from this date to the next date (or end of section)
            start_pos = date_match.start()
            end_pos = date_matches[i + 1].start() if i + 1 < len(date_matches) else len(experience_text)

            job_text = experience_text[start_pos:end_pos]
            job_entry = self._parse_single_job_entry(job_text, date_match.group())

            if job_entry:
                experience_list.append(job_entry)

        return experience_list

    def _parse_single_job_entry(self, job_text: str, duration: str) -> Optional[Dict[str, str]]:
        """Parse a single job entry."""
        entry = {'duration': duration}
        lines = [line.strip() for line in job_text.split('\n') if line.strip()]

        responsibilities = []

        for line in lines:
            # Skip the duration line
            if duration in line:
                continue

            # Check for job title and company
            if any(keyword in line.lower() for keyword in self.experience_keywords):
                if ',' in line or ' at ' in line.lower() or ' with ' in line.lower():
                    # Try to split title and company
                    parts = re.split(r'[,@]|(?:\s+at\s+)|(?:\s+with\s+)', line, 1)
                    if len(parts) == 2:
                        entry['title'] = parts[0].strip()
                        entry['company'] = parts[1].strip()
                    else:
                        entry['title'] = line
                else:
                    entry['title'] = line

            # Check for responsibilities (lines with action verbs)
            elif len(line) > 20 and any(verb in line.lower() for verb in [
                'led', 'managed', 'developed', 'created', 'implemented', 'designed',
                'collaborated', 'coordinated', 'analyzed', 'optimized', 'maintained',
                'participating', 'assisting', 'supporting', 'contributing'
            ]):
                responsibilities.append(line.strip('•-').strip())

        if responsibilities:
            entry['responsibilities'] = responsibilities

        return entry if len(entry) > 1 else None  # At least duration and one other field

    def _extract_experience_from_text(self, text: str) -> List[Dict[str, str]]:
        """Extract experience entries scattered throughout the text."""
        experience_list = []

        # Find all date ranges in the entire text
        date_matches = list(self.patterns['date_range'].finditer(text))

        for date_match in date_matches:
            # Get context around the date
            start = max(0, date_match.start() - 200)
            end = min(len(text), date_match.end() + 300)
            context = text[start:end]

            # Check if this looks like work experience
            if any(keyword in context.lower() for keyword in self.experience_keywords):
                job_entry = self._parse_single_job_entry(context, date_match.group())
                if job_entry:
                    experience_list.append(job_entry)

        return experience_list

    def _deduplicate_experience(self, experience_list: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Remove duplicate experience entries."""
        seen = set()
        unique_experience = []

        for exp in experience_list:
            # Create a signature for deduplication
            signature = f"{exp.get('duration', '')}-{exp.get('title', '')}-{exp.get('company', '')}"
            if signature not in seen:
                seen.add(signature)
                unique_experience.append(exp)

        return unique_experience

    def _extract_projects(self, text: str, sections: Dict[str, str]) -> List[Dict[str, str]]:
        """Extract project information."""
        projects = []

        # Find projects section
        projects_section = self._find_projects_section(sections)
        if projects_section:
            projects = self._parse_projects_section(projects_section)

        return projects

    def _find_projects_section(self, sections: Dict[str, str]) -> Optional[str]:
        """Find projects section from parsed sections."""
        project_keywords = ['projects', 'portfolio', 'work samples', 'key projects']

        for section_name, content in sections.items():
            if any(keyword in section_name.lower() for keyword in project_keywords):
                return content

        return None

    def _parse_projects_section(self, projects_text: str) -> List[Dict[str, str]]:
        """Parse projects from projects section."""
        projects = []

        # Split by project boundaries (typically indicated by links, bullets, or clear separators)
        project_blocks = re.split(r'(?=🔗|(?:^|\n)(?:[A-Z][^:\n]*[:-]\s*[A-Z]))', projects_text, flags=re.MULTILINE)

        for block in project_blocks:
            block = block.strip()
            if len(block) < 30:  # Skip very short blocks
                continue

            project = self._parse_single_project(block)
            if project:
                projects.append(project)

        return projects

    def _parse_single_project(self, project_text: str) -> Optional[Dict[str, str]]:
        """Parse a single project entry."""
        lines = [line.strip() for line in project_text.split('\n') if line.strip()]
        if not lines:
            return None

        # First non-link line is usually the project name
        project_name = None
        description_lines = []

        for line in lines:
            if line.startswith('🔗') or line.lower() == 'github':
                continue

            if not project_name:
                project_name = line
            else:
                description_lines.append(line)

        if not project_name:
            return None

        description = ' '.join(description_lines).strip()
        technologies = self._find_skills_by_keywords(project_text.lower())

        return {
            'name': project_name,
            'description': description,
            'technologies': technologies
        }

    def _extract_certifications(self, text: str, sections: Dict[str, str]) -> List[str]:
        """Extract certifications and achievements."""
        certifications = []

        # Find certifications section
        cert_section = self._find_certifications_section(sections)
        if cert_section:
            certifications = self._parse_certifications_section(cert_section)

        return certifications

    def _find_certifications_section(self, sections: Dict[str, str]) -> Optional[str]:
        """Find certifications section from parsed sections."""
        cert_keywords = ['certifications', 'achievements', 'awards', 'honors', 'licenses']

        for section_name, content in sections.items():
            if any(keyword in section_name.lower() for keyword in cert_keywords):
                return content

        return None

    def _parse_certifications_section(self, cert_text: str) -> List[str]:
        """Parse certifications from certifications section."""
        certifications = []
        lines = [line.strip() for line in cert_text.split('\n') if line.strip()]

        for line in lines:
            # Skip section headers
            if line.lower() in ['certifications:', 'achievements:', 'awards:', 'honors:']:
                continue

            # Look for certification indicators
            if any(indicator in line.lower() for indicator in [
                'certificate', 'certified', 'certification', 'course', 'training',
                'badge', 'license', 'diploma', 'workshop', 'seminar', 'program'
            ]) and len(line) > 10:
                certifications.append(line.strip('•-').strip())

        return certifications

    def _extract_languages(self, text: str, sections: Dict[str, str]) -> List[str]:
        """Extract languages."""
        languages = ['English']  # Default assumption

        # Find languages section
        lang_section = self._find_languages_section(sections)
        if lang_section:
            section_languages = self._parse_languages_section(lang_section)
            languages.extend(section_languages)

        # Also search for common languages in text
        common_languages = [
            'hindi', 'spanish', 'french', 'german', 'chinese', 'japanese',
            'arabic', 'russian', 'portuguese', 'italian', 'korean'
        ]

        text_lower = text.lower()
        for lang in common_languages:
            if lang in text_lower and lang.title() not in languages:
                languages.append(lang.title())

        return list(set(languages))

    def _find_languages_section(self, sections: Dict[str, str]) -> Optional[str]:
        """Find languages section from parsed sections."""
        lang_keywords = ['languages', 'linguistic', 'communication']

        for section_name, content in sections.items():
            if any(keyword in section_name.lower() for keyword in lang_keywords):
                return content

        return None

    def _parse_languages_section(self, lang_text: str) -> List[str]:
        """Parse languages from languages section."""
        languages = []

        # Split by common delimiters
        items = re.split(r'[,;|\n•]', lang_text)

        for item in items:
            item = item.strip().strip('•-').strip()
            if item and len(item) > 2:
                # Remove proficiency levels
                lang = re.sub(r'\s*\([^)]*\)|\s*-\s*\w+|\s*:\s*\w+', '', item)
                if lang:
                    languages.append(lang.strip())

        return languages

    def _calculate_experience_years(self, work_experience: List[Dict[str, str]]) -> int:
        """
        Calculate total years of experience from work history.

        Args:
            work_experience: List of work experience entries

        Returns:
            Total years of experience
        """
        if not work_experience:
            return 0

        total_months = 0
        current_date = datetime.now()

        for job in work_experience:
            duration = job.get('duration', '')
            if not duration:
                continue

            try:
                months = self._parse_duration_to_months(duration, current_date)
                total_months += months
            except Exception as e:
                logger.warning("Failed to parse duration '%s': %s", duration, str(e))
                # Fallback: assume 1 year per job
                total_months += 12

        # Convert to years (minimum 1 if there's any experience)
        experience_years = total_months / 12
        return max(int(round(experience_years)), 1 if work_experience else 0)

    def _parse_duration_to_months(self, duration: str, current_date: datetime) -> int:
        """
        Parse duration string to months.

        Args:
            duration: Duration string (e.g., "Jan 2020 - Dec 2022")
            current_date: Current date for "Present" calculations

        Returns:
            Number of months
        """
        # Clean the duration string
        duration = duration.strip()

        # Extract start and end dates
        match = self.patterns['date_range'].search(duration)
        if not match:
            return 12  # Fallback: assume 1 year

        start_str = match.group(1)
        end_str = match.group(2)

        try:
            # Parse start date
            start_date = date_parser.parse(start_str, fuzzy=True)

            # Parse end date
            if end_str.lower() == 'present':
                end_date = current_date
            else:
                end_date = date_parser.parse(end_str, fuzzy=True)

            # Calculate difference
            delta = relativedelta(end_date, start_date)
            months = delta.years * 12 + delta.months

            return max(months, 1)  # At least 1 month

        except Exception as e:
            logger.warning("Date parsing failed for '%s': %s", duration, str(e))
            return 12  # Fallback: assume 1 year

    def _enhance_with_llm(self, cv_text: str, structured_data: Dict) -> Dict:
        """
        Enhance extracted data using LLM.

        Args:
            cv_text: Original CV text
            structured_data: Already extracted structured data

        Returns:
            Enhancement data from LLM
        """
        if not structured_data.get('skills'):
            return {}

        # Use first part of CV for context
        resume_summary = cv_text[:1500]

        prompt = f"""
        Analyze this resume and extract any additional technical skills that might have been missed:

        Resume Summary:
        {resume_summary}

        Already identified skills: {structured_data.get('skills', [])}

        Please return only NEW technical skills in this exact JSON format:
        {{"additional_skills": ["skill1", "skill2", "skill3"]}}

        Focus on:
        - Programming languages
        - Frameworks and libraries
        - Tools and platforms
        - Technical methodologies

        Return only valid JSON without any additional text.
        """

        try:
            enhancement = self.llm.parse_json_response(prompt)
            return enhancement
        except Exception as e:
            logger.warning("LLM enhancement failed: %s", str(e))
            return {}

    def _merge_extracted_data(self, original: Dict, enhancement: Dict) -> Dict:
        """
        Merge LLM enhancement with original extracted data.

        Args:
            original: Original extracted data
            enhancement: Enhancement data from LLM

        Returns:
            Merged data
        """
        if not enhancement or 'additional_skills' not in enhancement:
            return original

        if isinstance(enhancement['additional_skills'], list):
            existing_skills_lower = [skill.lower() for skill in original.get('skills', [])]

            for skill in enhancement['additional_skills']:
                if (skill and isinstance(skill, str) and
                        skill.lower() not in existing_skills_lower and
                        len(skill) > 1):
                    original['skills'].append(skill)

        return original


# Factory function for creating parser instances
def create_cv_parser(llm_client=None, use_llm: bool = True) -> EnhancedCVParser:
    """
    Create a new CV parser instance.

    Args:
        llm_client: Optional LLM client for enhancement
        use_llm: Whether to use LLM enhancement

    Returns:
        EnhancedCVParser instance
    """
    return EnhancedCVParser(llm_client=llm_client, use_llm=use_llm)


# Default instance for backward compatibility
cv_parser = create_cv_parser()

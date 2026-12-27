from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from docx import Document
from pydantic import BaseModel, EmailStr
import io
import sqlite3
from pathlib import Path
import os
from dotenv import load_dotenv
import tempfile
import re
import hashlib
import uuid
import secrets
from analysis import analyze_resume as run_resume_analysis

load_dotenv(Path(__file__).resolve().parent / ".env")

SKILLS = {
    "python", "javascript", "typescript", "react", "node.js", "sql", "postgresql",
    "mongodb", "fastapi", "django", "flask", "docker", "kubernetes", "aws", "azure",
    "git", "rest api", "graphql", "html", "css", "tailwind", "machine learning",
    "data analysis", "excel", "communication", "leadership", "project management",
}

ROLE_PATTERNS = {
    "Software Engineer": [r"software engineer", r"software developer", r"full[- ]stack developer", r"backend developer", r"frontend developer"],
    "Data Analyst": [r"data analyst", r"business analyst", r"data analytics", r"reporting analyst"],
    "Data Scientist": [r"data scientist", r"machine learning engineer", r"artificial intelligence", r"deep learning"],
    "Project Manager": [r"project manager", r"project management", r"scrum master", r"program manager"],
    "DevOps Engineer": [r"devops", r"site reliability", r"platform engineer", r"cloud engineer"],
    "QA Engineer": [r"quality assurance", r"qa engineer", r"test engineer", r"software tester"],
    "Web Developer": [r"web developer", r"wordpress", r"react developer", r"frontend"],
}

ROLE_SKILLS = {
    "Software Engineer": ["python", "javascript", "typescript", "react", "node.js", "sql", "git", "rest api", "docker"],
    "Data Analyst": ["sql", "excel", "data analysis", "python", "communication", "project management"],
    "Data Scientist": ["python", "machine learning", "sql", "data analysis", "statistics", "tensorflow", "pandas"],
    "Project Manager": ["project management", "leadership", "communication", "excel", "agile", "jira"],
    "DevOps Engineer": ["docker", "kubernetes", "aws", "azure", "linux", "git", "ci/cd", "terraform"],
    "QA Engineer": ["testing", "selenium", "automation", "jira", "sql", "python", "communication"],
    "Web Developer": ["html", "css", "javascript", "react", "typescript", "git", "rest api"],
}

ALL_ROLE_SKILLS = set(SKILLS) | {"statistics", "tensorflow", "pandas", "agile", "jira", "linux", "ci/cd", "terraform", "testing", "selenium", "automation"}

app = FastAPI(title="ResumeAI API", version="1.0.0")

frontend_url = os.getenv("FRONTEND_URL", "https://ai-reume-scan.vercel.app").strip().rstrip("/")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        frontend_url,
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# SQLite deployment database: Vercel's project directory is read-only.
# /tmp is writable during a serverless function instance.
DB_PATH = Path(tempfile.gettempdir()) / "resumeai.db"


def get_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_db() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                email TEXT NOT NULL,
                FOREIGN KEY(email) REFERENCES users(email)
            )
        """)


init_db()


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


def password_hash(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def public_user(email: str) -> dict:
    with get_db() as connection:
        account = connection.execute("SELECT name FROM users WHERE email = ?", (email,)).fetchone()
        if account:
            return {"name": account["name"], "email": email}
    return {}


def require_user(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Please sign in to continue")
    token = authorization.removeprefix("Bearer ").strip()
    with get_db() as connection:
        email = connection.execute("SELECT email FROM sessions WHERE token = ?", (token,)).fetchone()
        if not email:
            raise HTTPException(status_code=401, detail="Your session has expired")
    return public_user(email["email"])


def infer_target_role(resume_text: str, job_description: str) -> str:
    source = job_description if job_description.strip() else resume_text
    source = source.lower()

    scores = {}
    for role, patterns in ROLE_PATTERNS.items():
        score = sum(3 for pattern in patterns if re.search(pattern, source, re.I))
        if role in {"Software Engineer", "Web Developer", "DevOps Engineer", "QA Engineer"}:
            score += sum(1 for skill in ROLE_SKILLS[role] if skill in source)
        scores[role] = score

    best_role = max(scores, key=scores.get)
    return best_role if scores[best_role] > 0 else "General Professional Role"


def find_extended_skills(text: str) -> set[str]:
    normalized = re.sub(r"[^a-z0-9+#./]+", " ", text.lower())
    found = set()
    for skill in ALL_ROLE_SKILLS:
        if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", normalized):
            found.add(skill)
    return found


def make_recommendations(
    resume_text: str,
    target_role: str,
    matched_skills: list[str],
    missing_skills: list[str],
) -> tuple[list[str], list[str], list[str]]:
    add_items = []
    remove_items = []
    important_items = []

    if target_role != "General Professional Role":
        add_items.append(f"Tailor the resume headline and summary specifically for a {target_role} position.")
    if missing_skills:
        add_items.append("Add genuine experience evidence for these priority skills: " + ", ".join(missing_skills[:6]) + ".")
    add_items.append("Add measurable accomplishments using percentages, revenue, cost savings, speed, team size, or number of users/projects.")
    add_items.append("Use strong action verbs and show impact, for example: “Built,” “Reduced,” “Improved,” or “Led.”")

    important_items = [
        f"Professional summary focused on {target_role}",
        "Relevant skills and tools that match the target role",
        "Work experience with action verbs and measurable outcomes",
        "Education and role-relevant certifications",
        "Projects that demonstrate practical experience",
        "Clear phone number and professional email address",
    ]

    if re.search(r"(?i)\bobjectives?\b", resume_text):
        remove_items.append("Replace an old-style objective with a targeted professional summary.")
    if re.search(r"(?i)\b(hobbies|marital status|religion|date of birth|social security|passport)\b", resume_text):
        remove_items.append("Remove personal details that are unrelated to hiring, such as hobbies, age, marital status, religion, or ID numbers.")
    remove_items.append("Do not include a photo, full address, salary history, or unnecessary personal information unless the employer explicitly requests them.")
    if len(resume_text.split()) > 900:
        remove_items.append("Remove repetitive content and keep the resume concise—ideally one page for early-career or two pages for extensive experience.")
    remove_items.append("Do not copy skills you do not have; only include tools and methods you can discuss in an interview.")

    return add_items, remove_items, important_items


def extract_text(filename: str, content: bytes) -> str:
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read this PDF: {exc}")

        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="This PDF contains no readable text. Upload a text-based PDF or a DOCX version.",
            )
        return text

    if lower_name.endswith(".docx"):
        try:
            document = Document(io.BytesIO(content))
            parts = [paragraph.text for paragraph in document.paragraphs]
            for table in document.tables:
                for row in table.rows:
                    parts.extend(cell.text for cell in row.cells)
            text = "\n".join(part.strip() for part in parts if part.strip())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read this DOCX: {exc}")

        if not text.strip():
            raise HTTPException(status_code=400, detail="This DOCX file does not contain readable text.")
        return text

    raise HTTPException(status_code=400, detail="Please upload a PDF or DOCX resume.")


def find_skills(text: str) -> list[str]:
    normalized = re.sub(r"[^a-z0-9+#.]+", " ", text.lower())
    found = []
    for skill in SKILLS:
        if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", normalized):
            found.append(skill)
    return sorted(found)


@app.get("/")
def health_check():
    return {"status": "ok", "service": "ResumeAI API"}


@app.post("/analyze")
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(default=""),
    user: dict = Depends(require_user),
):
    if not resume.filename:
        raise HTTPException(status_code=400, detail="Resume file is required")

    content = await resume.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Resume exceeds 10 MB")

    resume_text = extract_text(resume.filename, content)
    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="No readable text found in the resume")

    return run_resume_analysis(resume_text, job_description)

    resume_skills = find_extended_skills(resume_text)
    target_role = infer_target_role(resume_text, job_description)
    comparison_text = job_description if job_description.strip() else resume_text

    if job_description.strip():
        required_skills = find_extended_skills(comparison_text)
    elif target_role in ROLE_SKILLS:
        required_skills = {skill for skill in ROLE_SKILLS[target_role] if skill in ALL_ROLE_SKILLS}
    else:
        required_skills = resume_skills

    matched = sorted(resume_skills & required_skills)
    missing = sorted(required_skills - resume_skills)

    total = len(required_skills) if required_skills else 1
    matched_count = len(matched)
    skill_score = round((matched_count / total) * 70) if total else 35
    length_score = 15 if len(resume_text.split()) >= 150 else min(15, len(resume_text.split()) // 10)
    formatting_score = 15 if re.search(r"(?i)(experience|education|skills)", resume_text) else 8
    score = min(100, skill_score + length_score + formatting_score)

    suggestions = []
    if target_role != "General Professional Role":
        suggestions.append(f"Position the resume clearly for a {target_role} role.")
    if missing:
        suggestions.append(f"Add relevant experience with: {', '.join(missing[:5])}. Only include skills you can demonstrate in an interview.")
    if len(resume_text.split()) < 150:
        suggestions.append("Expand your experience section with measurable achievements and outcomes.")
    if not re.search(r"\b\d+%|\$\d|\d+ (users|customers|projects)", resume_text, re.I):
        suggestions.append("Include quantifiable results, such as percentages, revenue, cost savings, team size, or number of users/projects.")
    suggestions.append("Tailor each application by aligning relevant keywords with the target job description.")

    weak_points = []
    if len(resume_text.split()) < 150:
        weak_points.append("The resume is too short and may not provide enough detail about experience or achievements.")
    if not re.search(r"(?i)(summary|profile|objective)", resume_text):
        weak_points.append("A professional summary is missing or not clearly labeled.")
    if not re.search(r"(?i)(education)", resume_text):
        weak_points.append("The education section is missing or unclear.")
    if not re.search(r"\b\d+%|\$\d|\d+ (users|customers|projects|employees)", resume_text, re.I):
        weak_points.append("The resume lacks measurable achievements and results with numbers.")

    required_sections = {
        "summary": "Professional Summary",
        "experience": "Work Experience",
        "skills": "Skills",
        "education": "Education",
    }
    missing_sections = []
    for keyword, label in required_sections.items():
        if not re.search(rf"(?i)\b{keyword}\b", resume_text):
            missing_sections.append(label)

    important_sections = [
        "Professional summary",
        "Relevant skills",
        "Work experience with measurable achievements",
        "Education",
        "Projects or certifications",
        "Clear contact information",
    ]

    if score >= 80:
        summary = "Strong resume — nearly ready"
    elif score >= 60:
        summary = "Good foundation — room to improve"
    else:
        summary = "Needs improvement"

    extended_skills = find_extended_skills(resume_text)
    add_recommendations, remove_recommendations, important_recommendations = make_recommendations(
        resume_text, target_role, matched, missing
    )

    return {
        "score": score,
        "summary": summary,
        "matched_skills": matched,
        "missing_skills": missing,
        "suggestions": suggestions,
        "weak_points": weak_points,
        "missing_sections": missing_sections,
        "important_sections": important_sections,
        "resume_text": resume_text,
        "resume_skills": sorted(resume_skills),
        "comparison_text": comparison_text,
        "required_skills": sorted(required_skills),
        "matched_skills_detail": matched,
        "missing_skills_detail": missing,
        "total_skills": total,
        "matched_count": matched_count,
        "skill_score": skill_score,
        "length_score": length_score,
        "formatting_score": formatting_score,
        "target_role": target_role,
        "extended_skills": sorted(extended_skills),
        "add_recommendations": add_recommendations,
        "remove_recommendations": remove_recommendations,
        "important_recommendations": important_recommendations,
    }


@app.post("/register")
async def register(user: RegisterRequest):
    email = user.email.strip().lower()
    if len(user.name.strip()) < 2:
        raise HTTPException(status_code=400, detail="Please enter your full name")
    if len(user.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    if not re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address")
    with get_db() as connection:
        if connection.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise HTTPException(status_code=400, detail="An account with this email already exists")

        connection.execute(
            "INSERT INTO users (email, name, password_hash) VALUES (?, ?, ?)",
            (email, user.name.strip(), password_hash(user.password)),
        )
        token = uuid.uuid4().hex
        connection.execute(
            "INSERT INTO sessions (token, email) VALUES (?, ?)",
            (token, email),
        )
    return {"access_token": token, "token_type": "bearer", "user": public_user(email)}


@app.post("/login")
async def login(user: LoginRequest):
    email = user.email.strip().lower()
    if not re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address")
    account = None
    with get_db() as connection:
        account = connection.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if not account or account["password_hash"] != password_hash(user.password):
            raise HTTPException(status_code=401, detail="Invalid email or password")

        token = uuid.uuid4().hex
        connection.execute(
            "INSERT OR REPLACE INTO sessions (token, email) VALUES (?, ?)",
            (token, email),
        )
    return {"access_token": token, "token_type": "bearer", "user": public_user(email)}


@app.get("/users/me")
def read_users_me(user: dict = Depends(require_user)):
    return user
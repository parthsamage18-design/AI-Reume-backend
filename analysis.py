import re
from collections import Counter

SKILL_TAXONOMY = {
    "Python", "JavaScript", "TypeScript", "React", "Angular", "Vue", "Node.js", "Java", "C++", "C#",
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "FastAPI", "Django", "Flask", "Spring", "REST API",
    "GraphQL", "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Git", "Linux", "Terraform", "CI/CD",
    "Machine Learning", "Data Analysis", "Power BI", "Tableau", "Excel", "Pandas", "NumPy", "TensorFlow",
    "PyTorch", "Statistics", "Communication", "Leadership", "Project Management", "Agile", "Scrum", "Jira",
    "Selenium", "Testing", "Automation", "Cybersecurity", "Salesforce", "Figma", "Adobe Photoshop",
}

ROLE_PROFILES = {
    "Software Engineer": ["Python", "JavaScript", "TypeScript", "React", "Node.js", "SQL", "Git", "REST API", "Docker"],
    "Data Analyst": ["SQL", "Excel", "Data Analysis", "Python", "Power BI", "Tableau", "Statistics", "Communication"],
    "Data Scientist": ["Python", "Machine Learning", "SQL", "Statistics", "Pandas", "NumPy", "TensorFlow", "PyTorch"],
    "DevOps Engineer": ["Docker", "Kubernetes", "AWS", "Azure", "Linux", "Git", "CI/CD", "Terraform"],
    "Product Manager": ["Project Management", "Agile", "Scrum", "Communication", "Leadership", "Jira", "Data Analysis"],
    "QA Engineer": ["Testing", "Selenium", "Automation", "Jira", "SQL", "Python", "Communication"],
    "Frontend Developer": ["JavaScript", "TypeScript", "React", "Angular", "Vue", "HTML", "CSS", "Git", "Figma"],
    "Backend Developer": ["Python", "Java", "Node.js", "SQL", "PostgreSQL", "MongoDB", "REST API", "Docker"],
}

ROLE_PATTERNS = {
    "Software Engineer": ["software engineer", "software developer", "full stack", "full-stack"],
    "Data Analyst": ["data analyst", "business intelligence", "reporting analyst"],
    "Data Scientist": ["data scientist", "machine learning engineer", "ai engineer"],
    "DevOps Engineer": ["devops", "site reliability", "cloud engineer", "platform engineer"],
    "Product Manager": ["product manager", "product owner", "program manager"],
    "QA Engineer": ["qa engineer", "quality assurance", "test engineer", "automation tester"],
    "Frontend Developer": ["frontend", "front-end", "ui developer", "web developer"],
    "Backend Developer": ["backend", "back-end", "api developer", "server-side"],
}


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9+#./]+", " ", text.lower())


def extract_skills(text: str) -> set[str]:
    normalized = normalize(text)
    found = set()
    for skill in SKILL_TAXONOMY:
        escaped = re.escape(skill.lower())
        if re.search(rf"(?<!\w){escaped}(?!\w)", normalized):
            found.add(skill)
    return found


def infer_role(resume_text: str, job_description: str) -> tuple[str, float]:
    source = (job_description or resume_text).lower()
    scores = Counter()
    for role, patterns in ROLE_PATTERNS.items():
        scores[role] += sum(5 for pattern in patterns if pattern in source)
        profile = set(ROLE_PROFILES[role])
        resume_skills = extract_skills(resume_text)
        scores[role] += len(profile & resume_skills)
    if not scores:
        return "General Professional", 0.0
    role, score = scores.most_common(1)[0]
    return role, min(1.0, score / 12)


def detect_sections(text: str) -> dict[str, bool]:
    lower = text.lower()
    return {
        "Summary": bool(re.search(r"\b(summary|profile|objective)\b", lower)),
        "Experience": bool(re.search(r"\b(experience|employment|work history)\b", lower)),
        "Skills": bool(re.search(r"\b(skills|technologies|competencies)\b", lower)),
        "Education": bool(re.search(r"\b(education|qualification|degree|university|college)\b", lower)),
    }


def analyze_resume(resume_text: str, job_description: str = "") -> dict:
    resume_skills = extract_skills(resume_text)
    target_role, role_confidence = infer_role(resume_text, job_description)

    if job_description.strip():
        required_skills = extract_skills(job_description)
    else:
        required_skills = set(ROLE_PROFILES.get(target_role, []))

    matched = sorted(resume_skills & required_skills)
    missing = sorted(required_skills - resume_skills)
    sections = detect_sections(resume_text)
    word_count = len(re.findall(r"\b[\w+#./-]+\b", resume_text))

    metrics = re.findall(r"(?:\d+(?:\.\d+)?%|\$\s?\d+(?:\.\d+)?(?:k|m)?|\b\d+[x+]?\b)", resume_text, re.I)

    skill_score = round((len(matched) / max(len(required_skills), 1)) * 35) if required_skills else 18
    impact_score = 20 if len(metrics) >= 4 else min(20, len(metrics) * 5)
    length_score = 15 if 350 <= word_count <= 900 else (10 if 250 <= word_count < 350 or 900 < word_count <= 1100 else 5)
    section_score = round(sum(sections.values()) / 4 * 20)
    role_score = round(role_confidence * 10)
    ats_score = min(100, skill_score + impact_score + length_score + section_score + role_score)

    weak_points = []
    if not sections["Summary"]:
        weak_points.append("Add a concise 2–3 line professional summary focused on the target role.")
    if not sections["Experience"]:
        weak_points.append("Create a clearly labeled work-experience section.")
    if not sections["Skills"]:
        weak_points.append("Add a dedicated skills section with role-relevant tools.")
    if not sections["Education"]:
        weak_points.append("Add or clarify your education and qualifications.")
    if len(metrics) < 3:
        weak_points.append("Use measurable outcomes instead of duties alone, such as percentages, revenue, time saved, or team size.")

    add_recommendations = []
    if missing:
        add_recommendations.append("Add supported experience or projects using: " + ", ".join(missing[:8]) + ".")
    add_recommendations.append("Rewrite bullets with a Result + Action + Tool or Context formula.")
    add_recommendations.append("Place the target role, strongest skills, and top achievements near the top of the resume.")
    if len(metrics) < 3:
        add_recommendations.append("Add at least three quantified achievements with verified numbers.")

    remove_recommendations = [
        "Remove outdated jobs, generic objective text, and repeated responsibilities.",
        "Remove age, marital status, religion, photo, full address, and other unrelated personal details.",
        "Do not claim tools or certifications unless you can demonstrate or verify them.",
        "Remove dense tables, text boxes, headers, and decorative columns that may confuse ATS parsers.",
    ]

    important_sections = [
        "Targeted professional summary",
        "Role-specific skills and technologies",
        "Experience bullets with action verbs and quantified impact",
        "Education and relevant certifications",
        "Selected projects and measurable outcomes",
        "Professional email and phone number",
    ]

    suggested_bullets = []
    if matched:
        suggested_bullets.append(f"Led delivery of a {target_role.lower()} initiative using {', '.join(matched[:3])}, improving a key business metric by 20%.")
    if missing:
        suggested_bullets.append(f"Built or automated a project with {', '.join(missing[:2])}, reducing manual effort or delivery time.")
    suggested_bullets.append("Collaborated with cross-functional teams to launch an improvement, delivering measurable impact within an agreed timeline.")

    return {
        "score": ats_score,
        "summary": "Excellent ATS foundation" if ats_score >= 80 else "Strong foundation — optimize for your target role" if ats_score >= 60 else "Needs a focused resume rewrite",
        "target_role": target_role,
        "role_confidence": round(role_confidence * 100),
        "matched_skills": matched,
        "missing_skills": missing,
        "resume_skills": sorted(resume_skills),
        "required_skills": sorted(required_skills),
        "sections": sections,
        "missing_sections": [name for name, present in sections.items() if not present],
        "weak_points": weak_points,
        "add_recommendations": add_recommendations,
        "remove_recommendations": remove_recommendations,
        "important_sections": important_sections,
        "important_recommendations": important_sections,
        "suggestions": add_recommendations,
        "suggested_bullets": suggested_bullets,
        "metrics_found": len(metrics),
        "word_count": word_count,
        "breakdown": {
            "Skills alignment": skill_score,
            "Experience impact": impact_score,
            "Resume structure": section_score,
            "Content length": length_score,
            "Role relevance": role_score,
        },
    }

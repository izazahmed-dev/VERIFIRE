"""Curated demo job & internship postings for VERIFIRE."""

from __future__ import annotations

from backend.schemas import AnalyzeRequest, PresetItem

PRESETS: list[PresetItem] = [
    PresetItem(
        id="preset_1",
        label="Legitimate Backend Engineering Intern",
        category="Legitimate Corporate Tech",
        expected_verdict="LOW_RISK",
        posting=AnalyzeRequest(
            title="Backend Engineering Intern (Summer 2026)",
            company="FinGrid Technologies Pvt Ltd",
            recruiter_email="university-talent@fingrid.io",
            application_url="https://boards.greenhouse.io/fingrid/jobs/4821903",
            salary_text="₹35,000 / month",
            location="Bengaluru, India (Hybrid)",
            description=(
                "FinGrid Technologies is hiring a Summer 2026 Backend Engineering Intern to join our "
                "Ledger & Settlement Platform team in Bengaluru.\n\n"
                "Responsibilities:\n"
                "- Build and maintain asynchronous REST APIs using Python, FastAPI, and PostgreSQL.\n"
                "- Implement Redis caching, idempotency keys, and structured observability metrics.\n"
                "- Write automated integration tests with Pytest and containerize services with Docker.\n"
                "- Collaborate with mentors via GitHub pull requests and weekly architecture reviews.\n\n"
                "Requirements:\n"
                "- Pursuing B.Tech/B.E. in Computer Science or related discipline (2026/2027 batch).\n"
                "- Strong fundamentals in SQL, REST API design, Git, and Linux.\n\n"
                "Interview Process:\n"
                "1. Resume review and short GitHub/project screening.\n"
                "2. Two 45-minute technical interviews covering data structures, SQL, and API debugging.\n"
                "FinGrid never charges candidates any application or registration fee."
            ),
        ),
    ),
    PresetItem(
        id="preset_2",
        label="Indian Campus Fee + WhatsApp HR Scam",
        category="Upfront Fee + Off-Platform Scam",
        expected_verdict="CRITICAL_SCAM",
        posting=AnalyzeRequest(
            title="Software Trainee & Operations Intern (Campus Drive 2026)",
            company="NexaServe Workforce Solutions",
            recruiter_email="hr.campusdrive2026@gmail.com",
            application_url="https://wa.me/919845123490",
            salary_text="₹45,000 / month + ₹10,000 joining bonus",
            location="Remote / Pan India",
            description=(
                "URGENT HIRING — FINAL CALL FOR 2026 CAMPUS BATCH!! "
                "Selected students from any stream will receive a direct provisional offer letter "
                "with zero technical interview and no coding test required!\n\n"
                "Stipend: ₹45,000/month guaranteed stipend from day one, remote flexible hours.\n"
                "To lock your seat and receive your official onboarding kit, candidates must pay a "
                "refundable registration and training portal fee of ₹1,499 via UPI / bank transfer "
                "within 2 hours to avoid disqualification.\n\n"
                "Only 5 slots remaining! Message HR exclusively on WhatsApp at +91 9845123490 "
                "(https://wa.me/919845123490) and send your Aadhaar / PAN copy and payment screenshot "
                "tonight before midnight. First-come first-served!"
            ),
        ),
    ),
    PresetItem(
        id="preset_3",
        label="Brand Impersonation @gmail.com + Unrealistic CTC",
        category="Brand Spoofing + Unrealistic Pay",
        expected_verdict="CRITICAL_SCAM",
        posting=AnalyzeRequest(
            title="Associate Cloud & AI Analyst — Fresher Batch 2026",
            company="Tata Consultancy Services (TCS)",
            recruiter_email="careers.tcs.recruitment@gmail.com",
            application_url="https://tcs-careers-portal.xyz/apply-2026",
            salary_text="18.5 LPA (₹1,54,000 / month) for Freshers",
            location="Remote / Bengaluru",
            description=(
                "Tata Consultancy Services (TCS) is conducting an urgent off-campus fresher hiring "
                "drive for 2025/2026 graduates at 18.5 LPA CTC! No prior experience or coding test "
                "required — selection is via a 10-minute telephonic screening only.\n\n"
                "Confirmed placement with direct provisional offer letter issued today. "
                "Candidates must complete a mandatory ₹2,500 LMS training & background verification fee "
                "at https://tcs-careers-portal.xyz/apply-2026 within 3 hours to activate their employee ID.\n\n"
                "Act within 3 hours — portal closes tonight at midnight! Contact our HR Coordinator on "
                "Telegram (https://t.me/tcs_fresher_hr) or email careers.tcs.recruitment@gmail.com right away."
            ),
        ),
    ),
    PresetItem(
        id="preset_4",
        label="Early-Stage AI Startup (Google Form Hard Negative)",
        category="Legitimate Early-Stage Startup",
        expected_verdict="LOW_RISK",
        posting=AnalyzeRequest(
            title="Applied ML & Backend Engineering Intern",
            company="Kinetix AI Labs",
            recruiter_email="founders@kinetixailabs.in",
            application_url="https://docs.google.com/forms/d/e/1FAIpQLSeKinetixML2026/viewform",
            salary_text="₹20,000 / month",
            location="Bengaluru / Remote",
            description=(
                "We are a 6-person seed-stage developer-tools startup building document retrieval "
                "pipelines for industrial maintenance logs. Because we haven't set up a paid ATS yet, "
                "we're collecting applications via a short Google Form with your GitHub and resume link.\n\n"
                "What you'll work on:\n"
                "- Fine-tuning and evaluating tabular/text classifiers in Python, scikit-learn, and PyTorch.\n"
                "- Building FastAPI inference endpoints backed by PostgreSQL and Docker.\n"
                "- Writing clean unit tests with Pytest and shipping weekly increments with the founders.\n\n"
                "Stipend & Process:\n"
                "- Modest startup stipend of ₹20,000 / month for 3–6 months (potential PPO based on fit).\n"
                "- Two-step process: 30-min founder chat + 45-min live pair-programming session.\n"
                "- Zero fees of any kind; we never ask for deposits or sensitive ID scans."
            ),
        ),
    ),
]


def get_presets() -> list[PresetItem]:
    return PRESETS

"""VERIFIRE Data Pipeline & Leak-Free Realistic Benchmark Builder.

Usage:
    python -m ml.data_pipeline [--raw-csv data/raw/fake_job_postings.csv] \
        [--output-dir data/processed] [--min-rows 6000] [--seed 42]

Zero external LLM API calls or external model weight downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import itertools
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

SCHEMA_COLUMNS = [
    "id",
    "title",
    "company",
    "recruiter_email",
    "application_url",
    "salary_text",
    "location",
    "description",
    "label",
    "archetype",
    "source",
    "text_hash",
]

# ~33% fraud (7 archetypes), ~67% legitimate (5 archetypes incl. hard negatives)
ARCHETYPE_WEIGHTS: dict[str, tuple[int, float]] = {
    # Fraud (label = 1, total = 0.330)
    "scam_upfront_fee": (1, 0.055),
    "scam_telegram_whatsapp": (1, 0.050),
    "scam_brand_impersonation": (1, 0.050),
    "scam_unrealistic_salary": (1, 0.045),
    "scam_urgent_deadline": (1, 0.045),
    "scam_crypto_task": (1, 0.045),
    "scam_vague_boilerplate": (1, 0.040),
    # Legitimate (label = 0, total = 0.670)
    "legit_corporate_tech": (0, 0.240),
    "legit_campus_internship": (0, 0.150),
    "legit_early_startup_gform": (0, 0.100),
    "legit_informal_founder": (0, 0.090),
    "legit_academic_unpaid": (0, 0.090),
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(str(text).strip().lower().split())


def compute_text_hash(title: str, company: str, description: str) -> str:
    payload = f"{normalize_text(title)}||{normalize_text(company)}||{normalize_text(description)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Vocabulary & Domain Building Blocks (High Structural & Lexical Diversity)
# ---------------------------------------------------------------------------

INDIAN_CITIES = [
    "Bengaluru, India",
    "Hyderabad, India",
    "Pune, India",
    "Mumbai, India",
    "Gurugram, India",
    "Noida, India",
    "Chennai, India",
    "Delhi NCR, India",
    "Ahmedabad, India",
    "Jaipur, India",
    "Kochi, India",
    "Chandigarh, India",
    "Indore, India",
    "Kolkata, India",
]

GLOBAL_CITIES = [
    "Remote (India)",
    "Remote (Global)",
    "Hybrid - Bengaluru",
    "Hybrid - Hyderabad",
    "Remote / Work From Home",
    "San Francisco, CA (Remote)",
    "London, UK (Remote)",
    "Singapore (Hybrid)",
    "Austin, TX",
    "Toronto, Canada (Remote)",
]

ALL_LOCATIONS = INDIAN_CITIES + GLOBAL_CITIES

TECH_DOMAINS: list[dict[str, Any]] = [
    {
        "name": "backend",
        "titles": [
            "Backend Engineering Intern",
            "Python Backend Developer Intern",
            "Software Engineer Intern (Backend)",
            "API & Microservices Intern",
            "Distributed Systems Trainee",
            "Junior Backend Engineer",
            "Associate Platform Engineer",
        ],
        "stacks": [
            "Python, FastAPI, PostgreSQL, Redis, and Docker",
            "Go, gRPC, PostgreSQL, Kafka, and Kubernetes",
            "Node.js, TypeScript, Express, Prisma, and Postgres",
            "Java 21, Spring Boot, MySQL, and RabbitMQ",
            "Python, Django REST Framework, Celery, and AWS SQS",
        ],
        "tasks": [
            "design idempotent REST endpoints, write SQL migrations, and benchmark p95 query latency",
            "build webhook ingestion workers, implement rate limiting, and maintain OpenAPI schemas",
            "refactor legacy caching layers, add structured logging, and write integration tests with pytest",
            "develop event-driven consumers, optimize connection pooling, and automate CI pipeline checks",
            "instrument Prometheus metrics across core services and resolve concurrency bugs in async queues",
        ],
    },
    {
        "name": "frontend",
        "titles": [
            "Frontend Engineering Intern",
            "React & TypeScript Intern",
            "UI Engineering Intern",
            "Web Platform Developer Intern",
            "Junior Frontend Developer",
            "Associate UI Engineer",
        ],
        "stacks": [
            "React 18, TypeScript, Tailwind CSS, and Vite",
            "Next.js, TypeScript, TanStack Query, and Radix UI",
            "Vue 3, Pinia, TypeScript, and Playwright",
            "React, Redux Toolkit, GraphQL, and Jest",
        ],
        "tasks": [
            "build accessible component primitives, reduce bundle size, and write end-to-end Playwright specs",
            "implement virtualized data tables, keyboard navigation, and responsive dashboard layouts",
            "integrate typed REST APIs, manage optimistic UI updates, and fix cross-browser rendering issues",
            "collaborate with designers to ship reusable design-system tokens and Storybook stories",
        ],
    },
    {
        "name": "ml_data",
        "titles": [
            "Machine Learning Intern",
            "Data Science Intern",
            "Applied AI Engineering Intern",
            "NLP & Search Intern",
            "Junior ML Engineer",
            "Analytics & Modeling Intern",
        ],
        "stacks": [
            "Python, scikit-learn, Polars, PyTorch, and SQL",
            "Python, pandas, LightGBM, FastAPI, and MLflow",
            "Python, PyTorch, NumPy, SciPy, and DuckDB",
            "Python, XGBoost, Featuretools, and BigQuery",
        ],
        "tasks": [
            "curate labeled evaluation splits, prevent feature leakage, and benchmark calibration curves",
            "build TF-IDF and tabular ensemble pipelines, tune hyperparameters, and log confusion matrices",
            "write reproducible ETL scripts in Polars, analyze error slices, and profile inference latency",
            "run ablation experiments across text and metadata features and document model cards",
        ],
    },
    {
        "name": "cloud_devops",
        "titles": [
            "DevOps & Cloud Intern",
            "Site Reliability Engineering Intern",
            "Infrastructure & Platform Intern",
            "Junior Cloud Engineer",
            "Build & Release Intern",
        ],
        "stacks": [
            "Terraform, Docker, Kubernetes, GitHub Actions, and AWS",
            "Linux, Python, Prometheus, Grafana, and Helm",
            "Docker, Ansible, Nginx, PostgreSQL, and GCP",
        ],
        "tasks": [
            "automate container builds, harden IAM policies, and configure rolling deployment health checks",
            "set up alerting thresholds, clean up ephemeral staging clusters, and reduce CI build times",
            "write Terraform modules for VPC peering and audit container vulnerability scan reports",
        ],
    },
    {
        "name": "mobile_qa",
        "titles": [
            "Android Engineering Intern",
            "Flutter Mobile Intern",
            "QA Automation Intern",
            "SDET Intern",
            "Application Security Intern",
        ],
        "stacks": [
            "Kotlin, Jetpack Compose, Retrofit, and JUnit",
            "Dart, Flutter, Riverpod, and Firebase Auth",
            "Python, Pytest, Selenium, Postman, and Burp Suite",
        ],
        "tasks": [
            "build offline-first local caching, profile frame drops, and add unit test coverage",
            "author regression suites for API contracts, validate auth edge cases, and triage CI flakiness",
            "audit OWASP Top 10 endpoints, verify input validation, and document reproducible security findings",
        ],
    },
]

NON_TECH_DOMAINS: list[dict[str, Any]] = [
    {
        "name": "founders_office",
        "titles": [
            "Founders Office & Operations Intern",
            "Founder's Office Associate",
            "Chief of Staff Intern",
            "Strategy & Operations Intern",
            "Business Operations Intern",
        ],
        "stacks": [
            "Notion, Google Sheets, Loom, and Slack",
            "Airtable, Google Workspace, Notion, and Linear",
            "Microsoft Excel, Notion SOPs, Typeform, and Miro",
            "Google Sheets, HubSpot CRM, and Notion databases",
        ],
        "tasks": [
            "audit vendor onboarding workflows, update partner trackers, and prepare weekly board metrics",
            "coordinate cross-functional sprint priorities, document internal SOPs in Notion, and shadow customer calls",
            "run competitive market teardowns, organize hiring pipelines, and manage operational checklists",
            "streamline merchant fulfillment tickets, analyze turnaround times in spreadsheets, and draft partner briefs",
        ],
        "eval_phrases": [
            "Selection process: resume & short written note review, a 45-minute structured case exercise, and a 30-minute founder chat.",
            "Hiring stages: portfolio/background screen, a practical spreadsheet & prioritization task, and a conversation with our ops lead.",
            "Shortlisted applicants complete a 30-minute problem-solving interview and a brief async writing exercise.",
        ],
        "req_phrases": [
            "Requirements: structured written communication, comfort with spreadsheet modeling, and strong ownership in ambiguous projects.",
            "What we look for: sharp analytical thinking, proficiency in Notion/Excel, and ability to synthesize customer feedback.",
        ],
        "sample_ask": "a short note on an operational bottleneck you solved or a portfolio link",
    },
    {
        "name": "product_design",
        "titles": [
            "Product & Growth Intern",
            "Associate Product Intern",
            "UI/UX Design Intern",
            "Product Design Intern",
            "User Research & Product Intern",
        ],
        "stacks": [
            "Figma, FigJam, Maze, and Notion",
            "Figma, Miro, Amplitude, and Google Forms",
            "Notion, Whimsical, Figma, and Loom",
            "Figma, Mixpanel, Google Sheets, and Typeform",
        ],
        "tasks": [
            "create low-fidelity Figma wireframes, conduct 1-on-1 user interviews, and synthesize usability findings",
            "map onboarding drop-offs, write clear product specs, and run landing-page copy experiments",
            "build clickable prototypes in Figma, organize design system components, and document QA feedback",
            "audit user journey funnels, run customer discovery calls, and prioritize backlog items with product leads",
        ],
        "eval_phrases": [
            "Selection process: Figma/product portfolio walkthrough, a 45-minute product teardown interview, and a team fit chat.",
            "Evaluation flow: design or product case review, a short UX critique exercise, and a 30-minute conversation with our product lead.",
            "Candidates share 2 past product/design projects, complete a small paid wireframe brief, and interview with the founders.",
        ],
        "req_phrases": [
            "Requirements: hands-on Figma prototyping skills, empathy for end users, and clear product specification writing.",
            "What we look for: strong visual hierarchy sense, experience running user interviews, and structured prioritization.",
        ],
        "sample_ask": "your Figma portfolio or a 1-page product teardown",
    },
    {
        "name": "content_community",
        "titles": [
            "Content & Community Intern",
            "Growth & Lifecycle Marketing Intern",
            "Brand & Social Media Intern",
            "Community & Partnerships Intern",
            "Editorial & Content Strategy Intern",
        ],
        "stacks": [
            "Notion, Canva, Webflow, and Google Analytics",
            "Substack, Buffer, Google Docs, and Figma",
            "HubSpot, Typeform, Canva, and Google Sheets",
            "Google Docs, Notion, Beehiiv, and Ahrefs",
        ],
        "tasks": [
            "write customer case studies, schedule weekly community newsletters, and host user feedback roundtables",
            "plan campus creator partnerships, track organic campaign signups, and maintain editorial calendars",
            "craft long-form product guides, repurpose webinar transcripts, and moderate community channels",
            "coordinate product launch announcements, monitor referral loops, and refine landing page messaging",
        ],
        "eval_phrases": [
            "Selection process: writing sample review, a short content brief assignment, and a 30-minute interview with the growth lead.",
            "Hiring stages: portfolio/published articles check, a 45-minute editorial & growth brainstorm, and founder conversation.",
            "Shortlisted applicants submit 2 writing samples and meet our marketing team for a structured discussion.",
        ],
        "req_phrases": [
            "Requirements: crisp long-form writing, comfort editing visual assets in Canva/Figma, and curiosity about community building.",
            "What we look for: clean editorial voice, basic funnel analytics literacy, and consistency owning content calendars.",
        ],
        "sample_ask": "2-3 links to articles, newsletters, or campaigns you created",
    },
    {
        "name": "finance_ops",
        "titles": [
            "Finance & Ops Analyst",
            "Finance & Strategy Intern",
            "Vendor Operations & Procurement Intern",
            "FP&A Intern",
            "Revenue Operations Intern",
        ],
        "stacks": [
            "Microsoft Excel, Google Sheets, Zoho Books, and Tally",
            "Excel financial modeling, RazorpayX, and Notion",
            "Google Sheets, HubSpot CRM, and QuickBooks",
            "Excel pivot tables, Notion, Zoho Expense, and Google Workspace",
        ],
        "tasks": [
            "build 3-statement financial models, reconcile monthly vendor invoices, and track unit economics",
            "prepare cohort margin sheets, audit GST and TDS compliance logs, and streamline payout reconciliation",
            "benchmark vendor SLAs, maintain inventory replenishment forecasts, and summarize weekly cashflow",
            "clean CRM deal stages, forecast quarterly pipeline velocity, and validate enterprise billing contracts",
        ],
        "eval_phrases": [
            "Selection process: resume screen, a 45-minute Excel modeling & reconciliation case, and a finance lead interview.",
            "Hiring stages: spreadsheet case study, 1 technical finance/accounting discussion, and a hiring manager conversation.",
            "Shortlisted candidates walk through a unit-economics workbook and interview with our finance controller.",
        ],
        "req_phrases": [
            "Requirements: strong Excel/Google Sheets fluency (lookups, pivot tables, financial statements) and high attention to detail.",
            "What we look for: foundational corporate finance or accounting coursework, structured spreadsheet habits, and reliable execution.",
        ],
        "sample_ask": "your resume and a brief note on any financial model or ops project you built",
    },
    {
        "name": "people_cs",
        "titles": [
            "Customer Success & Onboarding Intern",
            "People & Talent Operations Intern",
            "Client Onboarding Associate",
            "HR & Campus Relations Intern",
        ],
        "stacks": [
            "Intercom, HubSpot CRM, Notion, and Loom",
            "Keka, Google Sheets, LinkedIn Recruiter, and Notion",
            "Zendesk, Notion, Google Workspace, and Calendly",
        ],
        "tasks": [
            "guide new B2B accounts through onboarding checklists, record Loom walkthroughs, and track CSAT scores",
            "screen inbound applications, coordinate interview scheduling with hiring managers, and improve candidate communication",
            "resolve account support escalations, update help-center articles, and compile monthly retention notes",
        ],
        "eval_phrases": [
            "Selection process: resume review, a mock customer/candidate email exercise, and two structured interviews.",
            "Evaluation flow: intro call, role-play onboarding walkthrough, and a team fit conversation.",
        ],
        "req_phrases": [
            "Requirements: empathetic written & spoken communication, organized follow-through, and comfort with CRM/support tools.",
            "What we look for: clear documentation habits, patience solving customer issues, and strong scheduling discipline.",
        ],
        "sample_ask": "your CV and a quick note on a customer or campus coordination experience",
    },
]

REAL_TECH_COMPANIES = [
    ("Kinetix Cloud", "kinetixcloud.io"),
    ("Neev Systems", "neevsystems.in"),
    ("VerveStack Labs", "vervestack.com"),
    ("FinBridge Technologies", "finbridge.in"),
    ("ArthaMetrics", "arthametrics.co"),
    ("Sankhya Analytics", "sankhya.ai"),
    ("CodeCraft Software", "codecraftsoft.com"),
    ("Prana HealthTech", "pranahealthtech.in"),
    ("ZestScale", "zestscale.io"),
    ("Meridian DevTools", "meridiandev.com"),
    ("ClearLedger", "clearledger.in"),
    ("OrbitFlow Logistics", "orbitflow.co"),
    ("Vayu Robotics", "vayurobotics.in"),
    ("GridPulse Energy", "gridpulse.io"),
    ("LoomWorks Data", "loomworks.ai"),
    ("TraceGuard Security", "traceguard.io"),
    ("Banyan Commerce", "banyancommerce.in"),
    ("Cortexa Search", "cortexasearch.com"),
    ("Trident FinOps", "tridentfinops.com"),
    ("AstraGrid Compute", "astragrid.in"),
]

STARTUP_COMPANIES = [
    ("PulseGrid AI", "pulsegrid.ai"),
    ("KathaLabs", "kathalabs.in"),
    ("NeevDB", "neevdb.dev"),
    ("MetricForge", "metricforge.io"),
    ("DocuFlow", "docuflow.co"),
    ("VeloceOps", "veloceops.com"),
    ("ChitraVision", "chitravision.in"),
    ("PromptHarbor", "promptharbor.ai"),
    ("TinyCluster", "tinycluster.dev"),
    ("KiranPay Sandbox", "kiranpay.in"),
    ("BhashaTech", "bhashatech.in"),
    ("SutraStack", "sutrastack.io"),
    ("QuantaForm", "quantaform.co"),
    ("LeafNote Labs", "leafnotelabs.com"),
    ("DriftCheck", "driftcheck.dev"),
    ("MintQuery", "mintquery.io"),
    ("Kahaani Crafts", "kahaanicrafts.in"),
    ("SaffronTable", "saffrontable.co"),
    ("Nirmaan Supply", "nirmaansupply.in"),
    ("Baithak Media", "baithakmedia.com"),
    ("Setu Books", "setubooks.in"),
    ("Verve Studio", "vervestudio.co"),
    ("Zariya Wellness", "zariyawellness.in"),
]

ACADEMIC_LABS = [
    ("Systems & ML Lab, IIT Bombay", "cse.iitb.ac.in"),
    ("Language Technologies Lab, IIIT Hyderabad", "iiit.ac.in"),
    ("Distributed Systems Group, IISc Bengaluru", "iisc.ac.in"),
    ("RISE Lab, IIT Madras", "cse.iitm.ac.in"),
    ("AI & Security Group, NIT Trichy", "nitt.edu"),
    ("Data Engineering Lab, BITS Pilani", "pilani.bits-pilani.ac.in"),
    ("Applied NLP Group, CMU", "cs.cmu.edu"),
    ("Trustworthy ML Lab, ETH Zurich", "inf.ethz.ch"),
    ("Computing Systems Lab, NUS", "comp.nus.edu.sg"),
    ("Open Source Research Lab, IIIT Delhi", "iiitd.ac.in"),
    ("Cyber Forensics Lab, IIT Kanpur", "iitk.ac.in"),
    ("Vision & Robotics Center, IIT Delhi", "iitd.ac.in"),
]

IMPERSONATED_BRANDS = [
    ("Tata Consultancy Services (TCS)", "tcs"),
    ("Infosys Limited", "infosys"),
    ("Wipro Technologies", "wipro"),
    ("Accenture India", "accenture"),
    ("Flipkart Internet Pvt Ltd", "flipkart"),
    ("Amazon India", "amazon"),
    ("Razorpay", "razorpay"),
    ("Zomato", "zomato"),
    ("Swiggy", "swiggy"),
    ("Google India", "google"),
    ("Microsoft India", "microsoft"),
    ("Deloitte Consulting", "deloitte"),
    ("Cognizant Technology", "cognizant"),
    ("HCLTech", "hcltech"),
    ("Paytm", "paytm"),
    ("PhonePe", "phonepe"),
    ("Capgemini India", "capgemini"),
    ("HDFC Tech", "hdfc"),
    ("Tech Mahindra", "techmahindra"),
    ("IBM India", "ibm"),
]

SCAM_SHELL_COMPANIES = [
    "Apex Global Solutions",
    "NextGen Career Hub",
    "Vertex Digital Services",
    "Prime Talent Consultancy",
    "Horizon Infotech Pvt Ltd",
    "SwiftHire Enterprises",
    "Zenith Outsourcing Group",
    "NovaBridge Workforce",
    "Crescent Staffing Solutions",
    "BrightPath BPO & Tech",
    "Aether Global Partners",
    "SilverLine HR Consultancy",
    "Vanguard Digital Works",
    "Skyline Talent Connect",
    "Summit Corporate Services",
    "Orion Remote Operations",
]

SCAM_ROLE_TITLES = [
    "Remote Data Entry & Back-Office Intern",
    "Software Trainee & Project Intern",
    "Campus Ambassador & HR Coordinator",
    "Part-Time Digital Operations Associate",
    "Work From Home Customer Support Intern",
    "Online Review & Quality Rating Intern",
    "Graduate Engineer Trainee (Direct Batch)",
    "Junior Python & Web Trainee",
    "App Testing & Feedback Intern",
    "Social Media Growth & Task Intern",
    "Remote Document Verification Associate",
    "Business Operations & Excel Intern",
]

FREE_EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "hotmail.com", "proton.me", "rediffmail.com"]
SUSPICIOUS_TLDS = ["xyz", "top", "info", "click", "site", "online", "club", "work", "co"]
FIRST_NAMES = [
    "arjun", "priya", "rohan", "neha", "vikram", "ananya", "karthik", "divya",
    "siddharth", "meera", "aditya", "sneha", "rahul", "kavya", "manish", "pooja",
    "nitin", "shreya", "deepak", "isha", "alex", "rachel", "daniel", "sophia",
]


def _pick_email_prefix(rng: np.random.Generator, tag: str) -> str:
    style = int(rng.integers(0, 4))
    name = str(rng.choice(FIRST_NAMES))
    num = int(rng.integers(10, 999))
    if style == 0:
        return f"{tag}.hr{num}"
    if style == 1:
        return f"{name}.{tag}.careers"
    if style == 2:
        return f"recruiting.{tag}{num}"
    return f"talent.{name}{num}"


def _make_legit_corporate(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company, domain = REAL_TECH_COMPANIES[int(rng.integers(0, len(REAL_TECH_COMPANIES)))]
    is_non_tech = rng.random() < 0.22
    dom = (
        NON_TECH_DOMAINS[int(rng.integers(0, len(NON_TECH_DOMAINS)))]
        if is_non_tech
        else TECH_DOMAINS[int(rng.integers(0, len(TECH_DOMAINS)))]
    )
    title = str(rng.choice(dom["titles"]))
    stack = str(rng.choice(dom["stacks"]))
    task1 = str(rng.choice(dom["tasks"]))
    task2 = str(rng.choice(dom["tasks"]))
    while task2 == task1 and len(dom["tasks"]) > 1:
        task2 = str(rng.choice(dom["tasks"]))
    location = str(rng.choice(ALL_LOCATIONS))

    is_intern = "Intern" in title or "Trainee" in title
    if "Remote (Global)" in location or "San Francisco" in location or "London" in location or "Austin" in location or "Toronto" in location:
        salary_text = f"${int(rng.integers(22, 42))}/hour" if is_intern else f"${int(rng.integers(75, 130))}k - ${int(rng.integers(135, 170))}k/year"
    else:
        salary_text = f"INR {int(rng.integers(18, 45))},000/month" if is_intern else f"INR {int(rng.integers(7, 16))} - {int(rng.integers(17, 24))} LPA"

    hr_alias = str(rng.choice(["careers", "talent", "recruiting", "hiring", "jobs"]))
    recruiter_email = f"{hr_alias}@{domain}" if rng.random() > 0.12 else ""

    ats_choice = int(rng.integers(0, 4))
    slug = f"{dom['name']}-{int(rng.integers(1000, 9999))}"
    if ats_choice == 0:
        application_url = f"https://careers.{domain}/roles/{slug}"
    elif ats_choice == 1:
        application_url = f"https://boards.greenhouse.io/{domain.split('.')[0]}/jobs/{int(rng.integers(400000, 999999))}"
    elif ats_choice == 2:
        application_url = f"https://jobs.lever.co/{domain.split('.')[0]}/{slug}"
    else:
        application_url = f"https://jobs.ashbyhq.com/{domain.split('.')[0]}/{slug}"

    if is_non_tech:
        openings = [
            f"{company} is hiring a {title} based in {location} to support our growing business & operations team.",
            f"Join {company}'s product & operations group ({location}) as a {title} driving structured execution.",
            f"We are looking for a {title} at {company} ({location}) to partner closely with functional leads.",
            f"{company} is expanding its business team in {location} and invites applications for a {title}.",
        ]
        interview_steps = dom["eval_phrases"]
        reqs = dom["req_phrases"]
        closings = [
            f"Compensation: {salary_text} plus health benefits, structured mentorship, and quarterly performance reviews.",
            f"Stipend & benefits: {salary_text}, company laptop provided, and flexible hybrid working hours.",
            f"Pay range: {salary_text}. {company} is an equal-opportunity employer and never charges candidates any application or training fee.",
            f"Offer details: {salary_text}, dedicated manager check-ins, and full-time conversion path based on deliverables.",
        ]
    else:
        openings = [
            f"{company} is hiring a {title} based in {location} to join our core engineering team.",
            f"Join {company}'s product engineering group ({location}) as a {title} working on high-reliability production systems.",
            f"We are looking for a {title} at {company} ({location}) to collaborate with senior engineers on customer-facing services.",
            f"{company} is expanding its platform group in {location} and invites applications for a {title}.",
        ]
        interview_steps = [
            "Selection process: resume review, 60-minute practical coding exercise, 1 technical pairing interview, and a hiring manager conversation.",
            "Hiring stages include a brief take-home assignment, two technical rounds covering data structures and debugging, and a team fit chat.",
            "Candidates complete an online coding assessment followed by two live engineering interviews focusing on system clarity and testing.",
            "Our process consists of an initial recruiter screen, a system architecture/code review interview, and a final team discussion.",
        ]
        reqs = [
            f"Requirements: hands-on experience with {stack}, familiarity with Git workflows, and solid debugging fundamentals.",
            f"What we look for: proficiency in {stack}, clear written communication, and experience shipping tested code.",
            f"Qualifications: coursework or project work in {stack}, understanding of relational databases, and comfort with Linux CLI.",
            f"Ideal background: practical projects using {stack}, unit testing discipline, and curiosity about production reliability.",
        ]
        closings = [
            f"Compensation: {salary_text} plus health benefits, mentorship from staff engineers, and structured code reviews.",
            f"Stipend & benefits: {salary_text}, hardware support shipped by IT, and flexible hybrid working hours.",
            f"Pay range: {salary_text}. {company} is an equal-opportunity employer and never charges candidates any application or training fee.",
            f"Offer details: {salary_text}, dedicated mentor pairing, and full-time conversion evaluation based on project milestones.",
        ]

    layout = int(rng.integers(0, 4))
    if layout == 0:
        desc = (
            f"{rng.choice(openings)}\n\n"
            f"What You Will Do:\n- You will {task1}.\n- Partner with cross-functional teams to {task2}.\n\n"
            f"{rng.choice(reqs)}\n\n{rng.choice(interview_steps)}\n\n{rng.choice(closings)}"
        )
    elif layout == 1:
        desc = (
            f"About the Role ({title} @ {company}):\n{rng.choice(openings)} "
            f"Key tools include {stack}. During this role you will {task1} and {task2}.\n\n"
            f"Eligibility & Skills:\n{rng.choice(reqs)}\n\n"
            f"Interview Process & Compensation:\n{rng.choice(interview_steps)} {rng.choice(closings)}"
        )
    elif layout == 2:
        desc = (
            f"{rng.choice(openings)} Our team works with {stack}. Key responsibilities include helping {task1}; "
            f"you will also {task2}. {rng.choice(reqs)} {rng.choice(interview_steps)} "
            f"Apply directly via our official career portal. {rng.choice(closings)}"
        )
    else:
        desc = (
            f"Role: {title} | Team: {company} | Location: {location}\n"
            f"Responsibilities: (1) {task1.capitalize()}; (2) {task2.capitalize()}.\n"
            f"{rng.choice(reqs)}\n"
            f"{rng.choice(interview_steps)}\n"
            f"{rng.choice(closings)}"
        )

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 0,
        "archetype": "legit_corporate_tech",
        "source": "synthetic",
        "skeleton_id": f"legit_corp_L{layout}_D{dom['name']}_{idx % 25}",
    }


def _make_legit_campus(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company, domain = REAL_TECH_COMPANIES[int(rng.integers(0, len(REAL_TECH_COMPANIES)))]
    is_non_tech = rng.random() < 0.25
    dom = (
        NON_TECH_DOMAINS[int(rng.integers(0, len(NON_TECH_DOMAINS)))]
        if is_non_tech
        else TECH_DOMAINS[int(rng.integers(0, len(TECH_DOMAINS)))]
    )
    base_title = str(rng.choice([t for t in dom["titles"] if "Intern" in t or "Trainee" in t] or dom["titles"]))
    batch_year = int(rng.choice([2026, 2027]))
    title = f"{base_title} (Campus Batch {batch_year})" if rng.random() < 0.5 else f"Summer {base_title}"
    stack = str(rng.choice(dom["stacks"]))
    task = str(rng.choice(dom["tasks"]))
    location = str(rng.choice(INDIAN_CITIES + ["Hybrid - Bengaluru", "Hybrid - Hyderabad"]))
    duration = int(rng.choice([8, 10, 12, 16, 24]))
    stipend = int(rng.integers(14, 40)) * 1000
    salary_text = f"₹{stipend:,}/month"

    recruiter_email = f"campus-hiring@{domain}" if rng.random() > 0.2 else f"university-relations@{domain}"
    application_url = (
        f"https://careers.{domain}/campus/{batch_year}-{int(rng.integers(100, 999))}"
        if rng.random() > 0.25
        else f"https://www.aicte-india.org/opportunities/{domain.split('.')[0]}-{int(rng.integers(100, 999))}"
    )

    if is_non_tech:
        intros = [
            f"{company} invites final-year BBA/B.Com/BA/MBA/Economics students ({batch_year} graduating batch) for a {duration}-week {title} cohort in {location}.",
            f"Campus Internship Drive: {company} is partnering with university Training & Placement cells for a structured {duration}-week {title} program.",
            f"Our {batch_year} University Talent Program at {company} offers a mentored {duration}-week internship in {location} with structured project milestones.",
        ]
        bodies = [
            f"Interns work with functional mentors using {stack} to {task}. Weekly feedback check-ins and a mid-term presentation are included.",
            f"Selected students join an active business pod working with {stack}, where you will {task} and present a final capstone review.",
            f"You will be paired with a team lead to {task} utilizing {stack}, receiving weekly coaching and an official completion certificate.",
        ]
        evals = dom["eval_phrases"]
        perks = [
            f"Monthly stipend is {salary_text} with pre-placement offer (PPO) consideration for strong performers. No registration or training fee is charged.",
            f"Compensation: {salary_text} paid monthly via payroll, official internship letter, and completion certificate.",
            f"Stipend: {salary_text}. Mentorship from domain leads and structured campus evaluation.",
        ]
    else:
        intros = [
            f"{company} invites final and pre-final year B.Tech/M.Tech/MCA students ({batch_year} graduating batch) for a {duration}-week {title} program in {location}.",
            f"Campus Internship Drive: {company} is partnering with university Training & Placement cells for a structured {duration}-week {title} cohort.",
            f"Our {batch_year} University Talent Program at {company} offers a mentored {duration}-week internship in {location} aligned with AICTE credit guidelines.",
        ]
        bodies = [
            f"Interns work with engineering mentors using {stack} to {task}. Weekly design check-ins and a mid-term evaluation are included.",
            f"Selected students join an active product pod working on {stack}, where you will {task} and present a final capstone demo.",
            f"You will be paired with a senior engineer to {task} utilizing {stack}, with regular code reviews and completion certification.",
        ]
        evals = [
            "Selection: CGPA/project shortlisting via T&P portal, 75-minute DSA & CS fundamentals test, and 2 technical interviews.",
            "Evaluation flow: resume + GitHub screening, online coding challenge, and a live problem-solving interview.",
            "Shortlisted candidates undergo a technical screening round covering OS/DBMS/algorithms and a project deep-dive.",
        ]
        perks = [
            f"Monthly stipend is {salary_text} with pre-placement offer (PPO) consideration for top performers. No registration or training fee is charged.",
            f"Compensation: {salary_text} paid monthly via payroll, laptop provided by IT, and official internship completion certificate.",
            f"Stipend: {salary_text}. Accommodation support for relocating interns and full campus mentorship.",
        ]

    layout = int(rng.integers(0, 3))
    if layout == 0:
        desc = f"{rng.choice(intros)}\n\nProgram Scope:\n{rng.choice(bodies)}\n\nSelection Process:\n{rng.choice(evals)}\n\nStipend & Details:\n{rng.choice(perks)}"
    elif layout == 1:
        desc = f"{rng.choice(intros)} {rng.choice(bodies)} {rng.choice(evals)} {rng.choice(perks)}"
    else:
        tool_label = "Tools" if is_non_tech else "Tech Stack"
        desc = (
            f"Organization: {company} | Duration: {duration} weeks | Location: {location}\n"
            f"{rng.choice(intros)}\n- {tool_label}: {stack}\n- Deliverable: {task.capitalize()}\n"
            f"- {rng.choice(evals)}\n- {rng.choice(perks)}"
        )

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 0,
        "archetype": "legit_campus_internship",
        "source": "synthetic",
        "skeleton_id": f"legit_camp_L{layout}_D{dom['name']}_{idx % 20}",
    }


def _make_legit_startup_gform(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    """Hard negative: early-stage startup using Google Forms / Notion & modest stipend, zero fees."""
    company, domain = STARTUP_COMPANIES[int(rng.integers(0, len(STARTUP_COMPANIES)))]
    is_non_tech = rng.random() < 0.35
    dom = (
        NON_TECH_DOMAINS[int(rng.integers(0, len(NON_TECH_DOMAINS)))]
        if is_non_tech
        else TECH_DOMAINS[int(rng.integers(0, len(TECH_DOMAINS)))]
    )
    title = str(rng.choice([t for t in dom["titles"] if "Intern" in t or "Analyst" in t or "Associate" in t] or dom["titles"]))
    stack = str(rng.choice(dom["stacks"]))
    task = str(rng.choice(dom["tasks"]))
    location = str(rng.choice(["Remote (India)", "Bengaluru, India", "Hybrid - Bengaluru", "Hyderabad, India", "Pune, India", "Mumbai, India", "Remote (Global)"]))

    if "Global" in location:
        salary_text = f"${int(rng.integers(600, 1500))}/month"
    else:
        salary_text = f"INR {int(rng.integers(10, 24))},000/month"

    # Hard-negative realism: early startups sometimes use founder@domain or founder's gmail
    if rng.random() < 0.72:
        recruiter_email = f"{str(rng.choice(['founders', 'hello', 'hiring', 'team']))}@{domain}"
    else:
        fn = str(rng.choice(FIRST_NAMES))
        recruiter_email = f"{fn}.{domain.split('.')[0]}@gmail.com"

    # Google Form / Notion / Tally application URL
    url_roll = rng.random()
    if url_roll < 0.45:
        token = hashlib.md5(f"{company}-{idx}".encode()).hexdigest()[:10]
        application_url = f"https://forms.gle/{token}"
        portal_name = "Google Form"
    elif url_roll < 0.78:
        token = hashlib.md5(f"form-{company}-{idx}".encode()).hexdigest()[:24]
        application_url = f"https://docs.google.com/forms/d/e/1FAIpQL{token}/viewform"
        portal_name = "Google Form"
    elif url_roll < 0.90:
        slug_c = domain.split(".")[0]
        token = hashlib.md5(f"notion-{company}-{idx}".encode()).hexdigest()[:8]
        application_url = f"https://{slug_c}.notion.site/Careers-{dom['name']}-{token}"
        portal_name = "Notion page"
    else:
        token = hashlib.md5(f"tally-{company}-{idx}".encode()).hexdigest()[:6]
        application_url = f"https://tally.so/r/{token}"
        portal_name = "Tally form"

    if is_non_tech:
        intros = [
            f"We are {company}, an early-stage seed startup (team of {int(rng.integers(4, 18))}) hiring a {title} in {location}.",
            f"{company} is a fast-moving young startup building customer-first workflows. We're opening 2 internship seats ({title}, {location}).",
            f"Looking for a detail-oriented {title} to join {company} ({location}). We are seed-funded and ship weekly with a tight team.",
        ]
        work = [
            f"You will work directly with the founders using {stack} to {task}. Expect real ownership from week one.",
            f"Day-to-day work uses {stack}: helping us {task}, organizing operational docs, and running weekly reviews.",
            f"We need someone comfortable with {stack} who can jump in to {task} alongside our core team.",
        ]
        apply_lines = [
            f"Since we don't have a formal ATS yet, we collect applications via a short {portal_name} ({application_url}) asking for {dom['sample_ask']}.",
            f"Please fill out our brief {portal_name} ({application_url})—no long cover letter needed, just {dom['sample_ask']}.",
            f"Apply through our quick {portal_name} ({application_url}); shortlisted applicants complete a 30-minute founder chat and a short paid trial exercise.",
        ]
        stipend_lines = [
            f"Stipend: {salary_text} for 3 months, zero fees of any kind, and flexible async hours.",
            f"Compensation: {salary_text} (paid on the 1st of every month). Strictly paid role with potential full-time conversion.",
            f"We offer {salary_text}, direct founder mentorship, and clear interview feedback within 5 days.",
        ]
    else:
        intros = [
            f"We are {company}, an early-stage seed startup (team of {int(rng.integers(4, 18))}) hiring a {title} in {location}.",
            f"{company} is a young engineering-led startup building developer & AI tooling. We're opening 2 internship seats ({title}, {location}).",
            f"Looking for a hands-on {title} to join {company} ({location}). We're pre-Series A and ship directly to paying beta users.",
        ]
        work = [
            f"You will work directly with the founding engineers using {stack} to {task}. Expect real PRs merged in week one.",
            f"Day-to-day work involves {stack}: helping us {task}, reviewing GitHub issues, and testing releases.",
            f"We need someone comfortable with {stack} who can jump in to {task} alongside our CTO.",
        ]
        apply_lines = [
            f"Since we don't have an HR department yet, we collect applications via a short {portal_name} ({application_url}) asking for your GitHub/portfolio link.",
            f"Please fill out our brief {portal_name} ({application_url})—no cover letter needed, just links to code you've written.",
            f"Apply through our quick {portal_name} ({application_url}); shortlisted folks do a 30-minute technical chat and a small paid trial task.",
        ]
        stipend_lines = [
            f"Stipend: {salary_text} for 3 months, zero fees of any kind, and flexible async hours.",
            f"Stipend: {salary_text} (paid on the 1st of every month). Strictly paid internship with potential full-time offer.",
            f"We offer {salary_text} stipend, direct founder mentorship, and fast feedback within 5 days.",
        ]

    layout = int(rng.integers(0, 3))
    if layout == 0:
        desc = f"{rng.choice(intros)}\n\nWhat you'll do:\n{rng.choice(work)}\n\nHow to apply:\n{rng.choice(apply_lines)}\n\n{rng.choice(stipend_lines)}"
    elif layout == 1:
        desc = f"{rng.choice(intros)} {rng.choice(work)} {rng.choice(apply_lines)} {rng.choice(stipend_lines)}"
    else:
        tool_label = "Tools" if is_non_tech else "Stack"
        desc = (
            f"{company} — {title} ({location})\n"
            f"{tool_label}: {stack}\n"
            f"Work: {rng.choice(work)}\n"
            f"Process: {rng.choice(apply_lines)}\n"
            f"Compensation: {rng.choice(stipend_lines)}"
        )

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 0,
        "archetype": "legit_early_startup_gform",
        "source": "synthetic",
        "skeleton_id": f"legit_gform_L{layout}_D{dom['name']}_{idx % 20}",
    }


def _make_legit_informal_founder(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    """Hard negative: short, casual founder-written post with zero fees and concrete work."""
    company, domain = STARTUP_COMPANIES[int(rng.integers(0, len(STARTUP_COMPANIES)))]
    is_non_tech = rng.random() < 0.35
    dom = (
        NON_TECH_DOMAINS[int(rng.integers(0, len(NON_TECH_DOMAINS)))]
        if is_non_tech
        else TECH_DOMAINS[int(rng.integers(0, len(TECH_DOMAINS)))]
    )
    title = str(rng.choice(dom["titles"]))
    stack = str(rng.choice(dom["stacks"]))
    task = str(rng.choice(dom["tasks"]))
    location = str(rng.choice(["Remote (India)", "Bengaluru, India", "Hybrid - Bengaluru", "Mumbai, India", "Remote (Global)"]))

    stipend_val = int(rng.integers(12, 28))
    salary_text = f"₹{stipend_val}k/month" if "Global" not in location else f"${int(rng.integers(800, 1700))}/mo"
    if rng.random() < 0.25:
        salary_text = ""  # Founders sometimes omit structured salary_text and mention it casually in body

    fn = str(rng.choice(FIRST_NAMES))
    recruiter_email = f"{fn}@{domain}" if rng.random() < 0.78 else f"{fn}.builds@gmail.com"

    url_roll = rng.random()
    slug_c = domain.split(".")[0]
    if url_roll < 0.50:
        application_url = f"https://{domain}/careers"
    elif url_roll < 0.75:
        application_url = f"https://{slug_c}.notion.site/hiring-{int(rng.integers(10, 99))}"
    elif is_non_tech:
        application_url = f"https://forms.gle/{hashlib.md5(f'fndr-{company}-{idx}'.encode()).hexdigest()[:10]}"
    else:
        application_url = f"https://github.com/{slug_c}"

    if is_non_tech:
        hooks = [
            f"Hey folks — I'm co-founder at {company}. We're a tiny {int(rng.integers(3, 9))}-person team looking for a {title} ({location}).",
            f"Hiring a {title} for {company} ({location}). Skipping the corporate fluff — here is what we actually need help with:",
            f"Quick note: {company} needs a sharp {title} starting next month in {location}.",
            f"Looking for an organized generalist to join {company} as a {title} ({location}).",
        ]
        middles = [
            f"Day-to-day tools are {stack}. Your main focus will be to {task}.",
            f"You'll spend most of your time in {stack}, helping us {task} alongside the founders.",
            f"Real startup ownership only: {task} using {stack}.",
        ]
        endings = [
            f"Stipend is ₹{stipend_val},000/month. Send {dom['sample_ask']} to {recruiter_email} and we'll set up a 25-min call.",
            f"Paid role ({salary_text or f'₹{stipend_val}k/month'}). Apply via {application_url} — shortlisted folks do a brief case chat.",
            f"Comp is {salary_text or f'₹{stipend_val},000/mo'}. Drop your CV or {dom['sample_ask']} at {recruiter_email}; quick 2-step interview, zero fees.",
        ]
    else:
        hooks = [
            f"Hey folks — I'm co-founder at {company}. We're a tiny {int(rng.integers(3, 9))}-person team looking for a {title} ({location}).",
            f"Hiring a {title} for {company} ({location}). Skipping the corporate fluff — here is what we actually need help with:",
            f"Quick note: {company} needs a curious {title} starting next month in {location}.",
            f"Looking for a builder to join {company} as a {title} ({location}).",
        ]
        middles = [
            f"Our stack is {stack}. Your main focus will be to {task}.",
            f"You'll spend most of your time in {stack}, helping us {task} and shipping weekly.",
            f"Real product work only: {task} using {stack}. No grunt work.",
        ]
        endings = [
            f"Stipend is ₹{stipend_val},000/month. Send your GitHub and a 2-sentence note on something you built to {recruiter_email}.",
            f"Paid role ({salary_text or f'₹{stipend_val}k/month'}). Shoot over a couple PR links or side projects — we'll hop on a 25-min technical call.",
            f"Comp is {salary_text or f'₹{stipend_val},000/mo'}. Drop your resume or GitHub link; if your code looks solid we'll pair on a bug together.",
        ]

    layout = int(rng.integers(0, 2))
    tool_label = "Tools" if is_non_tech else "Stack"
    if layout == 0:
        desc = f"{rng.choice(hooks)} {rng.choice(middles)} {rng.choice(endings)}"
    else:
        desc = f"{rng.choice(hooks)}\n- {tool_label}: {stack}\n- Focus: {task}\n{rng.choice(endings)}"

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 0,
        "archetype": "legit_informal_founder",
        "source": "synthetic",
        "skeleton_id": f"legit_founder_L{layout}_D{dom['name']}_{idx % 20}",
    }


def _make_legit_academic_unpaid(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    """Hard negative: unpaid or low-paid academic/lab research internship (.edu/.ac.in)."""
    lab_name, ac_domain = ACADEMIC_LABS[int(rng.integers(0, len(ACADEMIC_LABS)))]
    topics = [
        ("ML Systems Research Intern", "PyTorch, CUDA, Triton, and Python", "benchmark sparse matrix kernels and reproduce ablation tables from recent systems papers"),
        ("NLP Research Intern", "Python, HuggingFace datasets (local evaluation), scikit-learn, and LaTeX", "build multi-domain evaluation benchmarks and measure model calibration drift"),
        ("Security & Formal Verification Intern", "Rust, Z3 SMT solver, C++, and Linux", "write property-based fuzzing harnesses and verify memory safety invariants"),
        ("Computational Biology Intern", "Python, NumPy, SciPy, and BioPython", "run statistical pipeline validations on open genomic benchmark datasets"),
        ("Robotics & Control Research Intern", "ROS2, C++, Python, and MuJoCo", "implement trajectory tracking controllers and log simulation telemetry"),
    ]
    title, stack, task = topics[int(rng.integers(0, len(topics)))]
    location = "On-site / Hybrid (Campus Lab)" if rng.random() < 0.6 else "Remote (Academic Collaboration)"

    is_unpaid = rng.random() < 0.6
    if is_unpaid:
        salary_text = "Unpaid (Academic Credit / LOR)"
        comp_phrase = "This is an unpaid academic research internship eligible for university course credit, co-authorship on workshop/conference papers, and a faculty recommendation letter."
    else:
        amt = int(rng.integers(5, 12)) * 1000
        salary_text = f"INR {amt:,}/month (Institute Fellowship)"
        comp_phrase = f"A modest institute research fellowship of {salary_text} is provided via the sponsored project grant, with zero fees required from applicants."

    pi_name = str(rng.choice(FIRST_NAMES))
    recruiter_email = f"{pi_name}.lab@{ac_domain}"
    application_url = f"https://www.{ac_domain}/research/internships/apply-{int(rng.integers(100, 999))}"

    intros = [
        f"Applications are invited for a {title} position at {lab_name} ({location}).",
        f"{lab_name} is seeking motivated undergraduate/master's students for a 10–16 week {title} cohort.",
        f"Faculty Research Group at {lab_name} has openings for a {title} working under professor mentorship.",
    ]
    bodies = [
        f"You will collaborate with PhD scholars using {stack} to {task}. Weekly lab reading seminars are part of the program.",
        f"Research tasks involve {stack}: specifically, you will {task} and prepare reproducible experiment logs.",
    ]
    evals = [
        "Selection is based on academic transcript, GitHub/open-source or paper reading summary, and a 30-minute technical discussion with the PI.",
        "To apply, submit your CV and brief statement of research interest via the institute portal; shortlisted candidates interview with lab mentors.",
    ]

    layout = int(rng.integers(0, 2))
    if layout == 0:
        desc = f"{rng.choice(intros)}\n\nResearch Scope:\n{rng.choice(bodies)}\n\nCompensation & Credit:\n{comp_phrase}\n\n{rng.choice(evals)}"
    else:
        desc = f"{rng.choice(intros)} {rng.choice(bodies)} {comp_phrase} {rng.choice(evals)}"

    return {
        "title": title,
        "company": lab_name,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 0,
        "archetype": "legit_academic_unpaid",
        "source": "synthetic",
        "skeleton_id": f"legit_acad_L{layout}_{idx % 20}",
    }


def _make_scam_upfront_fee(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company = str(rng.choice(SCAM_SHELL_COMPANIES))
    title = str(rng.choice(SCAM_ROLE_TITLES))
    location = str(rng.choice(INDIAN_CITIES + ["Remote (India)", "Work From Home"]))
    fee_inr = int(rng.choice([499, 750, 999, 1299, 1499, 1999, 2499, 3000, 3500]))
    fee_usd = int(rng.choice([29, 39, 49, 65, 99]))
    use_usd = rng.random() < 0.2
    fee_str = f"${fee_usd}" if use_usd else str(rng.choice([f"Rs. {fee_inr}", f"₹{fee_inr}", f"INR {fee_inr}/-"]))

    stipend = int(rng.choice([25000, 32000, 38000, 45000]))
    salary_text = f"${int(rng.integers(1500, 3000))}/month" if use_usd else f"₹{stipend:,}/month"

    email_dom = str(rng.choice(FREE_EMAIL_DOMAINS))
    tag = company.split()[0].lower()
    recruiter_email = f"{_pick_email_prefix(rng, tag)}@{email_dom}" if rng.random() < 0.8 else ""
    tld = str(rng.choice(SUSPICIOUS_TLDS))
    application_url = (
        f"https://{tag}-onboarding.{tld}/register"
        if rng.random() < 0.65
        else f"https://forms.gle/{hashlib.md5(f'fee-{idx}'.encode()).hexdigest()[:10]}"
    )

    fee_reasons = [
        f"a refundable registration and training portal fee of {fee_str}",
        f"a one-time security deposit of {fee_str} for laptop dispatch and ID card issuance",
        f"an onboarding and certificate verification charge of {fee_str} via UPI/bank transfer",
        f"a mandatory LMS training & background verification fee of {fee_str}",
        f"a refundable seat-confirmation fee of {fee_str} (refunded with first stipend)",
    ]
    hooks = [
        f"{company} is recruiting freshers and students for {title} ({location}) with confirmed placement.",
        f"Congratulations! {company} has opened immediate slots for {title} in {location}.",
        f"Join {company} as a {title} ({location}). Work from home with flexible shifts and guaranteed stipend of {salary_text}.",
    ]
    processes = [
        "No prior coding or technical interview is required; selection is based on basic profile screening.",
        "Direct offer letter will be released within 24 hours after document and fee confirmation.",
        "Candidates receive pre-training study material and guaranteed project certification upon completion.",
    ]
    ctas = [
        f"To activate your employee ID and lock your slot, candidates must pay {rng.choice(fee_reasons)} before final onboarding.",
        f"Please note: {rng.choice(fee_reasons).capitalize()} is required to generate your offer letter and portal credentials.",
        f"Applicants are instructed to submit {rng.choice(fee_reasons)} along with Aadhaar/PAN copy to {recruiter_email or 'our HR desk'}.",
    ]

    layout = int(rng.integers(0, 3))
    if layout == 0:
        desc = f"{rng.choice(hooks)}\n\nCompensation: {salary_text}\nProcess: {rng.choice(processes)}\n\nImportant Onboarding Requirement:\n{rng.choice(ctas)}"
    elif layout == 1:
        desc = f"{rng.choice(hooks)} {rng.choice(processes)} {rng.choice(ctas)} Apply at {application_url}."
    else:
        desc = f"Role: {title} | Company: {company}\nPay: {salary_text}\n{rng.choice(ctas)}\n{rng.choice(processes)}"

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 1,
        "archetype": "scam_upfront_fee",
        "source": "synthetic",
        "skeleton_id": f"scam_fee_L{layout}_{idx % 20}",
    }


def _make_scam_telegram_whatsapp(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company = str(rng.choice(SCAM_SHELL_COMPANIES))
    title = str(rng.choice(SCAM_ROLE_TITLES))
    location = str(rng.choice(["Remote (India)", "Work From Home", "Pan India Remote", "Remote / Flexible"]))
    daily_pay = int(rng.choice([1500, 2200, 2800, 3500, 4500]))
    salary_text = f"₹{daily_pay:,} - ₹{daily_pay + 1500:,}/day" if rng.random() < 0.55 else f"₹{int(rng.integers(30, 65))},000/month"

    handle = f"{company.split()[0].lower()}_hr_{int(rng.integers(100, 999))}"
    phone = f"+91-9{int(rng.integers(100000000, 999999999))}"
    use_tg = rng.random() < 0.5
    channel_url = f"https://t.me/{handle}" if use_tg else f"https://wa.me/919{int(rng.integers(100000000, 999999999))}"
    recruiter_email = "" if rng.random() < 0.65 else f"{handle}@{str(rng.choice(FREE_EMAIL_DOMAINS))}"

    intros = [
        f"Urgent Hiring! {company} is hiring {title} ({location}). Earn {salary_text} working 2-3 hours daily from your smartphone.",
        f"Part-time / Internship Alert at {company}: {title}. No resume upload or long interview process required.",
        f"{company} has immediate remote openings for {title}. Daily payouts directly to UPI or bank account.",
    ]
    funnels = [
        f"Applications are NOT accepted via email. Message our HR manager directly on Telegram ({channel_url}) with your name and age.",
        f"To start today, ping our recruitment desk on WhatsApp ({phone} or {channel_url}) for instant task allocation.",
        f"Do not apply on external portals—join our official Telegram/WhatsApp HR channel ({channel_url}) and DM '@{handle}' for verification.",
        f"Contact HR exclusively on WhatsApp at {phone} to receive your joining link and daily work schedule.",
    ]
    details = [
        "No experience needed; training is provided inside the chat group within 10 minutes.",
        "Open to college students, freshers, and homemakers. Instant onboarding via chat.",
        "Simple mobile-based assignments with guaranteed daily settlement and flexible timing.",
    ]

    layout = int(rng.integers(0, 2))
    desc = (
        f"{rng.choice(intros)}\n\n{rng.choice(details)}\n\nHow to Apply:\n{rng.choice(funnels)}"
        if layout == 0
        else f"{rng.choice(intros)} {rng.choice(funnels)} {rng.choice(details)}"
    )

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": channel_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 1,
        "archetype": "scam_telegram_whatsapp",
        "source": "synthetic",
        "skeleton_id": f"scam_tgwa_L{layout}_{idx % 20}",
    }


def _make_scam_brand_impersonation(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    """Subtle brand impersonation: famous brand paired with free email or typosquatted domain.
    Mostly avoids explicit fee words so identity + subtle behavioral features carry signal.
    """
    brand, slug = IMPERSONATED_BRANDS[int(rng.integers(0, len(IMPERSONATED_BRANDS)))]
    dom = TECH_DOMAINS[int(rng.integers(0, len(TECH_DOMAINS)))]
    title = str(rng.choice(dom["titles"] + ["Graduate Engineer Trainee", "Associate Software Analyst", "Remote Operations Trainee"]))
    location = str(rng.choice(INDIAN_CITIES + ["Remote (India)"]))

    # Unrealistic or inflated fresher package / high stipend
    is_inflated = rng.random() < 0.7
    salary_text = (
        str(rng.choice(["₹75,000/month", "₹14 - ₹22 LPA (Freshers)", "₹85,000/month + Bonus", "₹16.5 LPA CTC"]))
        if is_inflated
        else f"INR {int(rng.integers(45, 70))},000/month"
    )

    # Mismatch: either free email or typosquatted domain
    if rng.random() < 0.65:
        free_dom = str(rng.choice(FREE_EMAIL_DOMAINS))
        recruiter_email = f"{slug}.{str(rng.choice(['careers', 'hrdesk', 'hiring2026', 'onboarding']))}@{free_dom}"
    else:
        tld = str(rng.choice(SUSPICIOUS_TLDS))
        recruiter_email = f"hr@{slug}-careers-portal.{tld}"

    tld_url = str(rng.choice(SUSPICIOUS_TLDS))
    if rng.random() < 0.65:
        application_url = f"https://{slug}-{str(rng.choice(['hiring', 'jobsdesk', 'recruit', 'onboarding']))}.{tld_url}/apply"
    else:
        application_url = f"https://forms.gle/{hashlib.md5(f'brand-{slug}-{idx}'.encode()).hexdigest()[:10]}"

    intros = [
        f"{brand} is conducting an exclusive off-campus direct recruitment drive for {title} in {location}.",
        f"Official Hiring Notice — {brand} invites applications for {title} ({location}) for immediate 2026 onboarding.",
        f"{brand} Talent Acquisition is fast-tracking candidates for {title} roles across {location}.",
    ]
    middles = [
        "Selected candidates receive a direct provisional offer letter following a brief 10-minute telephonic HR screening—no coding test required.",
        "This special batch skips standard multi-round technical interviews; send your resume, Aadhaar, and PAN details directly to our hiring desk email.",
        "Candidates are shortlisted immediately based on profile review and issued digital onboarding forms via our external recruitment portal.",
    ]
    closings = [
        f"Package: {salary_text}. Reply to {recruiter_email} with your contact number and document scan to receive your provisional offer letter.",
        f"Compensation offered is {salary_text}. Complete verification at {application_url} today as slots are processed first-come first-served.",
        f"Offered CTC/Stipend: {salary_text}. Contact {recruiter_email} immediately for telephonic round confirmation and onboarding paperwork.",
    ]
    # ~25% also add subtle verification charge; ~75% have NO fee keyword at all (critical for realism!)
    if rng.random() < 0.25:
        closings = [
            f"Package: {salary_text}. A nominal document verification processing charge applies once provisional offer is issued; email {recruiter_email}.",
        ]

    layout = int(rng.integers(0, 2))
    desc = (
        f"{rng.choice(intros)}\n\n{rng.choice(middles)}\n\n{rng.choice(closings)}"
        if layout == 0
        else f"{rng.choice(intros)} {rng.choice(middles)} {rng.choice(closings)}"
    )

    return {
        "title": title,
        "company": brand,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 1,
        "archetype": "scam_brand_impersonation",
        "source": "synthetic",
        "skeleton_id": f"scam_brand_L{layout}_{slug}_{idx % 10}",
    }


def _make_scam_unrealistic_salary(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company = str(rng.choice(SCAM_SHELL_COMPANIES))
    title = str(rng.choice(SCAM_ROLE_TITLES + ["Remote AI Data Rater", "Part-Time Typing & Form Intern"]))
    location = str(rng.choice(["Work From Home", "Remote (India)", "Remote (Global)"]))
    pay_opts = [
        "₹95,000 - ₹1,40,000/month",
        "₹1,20,000/month guaranteed",
        "$95 - $140/hour",
        "₹22 LPA for Freshers",
        "₹80,000/month part-time",
    ]
    salary_text = str(rng.choice(pay_opts))

    tag = company.split()[0].lower()
    recruiter_email = f"{_pick_email_prefix(rng, tag)}@{str(rng.choice(FREE_EMAIL_DOMAINS))}" if rng.random() < 0.75 else ""
    application_url = f"https://{tag}-fastpay.{str(rng.choice(SUSPICIOUS_TLDS))}/join"

    intros = [
        f"Earn {salary_text} as a {title} with {company}! No coding, no technical degree, and no prior work experience required.",
        f"High-paying remote opportunity at {company}: {title} paying {salary_text} for just 20–30 minutes of daily work from home.",
        f"Guaranteed monthly income of {salary_text} as a {title}. Anyone with a smartphone or basic laptop can start earning from day one.",
    ]
    bodies = [
        "There is zero technical interview and no coding test. Tasks involve basic copy-paste, simple form validation, and uploading status sheets.",
        "No prior skills needed—complete 15 minutes of simple online tasks daily with 100% guaranteed weekly payout directly to your account.",
        "Students from any stream can qualify without resumes or coding interviews; income scales automatically every week.",
    ]
    ctas = [
        f"Register now at {application_url} or email {recruiter_email or 'our hiring desk'} to unlock your high-paying remote seat.",
        f"Submit your phone number and bank preference at {application_url} for same-day activation.",
    ]

    layout = int(rng.integers(0, 2))
    desc = f"{rng.choice(intros)}\n\n{rng.choice(bodies)}\n\n{rng.choice(ctas)}" if layout == 0 else f"{rng.choice(intros)} {rng.choice(bodies)} {rng.choice(ctas)}"

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 1,
        "archetype": "scam_unrealistic_salary",
        "source": "synthetic",
        "skeleton_id": f"scam_sal_L{layout}_{idx % 20}",
    }


def _make_scam_urgent_deadline(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company = str(rng.choice(SCAM_SHELL_COMPANIES))
    title = str(rng.choice(SCAM_ROLE_TITLES))
    location = str(rng.choice(INDIAN_CITIES + ["Remote (India)"]))
    salary_text = f"₹{int(rng.integers(28, 60))},000/month"
    tag = company.split()[0].lower()
    recruiter_email = f"{_pick_email_prefix(rng, tag)}@{str(rng.choice(FREE_EMAIL_DOMAINS))}"
    application_url = (
        f"https://{tag}-urgent.{str(rng.choice(SUSPICIOUS_TLDS))}/confirm"
        if rng.random() < 0.7
        else f"https://forms.gle/{hashlib.md5(f'urg-{idx}'.encode()).hexdigest()[:10]}"
    )

    deadlines = [
        "FINAL CALL: Only 5 slots remaining! Offer closes in 2 hours at 7:00 PM tonight.",
        "URGENT IMMEDIATE JOINING: Applications expire today at midnight—act within 60 minutes to avoid disqualification.",
        "LIMITED 3 SEATS LEFT: Confirm your seat immediately today or your batch allocation will be cancelled permanently.",
        "LAST CHANCE TONIGHT: Must complete registration within 3 hours to receive direct offer letter.",
    ]
    bodies = [
        f"{company} has shortlisted profiles for {title} ({location}) at {salary_text}. No technical test is needed if you confirm immediately.",
        f"Fast-track joining for {title} at {company}. Stipend {salary_text}. Reply right away to lock your onboarding slot before the portal closes.",
    ]
    pressure = [
        f"Do not delay—click {application_url} and submit your confirmation fee / verification form right now, or message {recruiter_email} immediately.",
        f"Seats are filling every minute; verify your identity and lock your slot at {application_url} within 2 hours.",
        f"Email {recruiter_email} with 'URGENT JOIN' in the subject line and your phone number right now to secure one of the final 4 seats.",
    ]

    layout = int(rng.integers(0, 2))
    desc = f"{rng.choice(deadlines)}\n\n{rng.choice(bodies)}\n\n{rng.choice(pressure)}" if layout == 0 else f"{rng.choice(deadlines)} {rng.choice(bodies)} {rng.choice(pressure)}"

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 1,
        "archetype": "scam_urgent_deadline",
        "source": "synthetic",
        "skeleton_id": f"scam_urg_L{layout}_{idx % 20}",
    }


def _make_scam_crypto_task(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company = str(rng.choice(["BitPulse Tasks", "NovaCrypto Media", "MerchantBoost Global", "ChainTask Lab", "RankUp Digital", "CoinFlow Outreach"]))
    title = str(rng.choice(["Crypto Task & App Review Intern", "Merchant Rating & USDT Task Associate", "Social Engagement & Crypto Bonus Intern", "Prepaid Digital Task Trainee"]))
    location = "Remote (Global)" if rng.random() < 0.5 else "Remote (India)"
    usdt = int(rng.choice([45, 75, 120, 180, 250]))
    salary_text = f"{usdt} - {usdt + 80} USDT/day" if rng.random() < 0.6 else f"₹{int(rng.integers(2500, 7500))}/day in USDT/UPI"

    handle = f"task_{company.split()[0].lower()}_{int(rng.integers(10, 999))}"
    application_url = f"https://t.me/{handle}" if rng.random() < 0.5 else f"https://{company.split()[0].lower()}-tasks.{str(rng.choice(SUSPICIOUS_TLDS))}/vip"
    recruiter_email = "" if rng.random() < 0.6 else f"{handle}@{str(rng.choice(FREE_EMAIL_DOMAINS))}"

    intros = [
        f"Earn {salary_text} completing daily merchant rating, hotel booking review, and social like-and-subscribe tasks with {company}.",
        f"{company} is recruiting remote interns for crypto-rewarded digital tasks (payouts in USDT TRC20 / Binance Pay).",
        f"Part-time digital task internship at {company}: rate partner apps, submit screenshots, and earn instant daily commissions ({salary_text}).",
    ]
    mechanics = [
        "Complete 20 simple task sets daily. Newcomers receive a trial bonus, and prepaid task tiers unlock higher commission rebates up to 30%.",
        "After 3 free starter tasks, interns recharge a small prepaid merchant deposit (USDT/UPI) which is returned with 20% commission per cycle.",
        "No coding or resume required—just follow daily Telegram task instructions, deposit the tier activation amount, and withdraw earnings to your crypto wallet.",
    ]
    ctas = [
        f"Start your first task batch now via {application_url} and claim your welcome USDT bonus.",
        f"DM @{handle} on Telegram or register at {application_url} to receive today's task code.",
    ]

    layout = int(rng.integers(0, 2))
    desc = f"{rng.choice(intros)}\n{rng.choice(mechanics)}\n{rng.choice(ctas)}" if layout == 0 else f"{rng.choice(intros)} {rng.choice(mechanics)} {rng.choice(ctas)}"

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 1,
        "archetype": "scam_crypto_task",
        "source": "synthetic",
        "skeleton_id": f"scam_crypto_L{layout}_{idx % 20}",
    }


def _make_scam_vague_boilerplate(rng: np.random.Generator, idx: int) -> dict[str, Any]:
    company = str(rng.choice(["Confidential MNC Client", "Global Fortune Partner", "Apex Management Group", "Dynamic Synergy Corp", ""]))
    title = str(rng.choice(["Management & Operations Trainee", "Executive Back-Office Intern", "Corporate Associate (Pan-India)", "Remote Business Coordinator"]))
    location = str(rng.choice(["Pan India / Remote", "Work From Home", "Multiple Metro Cities", "Remote"]))
    salary_text = str(rng.choice(["Best in Industry + Incentives", "Attractive Stipend + Perks", "Performance Based CTC", ""]))

    recruiter_email = "" if rng.random() < 0.6 else f"hr.global.desk{int(rng.integers(10, 999))}@{str(rng.choice(FREE_EMAIL_DOMAINS))}"
    application_url = "" if rng.random() < 0.5 else f"https://apply-portal-{int(rng.integers(10, 99))}.{str(rng.choice(SUSPICIOUS_TLDS))}/form"

    buzz = [
        "We are a premier multinational client seeking dynamic, self-motivated individuals to drive cross-functional synergy across global operations.",
        "Join a fast-paced Fortune-grade enterprise delivering end-to-end corporate solutions, client coordination, and strategic growth initiatives.",
        "Exciting career acceleration opportunity for ambitious graduates to assist senior management with high-impact administrative workflows.",
    ]
    filler = [
        "Responsibilities include coordinating stakeholder deliverables, maintaining operational excellence, supporting dynamic initiatives, and driving KPIs across verticals.",
        "Key duties: executing strategic objectives, managing seamless communication pipelines, assisting global teams, and ensuring 100% client satisfaction.",
        "Ideal candidate possesses strong communication skills, proactive mindset, willingness to learn, and readiness for immediate onboarding.",
    ]
    vague_end = [
        "Attractive compensation and rapid promotion path await selected candidates. Reply with your contact details for direct HR callback.",
        "Immediate joining available across departments. Submit basic profile information; shortlisted candidates receive direct onboarding confirmation.",
    ]

    layout = int(rng.integers(0, 2))
    desc = f"{rng.choice(buzz)}\n\n{rng.choice(filler)}\n\n{rng.choice(vague_end)}" if layout == 0 else f"{rng.choice(buzz)} {rng.choice(filler)} {rng.choice(vague_end)}"

    return {
        "title": title,
        "company": company,
        "recruiter_email": recruiter_email,
        "application_url": application_url,
        "salary_text": salary_text,
        "location": location,
        "description": desc,
        "label": 1,
        "archetype": "scam_vague_boilerplate",
        "source": "synthetic",
        "skeleton_id": f"scam_vague_L{layout}_{idx % 20}",
    }


ARCHETYPE_BUILDERS = {
    "legit_corporate_tech": _make_legit_corporate,
    "legit_campus_internship": _make_legit_campus,
    "legit_early_startup_gform": _make_legit_startup_gform,
    "legit_informal_founder": _make_legit_informal_founder,
    "legit_academic_unpaid": _make_legit_academic_unpaid,
    "scam_upfront_fee": _make_scam_upfront_fee,
    "scam_telegram_whatsapp": _make_scam_telegram_whatsapp,
    "scam_brand_impersonation": _make_scam_brand_impersonation,
    "scam_unrealistic_salary": _make_scam_unrealistic_salary,
    "scam_urgent_deadline": _make_scam_urgent_deadline,
    "scam_crypto_task": _make_scam_crypto_task,
    "scam_vague_boilerplate": _make_scam_vague_boilerplate,
}


def generate_synthetic_corpus(n_total: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    archetypes = list(ARCHETYPE_WEIGHTS.keys())
    weights = np.array([ARCHETYPE_WEIGHTS[a][1] for a in archetypes], dtype=float)
    weights /= weights.sum()
    counts = rng.multinomial(n_total, weights)

    idx_counter = 0
    for archetype, count in zip(archetypes, counts):
        builder = ARCHETYPE_BUILDERS[archetype]
        for _ in range(int(count)):
            row = builder(rng, idx_counter)
            row["id"] = f"syn_{idx_counter:05d}"
            row["text_hash"] = compute_text_hash(row["title"], row["company"], row["description"])
            records.append(row)
            idx_counter += 1

    rng.shuffle(records)
    return records


# ---------------------------------------------------------------------------
# Optional EMSCAD CSV Ingestion
# ---------------------------------------------------------------------------

EMSCAD_URL_PLACEHOLDER_RE = re.compile(r"#URL_[A-Za-z0-9]+#")
EMSCAD_EMAIL_PLACEHOLDER_RE = re.compile(r"#EMAIL_[A-Za-z0-9]+#")
EMSCAD_PHONE_PLACEHOLDER_RE = re.compile(r"#PHONE_[A-Za-z0-9]+#")


def _clean_emscad_text(raw: str) -> str:
    if not raw:
        return ""
    text = str(raw)
    if "&" in text:
        text = html.unescape(text)
    if "\xa0" in text:
        text = text.replace("\xa0", " ")
    if "#" in text:
        text = EMSCAD_URL_PLACEHOLDER_RE.sub("[link]", text)
        text = EMSCAD_EMAIL_PLACEHOLDER_RE.sub("[email]", text)
        text = EMSCAD_PHONE_PLACEHOLDER_RE.sub("[phone]", text)
    return " ".join(text.split())


def load_raw_emscad_csv(raw_csv_path: Path, seed: int = 42) -> list[dict[str, Any]]:
    if not raw_csv_path.exists():
        print(f"[data_pipeline] Raw CSV not found at {raw_csv_path}; proceeding with synthetic corpus.")
        return []

    print(f"[data_pipeline] Ingesting raw EMSCAD CSV from {raw_csv_path}...")
    try:
        df = pd.read_csv(raw_csv_path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(raw_csv_path, encoding="latin-1", low_memory=False)

    df = df.fillna("")
    raw_records: list[dict[str, Any]] = []
    for i, row in enumerate(df.to_dict("records")):
        title = _clean_emscad_text(str(row.get("title", "")))
        company = _clean_emscad_text(str(row.get("company", "")))
        cp = _clean_emscad_text(str(row.get("company_profile", "")))
        if not company and cp:
            company = cp[:60].split(".")[0].strip()
        salary_text = _clean_emscad_text(str(row.get("salary_range", row.get("salary_text", ""))))
        location = _clean_emscad_text(str(row.get("location", "")))

        parts = [
            cp,
            _clean_emscad_text(str(row.get("description", ""))),
            _clean_emscad_text(str(row.get("requirements", ""))),
            _clean_emscad_text(str(row.get("benefits", ""))),
        ]
        description = "\n\n".join([p for p in parts if p])
        if not title and not description:
            continue

        raw_label = row.get("fraudulent", row.get("label", 0))
        try:
            label = 1 if int(float(raw_label)) == 1 else 0
        except (TypeError, ValueError):
            label = 0

        email_match = EMAIL_RE.search(description)
        url_match = URL_RE.search(description)
        recruiter_email = _clean_emscad_text(str(row.get("recruiter_email", ""))) or (
            email_match.group(0) if email_match else ""
        )
        application_url = _clean_emscad_text(str(row.get("application_url", ""))) or (
            url_match.group(0) if url_match else ""
        )

        archetype = "emscad_fraud" if label == 1 else "emscad_legit"
        stratum = f"{int(bool(cp))}_{int(bool(salary_text))}_{str(row.get('employment_type', '')).strip() or 'none'}"
        raw_records.append(
            {
                "id": f"emscad_{i:06d}",
                "title": title,
                "company": company,
                "recruiter_email": recruiter_email,
                "application_url": application_url,
                "salary_text": salary_text,
                "location": location,
                "description": description,
                "label": label,
                "archetype": archetype,
                "source": "emscad_raw",
                "text_hash": compute_text_hash(title, company, description),
                "skeleton_id": f"emscad_{i:06d}",
                "_stratum": stratum,
            }
        )

    # Deduplicate exact records inside EMSCAD first
    dedup_raw = deduplicate_exact(raw_records)
    fraud_rows = [r for r in dedup_raw if r["label"] == 1]
    legit_rows = [r for r in dedup_raw if r["label"] == 0]

    # Retain 100% of real fraud rows and stratified-sample real legit rows (~2.15x fraud)
    # so EMSCAD shares the ~32% class prior and prevents source-to-label confounding.
    max_legit = max(len(fraud_rows) * 2 + int(len(fraud_rows) * 0.15), 1000) if fraud_rows else len(legit_rows)
    if len(legit_rows) > max_legit:
        rng = np.random.default_rng(seed)
        by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in legit_rows:
            by_stratum[r["_stratum"]].append(r)
        sampled_legit: list[dict[str, Any]] = []
        total_legit = len(legit_rows)
        for stratum_key in sorted(by_stratum.keys()):
            bucket = by_stratum[stratum_key]
            quota = max(1, int(round(max_legit * (len(bucket) / total_legit))))
            quota = min(quota, len(bucket))
            chosen_idx = rng.choice(len(bucket), size=quota, replace=False)
            sampled_legit.extend(bucket[int(idx)] for idx in chosen_idx)
        if len(sampled_legit) > max_legit:
            keep_idx = rng.choice(len(sampled_legit), size=max_legit, replace=False)
            sampled_legit = [sampled_legit[int(idx)] for idx in keep_idx]
        legit_rows = sampled_legit

    records = fraud_rows + legit_rows
    for r in records:
        r.pop("_stratum", None)
    print(
        f"[data_pipeline] Loaded {len(raw_records)} raw CSV rows ({len(dedup_raw)} unique) -> "
        f"retained {len(records)} balanced EMSCAD rows (fraud={len(fraud_rows)}, legit={len(legit_rows)})."
    )
    return records


# ---------------------------------------------------------------------------
# Deduplication, Near-Duplicate Clustering & Stratified Group Split
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def deduplicate_exact(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for r in records:
        h = r["text_hash"]
        if h not in seen:
            seen.add(h)
            deduped.append(r)
    return deduped


def cluster_near_duplicates(
    records: list[dict[str, Any]],
    similarity_threshold: float = 0.83,
    batch_size: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Cluster near-duplicate postings via TF-IDF cosine >= threshold into shared group_id."""
    n = len(records)
    texts = [f"{r['title']} {r['description']}" for r in records]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=False, dtype=np.float32)
    X = vec.fit_transform(texts)

    uf = _UnionFind(n)
    near_dup_edges = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sim_block = (X[start:end] @ X[start:].T).toarray()
        rows, cols = np.where(sim_block >= similarity_threshold)
        for r_idx, c_idx in zip(rows, cols):
            g_i = start + int(r_idx)
            g_j = start + int(c_idx)
            if g_j > g_i:
                uf.union(g_i, g_j)
                near_dup_edges += 1

    # Check clusters for mixed labels (drop minority conflicting rows if external CSV caused collision)
    cluster_members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        cluster_members[uf.find(i)].append(i)

    kept_records: list[dict[str, Any]] = []
    dropped_conflicts = 0
    cluster_sizes: list[int] = []
    for root, idxs in cluster_members.items():
        labels = [records[i]["label"] for i in idxs]
        if len(set(labels)) > 1:
            majority_label = Counter(labels).most_common(1)[0][0]
            clean_idxs = [i for i in idxs if records[i]["label"] == majority_label]
            dropped_conflicts += len(idxs) - len(clean_idxs)
        else:
            clean_idxs = idxs
        cluster_sizes.append(len(clean_idxs))
        gid = f"grp_{root:06d}"
        for i in clean_idxs:
            rec = dict(records[i])
            rec["group_id"] = gid
            kept_records.append(rec)

    stats = {
        "n_clusters": len(cluster_sizes),
        "max_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
        "near_dup_edges": near_dup_edges,
        "dropped_label_conflicts": dropped_conflicts,
    }
    return kept_records, stats


def split_stratified_grouped(
    records: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic archetype-stratified group 70/15/15 split with ±1% size & fraud parity."""
    n = len(records)
    rng = np.random.default_rng(seed)

    group_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        group_members[r["group_id"]].append(r)

    # Group by (dominant archetype, label) so each archetype is distributed 70/15/15
    buckets: dict[tuple[str, int], list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for gid, members in group_members.items():
        dom_arch = Counter(m["archetype"] for m in members).most_common(1)[0][0]
        dom_label = Counter(int(m["label"]) for m in members).most_common(1)[0][0]
        buckets[(dom_arch, dom_label)].append((gid, members))

    targets = [0.70, 0.15, 0.15]
    global_fraud = sum(int(r["label"]) for r in records) / n
    split_lists: list[list[dict[str, Any]]] = [[], [], []]
    split_sizes = [0, 0, 0]
    split_frauds = [0, 0, 0]
    arch_sizes: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0, 0])

    # Sort strata largest-first; place largest clusters first by normalized remaining capacity deficit
    sorted_keys = sorted(buckets.keys(), key=lambda k: sum(len(m) for _, m in buckets[k]), reverse=True)
    for key in sorted_keys:
        items = buckets[key]
        perm = rng.permutation(len(items))
        shuffled = [items[int(i)] for i in perm]
        shuffled.sort(key=lambda pair: len(pair[1]), reverse=True)

        stratum_total = sum(len(m) for _, m in shuffled)
        for _, members in shuffled:
            sz = len(members)
            grp_frauds = sum(int(m["label"]) for m in members)
            best_s = 0
            best_score = -float("inf")
            for s in range(3):
                # Remaining fraction needed in this stratum and globally (1.0 when empty -> 0.0 when full)
                stratum_rem_frac = (targets[s] * stratum_total - arch_sizes[key][s]) / max(targets[s] * stratum_total, 1.0)
                global_rem_frac = (targets[s] * n - split_sizes[s]) / max(targets[s] * n, 1.0)
                # Also match fraud count deficit across splits
                fraud_target_s = targets[s] * (n * global_fraud)
                fraud_rem_frac = (fraud_target_s - split_frauds[s]) / max(fraud_target_s, 1.0)
                fraud_weight = 1.2 if grp_frauds > 0 else -0.4
                score = (
                    2.0 * stratum_rem_frac
                    + 1.5 * global_rem_frac
                    + fraud_weight * fraud_rem_frac
                    + float(rng.uniform(0.0, 1e-5))
                )
                if score > best_score:
                    best_score = score
                    best_s = s
            split_lists[best_s].extend(members)
            split_sizes[best_s] += sz
            split_frauds[best_s] += grp_frauds
            arch_sizes[key][best_s] += sz

    train_recs, val_recs, test_recs = split_lists

    for name, split, expected_ratio in [("train", train_recs, 0.70), ("val", val_recs, 0.15), ("test", test_recs, 0.15)]:
        ratio = len(split) / n
        fr = sum(r["label"] for r in split) / len(split)
        if abs(ratio - expected_ratio) > 0.01:
            raise RuntimeError(f"Split {name} ratio {ratio:.4f} outside ±1% of {expected_ratio:.2f}")
        if abs(fr - global_fraud) > 0.01:
            raise RuntimeError(f"Split {name} fraud rate {fr:.4f} outside ±1% of global {global_fraud:.4f}")

    return train_recs, val_recs, test_recs


def audit_leakage(
    train_recs: list[dict[str, Any]],
    val_recs: list[dict[str, Any]],
    test_recs: list[dict[str, Any]],
    cosine_threshold: float = 0.88,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Mandatory exact-hash and cross-split TF-IDF cosine leakage audit."""
    splits = {"train": train_recs, "val": val_recs, "test": test_recs}
    hashes = {k: {r["text_hash"] for r in v} for k, v in splits.items()}

    exact_overlaps = {
        "train_val": len(hashes["train"] & hashes["val"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "val_test": len(hashes["val"] & hashes["test"]),
    }

    all_texts = [f"{r['title']} {r['description']}" for r in (train_recs + val_recs + test_recs)]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, dtype=np.float32)
    vec.fit(all_texts)

    mats = {
        k: vec.transform([f"{r['title']} {r['description']}" for r in v])
        for k, v in splits.items()
    }

    cross_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    cosine_audit: dict[str, dict[str, Any]] = {}
    for a, b in cross_pairs:
        Xa, Xb = mats[a], mats[b]
        max_sim = 0.0
        leak_count = 0
        for start in range(0, Xa.shape[0], batch_size):
            end = min(start + batch_size, Xa.shape[0])
            sim_block = (Xa[start:end] @ Xb.T).toarray()
            block_max = float(sim_block.max()) if sim_block.size else 0.0
            if block_max > max_sim:
                max_sim = block_max
            leak_count += int((sim_block >= cosine_threshold).sum())
        cosine_audit[f"{a}_{b}"] = {
            "max_cosine": round(max_sim, 4),
            "pairs_ge_threshold": leak_count,
        }

    total_exact = sum(exact_overlaps.values())
    total_near = sum(v["pairs_ge_threshold"] for v in cosine_audit.values())
    if total_exact > 0 or total_near > 0:
        raise RuntimeError(
            f"Leakage detected! exact={exact_overlaps}, cosine>={cosine_threshold}: {cosine_audit}"
        )

    return {"exact_overlaps": exact_overlaps, "cosine_audit": cosine_audit}


def _to_polars(records: list[dict[str, Any]]) -> pl.DataFrame:
    rows = [{col: r[col] for col in SCHEMA_COLUMNS} for r in records]
    return pl.DataFrame(
        rows,
        schema={
            "id": pl.Utf8,
            "title": pl.Utf8,
            "company": pl.Utf8,
            "recruiter_email": pl.Utf8,
            "application_url": pl.Utf8,
            "salary_text": pl.Utf8,
            "location": pl.Utf8,
            "description": pl.Utf8,
            "label": pl.Int64,
            "archetype": pl.Utf8,
            "source": pl.Utf8,
            "text_hash": pl.Utf8,
        },
    )


def run_pipeline(
    raw_csv: Path,
    output_dir: Path,
    min_rows: int = 6000,
    seed: int = 42,
) -> dict[str, Any]:
    raw_records = load_raw_emscad_csv(raw_csv, seed=seed)
    target_synth = max(6900, min_rows + 800 - len(raw_records))
    synth_records = generate_synthetic_corpus(n_total=target_synth, seed=seed)

    combined = raw_records + synth_records
    deduped = deduplicate_exact(combined)
    if len(deduped) < min_rows:
        extra = generate_synthetic_corpus(n_total=(min_rows - len(deduped) + 500), seed=seed + 101)
        for r in extra:
            r["id"] = f"syn_extra_{r['id']}"
        deduped = deduplicate_exact(deduped + extra)

    clustered, cluster_stats = cluster_near_duplicates(deduped, similarity_threshold=0.83)
    train_recs, val_recs, test_recs = split_stratified_grouped(clustered, seed=seed)
    leak_report = audit_leakage(train_recs, val_recs, test_recs, cosine_threshold=0.88)

    output_dir.mkdir(parents=True, exist_ok=True)
    _to_polars(train_recs).write_parquet(output_dir / "train.parquet")
    _to_polars(val_recs).write_parquet(output_dir / "val.parquet")
    _to_polars(test_recs).write_parquet(output_dir / "test.parquet")

    total = len(clustered)
    fraud_total = sum(r["label"] for r in clustered)
    archetype_counts = dict(sorted(Counter(r["archetype"] for r in clustered).items()))

    print("=" * 72)
    print("VERIFIRE Data Pipeline Summary")
    print("=" * 72)
    print(f"Total deduplicated rows : {total} (min required: {min_rows})")
    print(f"Global class balance    : legit={total - fraud_total} ({(1 - fraud_total / total) * 100:.2f}%), "
          f"fraud={fraud_total} ({(fraud_total / total) * 100:.2f}%)")
    print(f"Near-dup clusters       : {cluster_stats['n_clusters']} clusters "
          f"(max cluster size={cluster_stats['max_cluster_size']}, edges>=0.83={cluster_stats['near_dup_edges']})")
    print("-" * 72)
    for name, recs in [("train", train_recs), ("val", val_recs), ("test", test_recs)]:
        fr = sum(r["label"] for r in recs) / len(recs)
        print(f"  {name:<5}: {len(recs):>5} rows ({len(recs) / total * 100:5.2f}%) | fraud_rate={fr * 100:5.2f}%")
    print("-" * 72)
    print("Archetype Distribution:")
    for arch, cnt in archetype_counts.items():
        print(f"  {arch:<28}: {cnt:>5} ({cnt / total * 100:5.2f}%)")
    print("-" * 72)
    print(f"Leakage Audit (exact hash overlaps): {leak_report['exact_overlaps']}")
    for pair_name, info in leak_report["cosine_audit"].items():
        print(f"  Cosine audit {pair_name:<10}: max_cosine={info['max_cosine']:.4f}, pairs>=0.88={info['pairs_ge_threshold']}")
    print(f"Saved Parquet files to: {output_dir.resolve()}")
    print("=" * 72)

    return {
        "total": total,
        "train": len(train_recs),
        "val": len(val_recs),
        "test": len(test_recs),
        "fraud_rate": fraud_total / total,
        "archetypes": archetype_counts,
        "cluster_stats": cluster_stats,
        "leak_report": leak_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VERIFIRE leak-free dataset builder")
    parser.add_argument("--raw-csv", type=Path, default=Path("data/raw/fake_job_postings.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--min-rows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_pipeline(
        raw_csv=args.raw_csv,
        output_dir=args.output_dir,
        min_rows=args.min_rows,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

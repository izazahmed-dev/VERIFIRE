"""Deterministic forensic feature extractor & exact-span highlighter for VERIFIRE.

Extracts 25 domain-specific forensic features mapped across the 5 Canonical Risk Pillars
and produces exact, non-overlapping character-offset evidence spans for UI highlighting.

Zero external LLM API calls or external model weight downloads.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np

PILLAR_NAMES: list[str] = [
    "Fee & Financial Trap",
    "Recruiter Identity",
    "Compensation Realism",
    "Off-Platform & Urgency",
    "Linguistic Patterns",
]

FEATURE_NAMES: list[str] = [
    # 1. Fee & Financial Trap (4)
    "fee_keyword_count",
    "fee_with_currency_flag",
    "task_deposit_scam_count",
    "negative_fee_waiver_flag",
    # 2. Recruiter Identity (8)
    "free_email_domain_flag",
    "email_company_mismatch_score",
    "brand_impersonation_flag",
    "suspicious_url_tld_flag",
    "missing_recruiter_metadata_score",
    "official_or_academic_domain_flag",
    "google_form_url_flag",
    "typosquat_brand_flag",
    # 3. Compensation Realism (5)
    "monthly_comp_inr_norm",
    "unrealistic_high_comp_flag",
    "zero_skill_high_pay_interaction",
    "guaranteed_income_phrase_count",
    "modest_or_unpaid_flag",
    # 4. Off-Platform & Urgency (4)
    "telegram_whatsapp_count",
    "phone_in_body_flag",
    "urgency_pressure_count",
    "bypass_interview_flag",
    # 5. Linguistic Patterns (5)
    "uppercase_ratio",
    "punctuation_currency_density",
    "boilerplate_vagueness_ratio",
    "description_char_len",
    "concrete_tech_token_count",
    # 6. Extended Scam Forensics (2)
    "wire_crypto_upi_flag",
    "sensitive_pii_request_flag",
]

FEATURE_PILLAR_MAP: dict[str, str] = {
    "fee_keyword_count": "Fee & Financial Trap",
    "fee_with_currency_flag": "Fee & Financial Trap",
    "task_deposit_scam_count": "Fee & Financial Trap",
    "negative_fee_waiver_flag": "Fee & Financial Trap",
    "free_email_domain_flag": "Recruiter Identity",
    "email_company_mismatch_score": "Recruiter Identity",
    "brand_impersonation_flag": "Recruiter Identity",
    "suspicious_url_tld_flag": "Recruiter Identity",
    "missing_recruiter_metadata_score": "Recruiter Identity",
    "official_or_academic_domain_flag": "Recruiter Identity",
    "google_form_url_flag": "Recruiter Identity",
    "monthly_comp_inr_norm": "Compensation Realism",
    "unrealistic_high_comp_flag": "Compensation Realism",
    "zero_skill_high_pay_interaction": "Compensation Realism",
    "guaranteed_income_phrase_count": "Compensation Realism",
    "modest_or_unpaid_flag": "Compensation Realism",
    "telegram_whatsapp_count": "Off-Platform & Urgency",
    "phone_in_body_flag": "Off-Platform & Urgency",
    "urgency_pressure_count": "Off-Platform & Urgency",
    "bypass_interview_flag": "Off-Platform & Urgency",
    "uppercase_ratio": "Linguistic Patterns",
    "punctuation_currency_density": "Linguistic Patterns",
    "boilerplate_vagueness_ratio": "Linguistic Patterns",
    "description_char_len": "Linguistic Patterns",
    "concrete_tech_token_count": "Linguistic Patterns",
    "wire_crypto_upi_flag": "Fee & Financial Trap",
    "sensitive_pii_request_flag": "Fee & Financial Trap",
    "typosquat_brand_flag": "Recruiter Identity",
}

FEATURE_LABELS: dict[str, str] = {
    "fee_keyword_count": "Upfront Fee / Deposit Keyword Count",
    "fee_with_currency_flag": "Fee Demand with Currency / Payment Channel",
    "task_deposit_scam_count": "Crypto / Prepaid Task Deposit Signals",
    "negative_fee_waiver_flag": "Explicit Zero-Fee Guarantee",
    "free_email_domain_flag": "Free Webmail Recruiter Domain",
    "email_company_mismatch_score": "Email-to-Company Domain Mismatch",
    "brand_impersonation_flag": "Known Brand Impersonation Indicator",
    "suspicious_url_tld_flag": "Suspicious URL TLD / Portal Domain",
    "missing_recruiter_metadata_score": "Missing Recruiter Identity Metadata",
    "official_or_academic_domain_flag": "Verified Corporate / ATS / Academic Domain",
    "google_form_url_flag": "Google Form Application URL",
    "monthly_comp_inr_norm": "Normalized Monthly Compensation (INR x 100k)",
    "unrealistic_high_comp_flag": "Unrealistic Compensation for Role Level",
    "zero_skill_high_pay_interaction": "Zero-Skill + High-Pay Interaction",
    "guaranteed_income_phrase_count": "Guaranteed Income / Instant Payout Claims",
    "modest_or_unpaid_flag": "Modest Stipend or Academic Unpaid Role",
    "telegram_whatsapp_count": "Telegram / WhatsApp Off-Platform Funnel",
    "phone_in_body_flag": "Direct Phone Number in Posting Body",
    "urgency_pressure_count": "Urgency / Scarcity Pressure Phrases",
    "bypass_interview_flag": "Interview / Technical Screening Bypass",
    "uppercase_ratio": "Excessive Uppercase Ratio",
    "punctuation_currency_density": "Exclamation & Currency Symbol Density",
    "boilerplate_vagueness_ratio": "Corporate Boilerplate Vagueness Density",
    "description_char_len": "Description Character Length",
    "concrete_tech_token_count": "Concrete Engineering & Tooling Tokens",
    "wire_crypto_upi_flag": "Direct UPI / Wire / Crypto Payment Channel",
    "sensitive_pii_request_flag": "Sensitive PII / Banking Document Solicitation",
    "typosquat_brand_flag": "Brand Lookalike Domain in URL / Email",
    "nlp_prob": "Branch A Text NLP Fraud Probability",
}

FREE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "outlook.com",
        "yahoo.com",
        "yahoo.in",
        "hotmail.com",
        "proton.me",
        "protonmail.com",
        "rediffmail.com",
        "live.com",
        "icloud.com",
        "aol.com",
        "ymail.com",
        "gmx.com",
        "mail.com",
    }
)

SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "xyz",
        "top",
        "info",
        "click",
        "site",
        "online",
        "club",
        "work",
        "bid",
        "buzz",
        "icu",
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "rest",
        "cam",
    }
)

URL_SHORTENERS: frozenset[str] = frozenset(
    {"bit.ly", "tinyurl.com", "rb.gy", "cutt.ly", "shorturl.at", "ow.ly", "t.co", "is.gd"}
)

TRUSTED_ATS_DOMAINS: frozenset[str] = frozenset(
    {
        "greenhouse.io",
        "lever.co",
        "ashbyhq.com",
        "myworkdayjobs.com",
        "smartrecruiters.com",
        "workable.com",
        "icims.com",
        "bamboohr.com",
        "aicte-india.org",
        "github.com",
    }
)

ALLOWLISTED_HOSTING_DOMAINS: frozenset[str] = frozenset(
    {
        "notion.site",
        "notion.so",
    }
)

# Famous brands commonly impersonated -> set of legitimate domain keywords
IMPERSONATED_BRAND_DOMAINS: dict[str, tuple[str, ...]] = {
    "tcs": ("tcs.com", "tata.com"),
    "tata consultancy": ("tcs.com", "tata.com"),
    "infosys": ("infosys.com",),
    "wipro": ("wipro.com",),
    "accenture": ("accenture.com",),
    "flipkart": ("flipkart.com",),
    "amazon": ("amazon.com", "amazon.in", "amazon.jobs"),
    "razorpay": ("razorpay.com",),
    "zomato": ("zomato.com",),
    "swiggy": ("swiggy.com", "swiggy.in"),
    "google": ("google.com", "careers.google.com"),
    "microsoft": ("microsoft.com", "careers.microsoft.com"),
    "deloitte": ("deloitte.com",),
    "cognizant": ("cognizant.com",),
    "hcltech": ("hcltech.com", "hcl.com"),
    "hcl": ("hcltech.com", "hcl.com"),
    "paytm": ("paytm.com",),
    "phonepe": ("phonepe.com",),
    "capgemini": ("capgemini.com",),
    "hdfc": ("hdfcbank.com", "hdfc.com"),
    "tech mahindra": ("techmahindra.com",),
    "ibm": ("ibm.com",),
    "oracle": ("oracle.com",),
    "adobe": ("adobe.com",),
    "salesforce": ("salesforce.com",),
    "cisco": ("cisco.com",),
    "jpmorgan": ("jpmorgan.com", "jpmorganchase.com"),
    "goldman sachs": ("goldmansachs.com",),
    "morgan stanley": ("morganstanley.com",),
    "meesho": ("meesho.com",),
    "reliance": ("ril.com", "jio.com"),
    "netflix": ("netflix.com",),
    "uber": ("uber.com",),
}

_COMPILED_BRAND_CHECKS: list[tuple[re.Pattern[str], str, tuple[str, ...]]] = [
    (re.compile(rf"\b{re.escape(k)}\b"), re.sub(r"[^a-z0-9]", "", k), v)
    for k, v in IMPERSONATED_BRAND_DOMAINS.items()
]

SCAM_PORTAL_HYPHEN_RE = re.compile(
    r"(?:-careers-portal|-onboarding|-jobsdesk|-fastpay|-urgent|-tasks|-hiring|apply-portal-)",
    re.IGNORECASE,
)

WIRE_CRYPTO_UPI_RE = re.compile(
    r"(?:[a-z0-9._-]+@(?:okaxis|oksbi|okicici|okhdfcbank|ybl|paytm|ibl|axl)\b"
    r"|\b(?:trc20|erc20|binance\s+pay|western\s+union|moneygram|wire\s+transfer|pay\s+via\s+upi)\b)",
    re.IGNORECASE,
)
SENSITIVE_PII_RE = re.compile(
    r"\b(?:aadhaar\s*(?:/|\s*&\s*|\s+and\s+)?\s*pan|aadhaar\s+(?:card|copy|number)|pan\s+(?:card|copy)|bank\s+passbook|ifsc\s+code|passport\s+copy|share\s+(?:your\s+)?otp|atm\s+pin)\b",
    re.IGNORECASE,
)

_UPPER_RUN_RE = re.compile(r"[A-Z]+")
_LOWER_RUN_RE = re.compile(r"[a-z]+")

EMAIL_RE = re.compile(r"[a-z0-9._%+-]+@([a-z0-9.-]+\.[a-z]{2,})")
URL_RE = re.compile(r"https?://([a-z0-9.-]+\.[a-z]{2,})([^\s<>\"')\]]*)")
GOOGLE_FORM_RE = re.compile(r"(?:https?://)?(?:forms\.gle/|docs\.google\.com/forms)", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?:\+91[-\s]?[6-9]\d{9}\b|\+\d{1,3}[-\s]?\d{8,12}\b|\b[6-9]\d{9}\b|submit your phone number)",
    re.IGNORECASE,
)

SENTENCE_BOUNDARY_RE = re.compile(r"(?<!\bRs)(?<!\bDr)(?<!\bMr)(?<!\bMs)[.!?\n;]+(?:\s|$)")

NEGATION_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:strictly\s+)?(?:does|do|will)\s+not\s+(?:ask|charge|collect|require)\b"
    r"|\bnever\s+(?:charges?|asks?|collects?|requires?)\b"
    r"|\bwon['’]t\s+(?:ask|charge|collect|require)\b"
    r"|\b(?:no|zero|without)\s+(?:any\s+)?(?:kind\s+of\s+)?(?:(?:upfront|refundable|registration|training|application|onboarding|hidden|laptop|security|verification|processing|certificate|lms|fee|fees|deposit|deposits|charge|charges|payment|payments|or|and)\b[,\s]*)*$"
    r"|\b(?:no|zero|without)\s+(?:any\s+)?(?:(?:upfront|refundable|registration|training|application|onboarding|hidden|laptop|security|verification|processing|certificate|lms|fee|fees|deposit|deposits|charge|charges|or|and)\b[,\s]*)+"
    r"|\bfree\s+of\s+(?:any\s+)?(?:cost|charge|fee)\b"
    r"|\bwaived\b"
    r")",
    re.IGNORECASE,
)

NEGATION_POSTFIX_RE = re.compile(
    r"\b(?:is|are)\s+(?:never|not)\s+(?:charged|required|collected|asked)\b|\bwaived\b",
    re.IGNORECASE,
)

FEE_PHRASE_RE = re.compile(
    r"\b(?:"
    r"(?:refundable\s+)?registration\s+(?:and\s+training\s+(?:portal\s+)?)?fee"
    r"|security\s+deposit"
    r"|training\s+(?:&\s+\w+\s+)?fee"
    r"|onboarding\s+(?:and\s+certificate\s+verification\s+)?(?:fee|charge)"
    r"|verification\s+(?:processing\s+)?(?:fee|charge)"
    r"|seat[- ]confirmation\s+fee"
    r"|confirmation\s+fee"
    r"|processing\s+(?:fee|charge)"
    r"|certificate\s+(?:fee|charge)"
    r"|lms\s+training\s+(?:&\s+background\s+verification\s+)?fee"
    r"|laptop\s+(?:dispatch\s+)?deposit"
    r"|laptop\s+fee"
    r"|must\s+pay\b"
    r"|pay\s+(?:a\s+)?(?:nominal|refundable|one-time|mandatory)\b"
    r"|upi\s*/\s*bank\s+transfer"
    r"|bank\s+transfer"
    r"|aadhaar\s*/\s*pan"
    r")\b",
    re.IGNORECASE,
)

FEE_WAIVER_RE = re.compile(
    r"\b(?:"
    r"never\s+(?:charges?|asks?)\s+(?:candidates?|applicants?|students?)?\s*(?:any|for)?\s*(?:[\w,/&-]+\s+){0,8}(?:fee|fees|deposit|deposits|charge|charges|payment)"
    r"|(?:strictly\s+)?(?:does|do|will)\s+not\s+(?:ask|charge|collect|require)\s+(?:candidates?|applicants?|students?)?\s*(?:to\s+pay\s+)?(?:any\s+)?(?:kind\s+of\s+)?(?:[\w,/&-]+\s+){0,8}(?:fee|fees|deposit|deposits|charge|charges)"
    r"|no\s+(?:[\w,/&-]+\s+){0,10}(?:fee|fees|deposit|deposits|charge|charges)\s+(?:is|are)\s+(?:ever\s+)?(?:charged|required|collected|asked)"
    r"|no\s+(?:registration|training|application|onboarding|hidden|security|laptop)\s+(?:or\s+[\w\s,/&-]+?\s+)?(?:fee|fees|deposit|deposits)"
    r"|zero\s+fees?\s+(?:of\s+any\s+kind|required|charged)"
    r"|strictly\s+paid"
    r"|free\s+of\s+cost"
    r")\b",
    re.IGNORECASE,
)

CURRENCY_PAYMENT_RE = re.compile(
    r"(?:₹|rs\.?\s*\d|inr\s*\d|\$\s*\d|usdt|upi|bank\s+transfer|wallet)",
    re.IGNORECASE,
)

TASK_DEPOSIT_RE = re.compile(
    r"\b(?:"
    r"usdt|trc20|binance\s+pay|crypto\s+wallet|prepaid\s+task|prepaid\s+merchant\s+deposit"
    r"|merchant\s+rating|hotel\s+booking\s+review|like[- ]and[- ]subscribe"
    r"|commission\s+rebates?|tier\s+activation|deposit\s+the\s+tier|task\s+code"
    r"|starter\s+tasks|task\s+sets?\s+daily|welcome\s+usdt\s+bonus"
    r")\b",
    re.IGNORECASE,
)

TG_WA_RE = re.compile(
    r"(?:https?://t\.me/\S+|https?://wa\.me/\S+|\btelegram\b|\bwhatsapp\b|dm\s+['\"]?@|\bexclusively\s+on\s+whatsapp\b|\bchat\s+group\b)",
    re.IGNORECASE,
)

URGENCY_RE = re.compile(
    r"\b(?:"
    r"urgent\s+(?:hiring|immediate\s+joining|join)"
    r"|final\s+call"
    r"|last\s+chance"
    r"|only\s+\d+\s+(?:slots?|seats?)\s*(?:remaining|left)?"
    r"|limited\s+\d+\s+(?:slots?|seats?)\s*(?:left|remaining)?"
    r"|(?:closes?|within|expire[sd]?)\s+(?:in\s+)?\d+\s*(?:hours?|minutes?|mins?)"
    r"|expire\s+today"
    r"|at\s+midnight"
    r"|tonight"
    r"|avoid\s+disqualification"
    r"|cancelled\s+permanently"
    r"|do\s+not\s+delay"
    r"|act\s+within"
    r"|filling\s+every\s+minute"
    r"|immediate\s+joining"
    r"|first[- ]come\s+first[- ]served"
    r"|right\s+away"
    r")\b",
    re.IGNORECASE,
)

BYPASS_INTERVIEW_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:prior\s+)?(?:coding|technical)\s+(?:or\s+technical\s+)?(?:test|interview)"
    r"|zero\s+technical\s+interview"
    r"|no\s+interview\s+(?:process\s+)?required"
    r"|no\s+resume\s+upload"
    r"|without\s+resumes"
    r"|skips?\s+standard\s+multi[- ]round\s+technical\s+interviews"
    r"|direct\s+(?:provisional\s+)?offer\s+letter"
    r"|provisional\s+offer\s+letter"
    r"|10[- ]minute\s+telephonic"
    r"|instant\s+onboarding"
    r"|direct\s+batch"
    r"|no\s+coding\s+test"
    r")\b",
    re.IGNORECASE,
)

ZERO_SKILL_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:prior\s+)?(?:experience|skills?|coding|technical\s+degree)\s+(?:needed|required)"
    r"|anyone\s+with\s+a\s+smartphone"
    r"|working\s+\d+[-–]\d+\s+hours\s+daily\s+from\s+your\s+smartphone"
    r"|just\s+\d+[-–]\d+\s+minutes\s+of\s+daily\s+work"
    r"|\d+\s+minutes\s+of\s+simple\s+online\s+tasks"
    r"|basic\s+copy[- ]paste"
    r"|homemakers"
    r"|students\s+from\s+any\s+stream"
    r"|like[- ]and[- ]subscribe"
    r")\b",
    re.IGNORECASE,
)

GUARANTEED_INCOME_RE = re.compile(
    r"\b(?:"
    r"guaranteed\s+(?:stipend|monthly\s+income|daily\s+settlement|weekly\s+payout|payout|project\s+certification)"
    r"|100%\s+guaranteed"
    r"|confirmed\s+placement"
    r"|daily\s+payouts?"
    r"|instant\s+daily\s+commissions?"
    r"|earn\s+from\s+day\s+one"
    r"|income\s+scales\s+automatically"
    r"|same[- ]day\s+activation"
    r"|welcome\s+usdt\s+bonus"
    r")\b",
    re.IGNORECASE,
)

BOILERPLATE_VAGUE_RE = re.compile(
    r"\b(?:"
    r"premier\s+multinational"
    r"|confidential\s+mnc"
    r"|fortune[- ]grade\s+enterprise"
    r"|fortune\s+partner"
    r"|dynamic\s+synergy"
    r"|cross[- ]functional\s+synergy"
    r"|end[- ]to[- ]end\s+corporate\s+solutions"
    r"|stakeholder\s+deliverables"
    r"|operational\s+excellence"
    r"|driving\s+kpis"
    r"|strategic\s+objectives"
    r"|seamless\s+communication\s+pipelines"
    r"|100%\s+client\s+satisfaction"
    r"|proactive\s+mindset"
    r"|high[- ]impact\s+administrative\s+workflows"
    r"|best\s+in\s+industry"
    r"|attractive\s+(?:stipend|compensation)"
    r"|performance\s+based\s+ctc"
    r"|rapid\s+promotion\s+path"
    r"|direct\s+hr\s+callback"
    r"|career\s+acceleration\s+opportunity"
    r")\b",
    re.IGNORECASE,
)

CONCRETE_TECH_TOKENS_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"python|fastapi|postgresql|postgres|redis|docker|kubernetes|grpc|kafka"
    r"|typescript|javascript|react|next\.js|vue|pinia|vite|tailwind|radix|playwright|jest|storybook"
    r"|pytorch|scikit-learn|lightgbm|xgboost|polars|pandas|numpy|scipy|duckdb|mlflow|bigquery|sql"
    r"|terraform|prometheus|grafana|ansible|nginx|helm|linux|github|git|pytest|selenium|postman|burp\s+suite|owasp"
    r"|kotlin|jetpack\s+compose|retrofit|junit|flutter|dart|riverpod|firebase"
    r"|rust|z3|c\+\+|cuda|triton|ros2|mujoco|latex|biopython"
    r"|django|spring\s+boot|mysql|rabbitmq|graphql|rest|openapi|ci/cd|aws|gcp"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Salary parsing regexes
INR_RANGE_OR_VAL_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(k)?(?:\s*[-–to]+\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)\s*(k)?)?\s*/?\s*(month|mo|day|daily|lpa|year|yr)?",
    re.IGNORECASE,
)
USD_RANGE_OR_VAL_RE = re.compile(
    r"\$\s*([\d,]+(?:\.\d+)?)\s*(k)?(?:\s*[-–to]+\s*\$?\s*([\d,]+(?:\.\d+)?)\s*(k)?)?\s*/?\s*(hour|hr|month|mo|day|year|yr)?",
    re.IGNORECASE,
)
USDT_VAL_RE = re.compile(
    r"([\d,]+(?:\.\d+)?)(?:\s*[-–to]+\s*([\d,]+(?:\.\d+)?))?\s*usdt\s*/?\s*(day|week|wk|month|mo)?",
    re.IGNORECASE,
)
LPA_RE = re.compile(
    r"([\d.]+)(?:\s*[-–to]+\s*[\d₹.\s]+)?\s*lpa",
    re.IGNORECASE,
)

INTERN_OR_TASK_TITLE_RE = re.compile(
    r"\b(?:intern|internship|trainee|fresher|freshers|part-time|part\s+time|data\s+entry|back-office|review|rating|task|typing|ambassador)\b",
    re.IGNORECASE,
)
MODEST_HINT_RE = re.compile(
    r"\b(?:unpaid|academic\s+credit|recommendation\s+letter|\blor\b|institute\s+(?:research\s+)?fellowship|modest\s+startup\s+stipend)\b",
    re.IGNORECASE,
)
ANONYMOUS_COMPANY_RE = re.compile(
    r"\b(?:confidential\s+mnc|fortune\s+partner|undisclosed|reputed\s+mnc|leading\s+mnc)\b",
    re.IGNORECASE,
)

COMPANY_STOPWORDS: frozenset[str] = frozenset(
    {
        "ltd",
        "limited",
        "pvt",
        "private",
        "inc",
        "corp",
        "corporation",
        "india",
        "technologies",
        "technology",
        "solutions",
        "services",
        "systems",
        "labs",
        "lab",
        "group",
        "global",
        "consulting",
        "internet",
        "software",
        "enterprises",
        "workforce",
        "operations",
        "management",
        "partners",
        "partner",
        "the",
        "and",
        "for",
    }
)


def _get_field(posting: Any, name: str) -> str:
    if isinstance(posting, dict):
        val = posting.get(name, "")
    else:
        val = getattr(posting, name, "")
    return "" if val is None else str(val).strip()


def format_text_for_nlp(posting: Any) -> str:
    """Build structured posting text for Branch A TF-IDF vectorizer."""
    title = _get_field(posting, "title")
    company = _get_field(posting, "company")
    salary_text = _get_field(posting, "salary_text")
    location = _get_field(posting, "location")
    description = _get_field(posting, "description")
    return (
        f"Title: {title}\n"
        f"Company: {company}\n"
        f"Salary: {salary_text}\n"
        f"Location: {location}\n"
        f"Description: {description}"
    )


def _parse_num(num_str: str, k_suffix: str | None) -> float:
    val = float(num_str.replace(",", ""))
    if k_suffix:
        val *= 1000.0
    return val


def _extract_compensation_stats(salary_text: str, description: str) -> tuple[float, float, float, float, float]:
    """Return (monthly_inr, daily_inr, hourly_usd, usdt_per_day, lpa_val)."""
    source = f"{salary_text} \n {description[:600]}"
    source_lower = source.lower()
    monthly_inr = 0.0
    daily_inr = 0.0
    hourly_usd = 0.0
    usdt_day = 0.0
    lpa_val = 0.0

    # Check LPA explicitly
    if "lpa" in source_lower:
        lpa_m = LPA_RE.search(source)
        if lpa_m:
            try:
                lpa_val = float(lpa_m.group(1))
                monthly_inr = max(monthly_inr, (lpa_val * 100_000.0) / 12.0)
            except ValueError:
                pass

    # Check USDT
    if "usdt" in source_lower:
        usdt_m = USDT_VAL_RE.search(source)
        if usdt_m:
            try:
                v1 = float(usdt_m.group(1).replace(",", ""))
                v2 = float(usdt_m.group(2).replace(",", "")) if usdt_m.group(2) else v1
                mid = 0.5 * (v1 + v2)
                unit = (usdt_m.group(3) or "day").lower()
                if unit == "day":
                    usdt_day = max(usdt_day, mid)
                    monthly_inr = max(monthly_inr, mid * 22.0 * 85.0)
                elif unit in ("week", "wk"):
                    usdt_day = max(usdt_day, mid / 7.0)
                    monthly_inr = max(monthly_inr, mid * 4.33 * 85.0)
                else:
                    monthly_inr = max(monthly_inr, mid * 85.0)
            except ValueError:
                pass

    # Check INR
    if "₹" in source_lower or "rs" in source_lower or "inr" in source_lower:
        for m in INR_RANGE_OR_VAL_RE.finditer(source):
            try:
                v1 = _parse_num(m.group(1), m.group(2))
                v2 = _parse_num(m.group(3), m.group(4)) if m.group(3) else v1
                mid = 0.5 * (v1 + v2)
                unit = (m.group(5) or "").lower()
                if unit in ("day", "daily"):
                    daily_inr = max(daily_inr, mid)
                    monthly_inr = max(monthly_inr, mid * 25.0)
                elif unit == "lpa":
                    lpa_val = max(lpa_val, mid)
                    monthly_inr = max(monthly_inr, (mid * 100_000.0) / 12.0)
                elif unit in ("year", "yr"):
                    monthly_inr = max(monthly_inr, mid / 12.0)
                else:
                    if mid >= 4000 or m.start() < len(salary_text) + 2:
                        monthly_inr = max(monthly_inr, mid)
            except ValueError:
                continue

    # Check USD
    if "$" in source:
        for m in USD_RANGE_OR_VAL_RE.finditer(source):
            try:
                v1 = _parse_num(m.group(1), m.group(2))
                v2 = _parse_num(m.group(3), m.group(4)) if m.group(3) else v1
                mid = 0.5 * (v1 + v2)
                unit = (m.group(5) or "").lower()
                if unit in ("hour", "hr"):
                    hourly_usd = max(hourly_usd, mid)
                    monthly_inr = max(monthly_inr, mid * 160.0 * 83.0)
                elif unit == "day":
                    monthly_inr = max(monthly_inr, mid * 25.0 * 83.0)
                elif unit in ("year", "yr"):
                    monthly_inr = max(monthly_inr, (mid / 12.0) * 83.0)
                elif unit in ("month", "mo"):
                    monthly_inr = max(monthly_inr, mid * 83.0)
            except ValueError:
                continue

    return monthly_inr, daily_inr, hourly_usd, usdt_day, lpa_val


# Precompiled case-exact lowercase clones for fast scanning on pre-lowercased text
def _lc(pat: re.Pattern[str]) -> re.Pattern[str]:
    return re.compile(pat.pattern)


_LC_FEE_PHRASE_RE = _lc(FEE_PHRASE_RE)
_LC_FEE_WAIVER_RE = _lc(FEE_WAIVER_RE)
_LC_CURRENCY_PAYMENT_RE = _lc(CURRENCY_PAYMENT_RE)
_LC_TASK_DEPOSIT_RE = _lc(TASK_DEPOSIT_RE)
_LC_TG_WA_RE = _lc(TG_WA_RE)
_LC_URGENCY_RE = _lc(URGENCY_RE)
_LC_BYPASS_INTERVIEW_RE = _lc(BYPASS_INTERVIEW_RE)
_LC_ZERO_SKILL_RE = _lc(ZERO_SKILL_RE)
_LC_GUARANTEED_INCOME_RE = _lc(GUARANTEED_INCOME_RE)
_LC_BOILERPLATE_VAGUE_RE = _lc(BOILERPLATE_VAGUE_RE)
_LC_CONCRETE_TECH_TOKENS_RE = _lc(CONCRETE_TECH_TOKENS_RE)
_LC_WIRE_CRYPTO_UPI_RE = _lc(WIRE_CRYPTO_UPI_RE)
_LC_SENSITIVE_PII_RE = _lc(SENSITIVE_PII_RE)
_LC_MODEST_HINT_RE = _lc(MODEST_HINT_RE)
_LC_NEGATION_PREFIX_RE = _lc(NEGATION_PREFIX_RE)
_LC_NEGATION_POSTFIX_RE = _lc(NEGATION_POSTFIX_RE)
_LC_SENTENCE_BOUNDARY_RE = re.compile(r"(?<!\brs)(?<!\bdr)(?<!\bmr)(?<!\bms)[.!?\n;]+(?:\s|$)")


def _has_sentence_negation_lc(text_lower: str, match_start: int, match_end: int) -> bool:
    window = text_lower[max(0, match_start - 160) : match_start]
    last_sep_end = 0
    for b in _LC_SENTENCE_BOUNDARY_RE.finditer(window):
        last_sep_end = b.end()
    sentence_prefix = window[last_sep_end:]
    if _LC_NEGATION_PREFIX_RE.search(sentence_prefix):
        return True
    post_raw = text_lower[match_end : min(len(text_lower), match_end + 80)]
    post_clause = _LC_SENTENCE_BOUNDARY_RE.split(post_raw, maxsplit=1)[0]
    return bool(_LC_NEGATION_POSTFIX_RE.search(post_clause))


def _count_non_negated_fees_lc(text_lower: str) -> tuple[int, bool]:
    count = 0
    with_currency = False
    for m in _LC_FEE_PHRASE_RE.finditer(text_lower):
        if _has_sentence_negation_lc(text_lower, m.start(), m.end()):
            continue
        count += 1
        window = text_lower[max(0, m.start() - 30) : min(len(text_lower), m.end() + 55)]
        if _LC_CURRENCY_PAYMENT_RE.search(window):
            with_currency = True
    return count, with_currency


def _has_sentence_negation(text: str, match_start: int, match_end: int) -> bool:
    """Check whether a fee match sits inside a negated clause/sentence."""
    window = text[max(0, match_start - 160) : match_start]
    last_sep_end = 0
    for b in SENTENCE_BOUNDARY_RE.finditer(window):
        last_sep_end = b.end()
    sentence_prefix = window[last_sep_end:]
    if NEGATION_PREFIX_RE.search(sentence_prefix):
        return True

    post_raw = text[match_end : min(len(text), match_end + 80)]
    post_clause = SENTENCE_BOUNDARY_RE.split(post_raw, maxsplit=1)[0]
    return bool(NEGATION_POSTFIX_RE.search(post_clause))


def _count_non_negated_fees(text: str) -> tuple[int, bool]:
    """Count fee keyword matches excluding negated waivers; also detect currency proximity."""
    count = 0
    with_currency = False
    for m in FEE_PHRASE_RE.finditer(text):
        if _has_sentence_negation(text, m.start(), m.end()):
            continue
        count += 1
        window = text[max(0, m.start() - 30) : min(len(text), m.end() + 55)]
        if CURRENCY_PAYMENT_RE.search(window):
            with_currency = True
    return count, with_currency


def _root_domain(host: str) -> str:
    host = host.lower().strip().removeprefix("www.")
    parts = [p for p in host.split(".") if p]
    if len(parts) >= 3 and parts[-2] in ("ac", "co", "edu", "org", "gov", "net"):
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


def _company_tokens(company: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", company.lower())
    return [t for t in tokens if len(t) >= 3 and t not in COMPANY_STOPWORDS]


def _extract_identity_signals(
    company: str,
    recruiter_email: str,
    application_url: str,
    description: str,
) -> dict[str, float]:
    combined_lower = f"{recruiter_email} {application_url} {description}".lower()
    email_lower = f"{recruiter_email} {description}".lower()
    url_lower = f"{application_url} {description}".lower()
    email_domains = [m.group(1) for m in EMAIL_RE.finditer(email_lower)]
    url_hosts = [m.group(1) for m in URL_RE.finditer(url_lower)]

    has_email = len(email_domains) > 0
    has_url = len(url_hosts) > 0 or bool(GOOGLE_FORM_RE.search(combined_lower))
    primary_email_domain = email_domains[0] if email_domains else ""
    email_root = _root_domain(primary_email_domain) if primary_email_domain else ""

    free_email_flag = 1.0 if any(_root_domain(d) in FREE_EMAIL_DOMAINS for d in email_domains) else 0.0
    google_form_flag = 1.0 if GOOGLE_FORM_RE.search(combined_lower) else 0.0

    # Suspicious URL / email TLD or scam portal domain
    suspicious_flag = 0.0
    for dom in email_domains + url_hosts:
        tld = dom.rsplit(".", 1)[-1] if "." in dom else ""
        root = _root_domain(dom)
        if root in ALLOWLISTED_HOSTING_DOMAINS:
            continue
        if tld in SUSPICIOUS_TLDS or root in URL_SHORTENERS or SCAM_PORTAL_HYPHEN_RE.search(dom):
            suspicious_flag = 1.0
            break

    # Official or academic domain check
    official_or_academic = 0.0
    comp_tokens = _company_tokens(company)
    for dom in email_domains + url_hosts:
        root = _root_domain(dom)
        tld = dom.rsplit(".", 1)[-1] if "." in dom else ""
        if (
            dom.endswith(".edu")
            or ".ac." in dom
            or ".edu." in dom
            or root in TRUSTED_ATS_DOMAINS
        ):
            official_or_academic = 1.0
            break
        if (
            root not in FREE_EMAIL_DOMAINS
            and root not in URL_SHORTENERS
            and tld not in SUSPICIOUS_TLDS
            and "google.com" not in root
            and "forms.gle" not in root
            and "t.me" not in root
            and "wa.me" not in root
            and not SCAM_PORTAL_HYPHEN_RE.search(dom)
        ):
            # Custom non-suspicious corporate domain; verify alignment if company is provided
            if not comp_tokens or any(tok in dom for tok in comp_tokens):
                official_or_academic = 1.0
                break

    # Email-to-company mismatch score
    if not has_email:
        mismatch_score = 0.65 if (not company or ANONYMOUS_COMPANY_RE.search(company)) else 0.45
    elif free_email_flag > 0.5:
        mismatch_score = 0.85 if len(comp_tokens) >= 1 else 0.75
    elif SCAM_PORTAL_HYPHEN_RE.search(primary_email_domain) or (
        primary_email_domain.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS
    ):
        mismatch_score = 0.90
    elif comp_tokens:
        dom_alpha = re.sub(r"[^a-z0-9]", "", email_root.split(".")[0])
        matched = any(tok in dom_alpha or dom_alpha in tok for tok in comp_tokens)
        # Handle university acronyms like IIT / IIIT / NIT / BITS
        if not matched and (".ac." in primary_email_domain or ".edu" in primary_email_domain):
            matched = True
        mismatch_score = 0.0 if matched else 0.65
    else:
        mismatch_score = 0.30

    # Brand impersonation check (company claim vs email/url domains) + domain-only lookalike check
    brand_impersonation = 0.0
    typosquat_brand = 0.0
    comp_lower = company.lower()
    all_domains = email_domains + url_hosts
    non_allowlisted_domains = [
        dom
        for dom in all_domains
        if _root_domain(dom) not in FREE_EMAIL_DOMAINS
        and _root_domain(dom) not in TRUSTED_ATS_DOMAINS
        and _root_domain(dom) not in ALLOWLISTED_HOSTING_DOMAINS
    ]
    for brand_re, brand_compact, official_domains in _COMPILED_BRAND_CHECKS:
        if non_allowlisted_domains and len(brand_compact) >= 3 and typosquat_brand == 0.0:
            for dom in non_allowlisted_domains:
                if brand_compact in dom and not any(dom == od or dom.endswith("." + od) for od in official_domains):
                    typosquat_brand = 1.0
                    break

        if comp_lower and brand_re.search(comp_lower):
            has_official_brand_dom = any(
                any(dom == od or dom.endswith("." + od) for od in official_domains)
                for dom in all_domains
            )
            has_trusted_ats = any(_root_domain(dom) in TRUSTED_ATS_DOMAINS for dom in url_hosts)
            if not has_official_brand_dom and not has_trusted_ats:
                if free_email_flag > 0.5 or suspicious_flag > 0.5 or google_form_flag > 0.5 or not has_email:
                    brand_impersonation = 1.0
                    break
            elif free_email_flag > 0.5 or suspicious_flag > 0.5:
                brand_impersonation = 1.0
                break

    # Missing recruiter metadata score
    missing_score = 0.0
    if not company or ANONYMOUS_COMPANY_RE.search(company):
        missing_score += 0.35
    if not recruiter_email and not has_email:
        missing_score += 0.35
    if not application_url and not has_url:
        missing_score += 0.30
    missing_score = min(1.0, missing_score)

    return {
        "free_email_domain_flag": free_email_flag,
        "email_company_mismatch_score": float(round(mismatch_score, 4)),
        "brand_impersonation_flag": brand_impersonation,
        "suspicious_url_tld_flag": suspicious_flag,
        "missing_recruiter_metadata_score": float(round(missing_score, 4)),
        "official_or_academic_domain_flag": official_or_academic,
        "google_form_url_flag": google_form_flag,
        "typosquat_brand_flag": typosquat_brand,
    }


def extract_forensic_features(posting: Any) -> dict[str, float]:
    """Extract the 25 deterministic forensic features for a single posting."""
    title = _get_field(posting, "title")
    company = _get_field(posting, "company")
    recruiter_email = _get_field(posting, "recruiter_email")
    application_url = _get_field(posting, "application_url")
    salary_text = _get_field(posting, "salary_text")
    description = _get_field(posting, "description")

    full_text = f"{title}\n{company}\n{salary_text}\n{description}"
    text_lower = full_text.lower()

    # Pillar 1: Fee & Financial Trap (scan text_lower with case-exact regexes)
    fee_count, fee_currency = (
        _count_non_negated_fees_lc(text_lower)
        if ("fee" in text_lower or "deposit" in text_lower or "pay" in text_lower or "transfer" in text_lower or "aadhaar" in text_lower)
        else (0, False)
    )
    task_deposit_count = (
        len(_LC_TASK_DEPOSIT_RE.findall(text_lower))
        if ("usdt" in text_lower or "task" in text_lower or "crypto" in text_lower or "merchant" in text_lower or "trc20" in text_lower or "binance" in text_lower or "review" in text_lower or "rating" in text_lower or "commission" in text_lower)
        else 0
    )
    fee_waiver_flag = (
        1.0
        if (("fee" in text_lower or "deposit" in text_lower or "charge" in text_lower or "paid" in text_lower or "cost" in text_lower) and _LC_FEE_WAIVER_RE.search(text_lower))
        else 0.0
    )

    # Pillar 2: Recruiter Identity
    id_feats = _extract_identity_signals(company, recruiter_email, application_url, description)

    # Pillar 3: Compensation Realism
    monthly_inr, daily_inr, hourly_usd, usdt_day, lpa_val = _extract_compensation_stats(salary_text, description)
    monthly_comp_norm = float(min(3.0, monthly_inr / 100_000.0))

    is_junior_or_task = bool(INTERN_OR_TASK_TITLE_RE.search(title) or INTERN_OR_TASK_TITLE_RE.search(salary_text))
    is_fresher_pitch = "fresher" in text_lower or "freshers" in text_lower or "college students" in text_lower

    unrealistic_high = 0.0
    if (
        (is_junior_or_task and monthly_inr >= 65_000.0)
        or daily_inr >= 1200.0
        or usdt_day >= 25.0
        or hourly_usd >= 65.0
        or (is_fresher_pitch and lpa_val >= 12.0)
    ):
        unrealistic_high = 1.0

    zero_skill_matches = (
        len(_LC_ZERO_SKILL_RE.findall(text_lower))
        if ("no " in text_lower or "smartphone" in text_lower or "minutes" in text_lower or "copy" in text_lower or "homemakers" in text_lower or "stream" in text_lower or "subscribe" in text_lower)
        else 0
    )
    guaranteed_count = (
        len(_LC_GUARANTEED_INCOME_RE.findall(text_lower))
        if ("guaranteed" in text_lower or "confirmed" in text_lower or "payout" in text_lower or "commission" in text_lower or "day one" in text_lower or "scales" in text_lower or "activation" in text_lower or "bonus" in text_lower)
        else 0
    )
    zero_skill_high_pay = (
        1.0
        if zero_skill_matches > 0 and (unrealistic_high > 0.5 or monthly_comp_norm >= 0.25 or guaranteed_count > 0)
        else 0.0
    )

    modest_or_unpaid = (
        1.0
        if (
            _LC_MODEST_HINT_RE.search(text_lower)
            or (0.0 < monthly_inr <= 48_000.0 and daily_inr == 0.0 and usdt_day == 0.0 and unrealistic_high == 0.0)
        )
        else 0.0
    )

    # Pillar 4: Off-Platform & Urgency
    off_text_lower = f"{application_url} {description}".lower()
    tg_wa_count = (
        len(_LC_TG_WA_RE.findall(off_text_lower))
        if ("telegram" in off_text_lower or "whatsapp" in off_text_lower or "t.me" in off_text_lower or "wa.me" in off_text_lower or "dm " in off_text_lower or "chat group" in off_text_lower)
        else 0
    )
    phone_flag = 1.0 if PHONE_RE.search(description) else 0.0
    urgency_count = (
        len(_LC_URGENCY_RE.findall(text_lower))
        if ("urgent" in text_lower or "final" in text_lower or "last" in text_lower or "slot" in text_lower or "seat" in text_lower or "hour" in text_lower or "minute" in text_lower or "expire" in text_lower or "midnight" in text_lower or "tonight" in text_lower or "delay" in text_lower or "immediate" in text_lower or "first" in text_lower or "right away" in text_lower or "act within" in text_lower or "disqualification" in text_lower or "cancelled" in text_lower)
        else 0
    )
    bypass_flag = (
        1.0
        if (("interview" in text_lower or "test" in text_lower or "offer" in text_lower or "resume" in text_lower or "telephonic" in text_lower or "onboarding" in text_lower or "batch" in text_lower) and _LC_BYPASS_INTERVIEW_RE.search(text_lower))
        else 0.0
    )

    # Pillar 5: Linguistic Patterns
    alpha_source = f"{title} {description}"
    upper_count = sum(m.end() - m.start() for m in _UPPER_RUN_RE.finditer(alpha_source))
    lower_count = sum(m.end() - m.start() for m in _LOWER_RUN_RE.finditer(alpha_source))
    uppercase_ratio = float(upper_count / max(upper_count + lower_count, 1))

    punct_curr_count = (
        description.count("!")
        + description.count("₹")
        + description.count("$")
        + description.count("—")
    )
    punctuation_currency_density = float(min(10.0, (punct_curr_count * 100.0) / max(len(description), 1)))

    vague_hits = (
        len(_LC_BOILERPLATE_VAGUE_RE.findall(text_lower))
        if ("synergy" in text_lower or "fortune" in text_lower or "excellence" in text_lower or "kpis" in text_lower or "strategic" in text_lower or "seamless" in text_lower or "satisfaction" in text_lower or "proactive" in text_lower or "industry" in text_lower or "attractive" in text_lower or "ctc" in text_lower or "promotion" in text_lower or "callback" in text_lower or "acceleration" in text_lower or "premier" in text_lower or "confidential" in text_lower or "administrative" in text_lower)
        else 0
    )
    word_count = max(len(description.split()), 1)
    boilerplate_vagueness_ratio = float(min(1.0, (vague_hits * 25.0) / word_count))

    description_char_len = float(len(description))
    tech_tokens = {m.group(0) for m in _LC_CONCRETE_TECH_TOKENS_RE.finditer(text_lower)}
    concrete_tech_token_count = float(len(tech_tokens))
    wire_crypto_upi_flag = (
        1.0
        if (("@" in text_lower or "upi" in text_lower or "trc20" in text_lower or "erc20" in text_lower or "binance" in text_lower or "wire" in text_lower or "western union" in text_lower or "moneygram" in text_lower) and _LC_WIRE_CRYPTO_UPI_RE.search(text_lower))
        else 0.0
    )
    sensitive_pii_request_flag = (
        1.0
        if (("aadhaar" in text_lower or "pan" in text_lower or "ifsc" in text_lower or "passbook" in text_lower or "passport" in text_lower or "otp" in text_lower or "atm" in text_lower) and _LC_SENSITIVE_PII_RE.search(text_lower))
        else 0.0
    )

    return {
        "fee_keyword_count": float(fee_count),
        "fee_with_currency_flag": 1.0 if fee_currency else 0.0,
        "task_deposit_scam_count": float(task_deposit_count),
        "negative_fee_waiver_flag": fee_waiver_flag,
        **id_feats,
        "monthly_comp_inr_norm": round(monthly_comp_norm, 6),
        "unrealistic_high_comp_flag": unrealistic_high,
        "zero_skill_high_pay_interaction": zero_skill_high_pay,
        "guaranteed_income_phrase_count": float(guaranteed_count),
        "modest_or_unpaid_flag": modest_or_unpaid,
        "telegram_whatsapp_count": float(tg_wa_count),
        "phone_in_body_flag": phone_flag,
        "urgency_pressure_count": float(urgency_count),
        "bypass_interview_flag": bypass_flag,
        "uppercase_ratio": round(uppercase_ratio, 6),
        "punctuation_currency_density": round(punctuation_currency_density, 6),
        "boilerplate_vagueness_ratio": round(boilerplate_vagueness_ratio, 6),
        "description_char_len": description_char_len,
        "concrete_tech_token_count": concrete_tech_token_count,
        "wire_crypto_upi_flag": wire_crypto_upi_flag,
        "sensitive_pii_request_flag": sensitive_pii_request_flag,
        "typosquat_brand_flag": id_feats["typosquat_brand_flag"],
    }


def extract_forensic_matrix(records: Iterable[Any]) -> np.ndarray:
    """Vectorized batch conversion of postings into (N, 25) float64 feature matrix."""
    rows: list[list[float]] = []
    for rec in records:
        feats = extract_forensic_features(rec)
        rows.append([feats[name] for name in FEATURE_NAMES])
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# Exact Character-Offset Span Highlighter
# ---------------------------------------------------------------------------

_SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}

_SPAN_RULES: list[tuple[re.Pattern[str], str, str, str, bool]] = [
    # (compiled_pattern, pillar, severity, reason, check_negation)
    (
        FEE_PHRASE_RE,
        "Fee & Financial Trap",
        "critical",
        "Requests an upfront registration, training, deposit, or verification payment from the applicant.",
        True,
    ),
    (
        TASK_DEPOSIT_RE,
        "Fee & Financial Trap",
        "critical",
        "Matches crypto/prepaid merchant task-deposit scam terminology.",
        False,
    ),
    (
        re.compile(r"https?://(?:t\.me|wa\.me)/[^\s<>\"')\]]+", re.IGNORECASE),
        "Off-Platform & Urgency",
        "critical",
        "Redirects applicants to an unverified Telegram or WhatsApp off-platform funnel.",
        False,
    ),
    (
        re.compile(r"\b(?:telegram|whatsapp)\b", re.IGNORECASE),
        "Off-Platform & Urgency",
        "high",
        "Moves recruitment communication onto private messaging apps instead of corporate ATS/email.",
        False,
    ),
    (
        re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|outlook|yahoo|hotmail|proton|rediffmail)\.(?:com|me|in)\b", re.IGNORECASE),
        "Recruiter Identity",
        "high",
        "Uses a free consumer webmail address rather than a verified corporate or academic domain.",
        False,
    ),
    (
        re.compile(
            r"https?://(?!(?:[A-Za-z0-9-]+\.)*notion\.(?:site|so)(?=[/?#:\s]|$))[A-Za-z0-9.-]+\.(?:xyz|top|info|click|site|online|club|work|bid|buzz|icu)(?:/[^\s<>\"')\]]*)?",
            re.IGNORECASE,
        ),
        "Recruiter Identity",
        "high",
        "Links to an application portal hosted on a high-risk / disposable TLD.",
        False,
    ),
    (
        re.compile(r"\b(?:[A-Za-z0-9-]+(?:-careers-portal|-onboarding|-jobsdesk|-fastpay|-urgent|-tasks)\.[A-Za-z]{2,})\b", re.IGNORECASE),
        "Recruiter Identity",
        "critical",
        "Uses a suspicious hyphenated lookalike recruitment domain.",
        False,
    ),
    (
        PHONE_RE,
        "Off-Platform & Urgency",
        "medium",
        "Solicits direct personal phone/WhatsApp contact inside the posting body.",
        False,
    ),
    (
        BYPASS_INTERVIEW_RE,
        "Off-Platform & Urgency",
        "high",
        "Claims technical interviews or standard screening are bypassed for instant offer issuance.",
        False,
    ),
    (
        URGENCY_RE,
        "Off-Platform & Urgency",
        "high",
        "Applies artificial time-pressure or seat-scarcity tactics to rush candidate decisions.",
        False,
    ),
    (
        ZERO_SKILL_RE,
        "Compensation Realism",
        "high",
        "Promises lucrative compensation for zero technical skill or minimal daily tasks.",
        False,
    ),
    (
        GUARANTEED_INCOME_RE,
        "Compensation Realism",
        "high",
        "Uses guaranteed income, daily payout, or confirmed placement promises.",
        False,
    ),
    (
        WIRE_CRYPTO_UPI_RE,
        "Fee & Financial Trap",
        "critical",
        "Solicits direct payment via UPI handle, wire transfer, or crypto wallet.",
        False,
    ),
    (
        SENSITIVE_PII_RE,
        "Fee & Financial Trap",
        "critical",
        "Requests sensitive identity or banking documents (Aadhaar/PAN/IFSC/OTP) during application.",
        False,
    ),
    (
        BOILERPLATE_VAGUE_RE,
        "Linguistic Patterns",
        "medium",
        "Relies on generic corporate buzzwords without concrete deliverables or technical details.",
        False,
    ),
]


_LC_SPAN_RULES: list[tuple[re.Pattern[str], re.Pattern[str], str, str, str, bool]] = [
    (_lc(pat), pat, pillar, severity, reason, check_neg)
    for pat, pillar, severity, reason, check_neg in _SPAN_RULES
]


def extract_highlight_spans(description: str, posting: Any = None) -> list[dict[str, Any]]:
    """Extract non-overlapping, sorted, exact character-offset evidence spans from description."""
    if not description:
        return []

    candidates: list[tuple[int, int, int, int, str, str, str, str]] = []
    desc_len = len(description)
    desc_lower = description.lower()
    use_lc = len(desc_lower) == desc_len
    scan_text = desc_lower if use_lc else description

    for lc_pat, orig_pat, pillar, severity, reason, check_neg in _LC_SPAN_RULES:
        pat_str = orig_pat.pattern
        if "@" in pat_str and "@" not in desc_lower and "upi" not in desc_lower and "wire" not in desc_lower and "trc20" not in desc_lower and "erc20" not in desc_lower and "binance" not in desc_lower:
            continue
        if pat_str.startswith("https?://") and "http" not in desc_lower:
            continue
        if "aadhaar" in pat_str and ("aadhaar" not in desc_lower and "pan" not in desc_lower and "ifsc" not in desc_lower and "passbook" not in desc_lower and "passport" not in desc_lower and "otp" not in desc_lower and "atm" not in desc_lower):
            continue
        if "usdt|" in pat_str and ("usdt" not in desc_lower and "task" not in desc_lower and "crypto" not in desc_lower and "merchant" not in desc_lower and "trc20" not in desc_lower and "binance" not in desc_lower and "review" not in desc_lower and "rating" not in desc_lower and "commission" not in desc_lower):
            continue
        if "telegram|whatsapp" in pat_str and ("telegram" not in desc_lower and "whatsapp" not in desc_lower):
            continue
        if "registration" in pat_str and ("fee" not in desc_lower and "deposit" not in desc_lower and "pay" not in desc_lower and "transfer" not in desc_lower and "aadhaar" not in desc_lower):
            continue
        if "telephonic" in pat_str and ("interview" not in desc_lower and "test" not in desc_lower and "offer" not in desc_lower and "resume" not in desc_lower and "telephonic" not in desc_lower and "onboarding" not in desc_lower and "batch" not in desc_lower):
            continue
        if "homemakers" in pat_str and ("no " not in desc_lower and "smartphone" not in desc_lower and "minutes" not in desc_lower and "copy" not in desc_lower and "homemakers" not in desc_lower and "stream" not in desc_lower and "subscribe" not in desc_lower):
            continue
        if "confirmed" in pat_str and ("guaranteed" not in desc_lower and "confirmed" not in desc_lower and "payout" not in desc_lower and "commission" not in desc_lower and "day one" not in desc_lower and "scales" not in desc_lower and "activation" not in desc_lower and "bonus" not in desc_lower):
            continue
        pat = lc_pat if use_lc else orig_pat
        for m in pat.finditer(scan_text):
            start, end = m.start(), m.end()
            if not (0 <= start < end <= desc_len):
                continue
            if check_neg and (
                _has_sentence_negation_lc(desc_lower, start, end)
                if use_lc
                else _has_sentence_negation(description, start, end)
            ):
                continue
            phrase = description[start:end]
            if not phrase.strip():
                continue
            candidates.append(
                (
                    _SEVERITY_RANK[severity],
                    end - start,
                    start,
                    end,
                    phrase,
                    severity,
                    pillar,
                    reason,
                )
            )

    # Sort by highest severity, then longest span, then earliest start to resolve overlaps
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))

    selected: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for _, _, start, end, phrase, severity, pillar, reason in candidates:
        if any(start < o_end and end > o_start for o_start, o_end in occupied):
            continue
        occupied.append((start, end))
        selected.append(
            {
                "start": start,
                "end": end,
                "phrase": phrase,
                "severity": severity,
                "pillar": pillar,
                "reason": reason,
            }
        )

    selected.sort(key=lambda s: s["start"])
    return selected

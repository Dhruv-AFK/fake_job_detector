import os
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
DATASET_PATH = os.path.join(DATA_DIR, "fake_jobs.csv")
PIPELINE_PATH = os.path.join(MODEL_DIR, "pipeline.pkl")
LEGACY_MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
LEGACY_TFIDF_PATH = os.path.join(MODEL_DIR, "tfidf.pkl")

app = Flask(__name__)
CORS(app)
pipeline = None


def ensure_directories() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def combine_text_fields(record: Dict[str, str]) -> str:
    """Merge all job-posting text fields into one document for vectorization."""
    fields = [
        record.get("title", ""),
        record.get("company_profile", ""),
        record.get("description", ""),
        record.get("requirements", ""),
        record.get("benefits", ""),
    ]
    return " ".join(str(value).strip() for value in fields if str(value).strip())


def _real_company_profiles() -> List[str]:
    return [
        "Acme Analytics builds cloud data platforms for retail and logistics teams across North America.",
        "Northstar Health develops software that helps hospitals coordinate patient operations and staffing.",
        "BrightForge is a Series B infrastructure startup serving more than 8,000 engineering teams worldwide.",
        "Vertex Commerce provides payment optimization tools used by enterprise marketplaces and fintech companies.",
        "BluePeak Systems designs cybersecurity products for regulated industries including healthcare and finance.",
        "Harbor Labs is a product engineering company focused on workflow automation for manufacturing businesses.",
        "SignalPath AI builds ML tooling that helps analysts monitor production models and data quality.",
        "Pioneer Mobility operates a transportation technology platform used by municipal transit agencies.",
    ]


def generate_synthetic_jobs(num_fake: int = 500, num_real: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create realistic synthetic fake and real job postings for first-run training."""
    rng = np.random.default_rng(seed)

    fake_titles = [
        "Online Data Entry Specialist",
        "Work From Home Assistant",
        "Remote Typing Clerk",
        "Home Based Admin Support",
        "Virtual Payment Processing Agent",
        "Part Time Email Response Agent",
        "Remote Personal Assistant",
        "Customer Service Representative Online",
    ]
    fake_description_patterns = [
        "Earn ${pay}/day from home with no experience needed. Limited time offer and instant start available.",
        "Be your own boss and work anywhere. Guaranteed income after a short signup process.",
        "Simple online tasks and copy-paste work. Send your {sensitive} to secure your spot today.",
        "Immediate openings for flexible remote work. No interview required and weekly instant payment.",
        "Join our global expansion team and start receiving money right away after registration.",
    ]
    fake_sensitive_terms = [
        "SSN",
        "bank details",
        "account number",
        "wire transfer information",
        "credit card details",
    ]
    fake_requirements = [
        "None",
        "Basic internet",
        "No experience needed",
        "Must be motivated",
        "Anyone can apply",
        "",
    ]
    fake_benefits = [
        "Unlimited earnings, flexible hours, no boss",
        "Instant payment and work anywhere",
        "Guaranteed income with no cap",
        "Weekly cash bonuses, no experience required",
        "No office, no stress, immediate payout",
    ]

    real_titles = [
        "Senior Data Engineer",
        "Product Manager",
        "DevOps Engineer",
        "Backend Software Engineer",
        "Machine Learning Engineer",
        "Site Reliability Engineer",
        "Technical Program Manager",
        "Security Analyst",
        "Frontend Engineer",
        "Senior Software Engineer",
    ]
    real_company_profiles = _real_company_profiles()
    real_desc_templates = [
        "You will join the {team} team to design and maintain {systems}. The role partners with product, design, and platform engineers to ship reliable features.",
        "This position owns {systems} and collaborates with cross-functional stakeholders in a structured sprint process. You will mentor peers and improve engineering standards.",
        "The team is responsible for {systems}. You will contribute to architecture reviews, incident response, and feature delivery across a modern cloud stack.",
        "You will build and operate {systems}, work closely with managers and designers, and help define the technical roadmap for the next 12 months.",
    ]
    real_teams = [
        "platform",
        "growth engineering",
        "data infrastructure",
        "payments",
        "developer experience",
        "backend services",
        "security operations",
    ]
    real_systems = [
        "scalable APIs on Python, Go, and PostgreSQL",
        "Kubernetes-based deployment workflows and observability tooling",
        "batch and streaming pipelines using Spark, Airflow, and warehouse models",
        "internal services powering billing, authentication, and audit logging",
        "customer-facing product features backed by Redis and event-driven systems",
    ]
    real_requirements = [
        "3+ years experience with Python or Go, SQL, REST APIs, and cloud infrastructure",
        "5+ years in software engineering, strong system design, PostgreSQL, Redis, and CI/CD experience",
        "Experience with Kubernetes, Terraform, AWS, and production incident response",
        "Background in product delivery, stakeholder communication, analytics, and experimentation",
        "Strong knowledge of distributed systems, testing practices, and code review standards",
    ]
    real_benefits = [
        "Competitive salary $120k-$150k, health/dental/vision, 401k match, PTO, remote-friendly",
        "Salary range $140k-$175k, equity, annual bonus, health insurance, wellness stipend",
        "Comprehensive medical coverage, paid parental leave, 401k, learning budget, home office support",
        "Base salary $150k-$180k, performance bonus, paid time off, commuter support, life insurance",
    ]

    rows = []

    for _ in range(num_fake):
        pay = int(rng.integers(200, 900))
        desc_template = rng.choice(fake_description_patterns)
        description = desc_template.format(pay=pay, sensitive=rng.choice(fake_sensitive_terms))
        if rng.random() > 0.55:
            description += " No interview, no background check, and limited spots available."
        company_profile = "" if rng.random() > 0.2 else "Fast-growing global outsourcing company."
        requirements = rng.choice(fake_requirements)
        benefits = rng.choice(fake_benefits)
        rows.append(
            {
                "title": rng.choice(fake_titles),
                "company_profile": company_profile,
                "description": description,
                "requirements": requirements,
                "benefits": benefits,
                "fraudulent": 1,
            }
        )

    for _ in range(num_real):
        description = rng.choice(real_desc_templates).format(
            team=rng.choice(real_teams), systems=rng.choice(real_systems)
        )
        description += " The role includes collaboration with QA, product managers, and engineering leadership."
        rows.append(
            {
                "title": rng.choice(real_titles),
                "company_profile": rng.choice(real_company_profiles),
                "description": description,
                "requirements": rng.choice(real_requirements),
                "benefits": rng.choice(real_benefits),
                "fraudulent": 0,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def load_or_generate_dataset(dataset_path: str = DATASET_PATH) -> pd.DataFrame:
    """Read dataset from disk when available; otherwise synthesize and persist it."""
    ensure_directories()
    if os.path.exists(dataset_path):
        return pd.read_csv(dataset_path)

    df = generate_synthetic_jobs()
    df.to_csv(dataset_path, index=False)
    return df


def build_pipeline() -> Pipeline:
    """Create the TF-IDF + Logistic Regression text-classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    stop_words="english",
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, C=1.0)),
        ]
    )


def load_legacy_pipeline() -> Pipeline:
    """Reconstruct a pipeline when separate legacy model/vectorizer files are present."""
    vectorizer = joblib.load(LEGACY_TFIDF_PATH)
    classifier = joblib.load(LEGACY_MODEL_PATH)
    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ]
    )


def train_pipeline(dataset: pd.DataFrame) -> Pipeline:
    """Train the model, print startup metrics, and persist the fitted pipeline."""
    dataset = dataset.fillna("")
    texts = dataset.apply(combine_text_fields, axis=1)
    labels = dataset["fraudulent"].astype(int)

    # Split the generated documents into train/test sets to measure generalization.
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Fit the text vectorizer and logistic regression classifier as one pipeline.
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluate on the holdout set so startup logs expose basic model quality.
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Startup model accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(classification_report(y_test, predictions, target_names=["Real", "Fake"]))

    joblib.dump(pipeline, PIPELINE_PATH)
    return pipeline


def load_pipeline() -> Pipeline:
    """Load the saved pipeline or auto-train it on first run."""
    ensure_directories()
    if os.path.exists(PIPELINE_PATH):
        return joblib.load(PIPELINE_PATH)

    if os.path.exists(LEGACY_MODEL_PATH) and os.path.exists(LEGACY_TFIDF_PATH):
        return load_legacy_pipeline()

    dataset = load_or_generate_dataset()
    return train_pipeline(dataset)


def initialize_pipeline() -> Pipeline:
    """Load the global model once so routes can reuse the same fitted pipeline."""
    global pipeline
    if pipeline is None:
        pipeline = load_pipeline()
        print("Model loaded. Starting server at http://localhost:5000")
    return pipeline


def analyze_signals(payload: Dict[str, str]) -> List[str]:
    """Generate lightweight heuristic explanations to surface suspicious patterns to the UI."""
    signals = []
    company_profile = payload.get("company_profile", "").strip()
    description = payload.get("description", "").lower()
    requirements = payload.get("requirements", "").lower().strip()
    benefits = payload.get("benefits", "").lower()
    combined = combine_text_fields(payload).lower()

    suspicious_terms = [
        "ssn",
        "bank details",
        "account number",
        "wire transfer",
        "credit card",
        "personal info",
    ]
    unrealistic_terms = [
        "earn $",
        "guaranteed income",
        "instant payment",
        "unlimited earnings",
        "no boss",
        "limited time offer",
        "work anywhere",
    ]

    if not company_profile:
        signals.append("Vague or missing company information")
    if any(term in combined for term in unrealistic_terms):
        signals.append("Unrealistic salary or benefits")
    if not requirements or requirements in {"none", "basic internet", "anyone can apply"}:
        signals.append("Generic, template-like description")
    if any(term in description for term in suspicious_terms):
        signals.append("Requests for personal or financial information")
    if "no experience needed" in combined:
        signals.append("Low-friction hiring language with minimal screening")
    if "salary" in benefits and "$" in benefits and company_profile:
        signals.append("Detailed compensation and standard benefits listed")
    if company_profile and len(company_profile.split()) >= 8:
        signals.append("Company profile includes concrete business context")
    if requirements and any(char.isdigit() for char in requirements):
        signals.append("Requirements mention specific experience or technical expectations")

    if not signals:
        signals.append("Clear role scope and standard employment details")
    if len(signals) == 1:
        signals.append("Posting includes enough detail to resemble a standard hiring process")

    return signals[:3]


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": initialize_pipeline() is not None})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        model = initialize_pipeline()
        payload = request.get_json(silent=True)
        if not payload:
            return jsonify({"error": "Invalid or missing JSON body."}), 400

        title = str(payload.get("title", "")).strip()
        description = str(payload.get("description", "")).strip()
        if not title or not description:
            return (
                jsonify({"error": "Both 'title' and 'description' are required fields."}),
                400,
            )

        prepared = {
            "title": title,
            "company_profile": str(payload.get("company_profile", "")).strip(),
            "description": description,
            "requirements": str(payload.get("requirements", "")).strip(),
            "benefits": str(payload.get("benefits", "")).strip(),
        }

        text = combine_text_fields(prepared)
        probabilities = model.predict_proba([text])[0]
        predicted_label = int(np.argmax(probabilities))

        real_probability = float(probabilities[0])
        fake_probability = float(probabilities[1])
        label = "Fake" if predicted_label == 1 else "Real"
        confidence = fake_probability if label == "Fake" else real_probability

        return jsonify(
            {
                "label": label,
                "confidence": round(confidence, 4),
                "probabilities": {
                    "real": round(real_probability, 4),
                    "fake": round(fake_probability, 4),
                },
                "signals": analyze_signals(prepared),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    initialize_pipeline()
    app.run(debug=True, host="0.0.0.0", port=5000)

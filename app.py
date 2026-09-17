"""
Arixa BIS AI Assistant — Flask Website
----------------------------------------
This file turns the terminal-based BIS AI Assistant into a website.
All the AI logic (product lookup, verification, FAQs, flowcharts) is
the SAME as before — this version adds:
  - Continuous chat history (kept in the browser session, so refresh
    keeps your conversation; "Clear chat" starts fresh)
  - Flowchart answers return structured step data so the page can
    render a real box-and-arrow diagram (not just plain text)
"""

import os
import secrets
import pandas as pd
from groq import Groq
from flask import Flask, render_template, request, session, jsonify
from dotenv import load_dotenv

# Loads variables from a local .env file (if present) into the
# environment. On PythonAnywhere this does nothing — those variables
# come from the Web tab's Environment Variables panel instead, and
# load_dotenv() finding no .env file there is expected and harmless.
load_dotenv()

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(SCRIPT_DIR, "bis_data.csv")
LICENSES_FILE = os.path.join(SCRIPT_DIR, "verification_registry.csv")
MODEL_NAME = "openai/gpt-oss-120b"

# GROQ_API_KEY must come from the environment (.env locally, or the
# PythonAnywhere "Environment Variables" panel when deployed). No
# hardcoded fallback on purpose — a key baked into the code is a key
# that leaks the moment this file is shared, screenshotted, or pushed
# to GitHub. If this raises an error, set GROQ_API_KEY and try again.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set. Create a .env file (see .env.example) "
        "or set it in your PythonAnywhere Web tab's Environment Variables."
    )
client = Groq(api_key=GROQ_API_KEY)
preferred_language = "the same language and script the user is typing in"

FAQ_DATABASE = {
    "consumer complaint": (
        "You can file a consumer complaint against a BIS-certified product "
        "through the CPGRAMS portal (pgportal.gov.in) or BIS's own grievance "
        "cell. Keep the product's ISI/CRS license number and proof of "
        "purchase handy when filing."
    ),
    "standards club": (
        "BIS Standards Clubs are formed in schools and colleges to build "
        "awareness about quality and standardisation among students. "
        "Institutions can register for one through the BIS website."
    ),
    "isi mark meaning": (
        "The ISI mark certifies that a product conforms to an Indian "
        "Standard set by BIS, covering safety, quality, and performance "
        "requirements for that product category."
    ),
    "hallmark meaning": (
        "A BIS Hallmark certifies the purity/fineness of gold or silver "
        "jewellery, verified through BIS-recognised Assaying & Hallmarking "
        "centres."
    ),
}

BIS_INFO_TRIGGER_WORDS = [
    "logo", "history", "itihas", "jankari", "information", "info",
    "about", "kya hai", "kya h", "kaun", "founded", "sthapna",
    "kab bana", "kab bani", "establish", "background", "parichay",
]


def is_bis_org_query(user_query):
    q = user_query.lower()
    if "bis" not in q:
        return False
    return any(word in q for word in BIS_INFO_TRIGGER_WORDS)


# ---------------------------------------------------------
# Data
# ---------------------------------------------------------

def load_data():
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(f"bis_data.csv not found at {CSV_FILE}")
    return pd.read_csv(CSV_FILE)


def load_licenses():
    if not os.path.exists(LICENSES_FILE):
        return pd.DataFrame(columns=["License No.", "Product", "Standard No.", "Status", "Manufacturer"])
    return pd.read_csv(LICENSES_FILE)


PRODUCT_DATA = load_data()
LICENSES_DATA = load_licenses()


# ---------------------------------------------------------
# Intent Handling
# ---------------------------------------------------------

def classify_intent(user_query):
    prompt = (
        f"Classify this user message into exactly one category:\n"
        f"PRODUCT = describing/naming a physical product to find its "
        f"standard, certification, or testing info.\n"
        f"FLOWCHART = explicitly asks for a flowchart, diagram, or process "
        f"steps about BIS procedures.\n"
        f"VERIFY = asks to verify/check if a hallmark, ISI mark, or "
        f"license/registration number is genuine or valid.\n"
        f"FAQ = asks about consumer complaints, Standards Clubs, what ISI "
        f"mark or Hallmark means, or similar general BIS knowledge "
        f"questions (not a specific product).\n"
        f"GENERAL = greetings, thanks, language change requests, small "
        f"talk, or questions about BIS itself as an organization. 'BIS' "
        f"always means Bureau of Indian Standards — never a product.\n\n"
        f"Message: '{user_query}'\n\n"
        f"Reply with ONLY one word: PRODUCT, FLOWCHART, VERIFY, FAQ, or GENERAL."
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip().upper()


def handle_general_message(user_query):
    global preferred_language

    lang_check_prompt = (
        f"Does this message ask to change the reply language? "
        f"Message: '{user_query}'\n"
        f"If yes, reply with ONLY the language name. If no, reply ONLY: NO"
    )
    lang_response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": lang_check_prompt}],
    )
    detected_language = lang_response.choices[0].message.content.strip()

    if detected_language.upper() != "NO":
        preferred_language = detected_language
        return f"Sure! I'll reply in {detected_language} from now on. How can I help you with BIS standards?"

    prompt = (
        f"You are a friendly assistant for BIS (Bureau of Indian Standards) queries. "
        f"Reply briefly in {preferred_language}.\n"
        f"User message: '{user_query}'"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def generate_flowchart_answer(user_query):
    """
    Returns (summary_text, steps_list, title). steps_list is a plain
    list of short step strings — the template turns this into a real
    box-and-arrow diagram in HTML/CSS.
    """
    steps_prompt = (
        f"Break this BIS process into 3-6 short steps (3-6 words each), "
        f"in order. Reply with ONLY the steps separated by '|'.\n\n"
        f"Question: '{user_query}'"
    )
    steps_response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": steps_prompt}],
    )
    raw_steps = steps_response.choices[0].message.content.strip()
    steps = [s.strip() for s in raw_steps.split("|") if s.strip()]

    title_prompt = (
        f"Give a short 4-8 word title (no punctuation) for a diagram "
        f"answering this BIS-related question, in {preferred_language}.\n"
        f"Question: '{user_query}'"
    )
    title_response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": title_prompt}],
    )
    diagram_title = title_response.choices[0].message.content.strip()

    summary_prompt = (
        f"In 1-2 short sentences, in {preferred_language}, summarize this "
        f"process for the user (a diagram of the steps is shown separately):"
        f"\nQuestion: '{user_query}'\nSteps: {', '.join(steps)}"
    )
    summary_response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": summary_prompt}],
    )
    summary = summary_response.choices[0].message.content.strip()

    return summary, steps, diagram_title


def handle_faq(user_query):
    query_lower = user_query.lower()
    for keyword, answer in FAQ_DATABASE.items():
        if keyword in query_lower or all(word in query_lower for word in keyword.split()):
            return answer

    prompt = (
        f"Answer this general BIS (Bureau of Indian Standards) FAQ "
        f"question briefly and accurately, in {preferred_language}. "
        f"If not fully certain, say so and suggest checking bis.gov.in.\n\n"
        f"Question: '{user_query}'"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def extract_license_number(user_query):
    prompt = (
        f"Extract ONLY the license, registration, or certification number "
        f"mentioned in this message. Reply with ONLY the number/code. "
        f"If none present, reply exactly: NONE\n\nMessage: '{user_query}'"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def handle_verification(user_query):
    license_no = extract_license_number(user_query)
    disclaimer = (
        "\n\n(Note: this checks a small SAMPLE registry built for this demo — "
        "a production version would verify live against BIS's official "
        "Manak Online / CRS database.)"
    )

    if license_no == "NONE" or LICENSES_DATA.empty:
        return "Please share the license or registration number you'd like to verify (e.g. 'verify CML/9000000')." + disclaimer

    match = LICENSES_DATA[LICENSES_DATA["License No."].str.lower() == license_no.lower()]

    if match.empty:
        return (
            f"'{license_no}' was not found in our sample registry. Please "
            f"cross-check on the official BIS CRS/Manak Online portal." + disclaimer
        )

    row = match.iloc[0]
    return (
        f"License {license_no} — Status: {row['Status']}\n"
        f"Product: {row['Product']}\nStandard: {row['Standard No.']}\n"
        f"Manufacturer: {row['Manufacturer']}" + disclaimer
    )


def identify_product(user_query, product_list):
    prompt = (
        f"User query: '{user_query}'\n"
        f"From this list of products: {', '.join(product_list)}\n"
        f"Which single product matches best? Only match if clearly "
        f"referring to that product — never match on partial spelling "
        f"similarity alone. Reply with ONLY the exact product name. "
        f"If nothing genuinely matches, reply exactly: NO_MATCH"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def get_product_details(product_name, data):
    match = data[data["Product"].str.lower() == product_name.lower()]
    if match.empty:
        return None
    return match.iloc[0]


def get_licensing_procedure(details):
    if "Licensing Procedure" in details.index and pd.notna(details["Licensing Procedure"]):
        return str(details["Licensing Procedure"])
    prompt = (
        f"In 2-3 short sentences, describe the general BIS licensing "
        f"procedure for '{details['Product']}' under the "
        f"'{details['Scheme']}' scheme. Reply in {preferred_language}."
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def get_related_standards(details):
    if "Related Standards" in details.index and pd.notna(details["Related Standards"]):
        return str(details["Related Standards"])
    prompt = (
        f"In 1-2 short sentences, name 1-3 Indian Standards commonly "
        f"related to '{details['Standard No.']}' for '{details['Product']}'. "
        f"Reply in {preferred_language}."
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def generate_friendly_answer(user_query, details, licensing_procedure, related_standards):
    prompt = (
        f"A user asked: '{user_query}'\n"
        f"Product: {details['Product']}\nStandard No.: {details['Standard No.']}\n"
        f"Scheme: {details['Scheme']}\nTesting: {details['Testing']}\n"
        f"Licensing Procedure: {licensing_procedure}\n"
        f"Related Standards: {related_standards}\n\n"
        f"Write a short, friendly response (3-4 sentences) in "
        f"{preferred_language}, summarizing this for the user."
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def general_fallback_answer(user_query):
    prompt = (
        f"You are a helpful assistant for BIS-related queries. Answer "
        f"this using your general knowledge. Reply briefly in "
        f"{preferred_language}.\n\nQuestion: '{user_query}'"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------
# Main Pipeline (same logic as the terminal version)
# ---------------------------------------------------------

def get_bis_assistance(user_query):
    """
    Returns a dict:
      {"text": str, "diagram": {"title": str, "steps": [str, ...]} or None,
       "show_logo": bool}
    so the web page can render a real box diagram (and a BIS-style
    badge/logo graphic) for flowchart / BIS-org answers, not just text.
    """
    # BIS org overview (logo/history) — show the logo badge + the
    # certification-process diagram directly, regardless of how the
    # LLM classifies intent.
    if is_bis_org_query(user_query):
        text = handle_general_message(user_query)
        diagram = {
            "title": "BIS Certification Process",
            "steps": [
                "Apply on BIS portal (Manak Online)",
                "Sample sent for lab testing",
                "Factory / quality inspection",
                "License / certification granted",
                "Periodic surveillance & renewal",
            ],
        }
        return {"text": text, "diagram": diagram, "show_logo": True}

    intent = classify_intent(user_query)

    if intent == "FLOWCHART":
        summary, steps, title = generate_flowchart_answer(user_query)
        diagram = {"title": title, "steps": steps} if steps else None
        return {"text": summary, "diagram": diagram}

    if intent == "VERIFY":
        return {"text": handle_verification(user_query), "diagram": None}

    if intent == "FAQ":
        return {"text": handle_faq(user_query), "diagram": None}

    if intent == "GENERAL":
        return {"text": handle_general_message(user_query), "diagram": None}

    # PRODUCT intent
    product_list = PRODUCT_DATA["Product"].tolist()
    matched_product = identify_product(user_query, product_list)

    if matched_product == "NO_MATCH":
        return {"text": general_fallback_answer(user_query), "diagram": None}

    details = get_product_details(matched_product, PRODUCT_DATA)
    if details is None:
        return {"text": general_fallback_answer(user_query), "diagram": None}

    licensing_procedure = get_licensing_procedure(details)
    related_standards = get_related_standards(details)
    text = generate_friendly_answer(user_query, details, licensing_procedure, related_standards)

    diagram = {
        "title": f"{details['Product']} — Certification Path",
        "steps": [
            f"Product: {details['Product']}",
            f"Standard: {details['Standard No.']}",
            f"Scheme: {details['Scheme']}",
            str(details["Testing"]),
            "Licensing Procedure",
            "Certification Granted",
        ],
    }
    return {"text": text, "diagram": diagram}


# ---------------------------------------------------------
# Flask Web App
# ---------------------------------------------------------

app = Flask(__name__)
# Needed so Flask can sign the session cookie that stores chat history.
# For a real deployment, set this from an environment variable instead.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(16))


def _answer_and_save(query):
    """Run the assistant on a query and append the turn to session history.
    Shared by both the JSON endpoint (used by the JS chat) and the plain
    form fallback (used if JavaScript is off)."""
    result = get_bis_assistance(query)
    turn = {
        "query": query,
        "answer": result["text"],
        "diagram": result["diagram"],
        "show_logo": result.get("show_logo", False),
    }
    history = session.get("chat_history", [])
    history.append(turn)
    session["chat_history"] = history
    session.modified = True
    return turn


@app.route("/", methods=["GET", "POST"])
def home():
    if "chat_history" not in session:
        session["chat_history"] = []

    if request.method == "POST":
        # Fallback path for when JavaScript is disabled — the JS chat
        # normally talks to /ask instead and never triggers this branch.
        query = request.form.get("query", "").strip()
        if query:
            _answer_and_save(query)

    return render_template("index.html", chat_history=session.get("chat_history", []))


@app.route("/ask", methods=["POST"])
def ask():
    """JSON endpoint used by the live chat UI — no page reload."""
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "empty_query"}), 400
    turn = _answer_and_save(query)
    return jsonify(turn)


@app.route("/clear", methods=["POST"])
def clear_chat():
    session["chat_history"] = []
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify({"ok": True})
    return render_template("index.html", chat_history=[])


if __name__ == "__main__":
    app.run(debug=True)


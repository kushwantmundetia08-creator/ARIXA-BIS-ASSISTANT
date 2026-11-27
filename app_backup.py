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
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
load_dotenv(dotenv_path=env_path)

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(SCRIPT_DIR, "bis_data.csv")
LICENSES_FILE = os.path.join(SCRIPT_DIR, "verification_registry.csv")
LABS_FILE = os.path.join(SCRIPT_DIR, "bis_labs.csv")
FSSAI_FILE = os.path.join(SCRIPT_DIR, "fssai_data.csv")
FSSAI_LABS_FILE = os.path.join(SCRIPT_DIR, "fssai_labs.csv")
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


FSSAI_LAB_WORDS = ["fssai", "food lab", "food testing", "food safety lab", "khana", "khaane"]


def is_fssai_lab_query(user_query):
    """True when a LABS-type question is about FSSAI / food testing
    instead of BIS labs, so we can show FSSAI locations on the map."""
    q = user_query.lower()
    return any(w in q for w in FSSAI_LAB_WORDS)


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


def load_labs():
    """
    Loads the BIS-recognised labs list. Names/cities are sourced from
    BIS's own published lab-recognition lists; latitude/longitude are
    CITY-CENTER approximations (BIS does not publish exact street
    addresses), so "nearest lab" results point to the right city, not
    a pinpoint street address.
    """
    if not os.path.exists(LABS_FILE):
        return pd.DataFrame(columns=["Lab Name", "City", "State", "Latitude", "Longitude"])
    return pd.read_csv(LABS_FILE)


def load_fssai():
    """
    Loads the FSSAI (Food Safety and Standards Authority of India)
    product dataset — a SEPARATE regulator from BIS, covering food
    businesses and food products. Same CSV-lookup pattern as
    load_data(), kept as its own file/table on purpose: a product can
    legitimately need BOTH a BIS mark (e.g. IS 14543 for packaged
    water) AND an FSSAI license, and mixing the two tables would make
    that harder to represent cleanly.
    """
    if not os.path.exists(FSSAI_FILE):
        return pd.DataFrame(columns=[
            "Product", "License Category", "Applicable Regulation",
            "Requirements", "Licensing Procedure", "Related Regulations",
        ])
    return pd.read_csv(FSSAI_FILE)


def load_fssai_labs():
    """
    FSSAI offices (HQ, regional, branch) and FSSAI/referral food
    laboratories. Latitude/longitude are CITY-LEVEL approximations,
    same as the BIS labs list, so results point to the right city,
    not a pinpoint street address.
    """
    if not os.path.exists(FSSAI_LABS_FILE):
        return pd.DataFrame(columns=[
            "Name", "Type", "City", "State", "Latitude", "Longitude", "Address", "Note",
        ])
    return pd.read_csv(FSSAI_LABS_FILE).fillna("")


PRODUCT_DATA = load_data()
LICENSES_DATA = load_licenses()
LABS_DATA = load_labs()
FSSAI_DATA = load_fssai()
FSSAI_LABS_DATA = load_fssai_labs()


# ---------------------------------------------------------
# Intent Handling
# ---------------------------------------------------------

def classify_intent(user_query, context=""):
    prompt = (
        f"Classify this user message into exactly one category:\n"
        f"PRODUCT = describing/naming a physical product (including food "
        f"products) to find its standard, certification, license, or "
        f"testing info.\n"
        f"FLOWCHART = explicitly asks for a flowchart, diagram, or process "
        f"steps about BIS procedures.\n"
        f"VERIFY = asks to verify/check if a hallmark, ISI mark, or "
        f"license/registration number is genuine or valid.\n"
        f"LABS = asks to find/locate a nearby BIS-recognised testing lab, "
        f"or an FSSAI office / food testing lab, or asks for a "
        f"map/route/directions to a lab or office.\n"
        f"FAQ = asks about consumer complaints, Standards Clubs, what ISI "
        f"mark or Hallmark means, or similar general BIS knowledge "
        f"questions (not a specific product).\n"
        f"GENERAL = greetings, thanks, language change requests, small "
        f"talk, questions about BIS itself as an organization, or a "
        f"short follow-up question that only makes sense together with "
        f"the recent conversation below (e.g. 'can you tell me the "
        f"number' right after a phone number was mentioned). 'BIS' "
        f"always means Bureau of Indian Standards — never a product.\n\n"
        f"{('Recent conversation (for context only):' + chr(10) + context + chr(10) + chr(10)) if context else ''}"
        f"Message: '{user_query}'\n\n"
        f"Reply with ONLY one word: PRODUCT, FLOWCHART, VERIFY, LABS, FAQ, or GENERAL."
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


def handle_faq(user_query, context=""):
    query_lower = user_query.lower()
    for keyword, answer in FAQ_DATABASE.items():
        if keyword in query_lower or all(word in query_lower for word in keyword.split()):
            return answer

    prompt = (
        f"Answer this general BIS (Bureau of Indian Standards) FAQ "
        f"question briefly and accurately, in {preferred_language}. "
        f"If not fully certain, say so and suggest checking bis.gov.in.\n\n"
        f"{('Recent conversation (for context only):' + chr(10) + context + chr(10) + chr(10)) if context else ''}"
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


# ---------------------------------------------------------
# FSSAI (food products) — separate regulator, same lookup pattern
# ---------------------------------------------------------

def identify_fssai_product(user_query, product_list):
    """Same approach as identify_product(), but matched against the
    FSSAI food-product list instead of the BIS list."""
    if not product_list:
        return "NO_MATCH"
    prompt = (
        f"User query: '{user_query}'\n"
        f"From this list of FOOD products: {', '.join(product_list)}\n"
        f"Which single product matches best? Only match if clearly "
        f"referring to that food product — never match on partial "
        f"spelling similarity alone. Reply with ONLY the exact product "
        f"name. If nothing genuinely matches, reply exactly: NO_MATCH"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def generate_fssai_friendly_answer(user_query, details):
    prompt = (
        f"A user asked: '{user_query}'\n"
        f"Food Product: {details['Product']}\n"
        f"FSSAI License Category: {details['License Category']}\n"
        f"Applicable Regulation: {details['Applicable Regulation']}\n"
        f"Requirements: {details['Requirements']}\n"
        f"Licensing Procedure: {details['Licensing Procedure']}\n"
        f"Related Regulations: {details['Related Regulations']}\n"
        f"BIS Link: {details['BIS Product Link'] if 'BIS Product Link' in details.index else ''}\n"
        f"Risk Category: {details['Risk Category'] if 'Risk Category' in details.index else ''}\n\n"
        f"Write a short, friendly response (3-4 sentences) in "
        f"{preferred_language}, summarizing this for the user. "
        f"If the Related Regulations mention a BIS standard, say whether "
        f"it is mandatory or only voluntary exactly as written there "
        f"(for packaged drinking water, BIS certification is no longer "
        f"mandatory; FSSAI licence and the compulsory testing scheme "
        f"apply). Do not add any rule that is not in the data above."
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------
# Nearby Labs (location-based)
# ---------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points, in kilometers."""
    from math import radians, sin, cos, sqrt, atan2
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def find_nearest_labs(user_lat, user_lon, top_n=5, lab_type="bis"):
    """
    Returns the top_n nearest places to (user_lat, user_lon) as a list of
    dicts, sorted by distance. lab_type="bis" uses the BIS-recognised labs
    list; lab_type="fssai" uses FSSAI offices and food labs (each result
    also carries "type" and "address"). Distances/coordinates are
    approximate — good for "which city to head towards", not for
    turn-by-turn precision.
    """
    results = []
    if lab_type == "fssai":
        if FSSAI_LABS_DATA.empty:
            return []
        for _, row in FSSAI_LABS_DATA.iterrows():
            dist = haversine_km(user_lat, user_lon, row["Latitude"], row["Longitude"])
            results.append({
                "name": row["Name"],
                "city": row["City"],
                "state": row["State"],
                "lat": row["Latitude"],
                "lon": row["Longitude"],
                "type": row["Type"],
                "address": row["Address"],
                "distance_km": round(dist, 1),
            })
    else:
        if LABS_DATA.empty:
            return []
        for _, row in LABS_DATA.iterrows():
            dist = haversine_km(user_lat, user_lon, row["Latitude"], row["Longitude"])
            results.append({
                "name": row["Lab Name"],
                "city": row["City"],
                "state": row["State"],
                "lat": row["Latitude"],
                "lon": row["Longitude"],
                "distance_km": round(dist, 1),
            })
    results.sort(key=lambda r: r["distance_km"])
    return results[:top_n]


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


def generate_friendly_answer(user_query, details, licensing_procedure, related_standards, fssai_details=None):
    fssai_part = ""
    if fssai_details is not None:
        fssai_part = (
            f"\nThis is also a food product regulated by FSSAI. FSSAI data "
            f"(use ONLY this, do not add other rules):\n"
            f"FSSAI License Category: {fssai_details['License Category']}\n"
            f"FSSAI Requirements: {fssai_details['Requirements']}\n"
            f"Related Regulations: {fssai_details['Related Regulations']}\n"
            f"Mention the FSSAI requirement briefly in one extra sentence, "
            f"and state clearly whether BIS is mandatory or voluntary for "
            f"this product according to the FSSAI data above.\n"
        )
    prompt = (
        f"A user asked: '{user_query}'\n"
        f"Product: {details['Product']}\nStandard No.: {details['Standard No.']}\n"
        f"Scheme: {details['Scheme']}\nTesting: {details['Testing']}\n"
        f"Licensing Procedure: {licensing_procedure}\n"
        f"Related Standards: {related_standards}\n"
        f"{fssai_part}\n"
        f"Write a short, friendly response (3-5 sentences) in "
        f"{preferred_language}, summarizing this for the user."
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def get_fssai_for_bis_product(bis_product_name):
    """Food items such as packaged water, ghee or biscuits appear in
    BOTH datasets. fssai_data.csv has a 'BIS Product Link' column that
    holds the matching bis_data.csv product name, so a BIS answer can
    also show the FSSAI side. Returns a row or None."""
    if FSSAI_DATA.empty or "BIS Product Link" not in FSSAI_DATA.columns:
        return None
    match = FSSAI_DATA[FSSAI_DATA["BIS Product Link"].fillna("").str.lower() == bis_product_name.lower()]
    return None if match.empty else match.iloc[0]


def general_fallback_answer(user_query, context=""):
    prompt = (
        f"You are a helpful assistant for BIS-related queries. Answer "
        f"this using your general knowledge. Reply briefly in "
        f"{preferred_language}.\n\n"
        f"{('Recent conversation (use this to understand short/ambiguous follow-ups):' + chr(10) + context + chr(10) + chr(10)) if context else ''}"
        f"Question: '{user_query}'"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------
# Main Pipeline (same logic as the terminal version)
# ---------------------------------------------------------

def get_bis_assistance(user_query, context=""):
    """
    Returns a dict:
      {"text": str, "diagram": {"title": str, "steps": [str, ...]} or None,
       "show_logo": bool}
    so the web page can render a real box diagram (and a BIS-style
    badge/logo graphic) for flowchart / BIS-org answers, not just text.

    `context` is a short string built from the last couple of turns
    (see _answer_and_save) so short follow-ups like "can you tell me
    the number" can be understood instead of confusing the assistant.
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

    intent = classify_intent(user_query, context)

    if intent == "FLOWCHART":
        summary, steps, title = generate_flowchart_answer(user_query)
        diagram = {"title": title, "steps": steps} if steps else None
        return {"text": summary, "diagram": diagram}

    if intent == "VERIFY":
        return {"text": handle_verification(user_query), "diagram": None}

    if intent == "LABS":
        # We don't have the user's location yet — the frontend must
        # ask the browser for it, then call /nearby-labs separately
        # (passing lab_type so it shows BIS labs or FSSAI offices/labs).
        lab_type = "fssai" if is_fssai_lab_query(user_query) else "bis"
        what = "FSSAI offices and food testing labs" if lab_type == "fssai" else "BIS-recognised labs"
        return {
            "text": (
                f"Sure! To find {what} near you, please share "
                f"your location — I'll show the closest ones on a map."
            ),
            "diagram": None,
            "request_location": True,
            "lab_type": lab_type,
        }

    if intent == "FAQ":
        return {"text": handle_faq(user_query, context), "diagram": None}

    if intent == "GENERAL":
        return {"text": handle_general_message(user_query), "diagram": None}

    # PRODUCT intent — try BIS first, then FSSAI (food products), then
    # fall back to a general answer if neither dataset has a match.
    product_list = PRODUCT_DATA["Product"].tolist()
    matched_product = identify_product(user_query, product_list)

    if matched_product == "NO_MATCH":
        fssai_list = FSSAI_DATA["Product"].tolist() if not FSSAI_DATA.empty else []
        matched_fssai = identify_fssai_product(user_query, fssai_list)

        if matched_fssai != "NO_MATCH":
            fssai_details = get_product_details(matched_fssai, FSSAI_DATA)
            if fssai_details is not None:
                text = generate_fssai_friendly_answer(user_query, fssai_details)
                diagram = {
                    "title": f"{fssai_details['Product']} — FSSAI Compliance",
                    "steps": [
                        f"Product: {fssai_details['Product']}",
                        f"License: {fssai_details['License Category']}",
                        f"Regulation: {fssai_details['Applicable Regulation']}",
                        str(fssai_details["Requirements"]),
                        "Licensing Procedure",
                        "FSSAI License Granted",
                    ],
                }
                return {"text": text, "diagram": diagram}

        return {"text": general_fallback_answer(user_query, context), "diagram": None}

    details = get_product_details(matched_product, PRODUCT_DATA)
    if details is None:
        return {"text": general_fallback_answer(user_query, context), "diagram": None}

    licensing_procedure = get_licensing_procedure(details)
    related_standards = get_related_standards(details)
    fssai_details = get_fssai_for_bis_product(details["Product"])
    text = generate_friendly_answer(user_query, details, licensing_procedure, related_standards, fssai_details)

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


def _build_context(history, max_turns=2):
    """Turns the last `max_turns` Q&A pairs into a short text block the
    LLM can use to resolve ambiguous follow-ups (e.g. 'the number' after
    a phone number was just given). Kept short on purpose — only recent
    turns, not the whole conversation — to stay fast and cheap."""
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = []
    for turn in recent:
        lines.append(f"User: {turn['query']}")
        lines.append(f"Assistant: {turn['answer']}")
    return "\n".join(lines)


def _answer_and_save(query):
    """Run the assistant on a query and append the turn to session history.
    Shared by both the JSON endpoint (used by the JS chat) and the plain
    form fallback (used if JavaScript is off)."""
    history = session.get("chat_history", [])
    context = _build_context(history)
    result = get_bis_assistance(query, context)
    turn = {
        "query": query,
        "answer": result["text"],
        "diagram": result["diagram"],
        "show_logo": result.get("show_logo", False),
        "request_location": result.get("request_location", False),
        "lab_type": result.get("lab_type", "bis"),
    }
    history.append(turn)
    session["chat_history"] = history
    session.modified = True
    return turn


@app.route("/", methods=["GET"])
def landing():
    """New Vercel-style scroll landing page. Pure presentation — no chat
    logic here at all. The 'Launch Arixa' button on it goes to /app."""
    return render_template("landing.html")


@app.route("/app", methods=["GET", "POST"])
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


@app.route("/nearby-labs", methods=["POST"])
def nearby_labs():
    """
    Called by the browser after it gets the user's location via the
    Geolocation API. Returns the nearest BIS-recognised labs plus the
    data the frontend map needs (user point + lab points) to draw
    markers and a route.
    """
    data = request.get_json(silent=True) or {}
    try:
        user_lat = float(data.get("lat"))
        user_lon = float(data.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"error": "invalid_coordinates"}), 400

    lab_type = "fssai" if str(data.get("lab_type", "bis")).lower() == "fssai" else "bis"
    nearest = find_nearest_labs(user_lat, user_lon, top_n=5, lab_type=lab_type)
    if not nearest:
        return jsonify({"error": "no_labs_available"}), 404

    if lab_type == "fssai":
        note = (
            "FSSAI office and food-lab locations are city-level "
            "approximations compiled from FSSAI's published office and "
            "laboratory information — not exact street addresses. "
            "Please confirm the address on fssai.gov.in before visiting."
        )
    else:
        note = (
            "Lab locations are city-level approximations sourced from "
            "BIS's published recognition lists — not exact street "
            "addresses. Please confirm the exact address with the lab "
            "directly before visiting."
        )

    return jsonify({
        "user": {"lat": user_lat, "lon": user_lon},
        "lab_type": lab_type,
        "labs": nearest,
        "note": note,
    })


@app.route("/speech-to-text", methods=["POST"])
def speech_to_text():
    """
    Isolated voice-input endpoint. Does not touch any existing route or
    function above — the frontend sends a short recorded audio clip here,
    and this returns the transcribed text using Groq's Whisper model.
    Reuses the SAME `client`/GROQ_API_KEY already configured at the top
    of this file, so no new API key, account, or package is needed.
    This exists specifically because the browser's own built-in voice
    recognition (used elsewhere on the page) doesn't work on iPhone and
    is often inaccurate — this gives an accurate, cross-device fallback.
    """
    if "audio" not in request.files:
        return jsonify({"error": "no_audio_file"}), 400

    audio_file = request.files["audio"]
    if not audio_file or audio_file.filename == "":
        return jsonify({"error": "empty_audio_file"}), 400

    try:
        transcription = client.audio.transcriptions.create(
            file=(audio_file.filename or "audio.webm", audio_file.read()),
            model="whisper-large-v3",
        )
        return jsonify({"text": (transcription.text or "").strip()})
    except Exception as e:
        return jsonify({"error": "transcription_failed", "detail": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)


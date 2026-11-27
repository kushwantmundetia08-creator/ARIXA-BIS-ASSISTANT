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
import re
import io
import json
import base64
import hashlib
import hmac
import random
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from xml.sax.saxutils import escape as xml_escape
import pandas as pd
from groq import Groq
from flask import (Flask, render_template, render_template_string, request, session,
                   jsonify, Response, redirect, g, has_request_context)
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
# Text model: change from .env (LLM_MODEL=...) without touching code.
MODEL_NAME = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")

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

# ---------------------------------------------------------
# Text-model routing: small local model first, Groq as backup
# ---------------------------------------------------------
# If LLM_BASE_URL is set (e.g. Gemma served by Ollama through an ngrok
# tunnel), every text call goes there FIRST. If it is unreachable (laptop
# off, tunnel down, timeout) the call transparently falls back to Groq,
# so the public site never breaks. The local model is then skipped for
# LLM_RETRY_AFTER_S seconds so users don't wait on a dead tunnel, and is
# tried again afterwards. If LLM_BASE_URL is NOT set, Groq is used directly.
#   .env example:
#     LLM_BASE_URL=https://xxxx.ngrok-free.app/v1
#     LLM_API_KEY=ollama
#     LLM_MODEL=gemma3:4b
#     FALLBACK_LLM_MODEL=openai/gpt-oss-20b   (optional, this is the default)
# `client` (Groq) is also used for voice (Whisper) and label scan (vision).
import time
import logging

FALLBACK_MODEL = os.environ.get("FALLBACK_LLM_MODEL", "openai/gpt-oss-20b")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").strip()
LLM_API_KEY = os.environ.get("LLM_API_KEY", "ollama")
LLM_RETRY_AFTER_S = int(os.environ.get("LLM_RETRY_AFTER_S", "60"))
LLM_STATE = {"engine": "groq", "last_error": None}
_primary_client = None
_primary_down_until = 0.0

if LLM_BASE_URL:
    try:
        import httpx
        from openai import OpenAI
        _primary_client = OpenAI(
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            timeout=httpx.Timeout(float(os.environ.get("LLM_TIMEOUT_S", "40")), connect=4.0),
            max_retries=0,
            default_headers={"ngrok-skip-browser-warning": "true"},
        )
    except ImportError:
        logging.warning("LLM_BASE_URL is set but the 'openai' package is missing "
                        "(pip install openai) - using Groq only.")


def _llm_create(**kwargs):
    """Drop-in for client.chat.completions.create(...): local model first,
    Groq fallback. Returns the same response shape either way."""
    global _primary_down_until
    if _primary_client is not None and time.monotonic() >= _primary_down_until:
        try:
            resp = _primary_client.chat.completions.create(**kwargs)
            LLM_STATE.update(engine="local", last_error=None)
            return resp
        except Exception as e:
            _primary_down_until = time.monotonic() + LLM_RETRY_AFTER_S
            LLM_STATE.update(engine="groq-fallback", last_error=type(e).__name__)
            logging.warning("Local model failed (%s) - using Groq for the next %ss",
                            type(e).__name__, LLM_RETRY_AFTER_S)
    fb = dict(kwargs)
    if _primary_client is not None:
        fb["model"] = FALLBACK_MODEL
    if "gpt-oss" in str(fb.get("model", "")):
        fb.setdefault("extra_body", {"reasoning_effort": "low"})   # less "thinking" = faster
    return client.chat.completions.create(**fb)


_vision_down_until = 0.0
LLM_VISION_TIMEOUT_S = float(os.environ.get("LLM_VISION_TIMEOUT_S", "60"))


def _dbg(e):
    """Technical error text for the user ONLY when ARIXA_DEBUG=1 is set in .env."""
    if os.environ.get("ARIXA_DEBUG") == "1":
        return " [debug: %s: %s]" % (type(e).__name__, str(e)[:300])
    return ""


# Groq vision models to try, in order (first one that your key can use wins and is
# remembered). Put your preferred one first via GROQ_VISION_MODEL in .env
# (comma separated is fine). A "model not found / no access" answer from Groq just
# moves on to the next name instead of breaking the photo features.
_VISION_CANDIDATES = []
for _m in (os.environ.get("GROQ_VISION_MODEL", "") + ",qwen/qwen3.8-27b,meta-llama/llama-4-scout-17b-16e-instruct,qwen/qwen3.6-27b").split(","):
    _m = _m.strip()
    if _m and _m not in _VISION_CANDIDATES:
        _VISION_CANDIDATES.append(_m)
_groq_vision_ok = None


def _groq_vision(messages, **kwargs):
    global _groq_vision_ok
    cands = list(_VISION_CANDIDATES)
    if _groq_vision_ok in cands:
        cands.remove(_groq_vision_ok)
        cands.insert(0, _groq_vision_ok)
    last = None
    for m in cands:
        try:
            resp = client.chat.completions.create(model=m, messages=messages, **kwargs)
            _groq_vision_ok = m
            return resp
        except Exception as e:
            last = e
            txt = str(e).lower()
            gone = getattr(e, "status_code", None) == 404 or any(
                k in txt for k in ("model_not_found", "does not exist", "decommission", "no access"))
            if gone:
                logging.warning("Groq vision model %s not usable (%s) - trying the next one", m, type(e).__name__)
                continue
            raise
    raise last


def _vision_create(messages, prefer_local=True, **kwargs):
    """Image + text call. prefer_local=True (photo lookup): local Gemma 3 first (it is
    multimodal), Groq vision as backup. prefer_local=False (label scan, where exact
    digits matter): Groq vision first, local Gemma as backup. Has its own 'down' timer,
    so a vision problem never switches normal text answers away from the local model."""
    global _vision_down_until
    local_ok = _primary_client is not None and time.monotonic() >= _vision_down_until

    def run_local():
        global _vision_down_until
        try:
            c = _primary_client.with_options(timeout=LLM_VISION_TIMEOUT_S)
            resp = c.chat.completions.create(model=MODEL_NAME, messages=messages, **kwargs)
            LLM_STATE.update(vision_engine="local")
            return resp
        except Exception as e:
            _vision_down_until = time.monotonic() + LLM_RETRY_AFTER_S
            LLM_STATE.update(vision_engine="groq-fallback")
            logging.warning("Local vision failed (%s: %s) - skipping it for %ss",
                            type(e).__name__, str(e)[:200], LLM_RETRY_AFTER_S)
            return None

    if prefer_local and local_ok:
        r = run_local()
        if r is not None:
            return r
    if _primary_client is None:
        LLM_STATE["vision_engine"] = "groq"
    try:
        r = _groq_vision(messages, **kwargs)
        if not prefer_local and _primary_client is not None:
            LLM_STATE.update(vision_engine="groq")
        return r
    except Exception:
        if not prefer_local and local_ok:
            r = run_local()
            if r is not None:
                return r
        raise


class _RequestLanguage:
    """Reply-language preference that lives in the visitor's own session, so one user saying
    "reply in Marathi" no longer changes the language for everybody else on the server."""
    DEFAULT = "the same language and script the user is typing in"

    def __str__(self):
        if has_request_context():
            return session.get("pref_lang") or self.DEFAULT
        return self.DEFAULT

    __format__ = lambda self, spec: format(str(self), spec)


preferred_language = _RequestLanguage()


def _set_preferred_language(name):
    if has_request_context():
        session["pref_lang"] = str(name).strip()[:30]
        session.modified = True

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
    fall under both regulators (for example a food-contact product), and mixing
    the two tables would make that harder to represent cleanly.
    """
    if not os.path.exists(FSSAI_FILE):
        return pd.DataFrame(columns=[
            "Product", "License Category", "Applicable Regulation",
            "Requirements", "Licensing Procedure", "Related Regulations",
        ])
    return pd.read_csv(FSSAI_FILE)


def load_fssai_labs():
    """FSSAI offices and food laboratories (city-level coordinates, like the BIS labs file)."""
    if not os.path.exists(FSSAI_LABS_FILE):
        return pd.DataFrame(columns=["Lab Name", "City", "State", "Latitude", "Longitude", "Type"])
    return pd.read_csv(FSSAI_LABS_FILE)


PRODUCT_DATA = load_data()
LICENSES_DATA = load_licenses()
LABS_DATA = load_labs()
FSSAI_DATA = load_fssai()
FSSAI_LABS_DATA = load_fssai_labs()


def _trace(**kw):
    """Records what happened for this request (intent, regulator, product...). Used for the PDF
    report and analytics; silently does nothing outside a request."""
    if has_request_context():
        t = getattr(g, "trace", None)
        if t is None:
            t = g.trace = {}
        t.update(kw)


# ---------------------------------------------------------
# Intent Handling
# ---------------------------------------------------------

# ---------------------------------------------------------
# Fast product matching (no AI call)
# ---------------------------------------------------------
# A small local model answers slowly, and every AI call costs seconds. When the question
# plainly names a product from OUR dataset (whole-word match on the product name or one of
# its parts, e.g. "ceiling fan", "pressure cooker"), we match it directly instead of asking
# the model to classify the intent and to pick the product. Anything unclear (no name found,
# two products tie, a question about licence numbers / labs / process steps) still goes to
# the AI exactly as before.
_ALIAS_CACHE = {}
_OTHER_INTENT_RE = re.compile(
    r"verif|valid|genuine|fake|\bCML\b|\bR-?\d{5,}|\blab|laborator|nearby|near me|nearest|\bmap\b|"
    r"flowchart|diagram|\bsteps?\b|process|procedure|kaise|how to|how do|complaint|\bclub", re.I)


def _product_aliases(name):
    """Safe names to look for in a question. Deliberately strict: the full name, synonym lists
    written with "/" or ",", a one-word synonym in brackets (e.g. "(Geyser)"), and the
    multi-word halves of "A & B" names. A lone generic word such as "cables" is never used."""
    if name in _ALIAS_CACHE:
        return _ALIAS_CACHE[name]
    low = name.lower()
    out = set()

    def add(x):
        x = re.sub(r"\s+", " ", x).strip()
        if len(x) >= 4:
            out.add(x)
        if x.endswith("s") and len(x) - 1 >= 5:            # "ceiling fans" -> "ceiling fan"
            out.add(x[:-1])

    for br in re.findall(r"\(([^)]*)\)", low):
        if re.fullmatch(r"[a-z]{5,}", br.strip()):
            add(br)
    base = re.sub(r"\([^)]*\)", " ", low)
    for group in re.split(r"/|,", base):
        group = re.sub(r"\s+", " ", group).strip()
        if not group:
            continue
        add(group)
        for sub in re.split(r"&|\band\b", group):
            sub = sub.strip()
            if len(sub.split()) >= 2:
                add(sub)
    _ALIAS_CACHE[name] = out
    return out


def fast_match_product(user_query, names):
    """Exact product name from `names` if the query clearly names one, else None."""
    q = (user_query or "").lower()
    best_len, best = 0, set()
    for nm in names:
        for a in _product_aliases(nm):
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", q):
                if len(a) > best_len:
                    best_len, best = len(a), {nm}
                elif len(a) == best_len:
                    best.add(nm)
    return next(iter(best)) if len(best) == 1 else None


def _fssai_names():
    return FSSAI_DATA["Product"].tolist() if not FSSAI_DATA.empty else []


def classify_intent(user_query, context=""):
    if not _OTHER_INTENT_RE.search(user_query or "") and (
            fast_match_product(user_query, PRODUCT_DATA["Product"].tolist())
            or fast_match_product(user_query, _fssai_names())):
        return "PRODUCT"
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
        f"or asks for a map/route/directions to a lab.\n"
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
    response = _llm_create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip().upper()


def handle_general_message(user_query, context=""):
    lang_check_prompt = (
        f"Does this message ask to change the reply language? "
        f"Message: '{user_query}'\n"
        f"If yes, reply with ONLY the language name. If no, reply ONLY: NO"
    )
    lang_response = _llm_create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": lang_check_prompt}],
    )
    detected_language = lang_response.choices[0].message.content.strip()

    if detected_language.upper() != "NO":
        _set_preferred_language(detected_language)
        return f"Sure! I'll reply in {detected_language} from now on. How can I help you with BIS standards?"

    prompt = (
        f"You are a friendly assistant for BIS (Bureau of Indian Standards) queries. "
        f"Reply briefly in {preferred_language}.\n"
        f"{('Recent conversation (for context only):' + chr(10) + context + chr(10)) if context else ''}"
        f"User message: '{user_query}'"
    )
    response = _llm_create(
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
    steps_response = _llm_create(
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
    title_response = _llm_create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": title_prompt}],
    )
    diagram_title = title_response.choices[0].message.content.strip()

    summary_prompt = (
        f"In 1-2 short sentences, in {preferred_language}, summarize this "
        f"process for the user (a diagram of the steps is shown separately):"
        f"\nQuestion: '{user_query}'\nSteps: {', '.join(steps)}"
    )
    summary_response = _llm_create(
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
    response = _llm_create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip() + GENERAL_TAG


def extract_license_number(user_query):
    prompt = (
        f"Extract ONLY the license, registration, or certification number "
        f"mentioned in this message. Reply with ONLY the number/code. "
        f"If none present, reply exactly: NONE\n\nMessage: '{user_query}'"
    )
    response = _llm_create(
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
        _trace(verify_status="no_number")
        return "Please share the license or registration number you'd like to verify (e.g. 'verify CML/9000000')." + disclaimer

    match = LICENSES_DATA[LICENSES_DATA["License No."].str.lower() == license_no.lower()]

    if match.empty:
        _trace(verify_status="not_found")
        return (
            f"'{license_no}' was not found in our sample registry. Please "
            f"cross-check on the official BIS CRS/Manak Online portal." + disclaimer
        )

    row = match.iloc[0]
    _trace(verify_status=str(row["Status"]).strip())
    return (
        f"License {license_no} — Status: {row['Status']}\n"
        f"Product: {row['Product']}\nStandard: {row['Standard No.']}\n"
        f"Manufacturer: {row['Manufacturer']}" + disclaimer
    )


def identify_product(user_query, product_list):
    m = fast_match_product(user_query, product_list)
    if m:
        return m
    if fast_match_product(user_query, _fssai_names()):
        return "NO_MATCH"          # clearly a food product: let the FSSAI lookup take it
    prompt = (
        f"User query: '{user_query}'\n"
        f"From this list of products: {', '.join(product_list)}\n"
        f"Which single product matches best? Only match if clearly "
        f"referring to that product — never match on partial spelling "
        f"similarity alone. Reply with ONLY the exact product name. "
        f"If nothing genuinely matches, reply exactly: NO_MATCH"
    )
    response = _llm_create(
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
    m = fast_match_product(user_query, product_list)
    if m:
        return m
    prompt = (
        f"User query: '{user_query}'\n"
        f"From this list of FOOD products: {', '.join(product_list)}\n"
        f"Which single product matches best? Only match if clearly "
        f"referring to that food product — never match on partial "
        f"spelling similarity alone. Reply with ONLY the exact product "
        f"name. If nothing genuinely matches, reply exactly: NO_MATCH"
    )
    response = _llm_create(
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
        f"Related Regulations: {details['Related Regulations']}\n\n"
        f"Write a short, friendly response (3-4 sentences) in "
        f"{preferred_language}, summarizing this for the user. "
        f"Use ONLY the facts above. Do not say that a BIS mark or "
        f"certificate is required unless the facts above say so; if they "
        f"mention a BIS standard, describe it exactly as written."
    )
    response = _llm_create(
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


def find_nearest_labs(user_lat, user_lon, top_n=5):
    """
    Returns the top_n nearest labs to (user_lat, user_lon) as a list of
    dicts, sorted by distance. Distances/coordinates are approximate
    (see load_labs() note) — good for "which city to head towards",
    not turn-by-turn precision.
    """
    if LABS_DATA.empty:
        return []
    results = []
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


# Generic, scheme-level wording used ONLY when bis_data.csv has no "Licensing Procedure"
# column (today it does not). Fixed text, NOT written by the AI. Have these checked against
# bis.gov.in; add a "Licensing Procedure" column to the CSV for product-specific steps.
SCHEME_LICENSING_TEXT = {
    "isi": ("Apply to BIS for an ISI-mark licence on the Manak Online portal; the process includes "
            "sample testing and factory inspection, and the ISI mark may be used once the licence is granted."),
    "crs": ("Register the product with BIS under the Compulsory Registration Scheme: test it at a "
            "BIS-recognised lab and apply on the Manak Online portal; the registration number must be shown on the product."),
    "hallmark": ("Jewellers register with BIS, and articles are hallmarked at a BIS-recognised "
                 "Assaying & Hallmarking centre; each piece carries a HUID."),
}


def get_licensing_procedure(details):
    if "Licensing Procedure" in details.index and pd.notna(details["Licensing Procedure"]):
        return str(details["Licensing Procedure"])
    scheme = str(details["Scheme"]).lower() if "Scheme" in details.index else ""
    key = "isi" if "isi" in scheme else "crs" if "crs" in scheme else "hallmark" if "hallmark" in scheme else None
    base = SCHEME_LICENSING_TEXT.get(key, "Apply to BIS through its Manak Online portal.")
    return base + " Please confirm the current steps on bis.gov.in."


def get_related_standards(details):
    """Only from the CSV. The AI no longer guesses 'related' standard numbers."""
    if "Related Standards" in details.index and pd.notna(details["Related Standards"]):
        return str(details["Related Standards"])
    return ""


def generate_friendly_answer(user_query, details, licensing_procedure, related_standards):
    prompt = (
        f"A user asked: '{user_query}'\n"
        f"Product: {details['Product']}\nStandard No.: {details['Standard No.']}\n"
        f"Scheme: {details['Scheme']}\nTesting: {details['Testing']}\n"
        f"Licensing Procedure: {licensing_procedure}\n"
        f"{('Related Standards: ' + related_standards + chr(10)) if related_standards else ''}\n"
        f"Write a short, friendly response (3-4 sentences) in "
        f"{preferred_language}, summarizing this for the user. "
        f"Use ONLY the facts above. Do not add any other standard numbers, "
        f"scheme names or requirements that are not written above."
    )
    response = _llm_create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


GENERAL_TAG = ("\n\nℹ️ General guidance — not taken from Arixa's verified BIS/FSSAI dataset. "
               "Please confirm on bis.gov.in.")


def _not_in_dataset_message():
    """Safe answer when the product is not in our data: no AI-written compliance claims."""
    n_bis = len(PRODUCT_DATA)
    n_fssai = 0 if FSSAI_DATA.empty else len(FSSAI_DATA)
    return (
        "I couldn't find this product in Arixa's verified dataset (%d BIS + %d FSSAI products), "
        "so I won't guess its standard, scheme or licence rules. Please check bis.gov.in (BIS) or "
        "foscos.fssai.gov.in (food), or try the product's common name.\n\n"
        "Yeh product abhi Arixa ke dataset me nahi mila, isliye mai standard ya licence ka andaaza "
        "nahi laga raha. Kripya bis.gov.in ya foscos.fssai.gov.in par check karein."
    ) % (n_bis, n_fssai)


def general_fallback_answer(user_query, context=""):
    prompt = (
        f"You are a helpful assistant for BIS-related queries. Answer "
        f"this using your general knowledge. Reply briefly in "
        f"{preferred_language}.\n\n"
        f"{('Recent conversation (use this to understand short/ambiguous follow-ups):' + chr(10) + context + chr(10) + chr(10)) if context else ''}"
        f"Question: '{user_query}'"
    )
    response = _llm_create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip() + GENERAL_TAG


# ---------------------------------------------------------
# Main Pipeline (same logic as the terminal version)
# ---------------------------------------------------------

def _wants_fssai_labs(user_query):
    """True when a lab/office request is about food (FSSAI) rather than product standards (BIS)."""
    return bool(re.search(
        r"fssai|food|khana|khane|dairy|milk|dhaba|restaurant|bakery|sweet|mithai|spice|adulterat|"
        r"\u0916\u093e\u0926\u094d\u092f|\u0905\u0928\u094d\u0928|\u0aad\u0acb\u0a9c\u0aa8",
        user_query, re.I))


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
        _trace(intent="GENERAL")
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
    _trace(intent=intent)

    if intent == "FLOWCHART":
        summary, steps, title = generate_flowchart_answer(user_query)
        diagram = {"title": title, "steps": steps} if steps else None
        return {"text": summary, "diagram": diagram}

    if intent == "VERIFY":
        return {"text": handle_verification(user_query), "diagram": None}

    if intent == "LABS":
        # We don't have the user's location yet — the frontend must
        # ask the browser for it, then call /nearby-labs separately.
        if _wants_fssai_labs(user_query):
            return {
                "text": (
                    "Sure! To find FSSAI offices and food testing labs near you, please share "
                    "your location — I'll show the closest ones on a map."
                ),
                "diagram": None,
                "request_location": True,
                "lab_type": "fssai",
            }
        return {
            "text": (
                "Sure! To find BIS-recognised labs near you, please share "
                "your location — I'll show the closest ones on a map."
            ),
            "diagram": None,
            "request_location": True,
            "lab_type": "bis",
        }

    if intent == "FAQ":
        return {"text": handle_faq(user_query, context), "diagram": None}

    if intent == "GENERAL":
        fu = _followup_product(user_query)
        if fu:
            return _product_result(fu[0], fu[1], user_query)
        return {"text": handle_general_message(user_query, context), "diagram": None}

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
                _trace(regulator="FSSAI", product=str(fssai_details["Product"]))
                return {"text": text, "diagram": diagram,
                        "meta": {"regulator": "FSSAI", "product": str(fssai_details["Product"])}}

        fu = _followup_product(user_query)
        if fu:
            return _product_result(fu[0], fu[1], user_query)
        _trace(matched=False)
        return {"text": _not_in_dataset_message(), "diagram": None}

    details = get_product_details(matched_product, PRODUCT_DATA)
    if details is None:
        _trace(matched=False)
        return {"text": _not_in_dataset_message(), "diagram": None}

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
    _trace(regulator="BIS", product=str(details["Product"]))
    return {"text": text, "diagram": diagram,
            "meta": {"regulator": "BIS", "product": str(details["Product"])}}


# ---------------------------------------------------------
# Flask Web App
# ---------------------------------------------------------

app = Flask(__name__)
# Needed so Flask can sign the session cookie that stores chat history.
# For a real deployment, set this from an environment variable instead.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(16))


def _recent_product():
    """(regulator, product) of the last product answered in the previous 2 turns, else None."""
    try:
        hist = _load_history()
    except Exception:
        return None
    for t in reversed(hist[-2:]):
        if t.get("product") and t.get("regulator"):
            return t["regulator"], t["product"]
    return None


def _followup_product(user_query):
    """A short question about the product we were just discussing ("iska testing kya hai?",
    "and what about its licence?"). Strict on purpose: it must be short, contain a pronoun /
    aspect word, contain NO other word (otherwise it may be naming a NEW product, e.g.
    "pressure cooker ka testing"), and not look like a lab / verify / process / general-BIS
    question. Returns (regulator, product) of the last product answered, or None."""
    q = (user_query or "").strip()
    if len(q.split()) > 12 or not _FOLLOWUP_RE.search(q):
        return None
    if _OTHER_INTENT_RE.search(q) or _FAQ_LIKE_RE.search(q):
        return None
    if [t for t in re.findall(r"[a-z\u0900-\u097f]+", q.lower()) if t not in _FOLLOW_STOP]:
        return None
    if fast_match_product(q, PRODUCT_DATA["Product"].tolist()) or fast_match_product(q, _fssai_names()):
        return None
    rp = _recent_product()
    if rp:
        data = PRODUCT_DATA if rp[0] == "BIS" else FSSAI_DATA
        if get_product_details(rp[1], data) is not None:
            return rp
    return None


def _build_context(history, max_turns=3):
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
        lines.append(f"Assistant: {str(turn['answer'])[:300]}")
    return "\n".join(lines)


def _answer_and_save(query, lang_hint=None):
    """Run the assistant on a query and append the turn to session history.
    Shared by both the JSON endpoint (used by the JS chat) and the plain
    form fallback (used if JavaScript is off)."""
    history = _load_history()
    context = _build_context(history)
    g.trace = {}
    follow = _followup_product(query)
    if follow:
        # Follow-up about the product we were just discussing ("iska testing?"): answer
        # about THAT product directly, like a chat that remembers the previous message.
        result = _product_result(follow[0], follow[1], query + " (about " + follow[1] + ")")
    else:
        result = get_bis_assistance(query, context)
    return _save_turn(query, result, lang_hint)


# Short follow-ups that only make sense with the previous answer ("iska testing kya hai?",
# "what about its licence?"). Deliberately narrow: they must (a) be short, (b) contain a
# pronoun / aspect word, (c) NOT name a product themselves, (d) NOT look like a lab, verify,
# process or general-BIS question. Anything else is handled exactly as before.
_FOLLOWUP_RE = re.compile(
    r"\b(iska|iske|iski|isko|isme|isse|uska|uske|uski|usme|its|same|testing|tests?|"
    r"licen[cs]e|scheme|fees?|cost|price|documents?|requirements?|timeline|how long|kitna time)\b", re.I)
_FAQ_LIKE_RE = re.compile(r"isi mark|hallmark|huid|complaint|\bclub|bis care|manak|what is bis|who is bis", re.I)


# Words that may appear in a pure follow-up. If the question has ANY other word (e.g. "pressure
# cooker", "ac"), it may be naming a NEW product, so we do not treat it as a follow-up.
_FOLLOW_STOP = set("""iska iske iski isko isme isse uska uske uski usme its it this that same testing test tests
licence license scheme fees fee cost price document documents requirement requirements timeline how long kitna
time kya hai hain hota hoti hote kaun kaunsa kaunse aur and also what about tell me batao bataiye batana the is
are of for ka ki ke ko me mein se to a an please bhi kitne kitni needed chahiye lagta lagti lagega hoga""".split())


def _save_turn(query, result, lang_hint=None):
    """Append an assistant result to the session history and log it.
    (Split out of _answer_and_save so the photo lookup can reuse it.)"""
    history = _load_history()
    turn = {
        "query": query,
        "answer": result["text"],
        "diagram": result["diagram"],
        "show_logo": result.get("show_logo", False),
        "request_location": result.get("request_location", False),
    }
    if result.get("lab_type"):
        turn["lab_type"] = result["lab_type"]
    meta = result.get("meta") or {}
    if meta.get("product"):
        # small fields only: the chat history lives in a size-limited cookie
        turn["product"] = meta["product"]
        turn["regulator"] = meta["regulator"]
    turn["idx"] = len(history)
    history.append(turn)
    _store_history(history)

    tr = getattr(g, "trace", {}) or {}
    region = session.get("region")
    log_event("query", intent=tr.get("intent"), regulator=tr.get("regulator"), product=tr.get("product"),
              matched=0 if tr.get("matched") is False else 1, lang=guess_lang(query, lang_hint), region=region,
              detail=query[:120] if tr.get("matched") is False else None)
    vs = tr.get("verify_status")
    if vs in ("not_found", "Expired", "Cancelled", "Suspended"):
        log_event("flag", region=region, detail="Licence not in registry" if vs == "not_found" else "Licence status: " + vs)
    return turn


@app.route("/", methods=["GET"])
def landing():
    """New Vercel-style scroll landing page. Pure presentation — no chat
    logic here at all. The 'Launch Arixa' button on it goes to /app."""
    return render_template("landing.html")


@app.route("/app", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        # Fallback path for when JavaScript is disabled — the JS chat
        # normally talks to /ask instead and never triggers this branch.
        query = request.form.get("query", "").strip()
        if query:
            _answer_and_save(query)

    return render_template("index.html", chat_history=_load_history())


@app.route("/ask", methods=["POST"])
def ask():
    """JSON endpoint used by the live chat UI — no page reload."""
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "empty_query"}), 400
    turn = _answer_and_save(query, data.get("lang"))
    return jsonify(turn)


@app.route("/clear", methods=["POST"])
def clear_chat():
    _store_history([])
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify({"ok": True})
    return render_template("index.html", chat_history=[])


@app.route("/llm-status", methods=["GET"])
def llm_status():
    """Which engine answered last: 'local' (Gemma), 'groq-fallback', or 'groq'."""
    return jsonify({
        "local_model_configured": _primary_client is not None,
        "engine": LLM_STATE["engine"],
        "vision_engine": LLM_STATE.get("vision_engine", "none yet"),
        "last_error": LLM_STATE["last_error"],
    })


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

    nearest = find_nearest_labs(user_lat, user_lon, top_n=5)
    if not nearest:
        return jsonify({"error": "no_labs_available"}), 404

    return jsonify({
        "user": {"lat": user_lat, "lon": user_lon},
        "labs": nearest,
        "note": (
            "Lab locations are city-level approximations sourced from "
            "BIS's published recognition lists — not exact street "
            "addresses. Please confirm the exact address with the lab "
            "directly before visiting."
        ),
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


# =========================================================
# EXTRAS — added for the upgraded prototype
#   1. Product-label scanner        (/scan-label)
#   2. PDF compliance / audit report (/report/<n>.pdf)
#   3. Regulator insights dashboard  (/officer) + light analytics
#
# Everything here is ADDITIVE: no function above depends on it, and if
# analytics or reportlab are unavailable the chat keeps working.
# =========================================================

IST = timezone(timedelta(hours=5, minutes=30))
DB_PATH = os.environ.get("ARIXA_DB_PATH", os.path.join(SCRIPT_DIR, "arixa_analytics.db"))
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
MAX_IMAGE_BYTES = 4 * 1024 * 1024


def _now_ist():
    return datetime.now(IST)


# ---------------------------------------------------------
# Analytics (SQLite, standard library only)
# ---------------------------------------------------------

def _db():
    conn = sqlite3.connect(DB_PATH, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db():
    try:
        with closing(_db()) as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, etype TEXT NOT NULL, "
                "intent TEXT, regulator TEXT, product TEXT, matched INTEGER DEFAULT 1, "
                "lang TEXT, region TEXT, detail TEXT, is_demo INTEGER DEFAULT 0)"
            )
            c.commit()
        return True
    except Exception:
        return False


ANALYTICS_OK = _init_db()


# ---------------------------------------------------------
# Chat history (server-side, so the chat stays connected)
# ---------------------------------------------------------
# The browser cookie is limited to ~4 KB, so a long chat used to overflow it and the
# conversation was lost. The history now lives in SQLite; the cookie holds only a random
# session id. If SQLite is unavailable we fall back to the old cookie history.
MAX_STORED_TURNS = 300


def _init_chat_table():
    try:
        with closing(_db()) as c:
            c.execute("CREATE TABLE IF NOT EXISTS chat_sessions ("
                      "sid TEXT PRIMARY KEY, data TEXT NOT NULL, updated TEXT NOT NULL)")
            c.commit()
        return True
    except Exception:
        return False


CHAT_DB_OK = _init_chat_table()


def _chat_sid():
    sid = session.get("sid")
    if not sid:
        sid = secrets.token_hex(16)
        session["sid"] = sid
    return sid


def _load_history():
    if CHAT_DB_OK:
        try:
            with closing(_db()) as c:
                row = c.execute("SELECT data FROM chat_sessions WHERE sid=?", (_chat_sid(),)).fetchone()
            return json.loads(row["data"]) if row else []
        except Exception:
            pass
    return session.get("chat_history", [])


def _store_history(hist):
    hist = hist[-MAX_STORED_TURNS:]
    if CHAT_DB_OK:
        try:
            with closing(_db()) as c:
                c.execute("INSERT OR REPLACE INTO chat_sessions (sid, data, updated) VALUES (?,?,?)",
                          (_chat_sid(), json.dumps(hist, ensure_ascii=False),
                           _now_ist().strftime("%Y-%m-%d %H:%M:%S")))
                c.commit()
            session.pop("chat_history", None)
            return
        except Exception:
            pass
    session["chat_history"] = hist
    session.modified = True


def log_event(etype, intent=None, regulator=None, product=None, matched=1,
              lang=None, region=None, detail=None):
    """Never raises — analytics must not be able to break the chat."""
    if not ANALYTICS_OK:
        return
    try:
        with closing(_db()) as c:
            c.execute(
                "INSERT INTO events (ts, etype, intent, regulator, product, matched, lang, region, detail, is_demo) "
                "VALUES (?,?,?,?,?,?,?,?,?,0)",
                (_now_ist().strftime("%Y-%m-%d %H:%M:%S"), etype, intent, regulator, product,
                 1 if matched else 0, lang, region, (detail or None)),
            )
            c.commit()
    except Exception:
        pass


def guess_lang(text, hint=None):
    """Script-based guess of the language a query was written in."""
    if re.search(r"[\u0A80-\u0AFF]", text):
        return "gu-IN"
    if re.search(r"[\u0900-\u097F]", text):
        return "mr-IN" if hint == "mr-IN" else "hi-IN"
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "ta-IN"
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te-IN"
    if re.search(r"[\u0980-\u09FF]", text):
        return "bn-IN"
    return "en-IN"


@app.route("/track", methods=["POST"])
def track():
    """Tiny, privacy-friendly beacon from the page: state-level region and
    lab selections only — never exact coordinates."""
    data = request.get_json(silent=True) or {}
    kind = str(data.get("type") or "")[:20]
    reg = "FSSAI" if str(data.get("regulator") or "").upper() == "FSSAI" else "BIS"
    if kind == "location":
        state = str(data.get("state") or "").strip()[:40]
        if state and session.get("region") != state:
            session["region"] = state
            log_event("location", regulator=reg, region=state)
    elif kind == "lab_select":
        name = str(data.get("name") or "").strip()[:80]
        if name:
            log_event("lab_select", regulator=reg, region=session.get("region"), detail=name)
    return jsonify({"ok": True})


# ---------------------------------------------------------
# 1. Product-label scanner
# ---------------------------------------------------------

SCAN_PROMPT = (
    "You are reading a photo of a product label or packaging sold in India. "
    "Extract ONLY what is clearly printed. Never guess, complete or invent digits or letters; "
    "if something is unreadable use null. Reply with ONLY one JSON object with exactly these keys: "
    '"product_name" (string|null), "brand" (string|null), '
    '"isi_mark_visible" (true|false), '
    '"cml_number" (string|null: the CM/L licence number printed with the ISI mark), '
    '"r_number" (string|null: a BIS registration number like R-41234567), '
    '"bis_standard" (string|null: e.g. "IS 4151:2015"), '
    '"hallmark_visible" (true|false), '
    '"huid" (string|null: the 6-character HUID on hallmarked jewellery), '
    '"purity" (string|null: e.g. "22K916"), '
    '"fssai_number" (string|null: the 14-digit FSSAI licence/registration number), '
    '"veg_nonveg" ("veg"|"non-veg"|null), '
    '"other_text" (string|null: any other regulatory text, max 160 characters).'
)


def _extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _digits(s):
    return re.sub(r"\D", "", str(s or ""))


def _clean(v, n=120):
    if v is None:
        return ""
    return str(v).strip()[:n]


def validate_scan(f):
    """Checks the identifiers read from a label. Honest by design: it only
    reports FORMAT validity and matches against the demo registry/dataset —
    it never claims a product is genuine."""
    checks, flags = [], []

    def add(label, value, status, detail):
        checks.append({"label": label, "value": value, "status": status, "detail": detail})

    cml = _clean(f.get("cml_number"))
    if cml:
        d = _digits(cml)
        if 7 <= len(d) <= 10:
            hit = None
            if not LICENSES_DATA.empty:
                m = LICENSES_DATA[LICENSES_DATA["License No."].map(_digits) == d]
                if not m.empty:
                    hit = m.iloc[0]
            if hit is not None:
                st = str(hit["Status"]).strip()
                seen = _clean(f.get("product_name")).lower()
                stems = lambda t: {w[:4] for w in re.findall(r"[a-z]{3,}", t.lower())}
                if st.lower() == "valid" and seen and stems(seen) and not (stems(seen) & stems(str(hit["Product"]))):
                    add("ISI licence (CM/L)", cml, "flag",
                        "This licence is listed in Arixa's sample registry for '" + str(hit["Product"]) +
                        "', which does not match the product read from the label ('" + _clean(f.get("product_name")) +
                        "'). Check it carefully.")
                    flags.append("Licence listed for a different product")
                elif st.lower() == "valid":
                    add("ISI licence (CM/L)", cml, "registry_match",
                        "Found in Arixa's SAMPLE registry (" + str(hit["Product"]) + ", status " + st + ").")
                else:
                    add("ISI licence (CM/L)", cml, "flag",
                        "Found in the sample registry but its status is '" + st + "'.")
                    flags.append("Licence status: " + st)
            else:
                add("ISI licence (CM/L)", cml, "format_ok",
                    "Number format looks valid, but it is not in Arixa's sample registry. "
                    "Confirm it on the BIS Care app or Manak Online.")
        else:
            add("ISI licence (CM/L)", cml, "flag",
                "This does not look like a valid CM/L number (they are normally 7 digits).")
            flags.append("CM/L number format invalid")
    elif f.get("isi_mark_visible"):
        add("ISI mark", "visible", "info",
            "An ISI mark is visible but the CM/L number under it could not be read. Retake a closer, sharper photo.")
        flags.append("ISI mark seen, no CM/L readable")

    r = _clean(f.get("r_number"))
    if r:
        if re.fullmatch(r"R-?\d{8}", re.sub(r"\s+", "", r.upper())):
            add("BIS registration (R-number)", r, "format_ok",
                "Format looks valid. Verify it on the BIS Care app.")
        else:
            add("BIS registration (R-number)", r, "flag",
                "This does not match the usual R-number format (R- followed by 8 digits).")
            flags.append("R-number format invalid")

    std = _clean(f.get("bis_standard"))
    if std:
        m = re.search(r"IS\s*:?\s*(\d{1,6})", std, re.I)
        hits = None
        if m and not PRODUCT_DATA.empty:
            hits = PRODUCT_DATA[PRODUCT_DATA["Standard No."].astype(str).str.contains(
                r"\bIS\s*" + m.group(1) + r"\b", regex=True)]
        if hits is not None and not hits.empty:
            add("Indian Standard", std, "dataset_match",
                "Matches Arixa's dataset: " + ", ".join(hits["Product"].astype(str).head(2).tolist()) + ".")
        else:
            add("Indian Standard", std, "info", "Not in Arixa's current dataset - check bis.gov.in.")

    huid = re.sub(r"\s+", "", _clean(f.get("huid")).upper())
    if huid:
        if re.fullmatch(r"[A-Z0-9]{6}", huid):
            add("Hallmark HUID", huid, "format_ok",
                "A 6-character HUID has the right format. Verify it on the BIS Care app (it is checked against BIS's hallmark records).")
        else:
            add("Hallmark HUID", huid, "flag", "A HUID has exactly 6 letters/digits; this one does not match.")
            flags.append("HUID format invalid")
    elif f.get("hallmark_visible"):
        add("Hallmark", "visible", "info",
            "A hallmark is visible but no 6-character HUID could be read. Hallmarked jewellery is required to carry a HUID.")

    fs = _clean(f.get("fssai_number"))
    if fs:
        d = _digits(fs)
        if len(d) == 14:
            add("FSSAI licence", d, "format_ok",
                "A 14-digit FSSAI number has the right format. Confirm the business on FoSCoS (FSSAI's licence search).")
        else:
            add("FSSAI licence", fs, "flag",
                "FSSAI licence/registration numbers have 14 digits; " + str(len(d)) + " were read.")
            flags.append("FSSAI number format invalid")

    if not checks:
        add("Identifiers", "none found", "info",
            "No BIS or FSSAI identifiers could be read. Try a well-lit, close, straight-on photo of the printed marks.")
    return checks, flags


@app.route("/scan-label", methods=["POST"])
def scan_label():
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "no_image", "message": "Please choose a photo of the product label."}), 400
    mime = (f.mimetype or "").lower()
    if mime not in ("image/jpeg", "image/png", "image/webp"):
        return jsonify({"error": "bad_type", "message": "Please upload a JPG, PNG or WebP image."}), 400
    raw = f.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        return jsonify({"error": "too_large", "message": "That image is too large (max 4 MB)."}), 413

    data_url = "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii"))
    try:
        resp = _vision_create(
            [{"role": "user", "content": [
                {"type": "text", "text": SCAN_PROMPT},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
            prefer_local=False,
            temperature=0,
            max_tokens=1500,
        )
        fields = _extract_json(resp.choices[0].message.content)
    except Exception as e:
        app.logger.warning("scan-label vision call failed: %s", e)
        return jsonify({"error": "vision_failed",
                        "message": "The label reader is unavailable right now. Please try again in a moment." + _dbg(e)}), 502
    if not isinstance(fields, dict):
        return jsonify({"error": "unreadable",
                        "message": "Could not read the label. Try a clearer, closer photo."}), 422

    checks, flags = validate_scan(fields)
    region = session.get("region")
    log_event("scan", region=region, detail="checks=%d;flags=%d" % (len(checks), len(flags)))
    for fl in flags:
        log_event("flag", region=region, detail=fl)

    return jsonify({
        "ok": True,
        "extracted": {k: _clean(v, 160) for k, v in fields.items() if k not in ("isi_mark_visible", "hallmark_visible")},
        "isi_mark_visible": bool(fields.get("isi_mark_visible")),
        "hallmark_visible": bool(fields.get("hallmark_visible")),
        "checks": checks,
        "flags": len(flags),
        "disclaimer": (
            "Arixa checks the FORMAT of the numbers read from your photo and compares them with its own demo "
            "registry and dataset. It cannot confirm a product is genuine - verify on the BIS Care app "
            "(ISI / R-number / HUID) or FSSAI's FoSCoS portal (food licences)."
        ),
    })


# ---------------------------------------------------------
# 1b. Photo lookup ("Google Lens" style)
#     photo of a product -> what is it -> dataset answer
# ---------------------------------------------------------
# Only the DATASET answers. If the photo's product is not in the BIS / FSSAI
# data, we say so instead of letting the model make something up.

PHOTO_PROMPT = (
    "You are looking at a photo of a product sold in India. Identify WHAT the product is. "
    "Name it generically, the way a standards catalogue would (for example: 'packaged drinking water', "
    "'electric iron', 'PVC insulated cable', 'LPG cylinder', 'ceiling fan', 'biscuits'). "
    "Do not invent anything that is not visible. Reply with ONLY one JSON object with exactly these keys: "
    '"product_name" (string|null: the generic product type), '
    '"brand" (string|null: only if clearly printed), '
    '"is_food" (true|false: an edible or drinkable item, or food packaging), '
    '"isi_mark_visible" (true|false), "fssai_logo_visible" (true|false), '
    '"confidence" ("high"|"medium"|"low").'
)


def _read_upload_image():
    """Returns (data_url, None) or (None, (json_response, status))."""
    f = request.files.get("image")
    if not f:
        return None, (jsonify({"error": "no_image", "message": "Please take or choose a photo of the product."}), 400)
    mime = (f.mimetype or "").lower()
    if mime not in ("image/jpeg", "image/png", "image/webp"):
        return None, (jsonify({"error": "bad_type", "message": "Please use a JPG, PNG or WebP photo."}), 400)
    raw = f.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        return None, (jsonify({"error": "too_large", "message": "That photo is too large (max 4 MB)."}), 413)
    return "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii")), None


def _match_photo_product(name, brand, is_food):
    """Map the identified product to a row of the BIS or FSSAI dataset.
    Returns (regulator, exact_product_name) or (None, None)."""
    name = (name or "").strip()
    if not name:
        return None, None
    hint = name + ((" (" + brand.strip() + ")") if brand and brand.strip() else "")
    order = ["FSSAI", "BIS"] if is_food else ["BIS", "FSSAI"]
    for reg in order:
        if reg == "BIS":
            data, lst = PRODUCT_DATA, PRODUCT_DATA["Product"].tolist()
            m = identify_product(hint, lst)
        else:
            data = FSSAI_DATA
            lst = FSSAI_DATA["Product"].tolist() if not FSSAI_DATA.empty else []
            m = identify_fssai_product(hint, lst)
        m = (m or "").strip().strip("\"'").strip()
        if m and m != "NO_MATCH" and get_product_details(m, data) is not None:
            return reg, m
    return None, None


def _product_result(regulator, product, user_query):
    """Same answer + diagram the chat gives for a matched product."""
    if regulator == "FSSAI":
        d = get_product_details(product, FSSAI_DATA)
        text = generate_fssai_friendly_answer(user_query, d)
        diagram = {
            "title": f"{d['Product']} — FSSAI Compliance",
            "steps": [
                f"Product: {d['Product']}",
                f"License: {d['License Category']}",
                f"Regulation: {d['Applicable Regulation']}",
                str(d["Requirements"]),
                "Licensing Procedure",
                "FSSAI License Granted",
            ],
        }
    else:
        d = get_product_details(product, PRODUCT_DATA)
        text = generate_friendly_answer(user_query, d, get_licensing_procedure(d), get_related_standards(d))
        diagram = {
            "title": f"{d['Product']} — Certification Path",
            "steps": [
                f"Product: {d['Product']}",
                f"Standard: {d['Standard No.']}",
                f"Scheme: {d['Scheme']}",
                str(d["Testing"]),
                "Licensing Procedure",
                "Certification Granted",
            ],
        }
    _trace(intent="PRODUCT", regulator=regulator, product=str(d["Product"]))
    return {"text": text, "diagram": diagram,
            "meta": {"regulator": regulator, "product": str(d["Product"])}}


@app.route("/identify-photo", methods=["POST"])
def identify_photo():
    data_url, err = _read_upload_image()
    if err:
        return err
    try:
        resp = _vision_create(
            [{"role": "user", "content": [
                {"type": "text", "text": PHOTO_PROMPT},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
            # Gemma 3 4B reading an image is very slow on a laptop CPU, so Groq vision is
            # tried first and Gemma is the backup. Set PHOTO_PREFER_LOCAL=1 in .env to flip it.
            prefer_local=(os.environ.get("PHOTO_PREFER_LOCAL", "0") == "1"),
            temperature=0,
            max_tokens=1500,
        )
        fields = _extract_json(resp.choices[0].message.content)
    except Exception as e:
        app.logger.warning("identify-photo vision call failed: %s", e)
        return jsonify({"error": "vision_failed",
                        "message": "The photo reader is unavailable right now. Please try again in a moment." + _dbg(e)}), 502
    if not isinstance(fields, dict) or not _clean(fields.get("product_name")):
        return jsonify({"ok": True, "matched": False, "identified": None,
                        "message": "I couldn't tell what this product is. Try a clearer, closer photo with the product in the middle."})

    name = _clean(fields.get("product_name"), 80)
    brand = _clean(fields.get("brand"), 60)
    identified = {"product_name": name, "brand": brand or None,
                  "confidence": fields.get("confidence") or "medium"}
    region = session.get("region")

    g.trace = {}
    regulator, product = _match_photo_product(name, brand, bool(fields.get("is_food")))
    if not product:
        # Deliberately NO general-AI fallback here: not in the dataset = say so.
        log_event("query", intent="PRODUCT", matched=0, region=region, detail=("photo: " + name)[:120])
        return jsonify({
            "ok": True, "matched": False, "identified": identified,
            "message": ("This looks like: " + name + ". It isn't in Arixa's BIS / FSSAI dataset yet, "
                        "so I won't guess its standard. You can type the product name to double-check, "
                        "or look it up on bis.gov.in."),
        })

    query = "Tell me about " + product + " (identified from a photo)"
    result = _product_result(regulator, product, query)
    turn = _save_turn("📷 Photo: " + product, result)
    out = dict(turn)
    out.update(ok=True, matched=True, identified=identified)
    return jsonify(out)


# ---------------------------------------------------------
# 2. PDF compliance / audit report
# ---------------------------------------------------------

def find_nearest_fssai(user_lat, user_lon, top_n=5):
    if FSSAI_LABS_DATA.empty:
        return []
    rows = []
    for _, r in FSSAI_LABS_DATA.iterrows():
        rows.append({
            "name": r["Lab Name"], "city": r["City"], "state": r["State"], "type": r.get("Type", ""),
            "distance_km": round(haversine_km(user_lat, user_lon, r["Latitude"], r["Longitude"]), 1),
        })
    rows.sort(key=lambda x: x["distance_km"])
    return rows[:top_n]


def _shorten(text, n=200):
    text = str(text)
    if len(text) <= n:
        return text
    return text[:n].rsplit(" ", 1)[0].rstrip(".,;:") + " ..."


def _pdf_safe(s):
    s = "" if s is None else str(s)
    s = s.replace("\u20b9", "Rs. ")
    s = s.encode("cp1252", "replace").decode("cp1252")
    return xml_escape(s)


def build_audit_pdf(turn, lat=None, lon=None):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    regulator = turn.get("regulator") or "BIS"
    product = turn.get("product") or ""
    d = get_product_details(product, FSSAI_DATA if regulator == "FSSAI" else PRODUCT_DATA)
    if d is None:
        raise ValueError("product not found in dataset")

    NAVY, ACCENT, GREY = colors.HexColor("#14213D"), colors.HexColor("#2F6BFF"), colors.HexColor("#5B6475")
    base = ParagraphStyle("base", fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1B1F2A"))
    cell = ParagraphStyle("cell", parent=base, fontSize=9, leading=12.5)
    cell_b = ParagraphStyle("cell_b", parent=cell, fontName="Helvetica-Bold", textColor=NAVY)
    h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    small = ParagraphStyle("small", parent=base, fontSize=8, leading=11, textColor=GREY)
    title = ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=colors.white)
    sub = ParagraphStyle("sub", parent=base, fontSize=10, leading=14, textColor=colors.HexColor("#C9D6FF"))

    now = _now_ist()
    rid = "ARX-%s-%s" % (now.strftime("%Y%m%d"),
                         hashlib.sha1((str(turn.get("query")) + product + now.isoformat()).encode("utf-8")).hexdigest()[:6].upper())

    def P(t, s=cell):
        return Paragraph(_pdf_safe(t), s)

    def kv_table(pairs):
        t = Table([[P(k, cell_b), P(v)] for k, v in pairs], colWidths=[44 * mm, 130 * mm])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2FB")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD3E6")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    story = []
    head = Table([[Paragraph("ARIXA", title)],
                  [Paragraph("Compliance Audit Report &nbsp;|&nbsp; " + ("FSSAI (Food)" if regulator == "FSSAI" else "BIS (Standards)"), sub)]],
                 colWidths=[174 * mm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY),
                              ("LEFTPADDING", (0, 0), (-1, -1), 12), ("TOPPADDING", (0, 0), (0, 0), 12),
                              ("BOTTOMPADDING", (0, -1), (-1, -1), 12)]))
    story += [head, Spacer(1, 8)]
    story.append(kv_table([
        ("Report ID", rid),
        ("Generated", now.strftime("%d %b %Y, %I:%M %p IST")),
        ("Your question", turn.get("query") or ""),
        ("Matched product", product),
    ]))

    steps = []
    if regulator == "FSSAI":
        story.append(Paragraph("Applicable FSSAI requirements", h2))
        story.append(kv_table([
            ("Licence category", d["License Category"]),
            ("Applicable regulation", d["Applicable Regulation"]),
            ("Key requirements", d["Requirements"]),
            ("Licensing procedure", d["Licensing Procedure"]),
            ("Related regulations", d["Related Regulations"]),
        ]))
        steps = [
            ("Work out your licence category", str(d["License Category"])),
            ("Apply for the licence/registration", "FoSCoS portal (foscos.fssai.gov.in)"),
            ("Meet the product requirements", _shorten(d["Requirements"], 200)),
            ("Check your label", "FSSAI logo and 14-digit licence number, ingredients, date marking, veg/non-veg symbol"),
            ("Keep hygiene and records ready", "Schedule 4 hygiene norms; periodic inspection/audit as applicable"),
        ]
    else:
        story.append(Paragraph("Applicable standard and scheme", h2))
        pairs = [("Indian Standard", d["Standard No."]), ("Certification scheme", d["Scheme"]),
                 ("Testing parameters", d["Testing"])]
        if "Description" in d.index and pd.notna(d["Description"]):
            pairs.append(("Product description", d["Description"]))
        if "Licensing Procedure" in d.index and pd.notna(d["Licensing Procedure"]):
            pairs.append(("Licensing procedure", d["Licensing Procedure"]))
        if "Related Standards" in d.index and pd.notna(d["Related Standards"]):
            pairs.append(("Related standards", d["Related Standards"]))
        story.append(kv_table(pairs))
        steps = [
            ("Confirm the applicable standard", str(d["Standard No."])),
            ("Test the product", "At a BIS-recognised laboratory for: " + str(d["Testing"])),
            ("Apply under the scheme", str(d["Scheme"]) + " - through the BIS online portal (Manak Online)"),
            ("Display the mark", "Use the Standard Mark / registration number as required by the scheme"),
            ("Stay compliant", "Keep test reports and records ready for BIS surveillance"),
        ]

    story.append(Paragraph("Compliance checklist", h2))
    ck = Table([[P("Done", cell_b), P("Step", cell_b), P("Details", cell_b)]] +
               [[P("[    ]"), P(a, cell_b), P(b)] for a, b in steps],
               colWidths=[16 * mm, 50 * mm, 108 * mm])
    ck.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE5FA")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD3E6")),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(ck)

    story.append(Paragraph("Nearest FSSAI offices and food laboratories" if regulator == "FSSAI"
                           else "Nearest BIS-recognised testing laboratories", h2))
    if lat is not None and lon is not None:
        near = find_nearest_fssai(lat, lon, 5) if regulator == "FSSAI" else find_nearest_labs(lat, lon, 5)
        if near:
            rows = [[P("Name", cell_b), P("City / State", cell_b), P("Approx. distance", cell_b)]]
            for n in near:
                nm = n["name"] + ((" (" + str(n["type"]) + ")") if n.get("type") else "")
                rows.append([P(nm), P("%s, %s" % (n["city"], n["state"])), P("%s km" % n["distance_km"])])
            t = Table(rows, colWidths=[84 * mm, 54 * mm, 36 * mm])
            t.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE5FA")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD3E6")),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(t)
            story.append(Paragraph("Locations are city-level approximations from published lists, not street addresses - "
                                   "confirm the exact address with the facility before visiting.", small))
        else:
            story.append(P("No facility data is available.", base))
    else:
        story.append(P("Location was not shared when this report was generated. Open 'Nearby Labs Map' in Arixa "
                       "to find the closest facilities.", base))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Disclaimer: this report is generated from Arixa's curated dataset for guidance only. It is not an official "
        "BIS or FSSAI document and carries no legal standing. Regulations change - always verify the latest "
        "requirements on bis.gov.in or fssai.gov.in before taking action. Arixa - Team Arixa, Smart India Hackathon "
        "2026 (SIH 26107).", small))

    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(GREY)
        canvas.drawString(18 * mm, 9 * mm, "Report " + rid + "  |  Generated by Arixa - not an official BIS/FSSAI document")
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, "Page %d" % doc_.page)
        canvas.setStrokeColor(ACCENT)
        canvas.setLineWidth(1.2)
        canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=14 * mm, bottomMargin=18 * mm,
                      title="Arixa Compliance Audit Report " + rid, author="Arixa").build(
        story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


@app.route("/report/<int:idx>.pdf", methods=["GET", "POST"])
def report_pdf(idx):
    # POST is used by the page so the user's coordinates stay out of URLs / server access logs.
    hist = _load_history()
    if idx < 0 or idx >= len(hist) or not hist[idx].get("product"):
        return Response("No product report is available for this answer.", status=404, mimetype="text/plain")
    turn = hist[idx]
    try:
        lat = float(request.values.get("lat")) if request.values.get("lat") else None
        lon = float(request.values.get("lon")) if request.values.get("lon") else None
    except ValueError:
        lat = lon = None
    try:
        pdf = build_audit_pdf(turn, lat, lon)
    except ImportError:
        return Response("PDF support is not installed on the server (pip install reportlab).",
                        status=503, mimetype="text/plain")
    except Exception as e:
        app.logger.warning("report build failed: %s", e)
        return Response("Could not build the report for this answer.", status=500, mimetype="text/plain")
    log_event("report", regulator=turn.get("regulator"), product=turn.get("product"), region=session.get("region"))
    slug = re.sub(r"[^A-Za-z0-9]+", "_", turn["product"]).strip("_")[:40] or "report"
    return Response(pdf, mimetype="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="Arixa_Audit_Report_%s.pdf"' % slug})


# ---------------------------------------------------------
# 3. Regulator insights dashboard (/officer)
# ---------------------------------------------------------

def _officer_password():
    return os.environ.get("OFFICER_PASSWORD", "")


def _officer_ok():
    return bool(_officer_password()) and session.get("officer_ok") is True


def _csrf():
    if "officer_csrf" not in session:
        session["officer_csrf"] = secrets.token_hex(16)
    return session["officer_csrf"]


def _wchoice(rnd, pairs):
    return rnd.choices([p[0] for p in pairs], weights=[p[1] for p in pairs], k=1)[0]


def _seed_demo(n_queries=420):
    """Fills the dashboard with SIMULATED events (is_demo=1) so it can be
    demonstrated before real traffic exists. Always labelled as demo."""
    rnd = random.Random(2026)
    states = [("Maharashtra", 16), ("Uttar Pradesh", 14), ("Delhi", 12), ("Rajasthan", 10), ("Gujarat", 9),
              ("Karnataka", 9), ("Tamil Nadu", 8), ("Haryana", 6), ("West Bengal", 6), ("Madhya Pradesh", 5),
              ("Telangana", 5)]
    langs = [("en-IN", 45), ("hi-IN", 30), ("mr-IN", 11), ("gu-IN", 8), ("ta-IN", 3), ("bn-IN", 3)]
    bis_p = PRODUCT_DATA["Product"].tolist() if not PRODUCT_DATA.empty else ["Helmet"]
    fs_p = FSSAI_DATA["Product"].tolist() if not FSSAI_DATA.empty else ["Packaged Bread"]
    bis_w = [(p, 1.0 / (i + 1)) for i, p in enumerate(rnd.sample(bis_p, len(bis_p)))]
    fs_w = [(p, 1.0 / (i + 1)) for i, p in enumerate(rnd.sample(fs_p, len(fs_p)))]
    lab_names = [(x, 1.0 / (i + 1)) for i, x in enumerate(rnd.sample(LABS_DATA["Lab Name"].tolist(), 10))] if not LABS_DATA.empty else []
    fs_lab_names = [(x, 1.0 / (i + 1)) for i, x in enumerate(FSSAI_LABS_DATA["Lab Name"].tolist()[:8])] if not FSSAI_LABS_DATA.empty else []
    flag_labels = [("FSSAI number format invalid", 30), ("Licence not in registry", 26), ("Licence status: Expired", 18),
                   ("HUID format invalid", 12), ("CM/L number format invalid", 10), ("ISI mark seen, no CM/L readable", 14)]

    def ts():
        day = rnd.randint(0, 13)
        hour = _wchoice(rnd, [(h, 3 if 9 <= h <= 19 else 1) for h in range(24)])
        t = _now_ist() - timedelta(days=day)
        return t.replace(hour=hour, minute=rnd.randint(0, 59), second=rnd.randint(0, 59)).strftime("%Y-%m-%d %H:%M:%S")

    rows = []
    for _ in range(n_queries):
        r = rnd.random()
        region = _wchoice(rnd, states) if rnd.random() < 0.7 else None
        lang = _wchoice(rnd, langs)
        if r < 0.58:
            rows.append((ts(), "query", "PRODUCT", "BIS", _wchoice(rnd, bis_w), 1, lang, region, None, 1))
        elif r < 0.80:
            rows.append((ts(), "query", "PRODUCT", "FSSAI", _wchoice(rnd, fs_w), 1, lang, region, None, 1))
        elif r < 0.86:
            rows.append((ts(), "query", "PRODUCT", None, None, 0, lang, region,
                         rnd.choice(["agarbatti standard", "toy gun import rules", "tyre retreading", "paan masala licence",
                                     "drone certification", "mobile skin sticker"]), 1))
        else:
            rows.append((ts(), "query", _wchoice(rnd, [("FAQ", 4), ("GENERAL", 3), ("VERIFY", 3), ("LABS", 3), ("FLOWCHART", 2)]),
                         None, None, 1, lang, region, None, 1))
    for _ in range(55):
        rows.append((ts(), "scan", None, None, None, 1, None, _wchoice(rnd, states), "checks=3;flags=1", 1))
    for _ in range(46):
        rows.append((ts(), "flag", None, None, None, 1, None, _wchoice(rnd, states), _wchoice(rnd, flag_labels), 1))
    for _ in range(70):
        if lab_names and (not fs_lab_names or rnd.random() < 0.7):
            rows.append((ts(), "lab_select", None, "BIS", None, 1, None, _wchoice(rnd, states), _wchoice(rnd, lab_names), 1))
        elif fs_lab_names:
            rows.append((ts(), "lab_select", None, "FSSAI", None, 1, None, _wchoice(rnd, states), _wchoice(rnd, fs_lab_names), 1))
    for _ in range(30):
        reg = "FSSAI" if rnd.random() < 0.3 else "BIS"
        rows.append((ts(), "report", None, reg, _wchoice(rnd, fs_w if reg == "FSSAI" else bis_w), 1, None, _wchoice(rnd, states), None, 1))
    with closing(_db()) as c:
        c.executemany("INSERT INTO events (ts, etype, intent, regulator, product, matched, lang, region, detail, is_demo) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        c.commit()
    return len(rows)


def _bars(rows, top=None):
    rows = [(str(k), int(v)) for k, v in rows]
    if top:
        rows = rows[:top]
    mx = max([v for _, v in rows], default=1) or 1
    return [{"label": k, "n": v, "pct": round(100.0 * v / mx)} for k, v in rows]


def _officer_data(src):
    cond = {"real": "is_demo=0", "demo": "is_demo=1"}.get(src, "1=1")
    with closing(_db()) as c:
        def q(sql, *a):
            return c.execute(sql.replace("{W}", cond), a).fetchall()

        total_q = q("SELECT COUNT(*) FROM events WHERE etype='query' AND {W}")[0][0]
        by_reg = q("SELECT COALESCE(regulator,'Not a product query'), COUNT(*) FROM events WHERE etype='query' AND {W} GROUP BY 1 ORDER BY 2 DESC")
        by_intent = q("SELECT COALESCE(intent,'-'), COUNT(*) FROM events WHERE etype='query' AND {W} GROUP BY 1 ORDER BY 2 DESC")
        by_lang = q("SELECT COALESCE(lang,'unknown'), COUNT(*) FROM events WHERE etype='query' AND {W} GROUP BY 1 ORDER BY 2 DESC")
        by_state = q("SELECT region, COUNT(*) FROM events WHERE etype IN ('query','scan','report') AND region IS NOT NULL AND {W} GROUP BY 1 ORDER BY 2 DESC LIMIT 10")
        unknown_loc = q("SELECT COUNT(*) FROM events WHERE etype='query' AND region IS NULL AND {W}")[0][0]
        top_products = q("SELECT product || ' (' || regulator || ')', COUNT(*) FROM events WHERE etype='query' AND product IS NOT NULL AND {W} GROUP BY product, regulator ORDER BY 2 DESC LIMIT 10")
        labs = q("SELECT detail || ' (' || regulator || ')', COUNT(*) FROM events WHERE etype='lab_select' AND {W} GROUP BY detail, regulator ORDER BY 2 DESC LIMIT 8")
        flags = q("SELECT detail, COUNT(*) FROM events WHERE etype='flag' AND {W} GROUP BY 1 ORDER BY 2 DESC LIMIT 8")
        scans = q("SELECT COUNT(*) FROM events WHERE etype='scan' AND {W}")[0][0]
        reports = q("SELECT COUNT(*) FROM events WHERE etype='report' AND {W}")[0][0]
        unmatched = q("SELECT COUNT(*) FROM events WHERE etype='query' AND matched=0 AND {W}")[0][0]
        gaps = q("SELECT substr(ts,1,16), detail FROM events WHERE etype='query' AND matched=0 AND detail IS NOT NULL AND {W} ORDER BY id DESC LIMIT 8")
        daily = q("SELECT substr(ts,1,10), COUNT(*) FROM events WHERE etype='query' AND {W} GROUP BY 1 ORDER BY 1 DESC LIMIT 14")
        has_demo = c.execute("SELECT COUNT(*) FROM events WHERE is_demo=1").fetchone()[0]
        has_real = c.execute("SELECT COUNT(*) FROM events WHERE is_demo=0").fetchone()[0]
    daily = list(reversed(daily))
    dmax = max([r[1] for r in daily], default=1) or 1
    return {
        "total_q": total_q, "scans": scans, "reports": reports,
        "unmatched": unmatched, "gap_rate": round(100.0 * unmatched / total_q) if total_q else 0,
        "reg_bars": _bars(by_reg), "intent_bars": _bars(by_intent), "lang_bars": _bars(by_lang),
        "state_bars": _bars(by_state), "unknown_loc": unknown_loc, "product_bars": _bars(top_products),
        "lab_bars": _bars(labs), "flag_bars": _bars(flags),
        "gaps": [{"when": r[0], "text": r[1]} for r in gaps],
        "daily": [{"day": r[0][5:], "n": r[1], "pct": round(100.0 * r[1] / dmax)} for r in daily],
        "has_demo": has_demo, "has_real": has_real,
    }


OFFICER_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>Arixa - Regulator Insights</title>
<style>
:root{--bg:#0b0d12;--card:#12151c;--line:#232938;--text:#e8ebf3;--mut:#8b93a7;--acc:#4d8dff;--grn:#33d17a;--amb:#ffb020}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:22px 20px 60px}
header{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:18px}
h1{font-size:20px;margin:0}h1 small{display:block;font-size:12px;color:var(--mut);font-weight:400}
.sp{flex:1}.pill{border:1px solid var(--line);background:var(--card);color:var(--text);padding:7px 14px;border-radius:99px;font-size:12.5px;text-decoration:none;cursor:pointer}
.pill.on{border-color:var(--acc);background:rgba(77,141,255,.14)}
.banner{border:1px solid var(--amb);background:rgba(255,176,32,.09);color:#ffd88a;padding:10px 14px;border-radius:12px;margin-bottom:16px;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:14px}
.kpi,.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.kpi b{display:block;font-size:26px;letter-spacing:-.02em}.kpi span{color:var(--mut);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
.card h3{margin:0 0 4px;font-size:14px}.card p.n{margin:0 0 12px;color:var(--mut);font-size:12px}
.row{display:grid;grid-template-columns:minmax(0,150px) 1fr 38px;gap:10px;align-items:center;margin:7px 0;font-size:12.5px}
.row .l{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#cfd5e6}.row .v{text-align:right;color:var(--mut)}
.bar{height:8px;background:#1b2030;border-radius:99px;overflow:hidden}.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--acc),#00d4ff);border-radius:99px}
.bar.g i{background:linear-gradient(90deg,var(--grn),#7be8b0)}.bar.a i{background:linear-gradient(90deg,var(--amb),#ffd27a)}
.spark{display:flex;align-items:flex-end;gap:5px;height:90px;margin-top:6px}.spark div{flex:1;background:linear-gradient(180deg,#00d4ff,var(--acc));border-radius:5px 5px 2px 2px;min-height:3px;position:relative}
.spark small{position:absolute;bottom:-18px;left:50%;transform:translateX(-50%);font-size:9.5px;color:var(--mut);white-space:nowrap}
table{width:100%;border-collapse:collapse;font-size:12.5px}td{padding:6px 4px;border-top:1px solid var(--line);vertical-align:top}td:first-child{color:var(--mut);white-space:nowrap;width:110px}
form.inline{display:inline}.empty{color:var(--mut);font-size:12.5px;padding:6px 0}
.login{max-width:380px;margin:12vh auto;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:26px}
.login input{width:100%;padding:11px 12px;border-radius:10px;border:1px solid var(--line);background:#0e1118;color:var(--text);margin:12px 0}
.login button{width:100%;padding:11px;border-radius:10px;border:0;background:#fff;color:#111;font-weight:700;cursor:pointer}
.err{color:#ff7b7b;font-size:12.5px}
</style></head><body>
{% if mode == 'disabled' %}
<div class="login"><h1>Dashboard disabled</h1><p class="empty">Set the <code>OFFICER_PASSWORD</code> environment variable (PythonAnywhere: Web tab, Environment variables) and reload the app to enable this page.</p></div>
{% elif mode == 'login' %}
<form class="login" method="post" action="/officer/login"><h1>Regulator Insights<small>Arixa - authorised users only</small></h1>
<input type="password" name="password" placeholder="Password" autofocus required>{% if error %}<div class="err">{{ error }}</div>{% endif %}
<button type="submit">Sign in</button></form>
{% else %}
<div class="wrap">
<header><h1>Arixa - Regulator Insights<small>Usage patterns across BIS and FSSAI queries</small></h1><div class="sp"></div>
<a class="pill {{ 'on' if src=='all' }}" href="/officer?src=all">All</a><a class="pill {{ 'on' if src=='real' }}" href="/officer?src=real">Real only</a><a class="pill {{ 'on' if src=='demo' }}" href="/officer?src=demo">Demo only</a>
<form class="inline" method="post" action="/officer/demo"><input type="hidden" name="csrf" value="{{ csrf }}"><input type="hidden" name="op" value="seed"><button class="pill" type="submit">Load demo data</button></form>
<form class="inline" method="post" action="/officer/demo"><input type="hidden" name="csrf" value="{{ csrf }}"><input type="hidden" name="op" value="clear"><button class="pill" type="submit">Remove demo data</button></form>
<a class="pill" href="/officer/logout">Sign out</a></header>
{% if src != 'real' and d.has_demo %}<div class="banner"><b>Simulated demo data is included.</b> These figures are generated for demonstration and are NOT real traffic. Use "Real only" to see genuine usage.</div>{% endif %}
<div class="kpis">
<div class="kpi"><b>{{ d.total_q }}</b><span>Questions asked</span></div>
<div class="kpi"><b>{{ d.scans }}</b><span>Label scans</span></div>
<div class="kpi"><b>{{ d.reports }}</b><span>PDF reports downloaded</span></div>
<div class="kpi"><b>{{ d.gap_rate }}%</b><span>Unanswered by dataset ({{ d.unmatched }})</span></div>
</div>
{% macro bars(items, cls='') %}{% if items %}{% for b in items %}<div class="row"><div class="l" title="{{ b.label }}">{{ b.label }}</div><div class="bar {{ cls }}"><i style="width:{{ b.pct }}%"></i></div><div class="v">{{ b.n }}</div></div>{% endfor %}{% else %}<div class="empty">No data yet.</div>{% endif %}{% endmacro %}
<div class="grid">
<div class="card"><h3>BIS vs FSSAI</h3><p class="n">Which regulator users are asking about</p>{{ bars(d.reg_bars) }}</div>
<div class="card"><h3>Queries by region</h3><p class="n">Approx. state of the nearest lab to users who shared location. {{ d.unknown_loc }} queries had no location.</p>{{ bars(d.state_bars) }}</div>
<div class="card"><h3>Most-asked products</h3><p class="n">Top matched products across both datasets</p>{{ bars(d.product_bars) }}</div>
<div class="card"><h3>Labs and offices users head to</h3><p class="n">Facilities chosen on the map (load indicator)</p>{{ bars(d.lab_bars,'g') }}</div>
<div class="card"><h3>Compliance flags from user checks</h3><p class="n">Raised by label scans and licence checks - indicators, not proven violations</p>{{ bars(d.flag_bars,'a') }}</div>
<div class="card"><h3>Languages</h3><p class="n">Language of the question</p>{{ bars(d.lang_bars) }}</div>
<div class="card"><h3>Question types</h3><p class="n">What the assistant was asked to do</p>{{ bars(d.intent_bars) }}</div>
<div class="card"><h3>Dataset gaps</h3><p class="n">Recent questions the datasets could not answer</p>
{% if d.gaps %}<table>{% for g in d.gaps %}<tr><td>{{ g.when }}</td><td>{{ g.text }}</td></tr>{% endfor %}</table>{% else %}<div class="empty">None recorded.</div>{% endif %}</div>
<div class="card" style="grid-column:1/-1"><h3>Questions per day</h3><p class="n">Last 14 days</p>
{% if d.daily %}<div class="spark" style="margin-bottom:22px">{% for x in d.daily %}<div style="height:{{ [x.pct,4]|max }}%" title="{{ x.day }}: {{ x.n }}"><small>{{ x.day }}</small></div>{% endfor %}</div>{% else %}<div class="empty">No data yet.</div>{% endif %}</div>
</div></div>
{% endif %}
</body></html>"""


@app.route("/officer", methods=["GET"])
def officer():
    if not _officer_password():
        return render_template_string(OFFICER_HTML, mode="disabled")
    if not _officer_ok():
        return render_template_string(OFFICER_HTML, mode="login", error=request.args.get("e"))
    if not ANALYTICS_OK:
        return Response("Analytics database is not writable on this server.", status=503, mimetype="text/plain")
    src = request.args.get("src", "all")
    if src not in ("all", "real", "demo"):
        src = "all"
    return render_template_string(OFFICER_HTML, mode="dash", d=_officer_data(src), src=src, csrf=_csrf())


@app.route("/officer/login", methods=["POST"])
def officer_login():
    pw = _officer_password()
    given = request.form.get("password", "")
    if pw and hmac.compare_digest(given.encode("utf-8"), pw.encode("utf-8")):
        session["officer_ok"] = True
        return redirect("/officer")
    return redirect("/officer?e=Incorrect+password")


@app.route("/officer/logout")
def officer_logout():
    session.pop("officer_ok", None)
    return redirect("/officer")


@app.route("/officer/demo", methods=["POST"])
def officer_demo():
    if not _officer_ok() or not hmac.compare_digest(request.form.get("csrf", ""), session.get("officer_csrf", "x")):
        return Response("Not allowed.", status=403, mimetype="text/plain")
    try:
        with closing(_db()) as c:
            c.execute("DELETE FROM events WHERE is_demo=1")
            c.commit()
        if request.form.get("op") == "seed":
            _seed_demo()
    except Exception as e:
        app.logger.warning("demo data op failed: %s", e)
    return redirect("/officer?src=all")


if __name__ == "__main__":
    app.run(debug=True)
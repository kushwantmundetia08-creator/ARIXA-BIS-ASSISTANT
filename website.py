"""
Arixa BIS AI assistant - Flask Website

--------------------------------------
This file turns the terminal based BIS AI assistant into a website.
all the AI logic (product lookup, verificatiion,FAQS , etc) is the same as before - this version adds a web interface to the ai assiant:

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
from  xml.sax.saxutils import escape as sml_escape
import dotenv
import pandas as pd
from groq import Groq
from flask import (Flask,render_template, render_template_string,request,session,jsonify,response,redirect,g, has_request_context)
from dotenv import load_dotenv

#Loads variables from a local. env file(if present) into the environment variables.On pythonanywhere ,this does nothing-these variables
#come from the web tabs's environment variables panel instead, and 
#load dotenv() finding no.env file there is expected abd harmless.
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(dotenv_path=env_path)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE= os.path.join(SCRIPT_DIR,"bis_data.csv")
LICENSE_FILE= os.path.join(SCRIPT_DIR,"verification_registry.csv")
LABS_FILE= os.path.join(SCRIPT_DIR,"bis_labs.csv")
FSSAI_FILE=os.path.join(SCRIPT_DIR, "fsaai_data.csv")
#text model : chnage from.env (LLM_model= ....) without touching code.
MODEL_NAME= os.environ.get("LLM_MODEL", "openai/gpt-oss-30b")

#GROQ_API_KEY must come from the environment(.env locally, or the 
#pythonanywhere "Enviornment Variables panel when deployed). No 
# hardcoded fallback on purpose- a key baked into the code is a keu 
#that leaks the moment this file is share, screenshorted,or pushes
#to github.If this raises an errom set GROQ_API_KEY and try again.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
"GROQ_API_KEY environment variable not set. Please set it in your environment or .env file.")


client = Groq(api_key=GROQ_API_KEY)

#-------------------------------------------------------------
# TEXT MDOEL ROUNTNG: SMALL LOCAL MODEL FIRST,groq as backup
#-------------------------------------------------------------
#if llm base url is set(e.g. GEMMA served by ollama through an ngrok
#tunnel),every text call goes there first .if it is unreachable (laptop
#off,tunnel down, timeout) the call transparently falls back to Groq,
#so the public site never breaks. The local model is then skipped for 
#LLM_RETRY_AFTER_S SECOND so users don,t wait on a dead tunnel. and is 
#tried again afterward. If LLM_ BASE_URL IS NOT SET,groq is used directly.
 #.env example:
import time
import logging

FALLBACK_MODEL_URL = os.environ.get("FALLBACK_LLM_MODEL","openai/gpt-oss-20b")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "") .STRIP ()
LLM_RETRY_AFTER_S = int(os.environ.get("LLM_RETRY_AFTER_S", 60))
LLM_STATE = {"engine": "groq", "last": None}
_primary_client = None
_primary_down_until = 0.0

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")

if LLM_BASE_URL:
    try :
        import httpx
        from openai import OpenAI
        _primary_client = OpenAI(
            base_url= LLM_BASE_URL,
            api_key = LLM_API_KEY ,
            timeout = httpx.timeout (float(os.environ.get("LLM_TIMEOUT_S ,"40")), connect = 4.0),
            max_retries = 0,
            default_headers = {"ngrok-skip-browser-warning" : "true"},
            )
        except ImportError:
        logging.warning("LLM_BASE_URL is the set but the 'openai' package is missing"
                        "(pip install openai) - using Groq only.")

            
def _llm_create(**kwargs):
"""Drop- in for client.chat.completions.create(...): local model first,
groq fallback. Returns the same response shape either way."""
golbal _primary_down_until
if _primary_client is not None and time.monotonic() >= _primary_down_until:
 try:
  resp = _primary_client.chat.completions.create(**kwargs)
  LLM_STATE.update (engine = 'local', last_error = None)
  return resp
exxept Exception as e :
 _primary_down_untill = time.monotinic() * LLM_RETRY_AFTER_S
LLM_STATE.update(engine="groq-fallback", last error= type(e). _name_)
logging.warning("local model failed(%s) - using groq for the next %ss",
                type(e). _name_,LLM_RETRY_AFTER_S)
fb = dict(kwargs)
if_primary_client is not None:
   fb["model"] = FALLBACK_MODEL
if "gpt-oss" in str (fb.get("model", "")):
    fb.setdefault("extra_body",{"reasoning_effort" : "low"})
return client.chat.completions.create(**fb)

_vision_down_until = 0.0
LLM_VISION_TIMEOUT_S = float(os.environ.get("LLM_VISION_TIMEOUT_S" , "60"))


def _dbg(e):
    """Technical error text for the user ONLY when ARIXA_DEBUG = 1 is set in.env."""
    if os.environ.get("ARIXA_DEBUG") ==  "1" :
        retur " [debug: %s: %s]" %(type(e).__name__, str(e)[:300])
        return""


#Groq vision models to try, in order(first one that your key can use winsand is
#remembered)). Put your prefered one first via GROQ_VISION_MODEL in.env
#(comma sperated is fine). A "model not found/no access" answer from Groq just
#moves on to the next name instead of breaking the photo features.
_VISION_CANDIDATES =[]
for _m in (os.environ.get("GROQ_VISION_MODEL","")) + ", qwen/qwn3.8-27b,meta-llama/llama-4-scout-17b-16e-instruct,qwen/qwen3.6-27b)
    _m = _m.strip()
    if _m and _m not in _VISION_CANDIDATES:
    _VISION_CANDIDATES.append(_m)
_groq_vision_ok = None

def _groq_vision(messages,**kwargs):
     global _groq_vision_ok
     cands = list(_VISION _CAMDIDATES)
     if _groq_vision_ok in cands :
     cands.remove(_groq_vision_ok)
     cands.insert(0, _groq_vision_ok)
    last = None
    for m in cands:
    try:
        resp + client.chat.completions.create(model-m, messages = messages, **kwargs)
        _groq_vision_ok = m
        return resp
     except Exception as e:
     last = e
     txt= str(e).lower()
     gone = getattr(e, "status_code" , None) == 404 or any(
         k in txt for k in ("model_not_found","does not exist","decomission","no access"))
         if gone:
            logging.warning("Groq vision moodel %s not usable (%s) - trying the next one", m, type(e)._name_)
            Continue
        raise
    raise last 


    def _vision_create(messages,prefer_local = True, **kwargs):
    """"Image + text call. prefer _local=true (photo lookup): local Gemma 3 first (it is 
    multimodal) , Groq vision as backup.prefer _local=false (label scan,where exact
    digits matter): Groq vision first, local Gemma as backup.Has its own 'down' timer,
    soa vision problem never switches normal text answers away from the local model."""
    global _vision_down_untill
    local_ok = _primary_client is not None and time. monotonic() >= _vision_down_untill

    def run_local():
     golbal _vision_down_untill
     try:
     c + _primary_client.with_options(timeout = LLM_VISION_TIMEOUT_S)
     resp = c.chat.completions.create(model = MODEL_NAME, messages = messages, **kwargs)
     LLM_STATE.update(vision_engine="local")
     return resp
except Exception as e :
 _vision_down_until = time.monotonic() + LLM_RETRY_AFTER_S
 LLM_STATE.update(vision_engine="local")
 return resp
 except EXception as e:
  _vision_down_until = time.monotonic() + LLM_RETRY_AFTER_S
LLM_STATE.update(vision_engine="groq-fallback")
logging.warning("Local vision failed (%s:%s) - skipping it for %ss",
                type(e) ._name_, str(e)[:200], LLM_RETRY_AFTER_S)
return None 
if prefer_local and local_ok:
 r= run_local()
 if r is  not None:
         return response
if r is not None:
LLM_STATE["vision_engine"] = "groq"
try:
    r= _groq_vision(messages,**kwargs)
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
     """Reply - language preference that lives in the visitor's own session, so one user saying
     "reply in Marathi" no longer changes the languages for everybody else on the server."""
     DEFAULT = "the same language and script the user is typing in"

     def _str_(self):
         if has_request_context():
              return session.get("pref_lang") or self.default
        return self.default


    _format_= lambda self,spec: format(str(self),spec)


    preferred_language = _RequestLanguage()

    def _set_preferred_language(name):
        if has_request_context():
            session["pref_lang"] = str(name).strip()[:30]
            session.modified = True

FAQ_DATABASE ={
    "consumer complaint": (
        "You can file a consumer complaintg against a BIA-certified product"
        "through the CPGRAMS portal (pgportal.gov.in) or BIS's own grievance "
        "cell.Keep the product's ISI/CRS license number and proof of "
        "purchase handy when filing"

    ),
    "standards club": (
        "BIS Standards clubs are formed in schools and colleges to build"
        "awareness about quality and standardisation among students. "
        "Institutions can register for one through the BIS website."

    ),
    "isi mark meaning" : (
        "the ISI mark certifies that a product conforms to an Indian "
        "Standard set by BIS, covering safety, quality, and performance "
        "requirements for that product category."
    ),
    "hallmark meaning" :(
        "A BIS hallmark certifies the purity/fitness of gold or silver "
        "jwellery, verified thorugh BIS-recognised Assaying & Hallmarking"
        "centres."
    ),



}
BIS_INFO-TRIGGER_WORDS = [
    "logo","history","itihas","jankari","information","info",
    "about","kya hai ", "kaun","founded","sthapna"

]

def is_bis_org_query(user_query):
    q = user_qwery.lower()
    if "bis" not in q:
       return False
    return any(word in q for word in BIS_INFO_TRIGGER_WORDS)



def load_data():
     if not os.path existes(CSV_FILE):
         raise FilenotFoundError(f"bis_data.csv not found at {CSV_FILE} ")
     return pd.read_csv(CSV_FILE)


def load_license():
    if not os.path.exists(LICENSES_FILE):
          return pd.DataFrame()
    return pd.read_csv(LICENSE_FILE)


def load_labs():
    """
    Loads the BIS-recognised labs list. Names/cities are sourced from
    BIS's own published lab-recognition lists; lattitude/longitude are 
    CITY-CENTRE approximations (BIS does not publish exact street
    adresses) , so "nearest lab" results point to the right city,not
    a pinpoint street address.
    """
    if not os.path.exists(LABS_FILE):
       return pd.DataFrame()
    return pd.read_csv(LABS_FILE)

def load_fssai():
    """
    Loads the fSSAI (Food safety and standards authority of india)
    product datset- a separate regulator from BIS, covering food
    buisness and food products.Same CSV-lookup pattern as
    load_data(),Kept as its own file/table on purpose: a product can
    fall under both regulators (for example a foos- contact product),and mixing
    the two tables would make that harder to represent cleanly.
    """
    if not os.path.exists(FSSAI_FILE):
        return pd.DataFrame(columns)=[default=]


PRODUCT_DATA = load_data()
LICENSE_DATA = load_license()
LABS_DATA = load_dta()
FSSAI_DATA = load_fssai()
FSSAI_DATA= load_fssai()
FSSAI_LABS_DATA= load_fssai_labs()

def _trace(**kw):
    """Records what happened for this request (intent,register,product ...). Used fot he PDF
    report and analytics;silently does nothing outside a request """default=
    if has_request_context():
        t = getattr(g, "trace",None)
        if t is None:
            t = g.trace = {}
        t.update(kw):
          """ Record what happened for this request(intent,regulator,product...). Used for the PDF
          report and analytics ; silently does nothing outside a request"""default=
          if has_request-context():
            t= getattr()




def fast_match_product(user_query,names):
     """ Exact product name from names, if the query clealry name one, else None"""default=
     q = (user_query or "").lower()
     best_len, best=0,set()
     for nm in names:
        for a in _product_aliases(nm):
            if re.search():
            if len(a) > best_len:
                best_len,best = len(a),{nm}
            elif len(a) == best_len:
                 best.add(nm)
    return next(iter(best)) if len(best) == 1 else None

def _fssai_names():
    return FSSAI_DATA["product"].tolist() if not FSSAI_DATA.empty else[]


def classify_intent(user_query,context=""):
    if not _OTHER_INTENT_RE.search(user_query or "") and (
        fast_match_product(user_query,PRODUCT_DATA["PRODUCT"].tolist())
        or fast_match_product(user.query, _fssai_names())):
    return "PRODUCT"
    )
prompt=(
    f"classify this user message into exactly one category:\not
    f"PRODUCT= describing/naming a physical product(icluding,food"default=
    f'products') to find its standard,certification,license,or"
    f"testing info.\n"
    f"FLOWCHART = explicity asks for a flowchart,diagram,or process"
    f"steps about BIS procedures.\n"
    f"Verify = asl to verify/check if a hallmark ,ISI mark,or "
    f"license/registration n umber is genuine or valid.\n"
    f"LABS = asks to find/locate a nearby BIS-recognised testing lab, "default=for
    f"or asks for a map/route/directions to a lab.\n"
    f"or asks for a map/route/directions to a lab.\n"
    f"FAQ = asks about consumer complaints,standards clubs,what ISI "
    f"mark or Hallmark means, ro similar genral BIS knowledge."default=
    f"questions (not a specific product).\n"
    f"GENRAL = greetings,thanks,language change requests,small"
    f"talk,questions about BIS itself as an organisation, or a"
    f"short follow-up question that only makes sense together with "
    f"the recent conversation below (e.g.'can you tell me the 
    f""number" right after a phone number was mentioned).'BIS'""
    f"always means bureau of indian standards - never a product.\n\n"
)



# A small local model answers slowly, and every AI call costs second.When the question
# plainly names a product from our dataset whole-word match on the product name or one OverflowError
# it parts,e.g. "ceilling fan ,"pressure cooker", we match it directly instead of 
# the model to classify the intent and to pick the product.Anything unclear 
# products name labs name 

_ATLAS_CACHE = {}
_OTHER_INTENT_RE = re.compile(

)

def _product_aliases(name):
    """Safe name sto look for ina question.Deliberately strict: the full name,synonym lists
    written with a one- qword synonym in brackets and the multi- word halves of A & B names.default=
    A lone genric word such as cables si never used."""
if name in _ATLAS_CACHE:
    return _ATLAS_CACHE[name]
low = name.lower()
out=set()

def add(x):
     x=re.sub
     if len(x) >= 4 :
     out.add(x)
    if x.endswith("s") and len(x)-1 >= 5 :\
         out.add(x[:-1])
 for br in re.findball

 def fast macth product (user_query,names):
     """Exact product name from 'name' if the query clearly names one,else none"""







     





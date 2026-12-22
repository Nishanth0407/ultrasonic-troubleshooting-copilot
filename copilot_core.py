"""
copilot_core.py
================
The "brain" of the Ultrasonic Design Troubleshooting Copilot.

This file is written as plain, step-by-step FUNCTIONS instead of classes,
so it's easy to read top to bottom: each function does one clear thing,
takes plain inputs (text, numbers, DataFrames), and returns plain outputs
(strings, numbers, dicts). There is no hidden state and no inheritance.

Both the Jupyter notebook and the Streamlit app (app.py) import this same
file, so the diagnosis logic only exists in ONE place.

----------------------------------------------------------------------
HOW A DIAGNOSIS WORKS (the big picture):

    engineer's problem description (plain English)
            |
            v
    1. classify_problem()        -- which of the 8 categories is this?
            |
            v
    2. search_knowledge_base()   -- find the most relevant reference text
            |
            v
    3. run the relevant calculator (speed of sound / reflection / blind zone)
            |
            v
    4. call_llm() x 3            -- root cause -> recommended actions -> final decision
            |
            v
    a DiagnosticResult dict, ready to print or show in a web page

The single function that runs all of this for you is `diagnose()` near the
bottom of this file.
----------------------------------------------------------------------
"""

import re
import hashlib
import numpy as np
import pandas as pd
import os
try:
    import faiss
except ImportError:
    faiss = None

class _NumpyExactIP:
    """Exact inner-product equivalent for CPU-only analysis without FAISS."""
    def __init__(self, dimensions):
        self.vectors = np.empty((0, dimensions), dtype=np.float32)
    def add(self, vectors):
        self.vectors = np.concatenate([self.vectors, vectors], axis=0)
    def search(self, query, k):
        scores = query @ self.vectors.T
        ids = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, ids, axis=1), ids

def _flat_ip(dimensions):
    return faiss.IndexFlatIP(dimensions) if faiss is not None else _NumpyExactIP(dimensions)


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


# ============================================================================
# PART 1 -- Loading the data
# ============================================================================

def load_knowledge_base(csv_path: str) -> pd.DataFrame:
    """Loads the troubleshooting knowledge base (the 'library' of technical
    facts the copilot searches through)."""
    return pd.read_csv(csv_path)


def load_impedance_table(csv_path: str) -> pd.DataFrame:
    """Loads the acoustic-impedance reference table, used by the
    reflection-coefficient calculator."""
    return pd.read_csv(csv_path)


def load_blindzone_rules(csv_path: str) -> pd.DataFrame:
    """Loads the rule table used by the blind-zone diagnostic tool."""
    return pd.read_csv(csv_path)


# ============================================================================
# PART 2 -- Searching the knowledge base (a simple search engine)
# ============================================================================
#
# We turn each row of text into a short list of numbers (a "vector") that
# captures roughly what the text is about. Similar text gets similar
# vectors. To find relevant knowledge for a new question, we turn the
# question into a vector the same way and look for the closest matches.
#
# We build those vectors in two steps, both standard and well-understood:
#   1. TF-IDF: turns each piece of text into a row of word-importance scores
#   2. SVD:    compresses that row down to a small, dense vector (this
#              combination is the classic "LSA" technique)
#
# FAISS is just a fast library for finding the closest vectors in a big
# pile of vectors -- think of it as a fast nearest-neighbour search tool.


def build_search_index(knowledge_df: pd.DataFrame, text_column: str = "text",
                        category_column: str = "category", n_dimensions: int = 32) -> dict:
    """Builds a small search engine over the knowledge base.

    Returns a plain dict (not a class!) holding everything later searches
    need:
        index["vectorizer"]      -- turns new text into TF-IDF scores
        index["svd"]             -- compresses TF-IDF scores into a small vector
        index["faiss_index"]     -- fast nearest-neighbour search over all rows
        index["records"]         -- the original rows, as a list of dicts
        index["category_index"]  -- one small FAISS index per category, for
                                     fast filtered search (see search_knowledge_base)
    """
    texts = knowledge_df[text_column].tolist()
    records = knowledge_df.to_dict("records")

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_scores = vectorizer.fit_transform(texts)

    # n_dimensions can't exceed the number of rows/words we have
    safe_dims = max(2, min(n_dimensions, tfidf_scores.shape[0] - 1, tfidf_scores.shape[1] - 1))
    svd = TruncatedSVD(n_components=safe_dims, random_state=0)
    vectors = svd.fit_transform(tfidf_scores).astype("float32")
    vectors = _normalize_rows(vectors)  # so that "closeness" = cosine similarity

    faiss_index = _flat_ip(vectors.shape[1])
    faiss_index.add(vectors)

    # Pre-build one small index per category ONCE here, not per search --
    # this is what makes filtering by category fast instead of slow.
    rows_by_category = {}
    for i, row in enumerate(records):
        rows_by_category.setdefault(row.get(category_column), []).append(i)

    category_index = {}
    for category, row_ids in rows_by_category.items():
        small_index = _flat_ip(vectors.shape[1])
        small_index.add(vectors[row_ids])
        category_index[category] = {"faiss_index": small_index, "row_ids": row_ids}

    return {
        "search_backend": "FAISS" if faiss is not None else "NumPy exact inner product",
        "vectorizer": vectorizer,
        "svd": svd,
        "faiss_index": faiss_index,
        "records": records,
        "category_index": category_index,
    }


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Scales each vector to length 1, so inner-product search behaves like
    cosine-similarity search."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    lengths[lengths == 0] = 1  # avoid dividing by zero
    return vectors / lengths


def _text_to_vector(text: str, index: dict) -> np.ndarray:
    tfidf_scores = index["vectorizer"].transform([text])
    vector = index["svd"].transform(tfidf_scores).astype("float32")
    return _normalize_rows(vector)


def search_knowledge_base(query_text: str, index: dict, top_k: int = 3,
                           category: str = None) -> list:
    """Finds the `top_k` knowledge-base rows most relevant to `query_text`.

    If `category` is given, only searches within that category (faster and
    more precise, since we pre-built a small index per category above).
    Returns a list of dicts, each the original row plus a similarity score.
    """
    query_vector = _text_to_vector(query_text, index)

    if category and category in index["category_index"]:
        bucket = index["category_index"][category]
        k = min(top_k, len(bucket["row_ids"]))
        similarities, local_positions = bucket["faiss_index"].search(query_vector, k)
        row_ids = [bucket["row_ids"][p] for p in local_positions[0]]
        similarities = similarities[0]
    else:
        k = min(top_k, len(index["records"]))
        similarities, row_ids = index["faiss_index"].search(query_vector, k)
        row_ids, similarities = row_ids[0], similarities[0]

    results = []
    for rank, (row_id, score) in enumerate(zip(row_ids, similarities)):
        if row_id < 0:
            continue
        result = dict(index["records"][row_id])
        result["similarity"] = round(float(score), 3)
        result["rank"] = rank + 1
        results.append(result)
    return results


# ============================================================================
# PART 3 -- Engineering calculators
# ============================================================================
# These are plain physics/engineering formulas -- no AI involved. They give
# the copilot's conclusions real numbers to point to, instead of just
# opinions.

def speed_of_sound(temperature_c: float) -> float:
    """Speed of sound in air, in m/s, as a function of temperature (°C).
    Simple linear approximation: V = 331 + 0.6 * T"""
    return 331 + 0.6 * temperature_c


def distance_with_temperature_correction(nominal_temp_c: float, actual_temp_c: float,
                                          echo_time_s: float) -> dict:
    """Compares the distance you'd calculate using a FIXED speed of sound
    (nominal_temp_c) against the CORRECT distance using the actual
    temperature -- this quantifies the error a fixed-speed assumption
    introduces."""
    v_nominal = speed_of_sound(nominal_temp_c)
    v_actual = speed_of_sound(actual_temp_c)
    distance_uncorrected = (v_nominal * echo_time_s) / 2
    distance_corrected = (v_actual * echo_time_s) / 2
    error_m = distance_uncorrected - distance_corrected
    return {
        "speed_nominal_m_s": round(v_nominal, 2),
        "speed_actual_m_s": round(v_actual, 2),
        "distance_if_uncorrected_m": round(distance_uncorrected, 4),
        "distance_corrected_m": round(distance_corrected, 4),
        "error_m": round(error_m, 4),
        "error_percent": round(100 * error_m / distance_corrected, 2) if distance_corrected else None,
    }


def lookup_impedance(material: str, impedance_df: pd.DataFrame) -> float:
    """Looks up a material's acoustic impedance (Z) by name."""
    row = impedance_df.loc[impedance_df["material"] == material]
    if row.empty:
        raise KeyError(f"Unknown material '{material}'. Options: {list(impedance_df['material'])}")
    return float(row["acoustic_impedance_rayl"].iloc[0])


def reflection_coefficient(z1: float, z2: float) -> float:
    """Idealised intensity reflection coefficient between two materials:
    R = [(Z2 - Z1) / (Z2 + Z1)]^2. Bigger R means more of the sound
    bounces back (a stronger echo); smaller R means a weaker echo."""
    return ((z2 - z1) / (z2 + z1)) ** 2


def check_blindzone_rules(topology: str, pulse_count: int, ringing_behaviour: str,
                           rules_df: pd.DataFrame) -> list:
    """Looks up diagnostic guidance for a blind-zone problem, based on
    transducer topology, pulse count and ringing behaviour. Returns
    guidance text, not an exact calculated value -- blind-zone size
    depends on hardware details this tool doesn't have, so it points the
    engineer toward what to check rather than guessing a number."""
    if pulse_count is not None:
        pulse_count = int(pulse_count)
        if pulse_count < 1:
            raise ValueError("Pulse count must be positive.")
        band = "low (<8)" if pulse_count < 8 else "high (>=15)" if pulse_count >= 15 else None
    else:
        band = None
    # Unknown settings are not invented; only return rules consistent with supplied fields.
    matches = rules_df.copy()
    if topology and topology != "unknown":
        matches = matches[matches["topology"].isin([topology, "unknown"])]
    if ringing_behaviour:
        matches = matches[matches["ringing_behaviour"] == ringing_behaviour]
    if pulse_count is not None:
        matches = matches[matches["pulse_count_band"].isin([band, "any"])]
    return matches.to_dict("records")


# ============================================================================
# PART 4 -- Understanding the engineer's problem description
# ============================================================================

CATEGORIES = [
    "Temperature-related errors", "Echo detection problems", "Transducer-related problems",
    "Noise and interference", "Gain and threshold configuration", "Blind-zone problems",
    "Hardware configuration", "Measurement accuracy",
]

# A few obvious keywords per category -- a cheap, fast first signal that we
# combine with the smarter vector search below.
CATEGORY_KEYWORDS = {
    "Temperature-related errors": ["temperature", "heat", "cold", "thermal", "drift", "degrees"],
    "Echo detection problems": ["weak echo", "missing echo", "no echo", "faint", "foam", "soft surface"],
    "Transducer-related problems": ["transducer", "no echo at all", "new transducer", "cracked", "swapped"],
    "Noise and interference": ["noise", "false detection", "motor", "interference", "emi"],
    "Gain and threshold configuration": ["gain", "threshold", "distant target", "far target", "sensitivity"],
    "Blind-zone problems": ["blind zone", "close range", "minimum distance", "near range", "pulses"],
    "Hardware configuration": ["bring-up", "register", "reset", "firmware", "evm", "configuration"],
    "Measurement accuracy": ["offset", "bias", "shorter than", "longer than", "inaccurate", "calibration"],
}


def extract_parameters(problem_text: str) -> dict:
    """Pulls out any numbers/settings the engineer mentioned, using simple
    pattern matching (regular expressions) -- e.g. "at 45C" -> temperature_c=45."""
    params = {}

    match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:deg|degrees?|\u00b0)?\s*c\b", problem_text, re.I)
    if match:
        params["temperature_c"] = float(match.group(1))

    match = re.search(r"(\d+)\s*puls", problem_text, re.I)
    if match:
        params["pulse_count"] = int(match.group(1))

    if re.search(r"closed[- ]structure", problem_text, re.I):
        params["topology"] = "closed_structure"
    elif re.search(r"open[- ]structure", problem_text, re.I):
        params["topology"] = "open_structure"

    return params


def classify_problem(problem_text: str, index: dict) -> str:
    """Decides which of the 8 categories best matches the problem
    description, by combining two signals:
      1. simple keyword matches (cheap, fast)
      2. how well the text matches each category in the knowledge base
         (smarter, catches phrasing keywords miss)
    """
    text_lower = problem_text.lower()
    keyword_scores = {
        category: sum(keyword in text_lower for keyword in keywords)
        for category, keywords in CATEGORY_KEYWORDS.items()
    }

    # Smarter signal: how similar is the problem text to each category's
    # knowledge-base entries?
    search_scores = {category: 0.0 for category in CATEGORIES}
    for category in CATEGORIES:
        hits = search_knowledge_base(problem_text, index, top_k=3, category=category)
        if hits:
            search_scores[category] = sum(h["similarity"] for h in hits) / len(hits)

    combined_scores = {
        category: 0.6 * search_scores[category] + 0.4 * (keyword_scores[category] / 3.0)
        for category in CATEGORIES
    }
    return max(combined_scores, key=combined_scores.get)


# ============================================================================
# PART 5 -- Keeping prompts small enough for a limited context window
# ============================================================================
#
# A small local model (like Qwen3.5-2B here) may be run with a limited
# context budget to keep it fast. We measure "size" in WORDS, which is a
# simple, good-enough stand-in for token count (a real tokenizer usually
# counts a few more tokens than words, so this is a safe/conservative
# estimate).

def trim_to_word_budget(text: str, max_words: int) -> str:
    """Shortens `text` to at most `max_words` words, cutting at the last
    full sentence where possible."""
    words = text.split()
    if len(words) <= max_words:
        return text
    trimmed = " ".join(words[:max_words])
    last_period = trimmed.rfind(". ")
    return trimmed[:last_period + 1] if last_period > len(trimmed) * 0.5 else trimmed


def fit_evidence_to_budget(evidence_list: list, max_words: int) -> list:
    """Keeps the most relevant evidence chunks until we run out of our word
    budget, instead of always keeping a fixed number of chunks."""
    kept, words_used = [], 0
    for chunk in sorted(evidence_list, key=lambda c: -c["similarity"]):
        chunk_words = len(chunk["text"].split())
        if words_used + chunk_words > max_words:
            continue
        kept.append(chunk)
        words_used += chunk_words
    return kept


# ============================================================================
# PART 6 -- Calling the language model (one simple function, one job)
# ============================================================================
#
# Every language-model request is sent to the one required Qwen model server.
# There is no offline backend or automatic fallback in this project.

_response_cache = {}  # repeated prompts reuse a successful Qwen response
MODEL_SERVER_URL = os.environ.get("MODEL_SERVER_URL", "http://127.0.0.1:8765")


def call_llm(system_prompt: str, user_message: str, backend: str = "model_server",
             model_name: str = "", colab_model=None, max_new_tokens: int = 400) -> str:
    """Send a prompt to the mandatory, shared Qwen model server.

    There is deliberately no offline answer. If Qwen is unavailable, this
    function raises an error so the user never mistakes a placeholder for
    a model-generated diagnosis.
    """
    if backend != "model_server":
        raise RuntimeError(
            f"Unsupported backend {backend!r}. This project requires the "
            "Qwen3.5-2B-Q4_K_M model_server backend."
        )

    cache_key = hashlib.md5(
        f"{backend}::{system_prompt}::{user_message}".encode("utf-8")
    ).hexdigest()
    if cache_key in _response_cache:
        return _response_cache[cache_key]

    import requests
    response = requests.post(
        f"{MODEL_SERVER_URL}/chat",
        json={
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": int(max_new_tokens),
        },
        timeout=600,
    )
    response.raise_for_status()
    payload = response.json()
    answer = str(payload.get("answer", "")).strip()
    if not answer:
        raise RuntimeError("Qwen model server returned an empty response.")

    _response_cache[cache_key] = answer
    return answer


def load_required_gpu_model(repo_id: str = "unsloth/Qwen3.5-2B-GGUF",
                            filename: str = "Qwen3.5-2B-Q4_K_M.gguf",
                            context_size: int = 6000):
    """Load the required Qwen GGUF model with GPU offload or fail loudly.

    This function never returns None. The notebook's shared model server
    calls it once, so Streamlit and Gradio do not create duplicate copies.
    """
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required for this project. In Colab choose "
            "Runtime > Change runtime type > T4 GPU, then rerun the notebook."
        )

    try:
        from llama_cpp import Llama
        import llama_cpp.llama_cpp as llama_cpp_bindings
    except Exception as exc:
        raise RuntimeError(
            "llama-cpp-python could not be imported. Re-run Section 4.2 "
            "to install a CUDA-enabled llama-cpp-python wheel."
        ) from exc

    gpu_check = getattr(llama_cpp_bindings, "llama_supports_gpu_offload", None)
    if gpu_check is not None and not gpu_check():
        raise RuntimeError(
            "The installed llama-cpp-python build does not support GPU offload. "
            "Re-run Section 4.2 and install a CUDA-enabled wheel."
        )

    print(f"Loading required model: {repo_id}/{filename}", flush=True)
    model = Llama.from_pretrained(
        repo_id=repo_id,
        filename=filename,
        n_gpu_layers=-1,
        n_ctx=context_size,
        verbose=False,
    )
    print("Required Qwen model loaded successfully with GPU offload.", flush=True)
    return model


# ============================================================================
# PART 7 -- Action playbook (what to recommend, per category)
# ============================================================================

ACTION_PLAYBOOK = {
    "Temperature-related errors": [
        "Enable/verify the temperature sensor input is read and applied before computing distance.",
        "Apply V = 331 + 0.6*T rather than a fixed speed of sound.",
        "Re-run the measurement at two different temperatures and confirm the corrected distance stays constant.",
    ],
    "Echo detection problems": [
        "Re-test against a hard, flat, perpendicular reference target.",
        "Confirm transducer drive frequency matches the transducer's resonant frequency.",
        "Increase gain or burst count incrementally while monitoring the noise floor.",
    ],
    "Transducer-related problems": [
        "Measure transducer resonant frequency/impedance against datasheet values.",
        "Visually inspect for housing cracks or moisture ingress.",
        "Swap in a known-good transducer of the same part number to isolate the fault.",
    ],
    "Noise and interference": [
        "Power-cycle nearby noisy circuitry while monitoring the noise floor.",
        "Add shielding/grounding or increase physical separation from noise sources.",
        "Try an alternate operating frequency if cross-talk is suspected.",
    ],
    "Gain and threshold configuration": [
        "Plot measured echo amplitude vs. distance against the configured threshold curve.",
        "Switch to a distance-dependent (time-varying) threshold if using a fixed one.",
        "Re-tune gain against the application's expected minimum target reflectivity.",
    ],
    "Blind-zone problems": [
        "Reduce transmit pulse count if the application allows a shorter max range.",
        "Add/verify damping components appropriate to the transducer topology.",
        "Re-measure blind zone experimentally after each change.",
    ],
    "Hardware configuration": [
        "Reset to default register/firmware configuration and re-verify basic operation.",
        "Check supply rail stability under load.",
        "Confirm the correct transducer profile is loaded for the connected hardware.",
    ],
    "Measurement accuracy": [
        "Characterize offset across multiple distances against a known reference.",
        "Apply a fixed calibration offset if the error is constant across distance.",
        "Re-check speed-of-sound / temperature compensation if the error grows with distance.",
    ],
}


# ============================================================================
# PART 8 -- The master function: run a full diagnosis, step by step
# ============================================================================

def diagnose(problem_text: str, index: dict, impedance_df: pd.DataFrame,
             blindzone_df: pd.DataFrame, extra_params: dict = None,
             backend: str = "model_server", model_name: str = "", colab_model=None,
             max_context_words: int = 3000) -> dict:
    """Runs the full pipeline on one problem description and returns a
    dict with everything found along the way. This is the ONE function
    both the notebook and the Streamlit app call.

    Steps (each one is a function defined above):
      1. extract_parameters   -- pull out numbers mentioned in the text
      2. classify_problem     -- which of the 8 categories is this?
      3. search_knowledge_base-- find relevant reference text
      4. run a calculator     -- if the category has one that applies
      5. call mandatory Qwen three times -- root cause, actions, then final decision
    """
    # --- Step 1: parameters ---
    if not problem_text or not problem_text.strip():
        raise ValueError("Enter a problem description.")
    params = extract_parameters(problem_text)
    if extra_params:
        params.update(extra_params)

    # --- Step 2: category ---
    category = classify_problem(problem_text, index)

    # --- Step 3: evidence from the knowledge base, trimmed to fit ---
    raw_evidence = search_knowledge_base(problem_text, index, top_k=5, category=category)
    evidence = fit_evidence_to_budget(raw_evidence, max_context_words)
    evidence_text = "\n".join(f"[{e['doc_id']} sec {e['section']}] {e['text']}" for e in evidence)

    # --- Step 4: run a calculator, if this category has one ---
    calculations = {}
    if "temperature_c" in params and "echo_time_s" in params:
        echo_time = float(params["echo_time_s"])
        temp = float(params["temperature_c"])
        nominal = float(params.get("nominal_temp_c", 25.0))
        if not np.isfinite([echo_time, temp, nominal]).all() or echo_time <= 0 or min(temp, nominal) < -20 or max(temp, nominal) > 60:
            raise ValueError("Provide positive echo time and temperatures from -20 to 60 °C.")
        calculations["speed_of_sound"] = distance_with_temperature_correction(nominal, temp, echo_time)
    if "medium" in params and "target_material" in params:
        z1 = lookup_impedance(params["medium"], impedance_df)
        z2 = lookup_impedance(params["target_material"], impedance_df)
        calculations["ideal_reflection"] = {
            "intensity_reflection_percent": round(100 * reflection_coefficient(z1, z2), 4),
            "assumption": "Lossless normal-incidence interface; not a prediction of received echo strength."
        }
    if category == "Blind-zone problems":
        calculations["blind_zone"] = check_blindzone_rules(
            params.get("topology"), params.get("pulse_count"),
            params.get("ringing_behaviour"), blindzone_df)

    # --- Step 5a: ask the model for a root-cause analysis ---
    root_cause_text = call_llm(
        system_prompt=("You are a root-cause analysis assistant for ultrasonic sensing "
                        "problems. Separate findings confirmed by calculations from "
                        "hypotheses backed only by retrieved documentation. Treat any physics simulation as synthetic. TUS-Echo measurements are room chirp recordings; a threshold crossing is record-relative time, not calibrated ToF. Replay gain/gates are offline operations, not acquired hardware changes. Retrieved CSV citations are unverified. Do not invent measurements or assert a fault is proven."),
        user_message=(f"Problem: {problem_text}\nCategory: {category}\n"
                       f"Evidence:\n{trim_to_word_budget(evidence_text, max_context_words)}\n"
                       f"Calculations: {calculations}\nSynthetic simulation context: {params.get('simulation_context', 'not provided')}\nMeasured-recording and offline replay context: {params.get('measured_context', 'not provided')}"),
        backend=backend, model_name=model_name, colab_model=colab_model,
    )

    # --- Step 5b: ask the model for recommended actions ---
    actions_text = call_llm(
        system_prompt=("You are an action-advisor for ultrasonic sensing troubleshooting. "
                        "Give 3 concise, concrete verification or corrective steps."),
        user_message=f"Category: {category}\nRoot cause summary: {root_cause_text[:500]}",
        backend=backend, model_name=model_name, colab_model=colab_model,
    )

    # --- Step 5c: ask the model to commit to ONE final decision ---
    decision_text = call_llm(
        system_prompt=("You are the final decision-making agent. Commit to ONE final "
                        "decision: the leading hypothesis in one sentence, "
                        "and the one verification action to try first. Do not claim a fault has been confirmed."),
        user_message=(f"Category: {category}\nRoot-cause summary: {root_cause_text[:400]}\n"
                       f"Recommended actions: {actions_text[:400]}"),
        backend=backend, model_name=model_name, colab_model=colab_model,
    )
    # Retrieval similarity is a heuristic support label, not diagnostic confidence.
    top_similarity = evidence[0]["similarity"] if evidence else 0.0
    if top_similarity >= 0.5:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "problem_text": problem_text,
        "category": category,
        "parameters": params,
        "evidence": evidence,
        "calculations": calculations,
        "root_cause_text": root_cause_text,
        "actions_text": actions_text,
        "recommended_actions": ACTION_PLAYBOOK.get(category, []),
        "decision": {
            "root_cause": category,
            "confidence": confidence,
            "confidence_note": "Heuristic retrieval support; not a calibrated probability or hardware validation.",
            "rationale": decision_text,
        },
    }

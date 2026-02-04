import os
import re
import csv
from typing import Dict, List, Tuple, Set, Optional

import pandas as pd

# Paths
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(WORKSPACE_ROOT, "Medical Symptom Checking Chatbot DataSets")
OUTPUT_DIR = os.path.join(WORKSPACE_ROOT, "cleaned")

# Input files
FILE_DISEASE_DESC = os.path.join(DATA_DIR, "Disease_Description.csv")
FILE_DISEASE_SYMPTOM_WIDE = os.path.join(DATA_DIR, "Disease_Symtom.csv")
FILE_DISEASE_META = os.path.join(DATA_DIR, "Disease_Symptoms_Treatments_DiseaseCodeContagious_Chronic.csv")
FILE_SYMPTOM_SEVERITY = os.path.join(DATA_DIR, "Symptom_Severity.csv")
FILE_DISEASE_PRECAUTION = os.path.join(DATA_DIR, "Disease_Precaution.csv")
FILE_CURE_FATALITY = os.path.join(DATA_DIR, "Disease_CurePercentage_FatalityRate_DangerLevel_MedicineTreatable.csv")
FILE_TEXT_SYMPTOM = os.path.join(DATA_DIR, "Disease_textSymptom.csv")

# Mental health sources
MENTAL_FILES = [
    ("ADHD", os.path.join(DATA_DIR, "adhd.csv")),
    ("ASPERGERS", os.path.join(DATA_DIR, "aspergers.csv")),
    ("DEPRESSION", os.path.join(DATA_DIR, "depression.csv")),
    ("OCD", os.path.join(DATA_DIR, "ocd.csv")),
    ("PTSD", os.path.join(DATA_DIR, "ptsd.csv")),
]

# Outputs
OUT_DISEASE_MASTER = os.path.join(OUTPUT_DIR, "disease_master.csv")
OUT_SYMPTOM_SEVERITY = os.path.join(OUTPUT_DIR, "symptom_severity.csv")
OUT_DISEASE_SYMPTOMS = os.path.join(OUTPUT_DIR, "disease_symptoms.csv")
OUT_DISEASE_PRECAUTIONS = os.path.join(OUTPUT_DIR, "disease_precautions.csv")
OUT_DISEASE_TREATMENTS = os.path.join(OUTPUT_DIR, "disease_treatments.csv")
OUT_MENTAL_POSTS = os.path.join(OUTPUT_DIR, "mental_health_posts.csv")
OUT_CONVERSATIONS = os.path.join(OUTPUT_DIR, "conversation_dataset.csv")
OUT_MENTAL_KEYWORDS = os.path.join(OUTPUT_DIR, "mental_health_keywords.csv")
OUT_DISEASE_PRECAUTIONS_WIDE = os.path.join(OUTPUT_DIR, "disease_precautions_wide.csv")
OUT_DISEASE_SYMPTOMS_AGG = os.path.join(OUTPUT_DIR, "disease_symptoms_agg.csv")
OUT_MENTAL_SIGNALS = os.path.join(OUTPUT_DIR, "mental_health_signals.csv")


def ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def normalize_bool(value) -> Optional[bool]:
    if pd.isna(value):
        return None
    s = str(value).strip().lower()
    if s in {"true", "yes", "y", "1"}:
        return True
    if s in {"false", "no", "n", "0"}:
        return False
    return None


def clean_str(s: str) -> str:
    if pd.isna(s):
        return ""
    return re.sub(r"\s+", " ", str(s)).strip()


def normalize_symptom(sym: str) -> str:
    if not isinstance(sym, str):
        return ""
    s = sym.strip().lower()
    s = s.replace(" ", "_")
    s = s.replace("__", "_")
    s = s.replace("spotting_ urination", "spotting_urination")
    s = s.replace("dischromic _patches", "dischromic_patches")
    s = s.replace("toxic_look_(typhos)", "toxic_look_typhoid")
    s = s.replace("foul_smell_ofurine", "foul_smell_of_urine")
    return s


def normalize_disease_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = clean_str(name)
    # Common typos / variants seen in the datasets
    replacements = {
        "Osteoarthristis": "Osteoarthritis",
        "Peptic ulcer diseae": "Peptic ulcer disease",
        "Dimorphic hemmorhoids(piles)": "Hemorrhoids",
        "Dimorphic hemorrhoids(piles)": "Hemorrhoids",
        "(vertigo) Paroymsal  Positional Vertigo": "Benign paroxysmal positional vertigo",
        "hepatitis A": "Hepatitis A",
        "Hepatitis b": "Hepatitis B",
        "Hepatitis c": "Hepatitis C",
        "Bronchial Asthma": "Asthma",
        "Common Cold": "Common cold",
        "Typhoid": "Typhoid fever",
        "Chicken pox": "Chickenpox",
        "Paralysis (brain hemorrhage)": "Intracerebral hemorrhage",
        "Diabetes ": "Diabetes",
        "Hypertension ": "Hypertension",
        "Heart attack": "Myocardial infarction",
    }
    if s in replacements:
        return replacements[s]
    # Title-case general rule but keep known acronyms
    title = s.title()
    title = title.replace("Aids", "AIDS").replace("Gerd", "GERD")
    return title


def read_csv_safe(path: str, **kwargs) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except Exception:
        # Try with engine python and errors replace for messy CSV
        return pd.read_csv(path, engine="python", encoding_errors="replace", **kwargs)


def load_disease_description() -> pd.DataFrame:
    df = read_csv_safe(FILE_DISEASE_DESC)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    expected = {"Disease", "Description"}
    keep = [c for c in df.columns if c in expected]
    df = df[keep]
    df["Disease"] = df["Disease"].apply(normalize_disease_name)
    df["Description"] = df["Description"].apply(clean_str)
    df = df.drop_duplicates(subset=["Disease"]).reset_index(drop=True)
    return df.rename(columns={"Disease": "disease_name", "Description": "description"})


def load_disease_precautions() -> pd.DataFrame:
    df = read_csv_safe(FILE_DISEASE_PRECAUTION)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    if "Disease" not in df.columns:
        return pd.DataFrame()
    df["Disease"] = df["Disease"].apply(normalize_disease_name)
    # Melt precaution columns
    prec_cols = [c for c in df.columns if c.lower().startswith("precaution")]
    melted = df.melt(id_vars=["Disease"], value_vars=prec_cols, var_name="prec_idx", value_name="precaution")
    melted["precaution"] = melted["precaution"].apply(clean_str)
    melted = melted[~melted["precaution"].isna() & (melted["precaution"] != "")]
    melted = melted.drop_duplicates(subset=["Disease", "precaution"])
    return melted.rename(columns={"Disease": "disease_name"})


def load_symptom_severity() -> pd.DataFrame:
    df = read_csv_safe(FILE_SYMPTOM_SEVERITY)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    # Standard expected: Symptom, weight
    if "Symptom" in df.columns:
        df["Symptom"] = df["Symptom"].apply(normalize_symptom)
    elif "symptom" in df.columns:
        df["Symptom"] = df["symptom"].apply(normalize_symptom)
    else:
        return pd.DataFrame()
    weight_col = "weight" if "weight" in df.columns else df.columns[-1]
    df = df.rename(columns={"Symptom": "symptom", weight_col: "weight"})
    # Drop invalid weights
    df = df[~df["symptom"].isna() & (df["symptom"] != "")]
    df = df.drop_duplicates(subset=["symptom"])
    return df[["symptom", "weight"]]


def load_disease_symptoms_wide() -> pd.DataFrame:
    df = read_csv_safe(FILE_DISEASE_SYMPTOM_WIDE)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    if "Disease" not in df.columns:
        return pd.DataFrame()
    df["Disease"] = df["Disease"].apply(normalize_disease_name)
    symp_cols = [c for c in df.columns if c.lower().startswith("symptom")]
    melted = df.melt(id_vars=["Disease"], value_vars=symp_cols, var_name="symptom_idx", value_name="symptom")
    melted["symptom"] = melted["symptom"].apply(normalize_symptom)
    melted = melted[~melted["symptom"].isna() & (melted["symptom"] != "")]
    melted = melted.drop_duplicates(subset=["Disease", "symptom"])
    return melted.rename(columns={"Disease": "disease_name"})


def load_disease_meta() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = read_csv_safe(FILE_DISEASE_META)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df.columns = [c.strip() for c in df.columns]
    # Normalize columns
    col_map = {
        "Name": "disease_name",
        "Symptoms": "symptoms_text",
        "Treatments": "treatments_text",
        "Disease_Code": "disease_code",
        "Contagious": "contagious",
        "Chronic": "chronic",
    }
    for k, v in col_map.items():
        if k in df.columns:
            df = df.rename(columns={k: v})
    if "disease_name" not in df.columns:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df["disease_name"] = df["disease_name"].apply(normalize_disease_name)
    if "contagious" in df.columns:
        df["contagious"] = df["contagious"].apply(normalize_bool)
    if "chronic" in df.columns:
        df["chronic"] = df["chronic"].apply(normalize_bool)
    # Split treatments intelligently
    treatments = pd.DataFrame()
    if "treatments_text" in df.columns:
        treatments = df[["disease_name", "treatments_text"]].copy()
        treatments["treatments_text"] = treatments["treatments_text"].fillna("")
        
        def split_treatments_intelligently(text: str) -> List[str]:
            """Split treatment text into individual treatments, preserving parentheses."""
            if not text or pd.isna(text):
                return []
            text = str(text).strip()
            if not text:
                return []
            
            # Split on commas/semicolons, but ignore commas inside parentheses
            parts = []
            current = ""
            paren_depth = 0
            
            i = 0
            while i < len(text):
                char = text[i]
                
                if char == '(':
                    paren_depth += 1
                    current += char
                elif char == ')':
                    paren_depth -= 1
                    current += char
                elif char in [',', ';'] and paren_depth == 0:
                    # Split point - comma/semicolon outside parentheses
                    if current.strip():
                        parts.append(current.strip())
                    current = ""
                else:
                    current += char
                
                i += 1
            
            # Add last part
            if current.strip():
                parts.append(current.strip())
            
            # Clean and filter
            result = []
            for part in parts:
                cleaned = clean_str(part)
                if cleaned and len(cleaned) > 3:
                    result.append(cleaned)
            return result if result else [clean_str(text)] if text else []
        
        # Apply intelligent splitting
        treatments["treatment"] = treatments["treatments_text"].apply(split_treatments_intelligently)
        treatments = treatments.explode("treatment")
        treatments = treatments[(treatments["treatment"] != "") & (~treatments["treatment"].isna())]
        treatments = treatments.drop_duplicates(subset=["disease_name", "treatment"])[["disease_name", "treatment"]]
    # Split symptoms (additional text list) - similar to treatments, preserve parentheses
    dsym = pd.DataFrame()
    if "symptoms_text" in df.columns:
        dsym = df[["disease_name", "symptoms_text"]].copy()
        dsym["symptoms_text"] = dsym["symptoms_text"].fillna("")
        
        def split_symptoms_intelligently(text: str) -> List[str]:
            """Split symptom text into individual symptoms, preserving parentheses."""
            if not text or pd.isna(text):
                return []
            text = str(text).strip()
            if not text:
                return []
            
            # Split on commas/semicolons, but ignore commas inside parentheses
            parts = []
            current = ""
            paren_depth = 0
            
            i = 0
            while i < len(text):
                char = text[i]
                
                if char == '(':
                    paren_depth += 1
                    current += char
                elif char == ')':
                    paren_depth -= 1
                    current += char
                elif char in [',', ';'] and paren_depth == 0:
                    # Split point - comma/semicolon outside parentheses
                    if current.strip():
                        parts.append(current.strip())
                    current = ""
                else:
                    current += char
                
                i += 1
            
            # Add last part
            if current.strip():
                parts.append(current.strip())
            
            # Clean and normalize
            result = []
            for part in parts:
                normalized = normalize_symptom(part)
                if normalized and len(normalized) > 0:
                    result.append(normalized)
            return result if result else [normalize_symptom(text)] if text else []
        
        # Apply intelligent splitting
        dsym["symptom"] = dsym["symptoms_text"].apply(split_symptoms_intelligently)
        dsym = dsym.explode("symptom")
        dsym = dsym[(dsym["symptom"] != "") & (~dsym["symptom"].isna())]
        dsym = dsym.drop_duplicates(subset=["disease_name", "symptom"])[["disease_name", "symptom"]]
    # Meta
    keep_cols = [c for c in ["disease_name", "disease_code", "contagious", "chronic"] if c in df.columns]
    meta = df[keep_cols].drop_duplicates(subset=["disease_name"]) if keep_cols else pd.DataFrame()
    return meta, dsym, treatments


def load_cure_fatality() -> pd.DataFrame:
    df = read_csv_safe(FILE_CURE_FATALITY)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    # Normalize columns
    col_map = {
        "Name": "disease_name",
        "Cure Percentage": "cure_percentage",
        "Fatality Rate": "fatality_rate",
        "Danger Level": "danger_level",
        "Medicine Treatable": "medicine_treatable",
    }
    for k, v in col_map.items():
        if k in df.columns:
            df = df.rename(columns={k: v})
    if "disease_name" not in df.columns:
        return pd.DataFrame()
    df["disease_name"] = df["disease_name"].apply(normalize_disease_name)
    if "medicine_treatable" in df.columns:
        df["medicine_treatable"] = df["medicine_treatable"].apply(normalize_bool)
    for c in ["cure_percentage", "fatality_rate", "danger_level"]:
        if c in df.columns:
            df[c] = df[c].apply(clean_str)
    return df.drop_duplicates(subset=["disease_name"])


def load_text_symptoms() -> pd.DataFrame:
    df = read_csv_safe(FILE_TEXT_SYMPTOM)
    if df.empty:
        return df
    # Attempt to guess columns; keep disease and free-text symptom if present
    # This file varies widely; we just standardize columns if we can
    df.columns = [c.strip() for c in df.columns]
    possible_disease_cols = [c for c in df.columns if "disease" in c.lower() or c.lower() in {"name"}]
    possible_text_cols = [c for c in df.columns if "symptom" in c.lower() or "text" in c.lower()]
    if not possible_disease_cols or not possible_text_cols:
        return pd.DataFrame()
    dcol = possible_disease_cols[0]
    tcol = possible_text_cols[0]
    out = df[[dcol, tcol]].copy()
    out.columns = ["disease_name", "symptoms_text"]
    out["disease_name"] = out["disease_name"].apply(normalize_disease_name)
    out["symptoms_text"] = out["symptoms_text"].apply(clean_str)
    return out.drop_duplicates()


def build_disease_master(
    desc: pd.DataFrame,
    meta: pd.DataFrame,
    cure: pd.DataFrame,
) -> pd.DataFrame:
    # Left-join chain by disease_name
    master = pd.DataFrame()
    # Union of disease names
    disease_names: Set[str] = set()
    for df in [desc, meta, cure]:
        if not df.empty and "disease_name" in df.columns:
            disease_names.update(df["disease_name"].dropna().tolist())
    master["disease_name"] = sorted(list(disease_names))
    master["normalized_name"] = master["disease_name"].apply(lambda x: normalize_disease_name(x))
    # Join description
    if not desc.empty:
        master = master.merge(desc[["disease_name", "description"]], how="left", on="disease_name")
    # Join meta
    if not meta.empty:
        for col in ["disease_code", "contagious", "chronic"]:
            if col in meta.columns:
                master = master.merge(meta[["disease_name", col]], how="left", on="disease_name")
    # Join cure / fatality / etc
    if not cure.empty:
        for col in ["cure_percentage", "fatality_rate", "danger_level", "medicine_treatable"]:
            if col in cure.columns:
                master = master.merge(cure[["disease_name", col]], how="left", on="disease_name")
    # disease_id
    master.insert(0, "disease_id", master.index + 1)
    return master


def aggregate_disease_symptoms(
    from_wide: pd.DataFrame,
    from_text: pd.DataFrame,
    from_meta: pd.DataFrame,
) -> pd.DataFrame:
    frames = []
    if not from_wide.empty:
        frames.append(from_wide[["disease_name", "symptom"]])
    if not from_meta.empty:
        frames.append(from_meta[["disease_name", "symptom"]])
    if not from_text.empty and "symptoms_text" in from_text.columns:
        # Split free-text into tokens, preserving parentheses
        def split_symptoms_intelligently(text: str) -> List[str]:
            """Split symptom text into individual symptoms, preserving parentheses."""
            if not text or pd.isna(text):
                return []
            text = str(text).strip()
            if not text:
                return []
            
            # Split on commas/semicolons, but ignore commas inside parentheses
            parts = []
            current = ""
            paren_depth = 0
            
            i = 0
            while i < len(text):
                char = text[i]
                
                if char == '(':
                    paren_depth += 1
                    current += char
                elif char == ')':
                    paren_depth -= 1
                    current += char
                elif char in [',', ';'] and paren_depth == 0:
                    # Split point - comma/semicolon outside parentheses
                    if current.strip():
                        parts.append(current.strip())
                    current = ""
                else:
                    current += char
                
                i += 1
            
            # Add last part
            if current.strip():
                parts.append(current.strip())
            
            # Clean and normalize
            result = []
            for part in parts:
                normalized = normalize_symptom(part)
                if normalized and len(normalized) > 0:
                    result.append(normalized)
            return result if result else [normalize_symptom(text)] if text else []
        
        tx = from_text.copy()
        tx["symptom"] = tx["symptoms_text"].apply(split_symptoms_intelligently)
        tx = tx.explode("symptom")
        tx["symptom"] = tx["symptom"].apply(normalize_symptom)
        tx = tx[(tx["symptom"] != "") & (~tx["symptom"].isna())]
        frames.append(tx[["disease_name", "symptom"]])
    if not frames:
        return pd.DataFrame(columns=["disease_name", "symptom"])
    allsym = pd.concat(frames, ignore_index=True)
    allsym["disease_name"] = allsym["disease_name"].apply(normalize_disease_name)
    allsym["symptom"] = allsym["symptom"].apply(normalize_symptom)
    allsym = allsym[(allsym["symptom"] != "") & (~allsym["symptom"].isna())]
    allsym = allsym.drop_duplicates(subset=["disease_name", "symptom"])
    return allsym


def agg_precautions_wide(precautions_long: pd.DataFrame) -> pd.DataFrame:
    if precautions_long.empty:
        return pd.DataFrame(columns=["disease_name"])
    df = precautions_long.copy()
    # Assign order per disease
    df = df.sort_values(["disease_name", "precaution"])
    df["order"] = df.groupby("disease_name").cumcount() + 1
    # Pivot to columns Precaution_1..n
    df["prec_col"] = df["order"].apply(lambda i: f"Precaution_{i}")
    wide = df.pivot_table(index="disease_name", columns="prec_col", values="precaution", aggfunc="first")
    wide = wide.reset_index().sort_values("disease_name")
    # Ensure deterministic column order
    cols = ["disease_name"] + sorted([c for c in wide.columns if c != "disease_name"], key=lambda x: int(x.split("_")[1]))
    return wide[cols]


def agg_symptoms_list(symptoms_long: pd.DataFrame) -> pd.DataFrame:
    if symptoms_long.empty:
        return pd.DataFrame(columns=["disease_name", "symptoms"])
    df = symptoms_long.copy()
    df = df.groupby("disease_name")["symptom"].apply(lambda s: "; ".join(sorted(set(s)))).reset_index()
    df = df.rename(columns={"symptom": "symptoms"}).sort_values("disease_name")
    return df


STOPWORDS = {
    "the","and","or","to","of","in","a","is","it","for","on","with","that","this","as","be","are","was","were","by",
    "an","at","from","but","if","so","my","me","we","you","they","them","i","im","ive","dont","didnt","cant","couldnt",
    "its","just","like","get","got","really","know","think","feel","felt","any","has","have","had","he","she","him","her",
    "our","your","their","about","out","up","down","over","under","into","than","then","been","because","more","most",
    "also","no","not","yes","yeah","yep","hey","hi","thanks","thank","edit","tw","help"
}


def tokenize_and_count(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    # Lowercase, remove URLs and punctuation, split on non-letters
    text = re.sub(r"https?://\S+", " ", text.lower())
    tokens = re.split(r"[^a-z]+", text)
    tokens = [t for t in tokens if t and t not in STOPWORDS and len(t) > 2]
    return tokens


def build_mental_health_keywords(posts: pd.DataFrame, top_k: int = 200) -> pd.DataFrame:
    if posts.empty:
        return pd.DataFrame(columns=["label", "keyword", "count"])
    # Use title + body; group by label
    posts = posts.copy()
    if "title" not in posts.columns:
        posts["title"] = ""
    if "body" not in posts.columns:
        posts["body"] = ""
    posts["text"] = (posts["title"].fillna("") + " " + posts["body"].fillna("")).astype(str)
    records: List[Dict[str, str | int]] = []
    for label, df in posts.groupby("label"):
        counts: Dict[str, int] = {}
        for txt in df["text"]:
            for tok in tokenize_and_count(txt):
                counts[tok] = counts.get(tok, 0) + 1
        # Top-K
        top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_k]
        for kw, cnt in top:
            records.append({"label": label, "keyword": kw, "count": cnt})
    return pd.DataFrame.from_records(records)


MENTAL_SIGNAL_LEXICON: Dict[str, Dict[str, List[str]]] = {
    # Shared categories with signal phrases/keywords
    "symptom": [
        r"\binattention\b", r"\bhyperfocus\b", r"\bprocrastinat(e|ion)\b", r"\bforgetful(ness)?\b",
        r"\bintrusive thought(s)?\b", r"\bcompulsion(s)?\b", r"\britual(s|istic)?\b", r"\bpanic attack(s)?\b",
        r"\bflashback(s)?\b", r"\bnightmare(s)?\b", r"\bavoidance\b", r"\bmeltdown(s)?\b", r"\bshutdown(s)?\b",
        r"\bsensory overload\b", r"\banhedonia\b", r"\binsomnia\b", r"\bhypervigilance\b", r"\bstartle response\b",
    ],
    "treatment": [
        r"\bexposure and response prevention\b", r"\bexposure therapy\b", r"\bcbt\b", r"\bcognitive(-| )behavioral therapy\b",
        r"\btherapy\b", r"\bcounsel(l)?ing\b", r"\bpsychotherapy\b", r"\bpsychiatrist\b",
    ],
    "medication": [
        r"\badderall\b", r"\britalin\b", r"\bvyvanse\b", r"\bmethylphenidate\b", r"\bdexamphetamine\b",
        r"\bssri(s)?\b", r"\bssnri(s)?\b", r"\bsertraline\b", r"\bfluoxetine\b", r"\bescitalopram\b",
        r"\blexapro\b", r"\bwellbutrin\b", r"\bbupropion\b", r"\bbenzodiazepine(s)?\b", r"\bclonazepam\b",
    ],
    "coping": [
        r"\broutine\b", r"\bschedule\b", r"\bplanner\b", r"\bchecklist(s)?\b", r"\bto-?do list(s)?\b",
        r"\bpomodoro\b", r"\btime block(ing)?\b", r"\bmeditat(e|ion)\b", r"\bmindfulness\b",
        r"\bexercise\b", r"\bsleep hygiene\b", r"\bjournal(ing)?\b", r"\bsupport group(s)?\b",
    ],
    "trigger": [
        r"\bstress\b", r"\bloud noise(s)?\b", r"\bcrowd(s)?\b", r"\bsocial situation(s)?\b", r"\brelationship(s)?\b",
        r"\bconflict(s)?\b", r"\btrauma trigger(s)?\b",
    ],
    "diagnosis": [
        r"\bdiagnos(e|ed|is)\b", r"\bassessment\b", r"\bevaluat(e|ion)\b", r"\b(adhd|asd|ocd|ptsd)\b test\b",
    ],
    "impairment": [
        r"\bcan('?t| not) focus\b", r"\b(can('?t| not) (work|study))\b", r"\bmiss(ed|ing) deadline(s)?\b",
        r"\bexecutive dysfunction\b", r"\brelationship problem(s)?\b", r"\bjob (loss|issue|problem)s?\b",
    ],
}

# Optional label-specific additions
LABEL_SPECIFIC_LEX: Dict[str, Dict[str, List[str]]] = {
    "ADHD": {
        "symptom": [r"\binattentive\b", r"\bhyperactive\b", r"\bimpuls(iv(e)?|ivity)\b", r"\btime blindness\b"],
    },
    "OCD": {
        "symptom": [r"\bcontamination\b", r"\bchecking\b", r"\border\b", r"\bsymmetry\b", r"\bpure-?o\b"],
        "treatment": [r"\berp\b"],
    },
    "ASPERGERS": {
        "symptom": [r"\bsocial (anxiety|awkwardness|difficult(y|ies))\b", r"\bmask(ing)?\b"],
        "coping": [r"\bsp(eci|)al interest(s)?\b", r"\broutine\b"],
    },
    "DEPRESSION": {
        "symptom": [r"\blow mood\b", r"\bsuicid(al|e)\b", r"\bhopeless(ness)?\b", r"\banhedonia\b"],
    },
    "PTSD": {
        "symptom": [r"\bhypervigilance\b", r"\bflashback(s)?\b", r"\bnightmare(s)?\b", r"\brelive\b"],
        "trigger": [r"\btrigger(ed|s)?\b", r"\btrauma\b"],
    },
}


def build_mental_health_signals(posts: pd.DataFrame) -> pd.DataFrame:
    if posts.empty:
        return pd.DataFrame(columns=["label", "category", "signal", "count"])
    posts = posts.copy()
    posts["text"] = (posts.get("title", "") .fillna("").astype(str) + " " + posts.get("body", "").fillna("").astype(str)).str.lower()
    # Precompile regex
    compiled: Dict[str, List[re.Pattern]] = {}
    for cat, pats in MENTAL_SIGNAL_LEXICON.items():
        compiled[cat] = [re.compile(pat) for pat in pats]
    compiled_label: Dict[str, Dict[str, List[re.Pattern]]] = {}
    for label, catmap in LABEL_SPECIFIC_LEX.items():
        compiled_label[label] = {cat: [re.compile(p) for p in pats] for cat, pats in catmap.items()}
    records: List[Dict[str, str | int]] = []
    for label, df in posts.groupby("label"):
        counts: Dict[Tuple[str, str], int] = {}
        for text in df["text"]:
            for cat, patterns in compiled.items():
                for pat in patterns:
                    n = len(pat.findall(text))
                    if n:
                        key = (cat, pat.pattern)
                        counts[key] = counts.get(key, 0) + n
            # label-specific
            if label in compiled_label:
                for cat, patterns in compiled_label[label].items():
                    for pat in patterns:
                        n = len(pat.findall(text))
                        if n:
                            key = (cat, pat.pattern)
                            counts[key] = counts.get(key, 0) + n
        for (cat, pat), cnt in sorted(counts.items(), key=lambda x: (-x[1], x[0][0], x[0][1]))[:2000]:
            records.append({"label": label, "category": cat, "signal": pat, "count": cnt})
    return pd.DataFrame.from_records(records)


def build_conversation_dataset(master: pd.DataFrame) -> pd.DataFrame:
    if master.empty:
        return pd.DataFrame(columns=["intent", "user_utterance_template", "system_response_template", "disease_name", "attributes_used"])
    records: List[Dict[str, str]] = []
    intents = [
        ("ask_description", "What is {disease}?", "{disease} is described as: {description}", ["description"]),
        ("ask_treatments", "How is {disease} treated?", "Common treatments for {disease}: {treatments}", ["treatments"]),
        ("ask_precautions", "What precautions for {disease}?", "Recommended precautions for {disease}: {precautions}", ["precautions"]),
        ("ask_contagious", "Is {disease} contagious?", "{disease} contagious: {contagious}", ["contagious"]),
        ("ask_chronic", "Is {disease} chronic?", "{disease} chronic: {chronic}", ["chronic"]),
        ("ask_danger_level", "How dangerous is {disease}?", "{disease} danger level: {danger_level}", ["danger_level"]),
        ("ask_fatality", "What is the fatality rate of {disease}?", "{disease} fatality rate: {fatality_rate}", ["fatality_rate"]),
        ("ask_cure_percentage", "What is the cure rate for {disease}?", "{disease} cure percentage: {cure_percentage}", ["cure_percentage"]),
    ]
    for _, row in master.iterrows():
        disease = row["disease_name"]
        for intent, utemp, stemp, attrs in intents:
            records.append({
                "intent": intent,
                "user_utterance_template": utemp.replace("{disease}", disease),
                "system_response_template": stemp,
                "disease_name": disease,
                "attributes_used": ",".join(attrs),
            })
    return pd.DataFrame.from_records(records)


def load_mental_health_posts() -> pd.DataFrame:
    frames = []
    for label, path in MENTAL_FILES:
        if not os.path.exists(path):
            continue
        df = read_csv_safe(path)
        if df.empty:
            continue
        df.columns = [c.strip() for c in df.columns]
        # standard columns expected from reddit dumps
        cols = ["author", "body", "created_utc", "id", "num_comments", "score", "subreddit", "title", "upvote_ratio", "url"]
        keep = [c for c in cols if c in df.columns]
        df = df[keep]
        df["source"] = os.path.basename(path)
        df["label"] = label
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["source", "subreddit", "id", "created_utc", "title", "body", "url", "label"])
    out = pd.concat(frames, ignore_index=True)
    # Basic cleanup
    for col in ["title", "body"]:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).apply(lambda x: x.strip())
    return out


def main() -> None:
    ensure_output_dir()
    # Load sources
    desc = load_disease_description()
    precautions = load_disease_precautions()
    symptom_sev = load_symptom_severity()
    meta, dsym_from_meta, treatments = load_disease_meta()
    cure = load_cure_fatality()
    text_sym = load_text_symptoms()
    dsym_from_wide = load_disease_symptoms_wide()

    # Disease master
    disease_master = build_disease_master(desc, meta, cure)

    # Disease symptoms
    disease_symptoms = aggregate_disease_symptoms(dsym_from_wide, text_sym, dsym_from_meta)

    # Save knowledge tables
    disease_master.to_csv(OUT_DISEASE_MASTER, index=False)
    if not symptom_sev.empty:
        symptom_sev.to_csv(OUT_SYMPTOM_SEVERITY, index=False)
    if not disease_symptoms.empty:
        disease_symptoms.to_csv(OUT_DISEASE_SYMPTOMS, index=False)
    if not precautions.empty:
        precautions.to_csv(OUT_DISEASE_PRECAUTIONS, index=False)
    if not treatments.empty:
        treatments.to_csv(OUT_DISEASE_TREATMENTS, index=False)
    # Wide/aggregated variants
    prec_wide = agg_precautions_wide(precautions) if not precautions.empty else pd.DataFrame()
    if not prec_wide.empty:
        prec_wide.to_csv(OUT_DISEASE_PRECAUTIONS_WIDE, index=False)
    sym_agg = agg_symptoms_list(disease_symptoms) if not disease_symptoms.empty else pd.DataFrame()
    if not sym_agg.empty:
        sym_agg.to_csv(OUT_DISEASE_SYMPTOMS_AGG, index=False)

    # Mental health posts
    mh_posts = load_mental_health_posts()
    if not mh_posts.empty:
        mh_posts.to_csv(OUT_MENTAL_POSTS, index=False)
        # Keywords
        mh_keywords = build_mental_health_keywords(mh_posts, top_k=300)
        if not mh_keywords.empty:
            mh_keywords.to_csv(OUT_MENTAL_KEYWORDS, index=False)
        # Signals (symptoms, coping, meds, therapy, triggers, diagnosis, impairment)
        mh_signals = build_mental_health_signals(mh_posts)
        if not mh_signals.empty:
            mh_signals.to_csv(OUT_MENTAL_SIGNALS, index=False)

    # Conversation dataset (seed)
    convo = build_conversation_dataset(disease_master)
    convo.to_csv(OUT_CONVERSATIONS, index=False)

    print("Cleaned datasets generated in:", OUTPUT_DIR)
    print("Files:")
    for f in [
        OUT_DISEASE_MASTER,
        OUT_SYMPTOM_SEVERITY,
        OUT_DISEASE_SYMPTOMS,
        OUT_DISEASE_PRECAUTIONS,
        OUT_DISEASE_TREATMENTS,
        OUT_MENTAL_POSTS,
        OUT_CONVERSATIONS,
        OUT_MENTAL_KEYWORDS,
        OUT_DISEASE_PRECAUTIONS_WIDE,
        OUT_DISEASE_SYMPTOMS_AGG,
        OUT_MENTAL_SIGNALS,
    ]:
        if os.path.exists(f):
            print(" -", os.path.relpath(f, WORKSPACE_ROOT))


if __name__ == "__main__":
    main()



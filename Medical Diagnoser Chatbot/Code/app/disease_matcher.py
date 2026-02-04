from typing import List, Dict, Tuple
import pandas as pd


def score_diseases_from_symptoms(
    symptom_list: List[str],
    disease_symptoms: pd.DataFrame,
    symptom_severity: pd.DataFrame,
    disease_master: pd.DataFrame,
    top_k: int = 10,
) -> List[Dict]:
    if not symptom_list or disease_symptoms.empty:
        return []
    sym_set = set(symptom_list)
    sev_map = {}
    if not symptom_severity.empty:
        sev_map = {row["symptom"]: int(row["weight"]) for _, row in symptom_severity.iterrows()}
    # Aggregate match scores per disease
    scores: Dict[str, int] = {}
    for _, row in disease_symptoms.iterrows():
        d = row["disease_name"]
        s = row["symptom"]
        if s in sym_set:
            scores[d] = scores.get(d, 0) + int(sev_map.get(s, 1))
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    # Attach meta
    desc = {}
    danger = {}
    chronic = {}
    contagious = {}
    if not disease_master.empty:
        for _, r in disease_master.iterrows():
            dn = r["disease_name"]
            desc[dn] = r.get("description", "")
            danger[dn] = r.get("danger_level", "")
            chronic[dn] = r.get("chronic", "")
            contagious[dn] = r.get("contagious", "")
    out: List[Dict] = []
    for d, sc in ranked:
        out.append({
            "disease_name": d,
            "match_score": int(sc),
            "danger_level": danger.get(d, ""),
            "contagious": contagious.get(d, ""),
            "chronic": chronic.get(d, ""),
            "description": desc.get(d, ""),
        })
    return out


def attach_precautions_and_treatments(
    results: List[Dict],
    precautions: pd.DataFrame,
    treatments: pd.DataFrame,
    max_items: int = None,
) -> List[Dict]:
    """
    Attach precautions and treatments to disease suggestions.
    
    Args:
        results: List of disease match dictionaries
        precautions: DataFrame with disease_name and precaution columns
        treatments: DataFrame with disease_name and treatment columns
        max_items: Maximum items to include (None = all)
    
    Returns:
        List of dictionaries with added precautions and treatments
    """
    if not results:
        return []
    pre_map: Dict[str, List[str]] = {}
    if not precautions.empty:
        for dn, df in precautions.groupby("disease_name"):
            pre_list = df["precaution"].astype(str).dropna().unique().tolist()
            # Filter out invalid values
            pre_list = [p for p in pre_list if p.lower() not in ["nan", "none", ""]]
            pre_map[dn] = pre_list[:max_items] if max_items else pre_list
    tr_map: Dict[str, List[str]] = {}
    if not treatments.empty:
        for dn, df in treatments.groupby("disease_name"):
            tr_list = df["treatment"].astype(str).dropna().unique().tolist()
            # Filter out invalid values
            tr_list = [t for t in tr_list if t.lower() not in ["nan", "none", ""]]
            tr_map[dn] = tr_list[:max_items] if max_items else tr_list
    for r in results:
        dn = r["disease_name"]
        r["precautions"] = pre_map.get(dn, [])
        r["treatments"] = tr_map.get(dn, [])
    return results



"""
app/services/recommendation_service.py
Maps a predicted condition to a product recommendation.

A trimmed, dependency-free version of the original content-based matcher,
suitable for the API. Products live in a bundled catalog; swap in a real
table/DB later. Medical conditions get a dermatologist-referral flag instead
of a hard product sell.
"""

from typing import Dict, List


# condition -> consumer concerns it relates to
CONCERN_MAP = {
    "alopecia_areata": ["hairfall", "thinning"],
    "contact_dermatitis": ["dryness", "dandruff"],
    "folliculitis": ["oily_scalp", "dandruff"],
    "head_lice": ["dandruff"],
    "lichen_planus": ["hairfall", "thinning"],
    "male_pattern_baldness": ["hairfall", "thinning"],
    "psoriasis": ["dandruff", "dryness"],
    "seborrheic_dermatitis": ["dandruff", "oily_scalp"],
    "telogen_effluvium": ["hairfall", "thinning"],
    "tinea_capitis": ["dandruff", "hairfall"],
}

# bundled catalog: (name, brand, category, price, concerns, ingredients, rating, reviews)
CATALOG = [
    ("Anti-Hairfall Shampoo with Caffeine", "RootRevive", "shampoo", 399, ["hairfall", "thinning"], ["caffeine", "biotin"], 4.2, 3120),
    ("Keratin Repair Shampoo", "StrandLab", "shampoo", 549, ["damage", "frizz"], ["keratin"], 4.4, 1890),
    ("Anti-Dandruff Scalp Shampoo", "ScalpCare", "shampoo", 379, ["dandruff", "oily_scalp"], ["zinc", "ketoconazole"], 4.0, 5600),
    ("Sulfate-Free Moisture Shampoo", "PureLocks", "shampoo", 449, ["dryness"], ["argan oil"], 4.1, 2450),
    ("Keratin Smoothing Conditioner", "StrandLab", "conditioner", 499, ["frizz", "dryness"], ["keratin"], 4.3, 1450),
    ("Deep Moisture Conditioner", "PureLocks", "conditioner", 469, ["dryness"], ["argan oil"], 4.2, 1980),
    ("Caffeine Growth Serum", "RootRevive", "serum", 649, ["thinning", "hairfall"], ["caffeine"], 4.1, 2230),
    ("Redensyl Hair Regrowth Serum", "FollicleX", "serum", 899, ["thinning", "hairfall"], ["peptide", "caffeine"], 4.4, 1670),
    ("Rosemary Scalp Serum", "HerbRoot", "serum", 499, ["thinning", "hairfall"], ["rosemary"], 4.0, 3400),
    ("Biotin 10000mcg Supplement", "NutriHair", "supplement", 599, ["thinning", "hairfall"], ["biotin", "zinc"], 4.1, 8900),
    ("Saw Palmetto DHT-Block", "NutriHair", "supplement", 799, ["hairfall", "thinning"], ["saw palmetto"], 4.3, 2200),
    ("Argan Hair Oil", "PureLocks", "oil", 349, ["dryness", "frizz"], ["argan oil"], 4.3, 6700),
    ("Anti-Dandruff Scalp Oil", "HerbRoot", "oil", 329, ["dandruff", "oily_scalp"], ["tea tree"], 4.0, 1500),
]


def _score(product, target_concerns: set) -> float:
    concerns = set(product[4])
    overlap = len(concerns & target_concerns)
    concern_score = overlap / max(len(target_concerns), 1)
    # social proof (rating normalized + light volume weight)
    rating, reviews = product[6], product[7]
    social = rating / 5.0
    return round(0.7 * concern_score + 0.3 * social, 4)


def recommend(predicted_class: str, risk: str, needs_derm: bool) -> Dict:
    """
    Build a routine for the predicted condition.

    Returns:
      { "items": [ {category,name,brand,price,fit_score,reasons} ],
        "total_price": float, "needs_dermatologist": bool,
        "referral_note": str|None }
    """
    target = set(CONCERN_MAP.get(predicted_class, ["hairfall"]))

    # essential categories by risk
    if risk == "high":
        categories = ["shampoo", "serum", "supplement", "oil"]
    elif risk == "medium":
        categories = ["shampoo", "conditioner", "serum"]
    else:
        categories = ["shampoo", "conditioner", "oil"]

    items: List[Dict] = []
    total = 0.0
    for cat in categories:
        candidates = [p for p in CATALOG if p[2] == cat]
        if not candidates:
            continue
        best = max(candidates, key=lambda p: _score(p, target))
        score = _score(best, target)
        matched = [c.replace("_", " ") for c in best[4] if c in target]
        reasons = []
        if matched:
            reasons.append("Targets your " + ", ".join(matched))
        if best[5]:
            reasons.append("Contains " + ", ".join(best[5]))
        if best[6] >= 4.3 and best[7] > 1000:
            reasons.append(f"Highly rated ({best[6]}\u2605, {best[7]:,} reviews)")
        items.append({
            "category": cat, "name": best[0], "brand": best[1],
            "price": float(best[3]), "fit_score": score,
            "reasons": reasons or ["General support"],
        })
        total += best[3]

    referral = None
    if needs_derm:
        referral = ("This condition typically needs a dermatologist's care. "
                    "The products below are supportive only and not a substitute "
                    "for medical treatment.")

    return {
        "items": items,
        "total_price": round(total, 2),
        "currency": "INR",
        "needs_dermatologist": needs_derm,
        "referral_note": referral,
    }

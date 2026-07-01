"""
utils/labels.py
Class-label definitions for the Kaggle "Hair Diseases" dataset.

Kept in a SEPARATE, import-light module (no torch / numpy) so that the
business layer, the app, and any analytics code can import the label schema
without pulling in the deep-learning stack. dataset.py re-exports these.

Dataset: https://www.kaggle.com/datasets/sundarannamalai/hair-diseases
  ~4,000 images, 10 classes (~400 each), 224x224.
  Cited in multiple peer-reviewed papers (reliable, defensible source).
"""

CLASS_NAMES = [
    "alopecia_areata",
    "contact_dermatitis",
    "folliculitis",
    "head_lice",
    "lichen_planus",
    "male_pattern_baldness",
    "psoriasis",
    "seborrheic_dermatitis",
    "telogen_effluvium",
    "tinea_capitis",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

CLASS_DISPLAY = {
    "alopecia_areata":       "Alopecia Areata",
    "contact_dermatitis":    "Contact Dermatitis",
    "folliculitis":          "Folliculitis",
    "head_lice":             "Head Lice",
    "lichen_planus":         "Lichen Planus",
    "male_pattern_baldness": "Male Pattern Baldness",
    "psoriasis":             "Psoriasis",
    "seborrheic_dermatitis": "Seborrheic Dermatitis",
    "telogen_effluvium":     "Telogen Effluvium",
    "tinea_capitis":         "Tinea Capitis (Scalp Ringworm)",
}

# Hairfall risk level associated with each condition.
RISK_MAP = {
    "alopecia_areata":       "high",
    "contact_dermatitis":    "medium",
    "folliculitis":          "medium",
    "head_lice":             "low",
    "lichen_planus":         "high",
    "male_pattern_baldness": "high",
    "psoriasis":             "medium",
    "seborrheic_dermatitis": "medium",
    "telogen_effluvium":     "high",
    "tinea_capitis":         "high",
}

# Conditions that require a dermatologist (recommender refers out).
REQUIRES_DERMATOLOGIST = {
    "alopecia_areata", "lichen_planus", "tinea_capitis", "head_lice",
}

# Map each condition to consumer hair-care CONCERN tags the recommender knows.
CONCERN_MAP = {
    "alopecia_areata":       ["hairfall", "thinning"],
    "contact_dermatitis":    ["dryness", "dandruff"],
    "folliculitis":          ["oily_scalp", "dandruff"],
    "head_lice":             ["dandruff"],
    "lichen_planus":         ["hairfall", "thinning"],
    "male_pattern_baldness": ["hairfall", "thinning"],
    "psoriasis":             ["dandruff", "dryness"],
    "seborrheic_dermatitis": ["dandruff", "oily_scalp"],
    "telogen_effluvium":     ["hairfall", "thinning"],
    "tinea_capitis":         ["dandruff", "hairfall"],
}

# Typical recovery / management horizon in weeks (regression target).
DURATION_MAP = {
    "alopecia_areata":       24,
    "contact_dermatitis":     6,
    "folliculitis":           8,
    "head_lice":              2,
    "lichen_planus":         20,
    "male_pattern_baldness": 52,
    "psoriasis":             16,
    "seborrheic_dermatitis": 10,
    "telogen_effluvium":     16,
    "tinea_capitis":          8,
}

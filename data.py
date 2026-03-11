"""
data.py — Data generation & feature definitions
================================================
Responsible for:
  - Defining feature names and price-factor coefficients
  - Generating the synthetic housing dataset
  - Computing per-feature price contributions for a single property
"""

import numpy as np
import pandas as pd

# ─── Constants ─────────────────────────────────────────────────────────────────

FEATURES = [
    "sqft",
    "bedrooms",
    "bathrooms",
    "age",
    "garage",
    "neighborhood_score",
    "distance_to_center",
    "school_rating",
]

# Coefficients used in the price formula (also used for factor breakdown in UI)
COEFFICIENTS = {
    "sqft":               120,
    "bedrooms":          8_000,
    "bathrooms":        12_000,
    "age":                -800,     # negative: older → cheaper
    "garage":           15_000,
    "neighborhood_score": 30_000,
    "distance_to_center": -2_000,   # negative: farther → cheaper
    "school_rating":     5_000,
}

PRICE_MIN = 50_000
PRICE_MAX = 2_000_000


# ─── Dataset generation ────────────────────────────────────────────────────────

def generate_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic housing dataset with realistic price relationships.

    Parameters
    ----------
    n    : number of rows to generate
    seed : random seed for reproducibility

    Returns
    -------
    pd.DataFrame with columns matching FEATURES + 'price'
    """
    np.random.seed(seed)

    sqft         = np.random.randint(500, 5000, n)
    bedrooms     = np.clip(np.random.randint(1, 7, n), 1, 6)
    bathrooms    = np.clip(bedrooms - 1 + np.random.randint(0, 2, n), 1, 5).astype(float)
    age          = np.random.randint(0, 80, n)
    garage       = np.random.randint(0, 4, n)
    neighborhood = np.random.choice([1, 2, 3, 4, 5], n)
    distance     = np.round(np.random.uniform(0.5, 30.0, n), 2)
    school       = np.clip(neighborhood * 1.5 + np.random.normal(0, 0.5, n), 1, 10).round(1)
    noise        = np.random.normal(0, 20_000, n)

    price = (
        sqft         * COEFFICIENTS["sqft"]
        + bedrooms   * COEFFICIENTS["bedrooms"]
        + bathrooms  * COEFFICIENTS["bathrooms"]
        + age        * COEFFICIENTS["age"]
        + garage     * COEFFICIENTS["garage"]
        + neighborhood * COEFFICIENTS["neighborhood_score"]
        + distance   * COEFFICIENTS["distance_to_center"]
        + school     * COEFFICIENTS["school_rating"]
        + noise
    )
    price = np.round(np.clip(price, PRICE_MIN, PRICE_MAX) / 1000) * 1000

    return pd.DataFrame({
        "sqft":               sqft,
        "bedrooms":           bedrooms,
        "bathrooms":          bathrooms,
        "age":                age,
        "garage":             garage,
        "neighborhood_score": neighborhood,
        "distance_to_center": distance,
        "school_rating":      school,
        "price":              price,
    })


# ─── Per-property factor breakdown ─────────────────────────────────────────────

def compute_price_factors(house: dict) -> list[dict]:
    """
    Break down how each feature contributes to the predicted price.

    Parameters
    ----------
    house : dict with keys matching FEATURES

    Returns
    -------
    List of dicts: [{"label": str, "icon": str, "value": float}, ...]
    """
    return [
        {"label": "Size Value",        "icon": "📐", "value": house["sqft"]               * COEFFICIENTS["sqft"]},
        {"label": "Bedrooms",          "icon": "🛏",  "value": house["bedrooms"]           * COEFFICIENTS["bedrooms"]},
        {"label": "Bathrooms",         "icon": "🚿",  "value": house["bathrooms"]          * COEFFICIENTS["bathrooms"]},
        {"label": "Garage",            "icon": "🚗",  "value": house["garage"]             * COEFFICIENTS["garage"]},
        {"label": "Neighborhood",      "icon": "⭐",  "value": house["neighborhood_score"] * COEFFICIENTS["neighborhood_score"]},
        {"label": "School Quality",    "icon": "🎓",  "value": house["school_rating"]      * COEFFICIENTS["school_rating"]},
        {"label": "Age Penalty",       "icon": "📅",  "value": house["age"]                * COEFFICIENTS["age"]},
        {"label": "Distance Penalty",  "icon": "🗺",  "value": house["distance_to_center"] * COEFFICIENTS["distance_to_center"]},
    ]


# ─── Analysis helpers ──────────────────────────────────────────────────────────

def size_vs_price_curve(
    sqft_range: tuple[int, int] = (500, 5500),
    step: int = 250,
) -> pd.DataFrame:
    """
    Return a DataFrame of (sqft, price) holding all other features at typical values,
    used to show how square footage alone drives price.
    """
    sizes = np.arange(sqft_range[0], sqft_range[1], step)
    # Typical fixed values for every other feature
    typical = dict(
        bedrooms=3, bathrooms=2, age=15, garage=2,
        neighborhood_score=3, distance_to_center=10, school_rating=7,
    )
    prices = (
        sizes * COEFFICIENTS["sqft"]
        + typical["bedrooms"]           * COEFFICIENTS["bedrooms"]
        + typical["bathrooms"]          * COEFFICIENTS["bathrooms"]
        + typical["age"]                * COEFFICIENTS["age"]
        + typical["garage"]             * COEFFICIENTS["garage"]
        + typical["neighborhood_score"] * COEFFICIENTS["neighborhood_score"]
        + typical["distance_to_center"] * COEFFICIENTS["distance_to_center"]
        + typical["school_rating"]      * COEFFICIENTS["school_rating"]
    )
    return pd.DataFrame({"sqft": sizes, "price": prices})


def neighborhood_premium_table() -> pd.DataFrame:
    """Return the price premium added by each neighborhood tier (1–5)."""
    tiers = list(range(1, 6))
    return pd.DataFrame({
        "tier":    [f"Tier {t}" for t in tiers],
        "premium": [t * COEFFICIENTS["neighborhood_score"] for t in tiers],
    })

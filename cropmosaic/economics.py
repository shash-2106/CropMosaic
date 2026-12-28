"""Per-hectare crop economics from config/economics.json."""
import json
import os

_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "config", "economics.json"
)


def load_economics(path=None):
    """Read the table. ECONOMICS_FILE replaces it without a code change."""
    path = path or os.environ.get("ECONOMICS_FILE") or _DEFAULT_PATH
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    for name, crop in table["crops"].items():
        for key in (
            "product_per_model_yield", "price_inr_per_quintal",
            "official_cost_inr_per_quintal", "reference_model_yield_kg_per_ha",
            "water_m3_per_ha",
        ):
            if not crop.get(key, 0) > 0:
                raise ValueError("Economics for {}: {} must be positive.".format(name, key))
    return table


ECONOMICS = load_economics()
CROPS = ECONOMICS["crops"]


def cost_per_ha(crop):
    row = CROPS[crop]
    reference_product_kg = (
        row["reference_model_yield_kg_per_ha"] * row["product_per_model_yield"]
    )
    return row["official_cost_inr_per_quintal"] * reference_product_kg / 100.0


def crop_terms(crop, overrides=None):
    """Price, cost and water for one crop, after any user overrides."""
    row, overrides = CROPS[crop], overrides or {}
    return {
        "price_inr_per_quintal": float(
            overrides.get("price_inr_per_quintal", row["price_inr_per_quintal"])
        ),
        "cost_inr_per_ha": float(overrides.get("cost_inr_per_ha", cost_per_ha(crop))),
        "water_m3_per_ha": float(overrides.get("water_m3_per_ha", row["water_m3_per_ha"])),
        "market_product": row["market_product"],
        "product_per_model_yield": row["product_per_model_yield"],
    }


def revenue_per_ha(yield_kg_per_ha, terms):
    market_kg = yield_kg_per_ha * terms["product_per_model_yield"]
    return market_kg / 100.0 * terms["price_inr_per_quintal"]

"""Request validation. Every problem is collected, keyed by dotted field name."""
import math
import re
import uuid

from .economics import CROPS

# v1 field name -> (model input name, hard minimum, hard maximum)
CONDITION_FIELDS = {
    "fertilizer_n_kg_per_ha": ("nitrogen", 0, 500),
    "fertilizer_p2o5_kg_per_ha": ("phosphorus", 0, 500),
    "fertilizer_k2o_kg_per_ha": ("potassium", 0, 500),
    "mean_annual_temperature_c": ("temperature", -10, 50),
    "annual_rainfall_mm": ("rainfall", 0, 12000),
    "mean_annual_humidity_pct": ("humidity", 0, 100),
    "soil_ph": ("ph", 3, 10),
}
RESOURCE_FIELDS = {
    "area_ha": (0, 10000),
    "water_m3": (0, 1e9),
    "budget_inr": (0, 1e11),
}
OVERRIDE_FIELDS = {
    "price_inr_per_quintal": (1, 1e6),
    "cost_inr_per_ha": (1, 1e7),
    "water_m3_per_ha": (1, 1e6),
}
SEASONS = ("kharif", "rabi")
YIELD_SOURCES = ("auto", "model")
IRRIGATION = ("rainfed", "canal", "borewell", "drip", "other")


class ValidationError(ValueError):
    def __init__(self, fields):
        self.fields = fields
        super().__init__(
            " ".join("{}: {}".format(k, v) for k, v in fields.items())
        )


def number(value, field, errors, minimum, maximum):
    if isinstance(value, bool) or value is None or value == "":
        errors[field] = "A number is required."
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        errors[field] = "Must be a number."
        return None
    if not math.isfinite(value):
        errors[field] = "Must be a finite number."
    elif value < minimum or value > maximum:
        errors[field] = "Must be between {:g} and {:g}.".format(minimum, maximum)
    else:
        return value
    return None


def text(value, field, errors, maximum=100, required=True):
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            errors[field] = "Required."
        return ""
    if not isinstance(value, str) or len(value.strip()) > maximum or "\x00" in value:
        errors[field] = "Must be text of at most {} characters.".format(maximum)
        return ""
    return value.strip()


def obj(value, field, errors, allowed):
    if not isinstance(value, dict):
        errors[field] = "Must be an object."
        return {}
    for key in set(value) - set(allowed):
        errors["{}.{}".format(field, key)] = "Unknown field."
    return value


def overrides(value, errors):
    result = {}
    for crop, terms in obj(value or {}, "overrides", errors, CROPS).items():
        if crop not in CROPS:
            continue
        name = "overrides." + crop
        clean = {}
        for key, raw in obj(terms, name, errors, OVERRIDE_FIELDS).items():
            if key in OVERRIDE_FIELDS:
                clean[key] = number(raw, name + "." + key, errors, *OVERRIDE_FIELDS[key])
        result[crop] = clean
    return result


def optimization_request(body, default_area=None):
    """Return clean kwargs for the recommendation service."""
    errors = {}
    body = obj(body, "body", errors,
               ("farm_id", "season", "resources", "conditions", "crops", "overrides", "seed",
                "yield_source"))

    season = body.get("season")
    if season not in SEASONS:
        errors["season"] = "Must be 'kharif' or 'rabi'."

    raw = obj(body.get("resources"), "resources", errors, RESOURCE_FIELDS)
    resources = {}
    for key, (low, high) in RESOURCE_FIELDS.items():
        value = raw.get(key, default_area if key == "area_ha" else None)
        resources[key] = number(value, "resources." + key, errors, low, high)
    if resources.get("area_ha") == 0:
        errors["resources.area_ha"] = "Must be greater than 0."

    raw = obj(body.get("conditions"), "conditions", errors, CONDITION_FIELDS)
    conditions = {
        key: number(raw.get(key), "conditions." + key, errors, low, high)
        for key, (_, low, high) in CONDITION_FIELDS.items()
    }

    crops = body.get("crops")
    if crops is not None:
        in_season = [c for c, row in CROPS.items() if row["season"] == season]
        if (not isinstance(crops, list) or not crops
                or not all(isinstance(c, str) and c in in_season for c in crops)):
            errors["crops"] = "Choose from: {}.".format(", ".join(in_season) or "-")
        else:
            crops = sorted(set(crops), key=list(CROPS).index)

    seed = body.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
        errors["seed"] = "Must be a whole number of at least 0."

    yield_source = body.get("yield_source", "auto")
    if yield_source not in YIELD_SOURCES:
        errors["yield_source"] = "Must be 'auto' or 'model'."

    clean_overrides = overrides(body.get("overrides"), errors)
    if errors:
        raise ValidationError(errors)
    return {
        "season": season, "resources": resources, "conditions": conditions,
        "crops": crops, "overrides": clean_overrides, "seed": seed,
        "yield_source": yield_source,
    }


def farm(body):
    errors = {}
    body = obj(body, "body", errors, ("name", "state", "district", "plots"))
    clean = {
        "name": text(body.get("name"), "name", errors),
        "state": text(body.get("state"), "state", errors, required=False),
        "district": text(body.get("district"), "district", errors, required=False),
        "plots": [],
    }
    plots = body.get("plots")
    if not isinstance(plots, list) or not 1 <= len(plots) <= 50:
        errors["plots"] = "Provide between 1 and 50 plots."
        plots = []
    for index, plot in enumerate(plots):
        name = "plots.{}".format(index)
        plot = obj(plot, name, errors, ("id", "name", "area_ha", "irrigation", "soil_test"))
        area = number(plot.get("area_ha"), name + ".area_ha", errors, 0.001, 10000)
        irrigation = plot.get("irrigation", "other")
        if irrigation not in IRRIGATION:
            errors[name + ".irrigation"] = "One of: {}.".format(", ".join(IRRIGATION))
        soil = plot.get("soil_test")
        if soil is not None:
            soil = obj(soil, name + ".soil_test", errors,
                       ("ph", "n_kg_per_ha", "p_kg_per_ha", "k_kg_per_ha", "sampled_on"))
            clean_soil = {}
            for key, value in soil.items():
                field = name + ".soil_test." + key
                if key == "sampled_on":
                    if not (isinstance(value, str)
                            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)):
                        errors[field] = "Use YYYY-MM-DD."
                    clean_soil[key] = value
                else:
                    high = 14 if key == "ph" else 100000
                    clean_soil[key] = number(value, field, errors, 0, high)
            soil = clean_soil
        clean["plots"].append({
            "name": text(plot.get("name"), name + ".name", errors, required=False)
                    or "Plot {}".format(index + 1),
            "area_ha": area, "irrigation": irrigation, "soil_test": soil,
        })
    if errors:
        raise ValidationError(errors)
    return clean


def as_uuid(value):
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None

# CropMosaic API contract (v1)

Base path `/api/v1`. JSON in and out. All ids are UUID strings. All timestamps are ISO 8601 UTC.

Units are part of the field name: `_ha` hectares, `_m3` cubic metres, `_inr` rupees, `_t` metric tonnes, `_c` °C, `_mm` millimetres, `_pct` percent.

## Conventions

**Session.** `register` and `login` set an HttpOnly cookie `cm_session`. Call with `credentials: "include"`.

**CSRF.** `register`, `login` and `me` return `csrf_token`. Send it as `X-CSRF-Token` on every other `POST`, `PUT` and `DELETE`.

**Cross-origin development.** Start the backend with `CORS_ORIGINS=http://localhost:5173` (your dev server's origin). Use `localhost` for both, not a mix of `localhost` and `127.0.0.1`.

**Errors**, always this shape:

```json
{"error": {"code": "validation_error", "message": "Check the highlighted fields.",
           "fields": {"resources.area_ha": "Must be greater than 0."}}}
```

| Status | `code` |
|---|---|
| 400 | `bad_request` |
| 401 | `not_authenticated`, `invalid_credentials` |
| 403 | `csrf_failed` |
| 404 | `not_found` (also for another user's records) |
| 409 | `email_taken` |
| 415 | `unsupported_media_type` |
| 422 | `validation_error` |
| 429 | `rate_limited` |
| 500 | `internal_error` |
| 503 | `unavailable` |

## Authentication

| Method and path | Body | Success |
|---|---|---|
| `POST /auth/register` | `{"email", "password" (10+ chars), "name"}` | 201 `{"user", "csrf_token"}` |
| `POST /auth/login` | `{"email", "password"}` | 200 `{"user", "csrf_token"}` |
| `POST /auth/logout` | | 200 `{"ok": true}` |
| `GET /auth/me` | | 200 `{"user", "csrf_token"}` |

`user` = `{"id", "email", "name", "created_at"}`

## Farms

| Method and path | Success |
|---|---|
| `GET /farms` | 200 `{"items": [farm]}` |
| `POST /farms` | 201 `{"farm"}` |
| `GET /farms/{farm_id}` | 200 `{"farm"}` |
| `PUT /farms/{farm_id}` | 200 `{"farm"}` (replaces the farm and its plot list) |
| `DELETE /farms/{farm_id}` | 200 `{"ok": true}`. Saved runs stay retrievable |

Request body for `POST` and `PUT`:

```json
{"name": "North field", "state": "Karnataka", "district": "Tumakuru",
 "plots": [{"name": "A", "area_ha": 2.5, "irrigation": "borewell",
            "soil_test": {"ph": 6.8, "n_kg_per_ha": 280, "p_kg_per_ha": 22,
                          "k_kg_per_ha": 190, "sampled_on": "2026-05-01"}}]}
```

`irrigation` is one of `rainfed`, `canal`, `borewell`, `drip`, `other`. `soil_test` is optional. **Soil tests are stored but not fed to the yield model** (see "What the conditions mean").

`farm` = the request fields plus `id`, `total_area_ha`, `created_at`, `updated_at`; each plot also has `id`.

## Crops

`GET /crops` → 200 `{"items": [{"crop", "display_name", "season", "market_product", "price_inr_per_quintal", "cost_inr_per_ha", "water_m3_per_ha", "sources"}], "assumptions": [string]}`

Crop keys: `rice`, `maize`, `cotton`, `pigeonpeas`, `mungbean`, `blackgram` (kharif); `chickpea`, `lentil` (rabi).

## Optimization

### `POST /optimize` → 201 `{"run": Run}`

```json
{
  "farm_id": "…",
  "season": "kharif",
  "resources": {"area_ha": 10, "water_m3": 75000, "budget_inr": 500000},
  "conditions": {
    "fertilizer_n_kg_per_ha": 45,
    "fertilizer_p2o5_kg_per_ha": 40,
    "fertilizer_k2o_kg_per_ha": 35,
    "mean_annual_temperature_c": 26.5,
    "annual_rainfall_mm": 900,
    "mean_annual_humidity_pct": 60,
    "soil_ph": 6.5
  },
  "crops": ["rice", "maize", "mungbean"],
  "overrides": {"rice": {"price_inr_per_quintal": 2600, "cost_inr_per_ha": 60000,
                         "water_m3_per_ha": 11000}},
  "seed": 42,
  "yield_source": "auto"
}
```

`resources.area_ha` defaults to the farm's total plot area. `crops`, `overrides`, `seed` and `yield_source` are optional.

#### Which yield the plan uses

| `yield_source` | Yield used for each crop |
|---|---|
| `auto` (default) | District 2013-2017 median; else state median; else the model |
| `model` | Always the model |

Every crop and allocation says what happened: `planning_yield_kg_per_ha` is the figure used for production, revenue and profit, and `yield_source` is `district_median`, `state_median` or `model`. `predicted_yield_kg_per_ha` is **always the model's figure**, shown for comparison. Show the planning yield as the main number.

**Under medians, `conditions` do not change the plan**; the run carries a `conditions_not_used` warning. For a weather or soil what-if, create a run with `yield_source: "model"` and make scenarios from it. Scenarios keep their baseline's setting.

Set the farm's `state` and `district` using the dataset's spellings (for example `Karnataka`, `Tumkur`), or plans fall back to the state median or the model.

#### What the conditions mean

The yield model was trained on **district averages**, so these are not farm soil-test readings.

| Field | Meaning | Allowed | Trained range |
|---|---|---|---|
| `fertilizer_*_kg_per_ha` | Fertilizer **applied** per hectare | 0–500 | N 0–338, P 0–173, K 0–223 |
| `mean_annual_temperature_c` | Yearly mean, not today's | −10–50 | −2.8–29.1 |
| `annual_rainfall_mm` | Yearly total, not monthly | 0–12000 | 7–8409 |
| `mean_annual_humidity_pct` | Yearly mean | 0–100 | 24.6–83.4 |
| `soil_ph` | Soil pH | 3–10 | 5.6–8.0 |

Values outside the allowed range are rejected (422). Values outside the trained range are accepted with a warning. Label the form fields with these meanings.

### `Run`

```json
{
  "run_id": "…", "farm_id": "…", "parent_run_id": null, "label": null,
  "created_at": "2026-12-28T12:00:00Z",
  "status": "completed",
  "season": "kharif",
  "economics_version": "2026-12-28",
  "inputs": {"resources": {}, "conditions": {}, "crops": [], "overrides": {},
             "location": {"state": "Karnataka", "district": "Tumkur"}, "yield_source": "auto"},
  "model": {"name": "…", "version": "c787805ef49c", "trained_on": "2026-12-01 16:57:51",
            "training_years": "1981-2012", "predicts": "district average yield",
            "yield_unit": "kg/ha", "evaluation": "docs/ml/EVALUATION.md"},
  "algorithm": {"name": "NSGA-II", "library": "pymoo 0.6.2", "population_size": 100,
                "generations": 150, "seed": 42, "runtime_ms": 900, "max_crops": 5,
                "objectives": ["maximize profit_inr", "minimize water_m3"],
                "strategy_method": {"aggressive": "…", "balanced": "…", "conservative": "…"}},
  "feasible_solution_count": 101,
  "pareto_front": [{"solution_id": 0, "profit_inr": 0, "water_m3": 0, "cost_inr": 0,
                    "allocations": [{"crop": "mungbean", "area_ha": 1.2}]}],
  "strategies": [{
    "key": "balanced", "solution_id": 57,
    "totals": {"revenue_inr": 0, "cost_inr": 0, "profit_inr": 0, "water_m3": 0,
               "planted_area_ha": 0, "fallow_area_ha": 0, "production_t": 0},
    "allocations": [{"crop": "rice", "area_ha": 0, "share_pct": 0,
                     "predicted_yield_kg_per_ha": 0, "planning_yield_kg_per_ha": 0,
                     "yield_source": "district_median", "production_t": 0,
                     "market_product": "paddy", "market_quantity_t": 0,
                     "price_inr_per_quintal": 0, "revenue_inr": 0, "cost_inr": 0,
                     "profit_inr": 0, "water_m3": 0}],
    "constraints": {"land_ha": {"used": 0, "limit": 0, "satisfied": true},
                    "water_m3": {"used": 0, "limit": 0, "satisfied": true},
                    "budget_inr": {"used": 0, "limit": 0, "satisfied": true},
                    "crop_count": {"used": 0, "limit": 5, "satisfied": true}}
  }],
  "crops": [{"crop": "rice", "display_name": "Rice", "eligible": true, "reason": null,
             "model_category": "Rice", "model_season": "Kharif", "is_aggregate_category": false,
             "predicted_yield_kg_per_ha": 0, "yield_unit": "kg/ha",
             "planning_yield_kg_per_ha": 0, "yield_source": "district_median",
             "historical_reference": {"yield_kg_per_ha": 0, "level": "district",
                                      "area": "Tumkur, Karnataka", "period": "2013-2017",
                                      "observations": 5},
             "prediction_interval": {"lower_kg_per_ha": 0, "upper_kg_per_ha": 0,
                                     "nominal_coverage": 0.8, "test_coverage": 0.737},
             "model_test_error": {"mae_kg_per_ha": 568.8, "bias_kg_per_ha": -334.0,
                                  "r2": 0.39, "five_year_median_mae_kg_per_ha": 340.0,
                                  "observations": 756, "test_years": "2015-2017"},
             "historical_test_mae_kg_per_ha": 568.76,
             "market_product": "paddy", "price_inr_per_quintal": 2441, "cost_inr_per_ha": 0,
             "water_m3_per_ha": 12000, "profit_per_ha_inr": 0}],
  "warnings": [{"code": "…", "message": "…", "field": null}],
  "limitations": ["…"]
}
```

`strategies` is always three items in the order `conservative`, `balanced`, `aggressive`. Two may share a `solution_id` when the front is very small; a `strategies_not_distinct` warning says so.

**Yield provenance** (runs saved earlier do not have these fields):

- `historical_reference` is the 2013-2017 median for the farm's district. `level` says whether it fell back to `state` or `national`; show that. Matching uses the dataset's spellings (for example `Tumkur`, not `Tumakuru`). A `district` or `state` figure is what `auto` plans on; a `national` one is for comparison only.
- `prediction_interval` and `model_test_error` describe the **model's** prediction, not the planning yield.
- `prediction_interval` aims for 80% but covered only `test_coverage` of 2015-2017 cases. Show the measured figure, not "80% confidence".
- `model_test_error` compares the model with the five-year median on the same test rows. The median was more accurate for every application crop.
- Any of the three may be `null`.

`status`:

| Value | Meaning | UI |
|---|---|---|
| `completed` | Plans with positive profit exist | Show the three strategies and the front |
| `no_profitable_crops` | Every eligible crop loses money at these values | Say "planting is not advised"; strategies are empty plans |
| `no_feasible_planting` | Water or budget is zero | Say which resource is missing |

`profit_inr` is revenue minus cost at support prices. It is an estimate, not a forecast. Show `warnings` and `limitations`.

### History and scenarios

| Method and path | Success |
|---|---|
| `GET /optimization-runs?farm_id=&limit=20&offset=0` | 200 `{"items": [summary], "total"}` |
| `GET /optimization-runs/{run_id}` | 200 `{"run": Run}` |
| `POST /optimization-runs/{run_id}/scenarios` | 201 `{"baseline": Run, "scenario": Run, "comparison"}` |

`summary` = `{"run_id", "farm_id", "farm_name", "parent_run_id", "label", "season", "status", "created_at", "area_ha", "water_m3", "budget_inr", "best_profit_inr"}`

Scenario body. Send only what changes; everything else, including the seed, comes from the baseline run:

```json
{"label": "Dry year",
 "resources": {"water_m3": 40000},
 "conditions": {"annual_rainfall_mm": 600},
 "overrides": {"rice": {"price_inr_per_quintal": 2200}}}
```

```json
"comparison": {"strategies": {"balanced": {
    "profit_inr": {"baseline": 0, "scenario": 0, "difference": 0, "difference_pct": null},
    "revenue_inr": {}, "cost_inr": {}, "water_m3": {}, "production_t": {}, "planted_area_ha": {}}}}
```

## Other

`GET /healthz` (no prefix) → 200 `{"status": "ok", "model": true, "database": true}`, or 503.

## Legacy endpoints

`POST /api/optimize`, `/predict` and `/api/scenario` keep their old request and response shapes so the current `index.html` works. They need no login, save nothing, and are switched off with `LEGACY_API_ENABLED=false`. Do not build new screens on them.

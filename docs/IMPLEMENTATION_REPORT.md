# Implementation report

## Starting architecture (commit `ebabfc6`)

`index.html` → Flask `app.py` → suitability ranking over `Crop_recommendation.csv` → Random Forest pipeline (`ml/yield_prediction.py`) → pymoo NSGA-II (`portfolio_optimization.py`) → three picks → JSON. No database, no accounts.

**Working:** model loading and schema check, numeric validation, scenario comparison shape, 21 passing tests.

## Defects to fix

1. NSGA-II returned dominated plans and reported feasible farms as infeasible.
2. Minor Pulses sent as `Kharif`; trained as `Whole Year`.
3. N/P/K presented as soil values; the model learned district fertilizer application.
4. Cost formula invented from static yields; prices unsourced; rice and cotton product bases mismatched.
5. `static_folder='.'` served source files; CORS open; debug on.
6. Suitability filter never excluded anything, and its data uses different units from the model.

## Files

| File | Change |
|---|---|
| `portfolio_optimization.py` | NSGA-II engine rewritten |
| `ml/yield_prediction.py`, `model/model_metadata.json` | Season labels |
| `config/economics.json`, `cropmosaic/economics.py` | Sourced economics |
| `cropmosaic/` | Settings, validation, service, database, auth, API |
| `app.py` | Now only builds the app |
| `migrations/`, `Dockerfile`, `requirements*.txt` | New or pinned |
| `tests/` | Extended; tests that asserted the old defects are replaced |
| `index.html` | **Not touched** (frontend owner) |

The API contract is in [API.md](API.md).

## Risks

- The `Rice = milled` and `Cotton = lint` product bases are inferred from ICRISAT documentation.
- Water needs per hectare remain unsourced assumptions.
- The yield model is unchanged and weak within several crops.
- Only two rabi crops have both a model category and economics.
- The teammate's frontend does not exist yet, so integration is verified only against the contract and the old page.

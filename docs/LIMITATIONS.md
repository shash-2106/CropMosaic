# Known limitations

**Model**
- District averages, trained on 1981-2012 data. Not a field diagnosis.
- Moong, urad and lentil share one prediction.
- Rainfall and several other inputs barely move some crops' predictions.
- Not retrained or re-evaluated in this work; reported error figures are the original ones.
- The metadata labels its per-crop errors "validation", though they match the test split.

**Economics**
- Water need per crop is an unsourced assumption, and it strongly affects which crop wins.
- Support price is assumed to be obtainable. National average cost is used everywhere.
- Rice (milled) and cotton (lint) yield bases are inferred, with assumed conversion ratios.
- Only rice, maize, cotton, tur, moong, urad, gram and lentil. No wheat or mustard.
- Figures are a snapshot; edit `config/economics.json` and bump `version` when prices change.

**Optimizer**
- Profit is linear in area, so plans concentrate on one or two crops. No rotation, market, labour or risk limits.
- Plot-level details are stored but the farm is optimized as one area.

**Application**
- No password reset or email verification.
- Rate limits are per server process.
- Legacy endpoints are open to anyone while enabled.
- The new frontend has not been integrated yet.
- The Docker image has not been built.
- `README.md` and the project report still describe the old design (FastAPI and React were never built).

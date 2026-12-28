from flask import g, jsonify, request
from sqlalchemy import func, select

from .. import models, recommend, validation, web
from . import v1
from .farms import owned_farm


def owned_run(session, run_id):
    """The only way to load a run: always scoped to the signed-in user."""
    key = validation.as_uuid(run_id)
    run = key and session.execute(select(models.OptimizationRun).where(
        models.OptimizationRun.id == key,
        models.OptimizationRun.user_id == g.user_id)).scalar_one_or_none()
    if not run:
        raise web.not_found()
    return run


def _run(row):
    return {
        "run_id": str(row.id), "farm_id": str(row.farm_id),
        "parent_run_id": str(row.parent_run_id) if row.parent_run_id else None,
        "label": row.label, "created_at": row.created_at.isoformat(),
        **row.result,
    }


def _save(session, farm, payload, parent_run_id=None, label=None):
    """Write the run, its predictions and its allocations in one transaction."""
    resources = payload["inputs"]["resources"]
    row = models.OptimizationRun(
        user_id=g.user_id, farm_id=farm.id, farm_name=farm.name,
        parent_run_id=parent_run_id, label=label,
        season=payload["season"], status=payload["status"],
        area_ha=resources["area_ha"], water_m3=resources["water_m3"],
        budget_inr=resources["budget_inr"],
        best_profit_inr=max(s["totals"]["profit_inr"] for s in payload["strategies"]),
        economics_version=payload["economics_version"],
        model_hash=recommend.model_hash(), result=payload)
    session.add(row)
    session.flush()
    session.add_all(models.Prediction(
        run_id=row.id, crop_key=crop["crop"],
        yield_kg_per_ha=crop["predicted_yield_kg_per_ha"],
        profit_per_ha_inr=crop["profit_per_ha_inr"]) for crop in payload["crops"])
    session.add_all(models.Allocation(
        run_id=row.id, strategy=strategy["key"], crop_key=a["crop"],
        **{k: a[k] for k in
           ("area_ha", "revenue_inr", "cost_inr", "profit_inr", "water_m3")})
        for strategy in payload["strategies"] for a in strategy["allocations"])
    session.flush()
    return _run(row)


@v1.post("/optimize")
@web.login_required
@web.rate_limit("optimize", 30)
def optimize():
    body = web.json_body()
    if not body.get("farm_id"):
        raise validation.ValidationError({"farm_id": "Required."})
    with web.db() as session:
        farm = owned_farm(session, body["farm_id"])
        farm_id, area = farm.id, round(sum(p.area_ha for p in farm.plots), 4)
        location = {"state": farm.state, "district": farm.district}
    clean = validation.optimization_request(body, default_area=area)
    # slow step, outside any transaction
    payload = recommend.recommend(**clean, location=location)
    with web.db() as session:
        data = _save(session, owned_farm(session, farm_id), payload)
    return jsonify({"run": data}), 201


@v1.get("/optimization-runs")
@web.login_required
def list_runs():
    errors = {}
    limit = validation.number(request.args.get("limit", 20), "limit", errors, 1, 100)
    offset = validation.number(request.args.get("offset", 0), "offset", errors, 0, 1e9)
    if errors:
        raise validation.ValidationError(errors)
    Run = models.OptimizationRun
    where = [Run.user_id == g.user_id]
    if request.args.get("farm_id"):
        key = validation.as_uuid(request.args["farm_id"])
        if not key:
            raise web.not_found()
        where.append(Run.farm_id == key)
    columns = (Run.id, Run.farm_id, Run.farm_name, Run.parent_run_id, Run.label,
               Run.season, Run.status, Run.created_at, Run.area_ha, Run.water_m3,
               Run.budget_inr, Run.best_profit_inr)
    with web.db() as session:
        total = session.scalar(select(func.count()).select_from(Run).where(*where))
        rows = session.execute(select(*columns).where(*where)
                               .order_by(Run.created_at.desc(), Run.id)
                               .limit(int(limit)).offset(int(offset))).all()
    items = [{
        **row._asdict(),
        "run_id": str(row.id), "farm_id": str(row.farm_id),
        "parent_run_id": str(row.parent_run_id) if row.parent_run_id else None,
        "created_at": row.created_at.isoformat(),
    } for row in rows]
    for item in items:
        del item["id"]
    return jsonify({"items": items, "total": total})


@v1.get("/optimization-runs/<run_id>")
@web.login_required
def get_run(run_id):
    with web.db() as session:
        data = _run(owned_run(session, run_id))
    return jsonify({"run": data})


@v1.post("/optimization-runs/<run_id>/scenarios")
@web.login_required
@web.rate_limit("optimize", 30)
def create_scenario(run_id):
    body = web.json_body()
    with web.db() as session:
        parent = owned_run(session, run_id)
        baseline, parent_id, farm_id = _run(parent), parent.id, parent.farm_id

    errors = {}
    body = validation.obj(body, "body", errors,
                          ("label", "resources", "conditions", "overrides"))
    label = validation.text(body.get("label"), "label", errors, required=False) or None
    changes = {
        name: validation.obj(body.get(name) or {}, name, errors, allowed)
        for name, allowed in (("resources", validation.RESOURCE_FIELDS),
                              ("conditions", validation.CONDITION_FIELDS),
                              ("overrides", body.get("overrides") or {}))
    }
    if not errors and not any(changes.values()):
        errors["body"] = "Change at least one resource, condition or price."
    if errors:
        raise validation.ValidationError(errors)

    inputs = baseline["inputs"]
    merged_overrides = {crop: dict(v) for crop, v in inputs["overrides"].items()}
    for crop, terms in changes["overrides"].items():
        if not isinstance(terms, dict):
            raise validation.ValidationError({"overrides." + crop: "Must be an object."})
        merged_overrides.setdefault(crop, {}).update(terms)
    request_body = {
        "season": baseline["season"],
        "resources": {**inputs["resources"], **changes["resources"]},
        "conditions": {**inputs["conditions"], **changes["conditions"]},
        "overrides": merged_overrides,
        "seed": baseline["algorithm"]["seed"],
        # Runs saved before this setting existed were built on the model.
        "yield_source": inputs.get("yield_source", "model"),
    }
    if inputs["crops"] is not None:
        request_body["crops"] = inputs["crops"]
    payload = recommend.recommend(**validation.optimization_request(request_body),
                                  location=inputs.get("location"))

    with web.db() as session:
        # Scenarios remain available even after the farm has been deleted.
        farm = session.get(models.Farm, farm_id)
        scenario = _save(session, farm, payload, parent_run_id=parent_id, label=label)
    return jsonify({
        "baseline": baseline, "scenario": scenario,
        "comparison": recommend.compare_runs(baseline, scenario),
    }), 201

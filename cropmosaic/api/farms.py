from flask import g, jsonify
from sqlalchemy import select

from .. import models, validation, web
from ..economics import CROPS, ECONOMICS, crop_terms
from . import v1


def owned_farm(session, farm_id):
    """The only way to load a farm: always scoped to the signed-in user."""
    key = validation.as_uuid(farm_id)
    farm = key and session.execute(select(models.Farm).where(
        models.Farm.id == key, models.Farm.user_id == g.user_id,
        models.Farm.deleted_at.is_(None))).scalar_one_or_none()
    if not farm:
        raise web.not_found()
    return farm


def _farm(farm):
    return {
        "id": str(farm.id), "name": farm.name, "state": farm.state,
        "district": farm.district,
        "total_area_ha": round(sum(p.area_ha for p in farm.plots), 4),
        "plots": [{"id": str(p.id), "name": p.name, "area_ha": p.area_ha,
                   "irrigation": p.irrigation, "soil_test": p.soil_test}
                  for p in farm.plots],
        "created_at": farm.created_at.isoformat(),
        "updated_at": farm.updated_at.isoformat(),
    }


def _plots(plots):
    return [models.Plot(position=i, **plot) for i, plot in enumerate(plots)]


def _clean(body):
    # Plot ids are returned to clients; accept them back but issue new ones.
    clean = validation.farm(body)
    return clean, clean.pop("plots")


@v1.get("/farms")
@web.login_required
def list_farms():
    with web.db() as session:
        farms = session.execute(select(models.Farm).where(
            models.Farm.user_id == g.user_id, models.Farm.deleted_at.is_(None))
            .order_by(models.Farm.created_at)).scalars().all()
        items = [_farm(f) for f in farms]
    return jsonify({"items": items})


@v1.post("/farms")
@web.login_required
@web.rate_limit("farms", 60)
def create_farm():
    clean, plots = _clean(web.json_body())
    with web.db() as session:
        farm = models.Farm(user_id=g.user_id, plots=_plots(plots), **clean)
        session.add(farm)
        session.flush()
        data = _farm(farm)
    return jsonify({"farm": data}), 201


@v1.get("/farms/<farm_id>")
@web.login_required
def get_farm(farm_id):
    with web.db() as session:
        data = _farm(owned_farm(session, farm_id))
    return jsonify({"farm": data})


@v1.put("/farms/<farm_id>")
@web.login_required
def update_farm(farm_id):
    clean, plots = _clean(web.json_body())
    with web.db() as session:
        farm = owned_farm(session, farm_id)
        for key, value in clean.items():
            setattr(farm, key, value)
        farm.plots = _plots(plots)
        farm.updated_at = models.now()
        session.flush()
        data = _farm(farm)
    return jsonify({"farm": data})


@v1.delete("/farms/<farm_id>")
@web.login_required
def delete_farm(farm_id):
    with web.db() as session:
        owned_farm(session, farm_id).deleted_at = models.now()
    return jsonify({"ok": True})


@v1.get("/crops")
def list_crops():
    items = []
    for key, row in CROPS.items():
        terms = crop_terms(key)
        items.append({
            "crop": key, "display_name": row["display_name"], "season": row["season"],
            "market_product": row["market_product"],
            "price_inr_per_quintal": terms["price_inr_per_quintal"],
            "cost_inr_per_ha": round(terms["cost_inr_per_ha"], 2),
            "water_m3_per_ha": terms["water_m3_per_ha"],
            "sources": [ECONOMICS["sources"][row["price_source"]],
                        ECONOMICS["sources"]["yields"]],
        })
    return jsonify({"items": items, "assumptions": ECONOMICS["assumptions"]})

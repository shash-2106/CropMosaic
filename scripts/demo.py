"""End-to-end demo against a running server, using only the standard library.

Usage: python scripts/demo.py [http://127.0.0.1:8000]
Registers a throwaway account, so point it at a local or demo database only.
"""
import http.cookiejar
import json
import secrets
import sys
import urllib.request

base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000") + "/api/v1"
opener = urllib.request.build_opener(
    urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
csrf = ""


def call(method, path, body=None):
    request = urllib.request.Request(
        base + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-CSRF-Token": csrf})
    with opener.open(request, timeout=60) as response:
        return json.load(response)


def show(run):
    print("  yields from:", ", ".join(sorted({c["yield_source"] for c in run["crops"]})))
    print("  status:", run["status"], "| front:", run["feasible_solution_count"],
          "plans |", run["algorithm"]["runtime_ms"], "ms")
    for strategy in run["strategies"]:
        totals = strategy["totals"]
        mix = ", ".join("{} {:.2f} ha".format(a["crop"], a["area_ha"])
                        for a in strategy["allocations"]) or "nothing planted"
        print("  {:<13} profit ₹{:>9,.0f}  water {:>7,.0f} m³  {}".format(
            strategy["key"], totals["profit_inr"], totals["water_m3"], mix))


email, password = "demo-{}@example.test".format(secrets.token_hex(4)), secrets.token_urlsafe(16)
csrf = call("POST", "/auth/register",
            {"email": email, "password": password, "name": "Demo"})["csrf_token"]
print("1. Registered")
call("POST", "/auth/logout", {})
csrf = call("POST", "/auth/login", {"email": email, "password": password})["csrf_token"]
print("2. Logged in")
farm = call("POST", "/farms", {"name": "Demo farm", "state": "Karnataka", "district": "Tumkur",
             "plots": [{"area_ha": 10}]})["farm"]
print("3. Created a", farm["total_area_ha"], "ha farm")
run = call("POST", "/optimize", {
    "farm_id": farm["id"], "season": "kharif",
    "resources": {"water_m3": 75000, "budget_inr": 500000},
    "conditions": {
        "fertilizer_n_kg_per_ha": 45, "fertilizer_p2o5_kg_per_ha": 40,
        "fertilizer_k2o_kg_per_ha": 35, "mean_annual_temperature_c": 26.5,
        "annual_rainfall_mm": 900, "mean_annual_humidity_pct": 60, "soil_ph": 6.5}})["run"]
print("4. Ran NSGA-II and saved run", run["run_id"])
show(run)
saved = call("GET", "/optimization-runs/" + run["run_id"])["run"]
print("5. Retrieved it; identical:", saved == run)
data = call("POST", "/optimization-runs/{}/scenarios".format(run["run_id"]),
            {"label": "Less water", "resources": {"water_m3": 15000}})
print("6. Scenario with 15,000 m³ of water")
show(data["scenario"])
delta = data["comparison"]["strategies"]["aggressive"]["profit_inr"]
print("7. Aggressive profit change: ₹{:,.0f} ({}%)".format(
    delta["difference"], delta["difference_pct"]))
print("History:", call("GET", "/optimization-runs")["total"], "runs")

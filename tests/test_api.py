"""v1 API against a real PostgreSQL. Set TEST_DATABASE_URL to run.

The database is wiped: migrations are run down and up again.
"""
import os
import unittest
import uuid
from unittest.mock import patch

from sqlalchemy import text

from cropmosaic import create_app
from tests.payloads import CONDITIONS, RESOURCES

URL = os.environ.get("TEST_DATABASE_URL")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGIN = "http://localhost:5173"
FARM = {"name": "North", "state": "Karnataka", "district": "Tumakuru",
        "plots": [{"name": "A", "area_ha": 4, "irrigation": "borewell",
                   "soil_test": {"ph": 6.8, "n_kg_per_ha": 280, "sampled_on": "2026-05-01"}},
                  {"name": "B", "area_ha": 6}]}


@unittest.skipUnless(URL, "TEST_DATABASE_URL is not set")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from alembic import command
        from alembic.config import Config
        config = Config(os.path.join(ROOT, "alembic.ini"))
        config.set_main_option("script_location", os.path.join(ROOT, "migrations"))
        with patch.dict(os.environ, {"DATABASE_URL": URL}):
            command.downgrade(config, "base")
            command.upgrade(config, "head")
        cls.app = create_app({"DATABASE_URL": URL.replace("postgresql://",
                              "postgresql+psycopg://"), "RATE_LIMIT_ENABLED": False,
                              "CORS_ORIGINS": [ORIGIN]})

    @classmethod
    def tearDownClass(cls):
        cls.app.extensions["db_engine"].dispose()

    def account(self, password="correct horse 1"):
        client = self.app.test_client()
        email = "{}@example.test".format(uuid.uuid4().hex)
        response = client.post("/api/v1/auth/register",
                               json={"email": email, "password": password, "name": "T"})
        self.assertEqual(response.status_code, 201, response.get_json())
        client.email, client.password = email, password
        client.environ_base["HTTP_X_CSRF_TOKEN"] = response.get_json()["csrf_token"]
        return client

    def make_farm(self, client, body=FARM):
        response = client.post("/api/v1/farms", json=body)
        self.assertEqual(response.status_code, 201, response.get_json())
        return response.get_json()["farm"]

    def optimize(self, client, farm_id, **changes):
        body = {"farm_id": farm_id, "season": "kharif", "conditions": CONDITIONS,
                "resources": {"water_m3": 75000, "budget_inr": 500000}, **changes}
        return client.post("/api/v1/optimize", json=body)

    def scalar(self, sql, **params):
        with self.app.extensions["db_engine"].connect() as connection:
            return connection.execute(text(sql), params).scalar()

    def test_full_flow(self):
        first = self.account()
        client = self.app.test_client()                      # log in afresh
        login = client.post("/api/v1/auth/login",
                            json={"email": first.email.upper(), "password": first.password})
        self.assertEqual(login.status_code, 200)
        client.environ_base["HTTP_X_CSRF_TOKEN"] = login.get_json()["csrf_token"]

        farm = self.make_farm(client)
        self.assertEqual(farm["total_area_ha"], 10)

        response = self.optimize(client, farm["id"])
        self.assertEqual(response.status_code, 201, response.get_json())
        run = response.get_json()["run"]
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["algorithm"]["name"], "NSGA-II")
        self.assertEqual(run["algorithm"]["generations"], 150)
        self.assertEqual(run["inputs"]["resources"]["area_ha"], 10)
        self.assertEqual(run["inputs"]["yield_source"], "auto")
        # "Tumakuru" is not the dataset's spelling, so the state median applies.
        self.assertEqual({c["yield_source"] for c in run["crops"]}, {"state_median"})
        self.assertEqual([s["key"] for s in run["strategies"]],
                         ["conservative", "balanced", "aggressive"])

        self.assertEqual(client.get("/api/v1/optimization-runs/" + run["run_id"])
                         .get_json()["run"], run)
        listing = client.get("/api/v1/optimization-runs?farm_id=" + farm["id"]).get_json()
        self.assertEqual((listing["total"], listing["items"][0]["run_id"]), (1, run["run_id"]))
        self.assertEqual(
            self.scalar("SELECT count(*) FROM predictions WHERE run_id = :r", r=run["run_id"]), 6)
        self.assertEqual(
            self.scalar("SELECT count(*) FROM allocations WHERE run_id = :r", r=run["run_id"]),
            sum(len(s["allocations"]) for s in run["strategies"]))

        response = client.post(
            "/api/v1/optimization-runs/{}/scenarios".format(run["run_id"]),
            json={"label": "Dry", "resources": {"water_m3": 15000},
                  "conditions": {"annual_rainfall_mm": 600}})
        self.assertEqual(response.status_code, 201, response.get_json())
        data = response.get_json()
        self.assertEqual(data["scenario"]["parent_run_id"], run["run_id"])
        self.assertEqual(data["scenario"]["inputs"]["resources"]["water_m3"], 15000)
        self.assertEqual(data["scenario"]["inputs"]["conditions"]["soil_ph"], 6.5)
        self.assertEqual(data["baseline"], run)
        self.assertLess(data["comparison"]["strategies"]["aggressive"]["profit_inr"]
                        ["difference"], 0)

        # Editing and deleting the farm must not change or lose saved runs.
        smaller = {**FARM, "name": "Renamed", "plots": [{"area_ha": 1}]}
        self.assertEqual(client.put("/api/v1/farms/" + farm["id"], json=smaller)
                         .get_json()["farm"]["total_area_ha"], 1)
        self.assertEqual(client.delete("/api/v1/farms/" + farm["id"]).status_code, 200)
        self.assertEqual(client.get("/api/v1/farms/" + farm["id"]).status_code, 404)
        self.assertEqual(client.get("/api/v1/farms").get_json()["items"], [])
        self.assertEqual(client.get("/api/v1/optimization-runs/" + run["run_id"])
                         .get_json()["run"], run)

        self.assertEqual(client.post("/api/v1/auth/logout").status_code, 200)
        self.assertEqual(client.get("/api/v1/auth/me").status_code, 401)

    def test_other_users_cannot_see_or_change_anything(self):
        owner, other = self.account(), self.account()
        farm = self.make_farm(owner)
        run = self.optimize(owner, farm["id"]).get_json()["run"]
        farm_url = "/api/v1/farms/" + farm["id"]
        run_url = "/api/v1/optimization-runs/" + run["run_id"]
        for response in (
            other.get(farm_url), other.put(farm_url, json=FARM), other.delete(farm_url),
            other.get(run_url), other.post(run_url + "/scenarios",
                                           json={"resources": {"water_m3": 1}}),
            self.optimize(other, farm["id"]),
        ):
            self.assertEqual(response.status_code, 404, response.request.path)
        self.assertEqual(other.get("/api/v1/farms").get_json()["items"], [])
        self.assertEqual(other.get("/api/v1/optimization-runs").get_json()["total"], 0)
        self.assertEqual(other.get("/api/v1/optimization-runs?farm_id=" + farm["id"])
                         .get_json()["total"], 0)
        self.assertEqual(owner.get(farm_url).status_code, 200)

    def test_login_is_required_everywhere(self):
        client = self.app.test_client()
        some = str(uuid.uuid4())
        for method, path in (
            ("get", "/auth/me"), ("post", "/auth/logout"), ("get", "/farms"),
            ("post", "/farms"), ("get", "/farms/" + some), ("put", "/farms/" + some),
            ("delete", "/farms/" + some), ("post", "/optimize"), ("get", "/optimization-runs"),
            ("get", "/optimization-runs/" + some),
            ("post", "/optimization-runs/{}/scenarios".format(some)),
        ):
            response = getattr(client, method)("/api/v1" + path)
            self.assertEqual(response.status_code, 401, path)

    def test_csrf_token_is_required_to_change_data(self):
        client = self.account()
        del client.environ_base["HTTP_X_CSRF_TOKEN"]
        self.assertEqual(client.post("/api/v1/farms", json=FARM).status_code, 403)
        self.assertEqual(client.post("/api/v1/farms", json=FARM,
                                     headers={"X-CSRF-Token": "wrong"}).status_code, 403)
        self.assertEqual(client.get("/api/v1/farms").status_code, 200)

    def test_passwords_cookies_and_tokens_are_stored_safely(self):
        client = self.account()
        stored = self.scalar("SELECT password_hash FROM users WHERE email = :e", e=client.email)
        self.assertTrue(stored.startswith("scrypt:"))
        self.assertNotIn(client.password, stored)
        login = self.app.test_client().post(
            "/api/v1/auth/login", json={"email": client.email, "password": client.password})
        cookie = login.headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        token = cookie.split("cm_session=")[1].split(";")[0]
        self.assertEqual(self.scalar("SELECT count(*) FROM sessions WHERE token_hash = :t",
                                     t=token), 0)

    def test_bad_logins_and_duplicates(self):
        client = self.account()
        wrong = client.post("/api/v1/auth/login",
                            json={"email": client.email, "password": "nope"})
        unknown = client.post("/api/v1/auth/login",
                              json={"email": "no@example.test", "password": "nope"})
        self.assertEqual((wrong.status_code, wrong.get_json()),
                         (unknown.status_code, unknown.get_json()))
        again = client.post("/api/v1/auth/register", json={
            "email": client.email, "password": "another pass 1", "name": "T"})
        self.assertEqual(again.status_code, 409)
        weak = client.post("/api/v1/auth/register", json={
            "email": "x@example.test", "password": "short", "name": "T"})
        self.assertIn("password", weak.get_json()["error"]["fields"])

    def test_invalid_requests(self):
        client = self.account()
        farm = self.make_farm(client)
        self.assertEqual(client.post("/api/v1/farms", data="x").status_code, 415)
        self.assertEqual(client.post("/api/v1/farms", data="{",
                                     content_type="application/json").status_code, 400)
        self.assertEqual(client.post("/api/v1/farms", json={"name": "", "plots": []})
                         .status_code, 422)
        self.assertEqual(client.get("/api/v1/farms/not-a-uuid").status_code, 404)
        self.assertEqual(client.get("/api/v1/optimization-runs?limit=1000").status_code, 422)
        response = self.optimize(client, farm["id"], season="summer", seed=1.5)
        self.assertEqual(set(response.get_json()["error"]["fields"]), {"season", "seed"})
        response = self.optimize(client, farm["id"], yield_source="national")
        self.assertEqual(set(response.get_json()["error"]["fields"]), {"yield_source"})
        self.assertEqual(self.optimize(client, None).status_code, 422)
        run = self.optimize(client, farm["id"]).get_json()["run"]
        url = "/api/v1/optimization-runs/{}/scenarios".format(run["run_id"])
        for body in ({}, {"resources": {"water_m3": -1}}, {"resources": 5},
                     {"overrides": [1]}, {"overrides": {"rice": 3}},
                     {"overrides": {"wheat": {}}, "label": "x"}, {"season": "rabi"}):
            self.assertEqual(client.post(url, json=body).status_code, 422, body)

    def test_failed_save_leaves_nothing_behind(self):
        client = self.account()
        farm = self.make_farm(client)
        before = self.scalar("SELECT count(*) FROM optimization_runs")
        with patch("cropmosaic.models.Allocation", side_effect=RuntimeError("secret detail")):
            response = self.optimize(client, farm["id"])
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret detail", response.get_data(as_text=True))
        self.assertEqual(self.scalar("SELECT count(*) FROM optimization_runs"), before)

    def test_cors_allows_only_the_configured_origin(self):
        client = self.app.test_client()
        for origin, expected in ((ORIGIN, ORIGIN), ("https://evil.example", None)):
            response = client.options("/api/v1/farms", headers={
                "Origin": origin, "Access-Control-Request-Method": "POST"})
            self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), expected)

    def test_rate_limit(self):
        self.app.config["RATE_LIMIT_ENABLED"] = True
        try:
            client = self.app.test_client()
            codes = [client.post("/api/v1/auth/login", json={
                "email": "a@example.test", "password": "x"}).status_code for _ in range(11)]
        finally:
            self.app.config["RATE_LIMIT_ENABLED"] = False
        self.assertEqual(codes[-1], 429)


if __name__ == "__main__":
    unittest.main()

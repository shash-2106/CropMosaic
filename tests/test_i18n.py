"""The translation files must keep up with the page and the server's wording."""
import json
import os
import re
import unittest

from cropmosaic import LANGUAGE_CODES, create_app, recommend
from cropmosaic.economics import CROPS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as handle:
        return handle.read()


def table(code):
    text = read("i18n/{}.js".format(code))
    body = text[text.index("{"):text.rindex("}") + 1]
    pairs = json.loads(body, object_pairs_hook=list)
    keys = [key for key, _ in pairs]
    assert len(keys) == len(set(keys)), "duplicate entry in " + code
    return dict(pairs)


class TranslationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {code: table(code) for code in LANGUAGE_CODES}
        cls.keys = set(cls.tables["hi"])

    def test_menu_server_and_files_agree(self):
        listed = re.findall(r'language_\("(\w+)"', read("i18n.js"))
        self.assertEqual(sorted(listed), sorted(LANGUAGE_CODES))
        files = [name[:-3] for name in os.listdir(os.path.join(ROOT, "i18n"))]
        self.assertEqual(sorted(files), sorted(LANGUAGE_CODES))

    def test_every_language_is_complete(self):
        for code, entries in self.tables.items():
            with self.subTest(code):
                self.assertEqual(set(entries), self.keys)
                for key, value in entries.items():
                    self.assertTrue(value.strip(), key)
                    self.assertEqual(sorted(re.findall(r"\{\w+\}", key)),
                                     sorted(re.findall(r"\{\w+\}", value)), key)

    def test_every_literal_used_by_the_page_is_listed(self):
        used = re.findall(r'(?:\bt\(|showMessage\("\w+",)\s*"([^"]+)"', read("index.html"))
        self.assertGreater(len(used), 100)
        self.assertEqual(sorted(set(used) - self.keys), [])

    def test_server_wording_is_listed(self):
        expected = list(recommend.LIMITATIONS)
        expected += [crop["display_name"] for crop in CROPS.values()]
        self.assertEqual(sorted(set(expected) - self.keys), [])

    def test_scripts_are_served(self):
        client = create_app({"DATABASE_URL": ""}).test_client()
        for path in ["/i18n.js"] + ["/i18n/{}.js".format(c) for c in LANGUAGE_CODES]:
            response = client.get(path)
            self.assertEqual(response.status_code, 200, path)
            self.assertIn("javascript", response.content_type)
            response.close()

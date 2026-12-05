import os
import unittest
from unittest.mock import patch
from app import create_app
from model import FEATURES
from train import read_data, split

class ServiceTest(unittest.TestCase):
    def setUp(self):
        env = {"API_USER":"student","API_SECRET":"test-key","MAX_BODY_BYTES":"1024","MODEL_PATH":""}
        self.env = patch.dict(os.environ,env)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = create_app().test_client()
        self.auth = {"auth":("student","test-key")}
        self.flat = dict(city="Kazan",rooms=2,m2=55,repair="needs",floor=5,all_floor=12)

    def test_api(self):
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertTrue(self.client.get("/info").json["ready"])
        result = self.client.post("/predict",json=self.flat,**self.auth)
        self.assertEqual(result.status_code,200)
        self.assertAlmostEqual(result.json["price_rub"],8568786,delta=8)
        self.assertLess(result.json["interval_rub"][0],result.json["price_rub"])
        self.assertLess(result.json["price_rub"],result.json["interval_rub"][1])

    def test_errors(self):
        def check(response,code):
            self.assertEqual(response.status_code,code)
            self.assertEqual(response.json["error"]["code"],code)
        check(self.client.post("/predict",json=self.flat),401)
        check(self.client.post("/predict",json=self.flat,auth=("student","incorrect")),401)
        for payload in ({},[],{**self.flat,"floor":14},{**self.flat,"m2":False}):
            check(self.client.post("/predict",json=payload,**self.auth),422)
        for raw,code in [(b"{",400),(b"x"*1025,413)]:
            check(self.client.post("/predict",data=raw,content_type="application/json",**self.auth),code)
        with patch("app.load_model",side_effect=FileNotFoundError):
            unavailable = create_app().test_client()
            self.assertFalse(unavailable.get("/info").json["ready"])
            check(unavailable.post("/predict",json=self.flat,**self.auth),503)
        with patch("app.predict",side_effect=RuntimeError):
            check(self.client.post("/predict",json=self.flat,**self.auth),500)

    def test_disjoint(self):
        groups = [{tuple(r[k] for k in FEATURES) for r in part} for part in split(read_data()).values()]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))

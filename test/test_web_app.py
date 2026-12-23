import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import BASE_DIR, app
from us_visa.exception import USvisaException


class PredictionFormTests(unittest.TestCase):
    def setUp(self):
        load_env = self.enterContext(patch("app.load_dotenv"))
        classifier = self.enterContext(patch("app.USvisaClassifier.from_environment"))
        self.client = self.enterContext(TestClient(app))
        load_env.assert_called_once_with(BASE_DIR / ".env", override=False)
        self.predict = classifier.return_value.predict
        self.case = {
            "continent": "Asia",
            "education_of_employee": "Master's",
            "has_job_experience": "Y",
            "requires_job_training": "N",
            "no_of_employees": "500",
            "company_age": "21",
            "region_of_employment": "West",
            "prevailing_wage": "72125.50",
            "unit_of_wage": "Year",
            "full_time_position": "Y",
        }

    def test_form_and_local_assets_load_without_prediction(self):
        self.assertEqual(self.client.get("/healthz").json(), {"status": "ok"})
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.template.name, "usvisa.html")
        self.assertIn('method="post"', response.text)
        for name in self.case:
            self.assertIn(f'name="{name}"', response.text)
        for path in ("style.css", "form.js", "bay.svg"):
            self.assertIn(f"/static/{path}", response.text)
            self.assertEqual(self.client.get(f"/static/{path}").status_code, 200)
        self.predict.assert_not_called()

    def test_links_keep_the_browser_origin_behind_an_https_proxy(self):
        page = self.client.get("/", headers={"host": "internal:8080"}).text
        self.assertIn('action="/#result"', page)
        self.assertIn('href="/"', page)
        self.assertIn('href="/static/style.css"', page)
        self.assertIn('src="/static/form.js"', page)
        self.assertIn('src="/static/bay.svg"', page)
        self.assertNotIn("http://internal", page)

    def test_predictions_use_typed_inputs_and_preserve_entered_values(self):
        for unit, wage, label in [("Year", "72125.50", "Certified"), ("Hour", "30.25", "Denied")]:
            with self.subTest(unit=unit):
                self.predict.return_value = label
                case = dict(self.case, unit_of_wage=unit, prevailing_wage=wage)
                response = self.client.post("/", data=case)
                self.assertEqual(response.status_code, 200)
                self.assertIn(f">{label}</output>", response.text)
                self.assertIn(f'value="{wage}"', response.text)
                self.assertIn(f'value="{unit}" selected', response.text)
                self.assertEqual(response.headers["cache-control"], "no-store")
                frame = self.predict.call_args.args[0]
                expected = dict(case, no_of_employees=500, company_age=21, prevailing_wage=float(wage))
                self.assertEqual(frame.to_dict("records"), [expected])

    def test_invalid_forms_never_reach_the_classifier(self):
        for changes in [
            {"company_age": "-1"}, {"no_of_employees": "2.5"}, {"prevailing_wage": "0"},
            {"continent": "unknown"}, {"education_of_employee": "College"},
            {"unit_of_wage": "Day"}, {"region_of_employment": "Anywhere"},
            {"full_time_position": "maybe"}, {"case_status": "Denied"},
            {"has_job_experience": ["N", "Y"]},
        ]:
            with self.subTest(changes=changes):
                response = self.client.post("/", data={**self.case, **changes})
                self.assertEqual(response.status_code, 422)
                self.assertTrue(response.context["error"])
                self.assertIsNone(response.context["prediction"])
        self.assertEqual(self.client.post("/", data={}).status_code, 422)
        self.predict.assert_not_called()

    def test_form_escapes_submitted_text(self):
        case = dict(self.case, company_age='"><script>bad()</script>')
        response = self.client.post("/", data=case)
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("<script>bad()</script>", response.text)
        self.predict.assert_not_called()

    def test_model_failure_keeps_case_but_hides_internal_details(self):
        self.predict.side_effect = USvisaException("private registry details")
        with self.assertLogs(level="ERROR"):
            response = self.client.post("/", data=self.case)
        self.assertEqual(response.status_code, 503)
        self.assertIn("temporarily unavailable", response.text)
        self.assertNotIn("private registry details", response.text)
        self.assertEqual(response.context["values"], self.case)

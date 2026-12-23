"""Run from the project root using python -m unittest discover -s tests -v."""

import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from streamlit.testing.v1 import AppTest


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = app.get_bundle()
        cls.data = app.load_data(app.file_version(app.DATA))
        cls.example = app.example_rows(cls.data, cls.b)

    def test_notebook_reproduction(self):
        # Independent replay. The live server never retrains a classifier.
        df = pd.read_csv(app.ROOT / "HR.csv")
        df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"], inplace=True)
        x, y = df.drop(columns="Attrition"), df["Attrition"]
        train, test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
        original = pickle.loads(app.trusted_bytes("preprocessor_tree.pkl"))
        encoded = original.fit_transform(train)
        holdout = original.transform(test)
        encoder = LabelEncoder().fit(y_train)
        self.assertEqual((1176, 51), encoded.shape)
        self.assertEqual((294, 51), holdout.shape)
        self.assertEqual(list(x), self.b.columns)
        self.assertEqual(encoder.classes_.tolist(), ["No", "Yes"])
        np.testing.assert_array_equal(self.b.prep.transform(test), holdout)
        np.testing.assert_array_equal(self.b.truth, encoder.transform(y_test))
        expected = self.b.model.predict(holdout)
        np.testing.assert_array_equal(expected, self.b.predictions)
        np.testing.assert_array_equal(confusion_matrix(self.b.truth, expected), [[254, 1], [36, 3]])
        # Compare internal decision paths and leaf values, beyond rounded metrics.
        replica = RandomForestClassifier(
            n_estimators=100, criterion="gini", max_depth=5, random_state=42
        ).fit(encoded, encoder.transform(y_train))
        for a, b in zip(replica.estimators_, self.b.model.estimators_, strict=True):
            for attr in (
                "feature",
                "children_left",
                "children_right",
                "threshold",
                "value",
                "n_node_samples",
                "weighted_n_node_samples",
            ):
                np.testing.assert_array_equal(getattr(a.tree_, attr), getattr(b.tree_, attr))
        np.testing.assert_array_equal(replica.predict_proba(holdout), self.b.model.predict_proba(holdout))

    def test_all_rows_with_extra_columns_and_reordered_headers(self):
        raw = self.data.iloc[:, ::-1]
        result, messages = app.batch_results(app.csv_bytes(raw), self.b)
        self.assertFalse(messages)
        self.assertEqual(list(result), list(raw) + [app.PRED, app.PROB])
        transformed = self.b.prep.transform(self.data[self.b.columns])
        expected = self.b.labels.inverse_transform(self.b.model.predict(transformed))
        np.testing.assert_array_equal(result[app.PRED], expected)
        np.testing.assert_array_equal(
            result[app.PROB], self.b.model.predict_proba(transformed)[:, 1] * 100
        )
        self.assertEqual(result.EmployeeNumber.tolist(), raw.EmployeeNumber.astype(str).tolist())

    def test_sample_and_individual_predictions(self):
        result, notes = app.batch_results((app.ROOT / "sample_batch.csv").read_bytes(), self.b)
        self.assertFalse(notes)
        self.assertEqual(result[app.PRED].tolist(), ["No", "Yes"])
        np.testing.assert_allclose(result[app.PROB], [4.75024487066, 67.79596100619])
        for i in range(2):
            pred, prob = app.score(self.example.iloc[[i]], self.b)
            self.assertEqual(pred[0], result.loc[i, app.PRED])
            self.assertAlmostEqual(prob[0], result.loc[i, app.PROB])

    def test_unknown_and_blank_cells(self):
        raw = self.example.copy()
        raw["Age"] = np.nan
        raw["Gender"] = np.nan
        raw.loc[0, "Department"] = "New Division"
        raw.loc[1, "OverTime"] = "  yes "
        results, notes = app.batch_results(app.csv_bytes(raw), self.b)
        self.assertEqual(len(notes), 2)
        self.assertTrue(np.isfinite(results[app.PROB]).all())
        raw.loc[1, "OverTime"] = "Yes"
        np.testing.assert_allclose(results[app.PROB], app.score(raw, self.b)[1])

    def test_bad_files(self):
        for bad in (
            b"",
            b"Age,Age\n19,20",
            b"Age\n31",
            b"\xff\xfeaa",
            b"\x00",
            app.csv_bytes(self.example.iloc[:0]),
            app.csv_bytes(self.example.assign(Age=17)),
            app.csv_bytes(self.example.assign(MonthlyRate="invalid")),
            app.csv_bytes(self.example.assign(HourlyRate=55.1)),
            app.csv_bytes(self.example.assign(Predicted_Attrition="No")),
            app.csv_bytes(self.example) + b"1,2\n",
        ):
            with self.subTest(fixture=bad[-12:]), self.assertRaises(app.InputError):
                app.batch_results(bad, self.b)

    def test_export(self):
        frame = pd.DataFrame({"ID": ["0012", "0003"], "Notes": ["=1+1", " @value"]})
        exported = pd.read_csv(io.BytesIO(app.csv_bytes(frame)), dtype=str)
        self.assertEqual(exported["ID"].tolist(), ["0012", "0003"])
        self.assertTrue(exported.Notes.str.startswith("'").all())

    def test_feature_importances(self):
        for grouped, count in [(True, 30), (False, 51)]:
            table = app.importance_table(self.b, grouped)
            self.assertEqual(len(table), count)
            self.assertAlmostEqual(table.Importance.sum(), 100)

    def test_missing_or_changed_assets(self):
        with tempfile.TemporaryDirectory() as empty, patch.object(app, "ROOT", Path(empty)):
            with self.assertRaises(FileNotFoundError):
                app.file_version(app.PREP)
            (app.ROOT / app.FOREST).write_bytes(b"wrong model")
            with self.assertRaises(app.InputError):
                app.trusted_bytes(app.FOREST)


class TestViews(unittest.TestCase):
    def test_dashboard_filters(self):
        ui = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=20).run()
        self.assertFalse(ui.exception or ui.error)
        self.assertEqual(len(ui.get("plotly_chart")), 7)
        ui.selectbox(key="filter_Department").select("Sales").run()
        self.assertTrue(any("446 of 1,470" in tag.proto.body for tag in ui.get("html")))
        ui.button[0].click().run()
        self.assertEqual(ui.selectbox(key="filter_Department").value, "All departments")

    def test_forms_and_diagnostics(self):
        setup = "import app\nb = app.get_bundle()\nd = app.load_data(app.file_version(app.DATA))\n"
        ui = AppTest.from_string(setup + "app.employee_form(d, b)", default_timeout=20).run()
        self.assertEqual(len(ui.number_input) + len(ui.selectbox), 30)
        ui.button[0].click().run()
        self.assertIn("Low Risk", ui.success[0].value)
        example = pd.read_csv(app.ROOT / "sample_batch.csv").iloc[1]
        for field in ui.number_input:
            field.set_value(int(example[field.key.removeprefix("emp_")]))
        for field in ui.selectbox:
            field.select(example[field.key.removeprefix("emp_")])
        ui.button[0].click().run()
        self.assertFalse(ui.exception)
        self.assertIn("High Risk", ui.error[0].value)
        self.assertEqual(len(ui.get("plotly_chart")), 1)
        for call in ("app.batch_page(d, b)", "app.model_page(b)"):
            ui = AppTest.from_string(setup + call, default_timeout=20).run()
            self.assertFalse(ui.exception or ui.error)


if __name__ == "__main__":
    unittest.main()

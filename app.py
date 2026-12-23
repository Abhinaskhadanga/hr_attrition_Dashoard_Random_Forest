"""PeopleLens • HR employee attrition prediction and analytics.

Run with Python 3.12 and the supplied requirements. The two pickle files and
HR.csv are trusted application assets. Only CSV data is accepted from viewers.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import pickle
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent
DATA = "HR.csv"
FOREST = "random_forest_model.pkl"
PREP = "preprocessor_tree.pkl"
# Bind this release to the original training rows and trusted, reviewed binaries.
# A different reference dataset would change fitted medians, means and scales.
DIGESTS = {
    DATA: "d11789e1db393cd1d985ca41a0e73a1d405543fb2c0d540a3b4f7d723bca92f7",
    FOREST: "03dddc6f3c1b0149a8ee4b2bf3189ac7d8023af3a9c7f59f25b3ec40727c2c82",
    PREP: "678004a7df5bfaabada60d1e4ea2dc9febe4394e81e2c7cc1118a3fae33e9b61",
}
DROP = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
TARGET = "Attrition"
PRED = "Predicted_Attrition"
PROB = "Attrition_Probability (%)"
MAX_ROWS, MAX_COLUMNS, MAX_MB = 10000, 100, 10
TEAL, MINT, INDIGO = "#087C73", "#36AEA1", "#6674D8"
INK, MUTED, GRID = "#152B44", "#586D83", "#E8EDF2"
CORAL, GOLD = "#DF654E", "#EEAD4A"
DEPT_COLORS = {"Research & Development": TEAL, "Sales": INDIGO, "Human Resources": GOLD}

# UI order is independent of the input order recovered from HR.csv.
SECTIONS = {
    "Role and work schedule": [
        "Department",
        "JobRole",
        "JobLevel",
        "OverTime",
        "BusinessTravel",
        "DistanceFromHome",
    ],
    "Employee background": [
        "Age",
        "Gender",
        "MaritalStatus",
        "Education",
        "EducationField",
        "NumCompaniesWorked",
    ],
    "Experience and development": [
        "TotalWorkingYears",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsWithCurrManager",
        "YearsSinceLastPromotion",
        "TrainingTimesLastYear",
    ],
    "Compensation and rates": [
        "MonthlyIncome",
        "PercentSalaryHike",
        "StockOptionLevel",
        "DailyRate",
        "HourlyRate",
        "MonthlyRate",
    ],
    "Workplace experience and ratings": [
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "RelationshipSatisfaction",
        "JobInvolvement",
        "WorkLifeBalance",
        "PerformanceRating",
    ],
}
FRIENDLY = {
    "OverTime": "Overtime",
    "WorkLifeBalance": "Work–life balance",
    "NumCompaniesWorked": "Companies worked for",
    "PercentSalaryHike": "Salary hike (%)",
    "YearsWithCurrManager": "Years with current manager",
    "TrainingTimesLastYear": "Training sessions last year",
    "MaritalStatus": "Marital status",
    "BusinessTravel": "Business travel",
}
CHOICE_TEXT = {
    "Travel_Rarely": "Travel rarely",
    "Travel_Frequently": "Travel frequently",
    "Non-Travel": "No travel",
}


def label(name: str) -> str:
    return FRIENDLY.get(name, re.sub(r"(?<!^)([A-Z])", r" \1", name).capitalize())


class InputError(ValueError):
    """A safe, actionable error that can be shown without a traceback."""


@dataclass(frozen=True)
class ModelBundle:
    model: RandomForestClassifier
    prep: ColumnTransformer
    labels: LabelEncoder
    columns: list[str]
    categories: dict[str, list[str]]
    numeric: list[str]
    bounds: dict[str, tuple[int, int]]
    truth: np.ndarray
    predictions: np.ndarray


def file_version(name: str) -> tuple[int, int]:
    stat = (ROOT / name).stat()
    return stat.st_mtime_ns, stat.st_size


def trusted_bytes(name: str) -> bytes:
    raw = (ROOT / name).read_bytes()
    if name == DATA:
        raw = raw.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise InputError(
            f"{name} has changed. Restore the original from the project ZIP. "
            "Use Batch prediction for new employee data."
        )
    return raw


@st.cache_data(show_spinner=False)
def load_data(version: tuple[int, int]) -> pd.DataFrame:
    """Cache a copy of the reference data only. The version invalidates stale reads."""
    return pd.read_csv(io.BytesIO(trusted_bytes(DATA)))


@st.cache_resource(show_spinner=False)
def load_model(version: tuple[int, int]) -> RandomForestClassifier:
    if sklearn.__version__ != "1.4.2":
        raise InputError(
            "This forest requires scikit-learn 1.4.2. Install requirements.txt "
            "in a Python 3.12 environment and restart the app."
        )
    return pickle.loads(trusted_bytes(FOREST))


@st.cache_resource(show_spinner=False)
def build_bundle(data_version: tuple, forest_version: tuple, prep_version: tuple) -> ModelBundle:
    """Mirror notebook cells 3–8. Never fit on the holdout, form or uploaded data."""
    df = load_data(data_version).drop(columns=DROP)
    x, y = df.drop(columns=TARGET), df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    model = load_model(forest_version)
    # This file contains an UNFITTED transformer. Fit once on the same 1,176 rows.
    prep = pickle.loads(trusted_bytes(PREP))
    train = prep.fit_transform(x_train)
    test = prep.transform(x_test)
    labels = LabelEncoder().fit(y_train)
    truth = labels.transform(y_test)
    transformers = {name: (pipe, cols) for name, pipe, cols in prep.transformers_}
    categorical, cat_cols = transformers["ohe"]
    numeric = list(transformers["scaling"][1])
    categories = {
        col: list(values)
        for col, values in zip(cat_cols, categorical.named_steps["encoder"].categories_, strict=True)
    }
    fields = [col for group in SECTIONS.values() for col in group]
    if (
        sorted(fields) != sorted(x.columns)
        or list(labels.classes_) != ["No", "Yes"]
        or list(model.classes_) != [0, 1]
        or train.shape[1] != model.n_features_in_
        or test.shape != (294, 51)
        or len(prep.get_feature_names_out()) != 51
    ):
        raise InputError("The model and input schema differ. Restore the matching project files.")
    preds = model.predict(test)
    if confusion_matrix(truth, preds, labels=[0, 1]).tolist() != [[254, 1], [36, 3]]:
        raise InputError(
            "The model failed the notebook validation check. Restore the original "
            "files and install the pinned dependencies."
        )
    limits = {c: (int(x[c].min()), int(x[c].max())) for c in numeric}
    return ModelBundle(model, prep, labels, list(x.columns), categories, numeric, limits, truth, preds)


def get_bundle() -> ModelBundle:
    return build_bundle(file_version(DATA), file_version(FOREST), file_version(PREP))


def score(rows: pd.DataFrame, bundle: ModelBundle) -> tuple[np.ndarray, np.ndarray]:
    """One inference path for both pages. Return labels and unrounded percentages."""
    features = bundle.prep.transform(rows.loc[:, bundle.columns])
    if features.shape[1] != bundle.model.n_features_in_:
        raise InputError("Unexpected feature count. Check that all model files match.")
    probabilities = bundle.model.predict_proba(features)
    # RandomForestClassifier.predict uses the first largest class on ties.
    codes = bundle.model.classes_[np.argmax(probabilities, axis=1)]
    positive = np.flatnonzero(bundle.model.classes_ == bundle.labels.transform(["Yes"])[0])[0]
    return bundle.labels.inverse_transform(codes.astype(int)), 100 * probabilities[:, positive]


def read_batch(payload: bytes, bundle: ModelBundle) -> pd.DataFrame:
    """Validate structure before building a DataFrame so duplicate headers are visible."""
    if len(payload) > MAX_MB * 1024**2:
        raise InputError(f"Choose a CSV of at most {MAX_MB} MB.")
    if b"\x00" in payload:
        raise InputError("Export a plain comma-separated UTF-8 CSV and try again.")
    try:
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        headers = [col.strip() for col in next(reader, [])]
        if not headers or any(not name for name in headers):
            raise InputError("The CSV needs one header row with no empty column names.")
        if len(headers) > MAX_COLUMNS:
            raise InputError(f"Keep at most {MAX_COLUMNS} columns, including the 30 inputs.")
        canonical = {name.casefold(): name for name in bundle.columns}
        headers = [canonical.get(h.casefold(), h) for h in headers]
        keys = {h.casefold() for h in headers}
        if len(keys) != len(headers):
            raise InputError("Duplicate headers found. Use each column name only once.")
        if keys.intersection({PRED.casefold(), PROB.casefold()}):
            raise InputError(f"Remove earlier results ({PRED} and {PROB}) before scoring again.")
        missing = [name for name in bundle.columns if name not in headers]
        if missing:
            raise InputError(
                "Missing columns — "
                + ", ".join(missing)
                + ". Download the sample for the required headers."
            )
        rows = []
        for record in reader:
            if not record:
                continue
            if len(record) != len(headers):
                raise InputError(
                    f"CSV line {reader.line_num} has {len(record)} fields. "
                    f"Expected {len(headers)}. Check commas and quotation marks."
                )
            if len(rows) >= MAX_ROWS:
                raise InputError(f"Split the file into batches of up to {MAX_ROWS:,} records.")
            rows.append(record)
    except UnicodeDecodeError as exc:
        raise InputError("Save the CSV with UTF-8 encoding and upload it again.") from exc
    except csv.Error as exc:
        raise InputError("Could not parse the CSV. Check field lengths and quotation marks.") from exc
    if not rows:
        raise InputError("Add at least one employee row beneath the headers.")
    return pd.DataFrame(rows, columns=headers)


def row_list(mask: pd.Series) -> str:
    positions = np.flatnonzero(mask.to_numpy()) + 1
    return ", ".join(map(str, positions[:5])) + (" …" if len(positions) > 5 else "")


def prepare_batch(original: pd.DataFrame, bundle: ModelBundle) -> tuple[pd.DataFrame, list[str]]:
    """Keep the source for export, and normalize a separate frame for the pipeline."""
    inputs = original[bundle.columns].copy()
    notes, errors = [], []
    for name in inputs:
        col = inputs[name].astype(str).str.strip()
        col = col.mask(col.str.casefold().isin(["", "na", "n/a", "nan", "null", "none", "<na>"]))
        if name in bundle.categories:
            known = {s.casefold(): s for s in bundle.categories[name]}
            # Leave unseen strings intact for OneHotEncoder(handle_unknown='ignore').
            values = col.map(
                lambda v, lookup=known: lookup.get(v.casefold(), v) if isinstance(v, str) else v
            )
            unseen = values.notna() & ~values.isin(bundle.categories[name])
            if unseen.any():
                notes.append(
                    f"{name} has unknown categories in {int(unseen.sum())} record(s) "
                    f"({row_list(unseen)}). The encoder sets this field's indicators to zero."
                )
            inputs[name] = values.astype(object)
        else:
            values = pd.to_numeric(col, errors="coerce").astype(float)
            bad = col.notna() & (~np.isfinite(values) | (values % 1 != 0))
            if bad.any():
                errors.append(f"{name} needs whole numbers in record(s) {row_list(bad)}.")
            lo, hi = bundle.bounds[name]
            out = values.notna() & ~bad & ~values.between(lo, hi)
            if out.any():
                errors.append(f"{name} must be between {lo} and {hi} in record(s) {row_list(out)}.")
            inputs[name] = values
    if errors:
        raise InputError(
            "Correct these values and re-upload. Record 1 follows the header. "
            + " ".join(errors[:6])
            + (" Check other columns too." if len(errors) > 6 else "")
        )
    empty = inputs.isna().all(axis=1)
    if empty.any():
        raise InputError(f"No input values in record(s) {row_list(empty)}. Fill or remove these rows.")
    gaps = inputs.isna()
    if gaps.any().any():
        missing_fields = ", ".join(inputs.columns[gaps.any()])
        notes.insert(
            0,
            f"The training medians or most frequent categories supplied "
            f"{int(gaps.sum().sum())} missing values across {int(gaps.any(axis=1).sum())} "
            f"record(s) in {missing_fields}. The download keeps the original blanks.",
        )
    return inputs, notes


def batch_results(payload: bytes, bundle: ModelBundle) -> tuple[pd.DataFrame, list[str]]:
    original = read_batch(payload, bundle)
    inputs, notes = prepare_batch(original, bundle)
    original[PRED], original[PROB] = score(inputs, bundle)
    return original, notes


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Neutralize formula-like uploaded text, including headers, for spreadsheet export."""

    def safe(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    output = frame.copy()
    for key in output.select_dtypes(include=["object", "string"]):
        output[key] = output[key].map(safe)
    output.columns = [safe(name) for name in output.columns]
    return output.to_csv(index=False).encode("utf-8-sig")


def example_rows(df: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    """Synthetic examples built from typical values, without identifiers or labels."""
    base = default_profile(df, bundle)
    other = {
        **base,
        "Age": 26,
        "Department": "Sales",
        "JobRole": "Sales Representative",
        "JobLevel": 1,
        "MonthlyIncome": 2300,
        "OverTime": "Yes",
        "JobSatisfaction": 1,
        "BusinessTravel": "Travel_Frequently",
        "WorkLifeBalance": 1,
        "TotalWorkingYears": 2,
        "YearsAtCompany": 1,
        "YearsWithCurrManager": 1,
        "YearsSinceLastPromotion": 0,
        "YearsInCurrentRole": 1,
        "StockOptionLevel": 0,
        "MaritalStatus": "Single",
        "DistanceFromHome": 18,
    }
    return pd.DataFrame([base, other], columns=bundle.columns)


def default_profile(df: pd.DataFrame, bundle: ModelBundle) -> dict:
    values = {c: round(df[c].median()) for c in bundle.numeric}
    values.update({c: df[c].mode().iat[0] for c in bundle.categories})
    values["JobRole"] = df.loc[df.Department == values["Department"], "JobRole"].mode().iat[0]
    return values


# Presentation helpers. Inline HTML receives only static markup or escaped content.
STYLES = """
<style>
:root{--ink:#152b44;--muted:#60748a;--line:#dfe6ed;--teal:#08796f}
[data-testid="stAppViewContainer"]{background:#f5f7fa;color:var(--ink)}
[data-testid="stHeader"]{background:rgba(245,247,250,.94);height:3.1rem}
[data-testid="stMainBlockContainer"]{max-width:1550px;padding:3.45rem 3.1vw 3.4rem}
[data-testid="stSidebar"]{background:white;border-right:1px solid var(--line)}
[data-testid="stSidebarUserContent"]{padding:0 0 1.5rem}
[data-testid="stSidebarUserContent"]>div{padding:0!important}
[data-testid="stSidebar"] .st-key-active_nav [data-testid="stPageLink-NavLink"]{
    background:#e1f4ef;border-radius:10px}
[data-testid="stSidebar"] .st-key-active_nav [data-testid="stPageLink-NavLink"] :is(p,span){
    color:#056c64;font-weight:640}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]{min-height:44px}
[data-testid="stSidebar"] [data-testid="stPageLink"]>div{padding:0}
[data-testid="stMain"] [data-testid="stCaptionContainer"]{opacity:1!important;color:#596f84!important}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p{color:#596f84!important}
[data-testid="stMain"] [data-testid="stColumn"]>[data-testid="stVerticalBlock"]>[data-testid="stLayoutWrapper"]:has(>[class*="st-key-card_"]){
    height:100%}
[data-testid="stMain"] [class*="st-key-card_"]:not(.st-key-card_matrix){height:100%}
[data-testid="stSidebarHeader"]{height:2.9rem;padding:.45rem .8rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.54rem}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]{
    border-radius:9px;padding:.53rem .8rem;gap:.7rem;color:#415871}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p{font-weight:500;font-size:.94rem}
[data-testid="stSidebar"] [data-testid="stSelectbox"]{padding-bottom:.28rem}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#f8fafc}
[data-testid="stWidgetLabel"] p{color:#384f66;font-size:.87rem;font-weight:550}
[class*="st-key-card_"],[data-testid="stForm"],
[data-testid="stExpander"] details{background:white;border-radius:16px;border-color:var(--line)}
[data-testid="stForm"]{padding:1.4rem}
[class*="st-key-card_"]{box-shadow:0 2px 3px #10263904}
[data-testid="stMain"] [class*="st-key-card_"]{padding:1.18rem 1.28rem}
[data-testid="stMain"] [data-testid="stBaseButton-secondary"]{background:white}

[data-testid="stMain"] [data-testid="stPlotlyChart"]{overflow:hidden}
[data-testid="stSidebar"] hr{margin:.66rem 0 .54rem;border-color:var(--line)}
.brand{display:flex;align-items:center;gap:10px;font-size:1.38rem;font-weight:760;
       color:var(--ink);letter-spacing:-.75px;padding:0 .36rem .94rem}
.brand b{color:var(--teal);font-weight:750}
.kicker{font-size:.68rem;font-weight:720;color:#718498;letter-spacing:1.6px;
        text-transform:uppercase;padding:.15rem .45rem .28rem}
.model-note{border:1px solid #dce9e8;background:#f4faf9;border-radius:12px;
            padding:.8rem 1rem;color:#526b78;font-size:.81rem;line-height:1.65}
.model-note b{display:block;color:#176b65;font-size:.91rem;margin-bottom:3px}
.hero h1{font-size:clamp(1.65rem,2.6vw,2.2rem);font-weight:730;line-height:1.2;
         letter-spacing:-1.05px;margin:0;padding:0;color:var(--ink)}
.hero p,.panel-sub{font-size:.92rem;color:var(--muted);margin:.37rem 0 0;line-height:1.45}
.panel-title{font-size:1.08rem;font-weight:670;color:var(--ink);letter-spacing:-.28px;line-height:1.4}
.panel-sub{margin-top:.16rem;font-size:.85rem}
.metric-grid{display:grid;grid-template-columns:repeat(var(--cols),minmax(0,1fr));gap:14px}
.stat{border:1px solid var(--line);background:#fff;border-radius:15px;min-width:0;
      padding:1.04rem 1.13rem 1rem;box-shadow:0 2px 3px #10263904}
.stat .top{display:flex;align-items:center;gap:8px;color:#455e75;font-weight:560;
           font-size:clamp(.78rem,1vw,.91rem);line-height:1.26;min-height:38px}
.stat .glyph{display:flex;align-items:center;justify-content:center;flex:none;border-radius:9px;
             width:31px;height:31px}
.stat strong{display:block;color:var(--ink);font-size:clamp(1.5rem,2.23vw,2.07rem);
             line-height:1.16;letter-spacing:-.8px;margin:9px 0 4px;font-weight:720}
.stat small{display:block;color:var(--muted);font-size:.8rem;line-height:1.35}
.dept{border-collapse:collapse;width:100%;font-size:.84rem;color:#344d65}
.dept td,.dept th{padding:6px 1px;border:0!important;text-align:right}
.dept td:first-child,.dept th:first-child{text-align:left}
.dept th{font-size:.74rem;font-weight:600;color:var(--muted)}
.dept tbody tr{border-top:1px solid #eef1f5}
.swatch{display:inline-block;border-radius:50%;width:9px;height:9px;margin-right:8px}
.insight{background:#eff8f6;color:#225e59;border-radius:10px;padding:.72rem .91rem;
         font-size:.88rem;line-height:1.45}
.advisory{padding:.8rem 1rem;border:1px solid #efdcb7;border-radius:11px;background:#fff9ee;
          font-size:.88rem;line-height:1.55;color:#76511e}

@media(max-width:1180px){
.stat{padding:.86rem}.stat .top{gap:6px}.stat .glyph{width:25px;height:25px}
.metric-grid{gap:9px}}
@media(max-width:1040px){
.metric-grid{grid-template-columns:repeat(auto-fit,minmax(142px,1fr))}
[data-testid="stMain"] [class*="st-key-card_"]{padding:1rem}}
@media(max-width:680px){
[data-testid="stMainBlockContainer"]{padding:3.7rem .92rem 2rem}
.metric-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
.metric-grid>.stat:last-child:nth-child(odd){grid-column:1/-1}
.dept{font-size:.77rem}.stat .top{font-size:.78rem}.stat small{font-size:.75rem}}
</style>
"""
GLYPHS = {
    "people": '<circle cx="9" cy="7" r="3"/><path d="M2 20v-2a6 5 0 0 1 6-5h2a6 5 0 0 1 6 5v2M16 4a3 3 0 0 1 0 6m2 4q4 1 4 6"/>',
    "exit": '<path d="M10 3H4v18h6m-1-9h12m-5-5 5 5-5 5"/>',
    "active": '<circle cx="9" cy="7" r="3.4"/><path d="M2 20v-1a7 6 0 0 1 12-4m1-5 2 2 5-5"/>',
    "income": '<rect x="2" y="5" width="20" height="14" rx="3"/><circle cx="12" cy="12" r="3.1"/><path d="M5 12h.4m13.2 0h.4"/>',
    "age": '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 10h18M8 15h3"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "chart": '<path d="M3 3v18h18M8 16v-5m5 5V5m5 11V9"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
}


def svg_image(svg: str, size: int) -> str:
    """Use embedded local vector icons. No external font or icon server is required."""
    source = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    data = base64.b64encode(source.encode()).decode()
    return f'<img alt="" width="{size}" height="{size}" src="data:image/svg+xml;base64,{data}">'


def metrics(values: list[tuple]) -> None:
    tiles = []
    for name, value, detail, icon, color in values:
        glyph = svg_image(
            f'<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.85" '
            f'stroke-linecap="round" stroke-linejoin="round">{GLYPHS[icon]}</svg>',
            18,
        )
        tiles.append(f"""
        <div class="stat"><div class="top">
        <span class="glyph" style="background:{color}16;color:{color}">
        {glyph}
        </span>{escape(name)}</div><strong>{escape(str(value))}</strong>
        <small>{escape(detail)}</small></div>""")
    st.html(f'<div class="metric-grid" style="--cols:{len(values)}">{"".join(tiles)}</div>')


def heading(title: str, subtitle: str) -> None:
    st.html(f'<div class="hero"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>')


def panel(title: str, subtitle: str = "") -> None:
    sub = f'<div class="panel-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.html(f'<div><div class="panel-title">{escape(title)}</div>{sub}</div>')


def insight(text: str) -> None:
    st.html(f'<div class="insight">{escape(text)}</div>')


def caution(bundle: ModelBundle) -> None:
    _, _, missed, caught = confusion_matrix(bundle.truth, bundle.predictions, labels=[0, 1]).ravel()
    st.html(
        f'<div class="advisory"><b>Low recall.</b> The model detected {caught} of '
        f"{missed + caught} departures in the test set. A low score can miss someone who "
        "needs support. Use scores for voluntary check-ins only. Avoid employment decisions "
        "based on these scores.</div>"
    )


def plot(fig: go.Figure, height: int, key: str, **layout) -> None:
    base = {
        "template": "none",
        "height": height,
        "margin": {"l": 5, "r": 10, "t": 8, "b": 5},
        "font": {"family": "Arial, sans-serif", "size": 12, "color": MUTED},
        "hoverlabel": {"bgcolor": INK, "font_color": "white", "font_size": 13},
        "plot_bgcolor": "rgba(0,0,0,0)",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "showlegend": False,
        "separators": ".,",
        "dragmode": False,
    }
    fig.update_layout(**{**base, **layout})
    st.plotly_chart(
        fig,
        theme=None,
        width="stretch",
        key=key,
        config={"displaylogo": False, "scrollZoom": False, "displayModeBar": False, "responsive": True},
    )


def segmented(options: list[str], key: str) -> str:
    return st.segmented_control(
        "Display", options, default=options[0], required=True, key=key, label_visibility="collapsed"
    )


def reset_filters() -> None:
    for col in ["Department", "Gender", "OverTime"]:
        st.session_state.pop(f"filter_{col}", None)


def sidebar(pages, df: pd.DataFrame, bundle: ModelBundle, current) -> pd.DataFrame:
    selected = df
    with st.sidebar:
        logo = svg_image(
            """<svg width="37" height="37" viewBox="0 0 40 40" fill="none">
        <rect width="40" height="40" rx="12" fill="#08796f"/>
        <path d="M10 28V19M20 28V13M30 28V22" stroke="#ffffff" stroke-width="4.5"
        stroke-linecap="round"/><circle cx="30" cy="14" r="3" fill="#95edcf"/>
        </svg>""",
            37,
        )
        st.html(f'<div class="brand">{logo}<span>People<b>Lens</b></span></div>')
        st.html('<div class="kicker">Workspace</div>')
        for page in pages:
            if current.url_path == page.url_path:
                with st.container(key="active_nav"):
                    st.page_link(page, width="stretch")
            else:
                st.page_link(page, width="stretch")
        st.divider()
        if current.url_path == pages[0].url_path:
            st.html('<div class="kicker">Dashboard filters</div>')
            for col, all_label in [
                ("Department", "All departments"),
                ("Gender", "All genders"),
                ("OverTime", "All schedules"),
            ]:
                choice = st.selectbox(
                    label(col), [all_label, *sorted(df[col].unique())], key=f"filter_{col}"
                )
                if choice != all_label:
                    selected = selected[selected[col] == choice]
            st.button(
                "Reset filters", icon=":material/restart_alt:", width="stretch", on_click=reset_filters
            )
            st.divider()
        st.html(
            f'<div class="model-note"><b>Random forest</b>'
            f"{len(bundle.model.estimators_)} trees · Max depth {bundle.model.max_depth}<br>"
            f"{len(bundle.columns)} inputs · {bundle.model.n_features_in_} model features</div>"
        )
    return selected


def group_summary(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    summary = frame.groupby(key, observed=True)["Left"].agg(Employees="size", Departures="sum")
    summary["Rate"] = 100 * summary.Departures / summary.Employees
    return summary


def department_chart(frame: pd.DataFrame) -> None:
    summary = group_summary(frame, "Department").sort_values("Departures", ascending=False)
    total = int(summary.Departures.sum())
    panel("Departures by department", "Share of all departures in the selection")
    if total:
        fig = go.Figure(
            go.Pie(
                labels=summary.index,
                values=summary.Departures,
                hole=0.74,
                sort=False,
                marker={
                    "colors": [DEPT_COLORS[s] for s in summary.index],
                    "line": {"color": "white", "width": 3},
                },
                textinfo="none",
                customdata=summary[["Employees", "Rate"]].to_numpy(),
                hovertemplate="<b>%{label}</b><br>%{value} left out of %{customdata[0]}"
                "<br>%{percent} of departures<br>%{customdata[1]:.1f}% attrition<extra></extra>",
            )
        )
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xanchor="center",
            yanchor="middle",
            showarrow=False,
            text=f"<span style='font-size:28px;color:{INK}'><b>{total:,}</b></span><br>Departures",
            font_size=12,
        )
        plot(fig, 190, "departments", margin={"l": 1, "r": 1, "t": 2, "b": 2})
    else:
        st.info("There are no recorded departures in this selection.")
    rows = "".join(
        f'<tr><td><span class="swatch" style="background:{DEPT_COLORS[k]}"></span>'
        f"{escape(k)}</td><td>{int(v.Departures):,}</td><td>{v.Rate:.1f}%</td></tr>"
        for k, v in summary.iterrows()
    )
    st.html(
        '<table class="dept"><thead><tr><th>Department</th><th>Left</th>'
        f"<th>Rate</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def horizontal(values, names, text_values, hover_texts, colors):
    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=list(names),
            orientation="h",
            text=text_values,
            textposition="outside",
            cliponaxis=False,
            marker={"color": colors, "cornerradius": 5},
            textfont={"size": 12, "color": INK},
            hovertext=hover_texts,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    fig.update_xaxes(visible=False, range=[0, max(max(values) * 1.22, 1)])
    fig.update_yaxes(
        autorange="reversed",
        automargin=True,
        tickfont_color=INK,
        ticks="outside",
        ticklen=10,
        tickcolor="rgba(0,0,0,0)",
        type="category",
    )
    fig.update_layout(bargap=0.39)
    return fig


def role_chart(frame: pd.DataFrame) -> None:
    a, b = st.columns([1.7, 1], vertical_alignment="center")
    with a:
        panel("Attrition by job role")
    with b:
        mode = segmented(["Rate", "Count"], "role_mode")
    use_rate = mode == "Rate"
    summary = group_summary(frame, "JobRole").sort_values(
        "Rate" if use_rate else "Departures", ascending=False
    )
    numbers = summary.Rate if use_rate else summary.Departures
    labels = [f"{v:.1f}%" if use_rate else f"{v:,.0f}" for v in numbers]
    hover = [
        f"<b>{escape(k)}</b><br>{int(v.Departures)} of {int(v.Employees)} left"
        f"<br>Attrition rate {v.Rate:.1f}%"
        for k, v in summary.iterrows()
    ]
    names = [
        n.replace("Healthcare Representative", "Healthcare rep.").replace(
            "Sales Representative", "Sales rep."
        )
        for n in summary.index
    ]
    fig = horizontal(numbers, names, labels, hover, [TEAL] + [MINT] * (len(summary) - 1))
    if len(summary) < 5:
        fig.update_traces(width=0.35)
    plot(fig, 355 if len(summary) >= 5 else 253, "roles", margin={"l": 0, "r": 22, "t": 7, "b": 0})


def group_bar(frame: pd.DataFrame, key: str, names: dict, color: str) -> None:
    summary = group_summary(frame, key)
    fig = go.Figure(
        go.Bar(
            x=[names[k] for k in summary.index],
            y=summary.Rate,
            marker_color=color,
            marker_cornerradius=6,
            text=[f"{v:.1f}%" for v in summary.Rate],
            textposition="outside",
            textfont_color=INK,
            cliponaxis=False,
            customdata=summary[["Departures", "Employees"]].to_numpy(),
            hovertemplate="<b>%{x}</b><br>%{customdata[0]} of %{customdata[1]} left"
            "<br>%{y:.1f}% attrition<extra></extra>",
        )
    )
    fig.update_yaxes(
        ticksuffix="%",
        range=[0, max(5, summary.Rate.max() * 1.26)],
        gridcolor=GRID,
        zeroline=False,
        nticks=5,
        automargin=True,
    )
    fig.update_xaxes(type="category", automargin=True, tickfont_color=INK)
    plot(fig, 224, key, bargap=0.46 if key == "OverTime" else 0.34)
    if len(summary) == 2 and key == "OverTime":
        delta = summary.loc["Yes", "Rate"] - summary.loc["No", "Rate"]
        if abs(delta) < 0.05:
            insight("Attrition rates were similar with and without overtime.")
        else:
            insight(
                f"Attrition was {abs(delta):.1f} percentage points "
                f"{'higher' if delta > 0 else 'lower'} among employees working overtime."
            )
    elif len(summary) > 1:
        top = summary.Rate.idxmax()
        insight(
            f"Rating {top} had the highest rate. {summary.loc[top, 'Departures']:,} of "
            f"{summary.loc[top, 'Employees']:,} employees left."
        )
    else:
        insight("Only one group is present. Broaden the filters to compare rates.")


def distributions(frame: pd.DataFrame) -> None:
    left, right = st.columns(2)
    legend = {"orientation": "h", "y": 1.04, "x": 0, "yanchor": "bottom"}
    with left, st.container(border=True, key="card_age"):
        panel("Age distribution", "Number of employees in each age group")
        groups = pd.cut(
            frame.Age, bins=[17, 24, 34, 44, 54, 60], labels=["18–24", "25–34", "35–44", "45–54", "55–60"]
        )
        fig = go.Figure()
        for state, name, color in [(0, "Active", MINT), (1, "Left", CORAL)]:
            counts = groups[frame.Left == state].value_counts(sort=False)
            fig.add_bar(
                x=list(counts.index),
                y=counts.to_list(),
                name=name,
                marker_color=color,
                hovertemplate="%{x} years<br>%{y:,} " + name.lower() + "<extra></extra>",
            )
        fig.update_xaxes(type="category", automargin=True, tickfont_color=INK)
        fig.update_yaxes(automargin=True, gridcolor=GRID, zeroline=False, rangemode="tozero")
        plot(
            fig, 278, "age", barmode="stack", showlegend=True, legend=legend, bargap=0.3, barcornerradius=5
        )
    with right, st.container(border=True, key="card_income"):
        panel("Monthly income by attrition", "Income in the original dataset units")
        fig = go.Figure()
        for state, name, color in [(0, "Active", TEAL), (1, "Left", CORAL)]:
            amounts = frame.loc[frame.Left == state, "MonthlyIncome"]
            if not amounts.empty:
                # Send only summary statistics to the chart.
                q1, median, q3 = amounts.quantile([0.25, 0.5, 0.75])
                fig.add_trace(
                    go.Box(
                        name=name,
                        x=[name],
                        q1=[q1],
                        median=[median],
                        q3=[q3],
                        lowerfence=[amounts.min()],
                        upperfence=[amounts.max()],
                        marker_color=color,
                        boxpoints=False,
                        width=0.45,
                    )
                )
        fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=",.0f", automargin=True)
        fig.update_xaxes(type="category", automargin=True, tickfont_color=INK)
        plot(fig, 247, "salary")
        st.caption("Boxes show the middle 50%. Whiskers span the full range.")


def heatmap(frame: pd.DataFrame, bundle: ModelBundle) -> None:
    with st.container(border=True, key="card_correlations"):
        a, b = st.columns([2.5, 1], vertical_alignment="center")
        with a:
            panel("Feature correlations", "Pearson correlation with departure coded as 1 and active as 0")
        with b:
            mode = segmented(["Selected", "All inputs"], "corr_mode")
        defaults = [
            "Left",
            "Age",
            "MonthlyIncome",
            "JobLevel",
            "TotalWorkingYears",
            "YearsAtCompany",
            "JobSatisfaction",
            "WorkLifeBalance",
            "DistanceFromHome",
        ]
        options = ["Left", *bundle.numeric]
        if mode == "Selected":
            selected = st.multiselect(
                "Numeric features",
                options,
                defaults,
                format_func=label,
                key="corr_features",
                label_visibility="collapsed",
            )
        else:
            selected = options
        if len(selected) < 2 or len(frame) < 2:
            st.info("Select at least two numeric fields and two employees.")
            return
        corr = frame[selected].corr()
        axis = [label(name) for name in selected]
        show_numbers = len(axis) <= 10
        fig = go.Figure(
            go.Heatmap(
                z=corr.to_numpy(),
                x=axis,
                y=axis,
                zmin=-1,
                zmax=1,
                xgap=1,
                ygap=1,
                colorscale=[[0, "#C55043"], [0.5, "#F2F5F7"], [1, TEAL]],
                texttemplate="%{z:.2f}" if show_numbers else None,
                textfont_size=11,
                hoverongaps=False,
                hovertemplate="%{x} × %{y}<br>r = %{z:.3f}<extra></extra>",
                colorbar={
                    "thickness": 12,
                    "len": 0.88,
                    "outlinewidth": 0,
                    "tickvals": [-1, -0.5, 0, 0.5, 1],
                },
            )
        )
        fig.update_yaxes(autorange="reversed", automargin=True)
        fig.update_xaxes(tickangle=-42, automargin=True)
        plot(fig, max(385, 200 + 31 * len(axis)), "correlations")
        st.caption("Blank cells indicate no variation. Correlations describe associations only.")


def overview(df: pd.DataFrame, selected: pd.DataFrame, bundle: ModelBundle) -> None:
    frame = selected.assign(Left=selected[TARGET].eq("Yes").astype(int))
    n = len(frame)
    if n == 0:
        heading("Executive overview", "Explore employee attrition and retention.")
        st.info("No records match these filters. Reset the sidebar filters to show all employees.")
        return
    left_count = int(frame.Left.sum())
    active = n - left_count
    a, b = st.columns([3, 1], vertical_alignment="center")
    with a:
        heading(
            "Executive overview",
            f"Showing {n:,} of {len(df):,} employee records"
            if n != len(df)
            else "Employee attrition and retention across all departments",
        )
    with b:
        summary = group_summary(frame, "Department").reset_index()
        summary["Rate"] = summary.Rate.round(4)
        summary.rename(columns={"Rate": "Attrition rate (%)"}, inplace=True)
        st.download_button(
            "Export summary",
            csv_bytes(summary),
            "department_summary.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
            help="Download department counts and attrition rates for this selection.",
        )
    metrics(
        [
            ("Total employees", f"{n:,}", f"{n / len(df):.1%} of records", "people", INDIGO),
            ("Attrition rate", f"{left_count / n:.1%}", f"{left_count:,} departures", "exit", CORAL),
            ("Active employees", f"{active:,}", f"{active / n:.1%} retained", "active", TEAL),
            (
                "Avg. monthly income",
                f"{frame.MonthlyIncome.mean():,.0f}",
                f"Median {frame.MonthlyIncome.median():,.0f}",
                "income",
                "#9B6B12",
            ),
            (
                "Average age",
                f"{frame.Age.mean():.1f}",
                f"Range {frame.Age.min()}–{frame.Age.max()} years",
                "age",
                "#8254C7",
            ),
        ]
    )
    first, second = st.columns([0.89, 1.21])
    with first, st.container(border=True, key="card_department"):
        department_chart(frame)
    with second, st.container(border=True, key="card_role"):
        role_chart(frame)
    first, second = st.columns(2)
    with first, st.container(border=True, key="card_overtime"):
        panel("Overtime and attrition", "Departure rate by overtime status")
        group_bar(frame, "OverTime", {"Yes": "Overtime", "No": "No overtime"}, TEAL)
    with second, st.container(border=True, key="card_balance"):
        panel("Work–life balance", "Departure rate by balance rating, from 1 to 4")
        group_bar(frame, "WorkLifeBalance", {i: f"Rating {i}" for i in range(1, 5)}, INDIGO)
    distributions(frame)
    heatmap(frame, bundle)
    st.caption(
        "Source · HR.csv. Rates use each group's headcount. The data does not specify a "
        "time window or currency. Filters apply only to this page."
    )


# Single prediction -----------------------------------------------------------
def recommendations(v: dict) -> list[str]:
    """Supportive questions linked to stated work conditions, never demographic fields."""
    tips = []
    if v["OverTime"] == "Yes" or v["WorkLifeBalance"] <= 2:
        tips.append(
            "Review workload and shift coverage together. Ask which tasks could move "
            "or be shared to protect time off."
        )
    if v["JobSatisfaction"] <= 2 or v["JobInvolvement"] <= 2:
        tips.append(
            "Ask which parts of the role feel least rewarding and agree on one change "
            "to responsibilities or support."
        )
    if v["EnvironmentSatisfaction"] <= 2 or v["RelationshipSatisfaction"] <= 2:
        tips.append("Offer a confidential check-in about team dynamics and workplace barriers.")
    if v["YearsSinceLastPromotion"] >= 3 or v["TrainingTimesLastYear"] < 2:
        tips.append(
            "Discuss career goals, promotion criteria and a training opportunity the employee would value."
        )
    if v["DistanceFromHome"] >= 15 or v["BusinessTravel"] == "Travel_Frequently":
        tips.append(
            "Ask whether travel or commuting is burdensome. Explore flexible scheduling "
            "or fewer trips where the role permits."
        )
    if v["YearsAtCompany"] <= 1:
        tips.append("Schedule an onboarding check-in and offer a peer mentor.")
    if not tips:
        tips.append(
            "Use the next one-to-one to ask what is working well and what would make "
            "the employee more likely to stay."
        )
    return tips[:3]


def gauge(percent: float, high: bool) -> None:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percent,
            number={"suffix": "%", "font": {"size": 35, "color": INK}, "valueformat": ".2f"},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": [0, 25, 50, 75, 100],
                    "tickwidth": 1,
                    "tickcolor": MUTED,
                    "ticksuffix": "%",
                },
                "bar": {"color": CORAL if high else TEAL, "thickness": 0.7},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#D7F2EC"},
                    {"range": [50, 100], "color": "#FBE1D9"},
                ],
                "threshold": {"line": {"color": INK, "width": 3}, "thickness": 1, "value": 50},
            },
        )
    )
    plot(fig, 224, "probability", margin={"t": 32, "b": 18, "l": 36, "r": 36})


def employee_form(df: pd.DataFrame, bundle: ModelBundle) -> None:
    heading(
        "Individual predictor", "Enter one employee profile to estimate the model's attrition probability."
    )
    caution(bundle)
    defaults = default_profile(df, bundle)
    values = {}
    with st.form("employee", enter_to_submit=False):
        st.caption(
            "Starting values are typical of the reference data. Check every section before scoring."
        )
        for section_no, (title, fields) in enumerate(SECTIONS.items(), 1):
            with st.expander(title, expanded=section_no <= 2):
                for first in range(0, len(fields), 3):
                    for col, field in zip(st.columns(3), fields[first : first + 3], strict=True):
                        with col:
                            if field in bundle.categories:
                                choices = bundle.categories[field]
                                values[field] = st.selectbox(
                                    label(field),
                                    choices,
                                    index=choices.index(defaults[field]),
                                    format_func=lambda s: CHOICE_TEXT.get(s, s),
                                    key=f"emp_{field}",
                                )
                            else:
                                lo, hi = bundle.bounds[field]
                                values[field] = st.number_input(
                                    label(field),
                                    min_value=lo,
                                    max_value=hi,
                                    value=defaults[field],
                                    step=1,
                                    key=f"emp_{field}",
                                    help=f"{field} · Whole numbers from {lo:,} to {hi:,} in HR.csv.",
                                )
        submit = st.form_submit_button(
            "Predict attrition", icon=":material/analytics:", type="primary", width="stretch"
        )
    if not submit:
        return
    if (
        values["YearsAtCompany"] > values["TotalWorkingYears"]
        or max(
            values[f] for f in ["YearsInCurrentRole", "YearsWithCurrManager", "YearsSinceLastPromotion"]
        )
        > values["YearsAtCompany"]
    ):
        st.warning(
            "Check the timeline. Time in the role, with the manager or since promotion "
            "cannot exceed company tenure. Tenure cannot exceed total working years."
        )
        return
    if values["JobRole"] not in df.loc[df.Department == values["Department"], "JobRole"].values:
        st.warning("This role and department combination was absent from HR.csv. Check the selection.")
    predictions, percentages = score(pd.DataFrame([values]), bundle)
    high = predictions[0] == "Yes"
    pct = float(percentages[0])
    with st.container(border=True, key="card_score"):
        a, b = st.columns([1, 1.35], vertical_alignment="center")
        with a:
            panel("Attrition probability", "Model estimate for the last submitted profile")
            gauge(pct, high)
            st.caption(f"Positive class probability · {pct:.6f}%")
        with b:
            if high:
                st.error("**High Risk of Attrition** · Predicted Yes")
            else:
                st.success("**Low Risk of Attrition** · Predicted No")
            panel("Suggested check-in")
            for tip in recommendations(values):
                st.markdown(f"- {tip}")
            st.caption(
                "These prompts reflect the entered working conditions. The model assigns "
                "High Risk above 50%. Its probabilities have not been calibrated separately."
            )


# Batch upload ---------------------------------------------------------------
def batch_page(df: pd.DataFrame, bundle: ModelBundle) -> None:
    heading("Batch prediction", "Score multiple employees from a CSV and export the full results.")
    caution(bundle)
    with st.container(border=True, key="card_upload"):
        a, b = st.columns([2.7, 1], vertical_alignment="center")
        with a:
            panel(
                "Upload employee records",
                "Use a UTF-8 CSV with all 30 inputs in any order. "
                "Leave out names and other unnecessary identifiers.",
            )
        with b:
            st.download_button(
                "Sample CSV",
                csv_bytes(example_rows(df, bundle)),
                "sample_batch.csv",
                "text/csv",
                icon=":material/download:",
                on_click="ignore",
            )
        upload = st.file_uploader(
            "Employee CSV",
            type=["csv"],
            max_upload_size=MAX_MB,
            label_visibility="collapsed",
            key="employee_csv",
        )
        st.caption(
            f"Up to {MAX_ROWS:,} records · {MAX_COLUMNS} columns · {MAX_MB} MB. "
            "Extra columns are retained in the export and excluded from prediction."
        )
        with st.expander("Required columns and accepted values"):
            st.caption(
                "Missing cells use training medians or most frequent categories. "
                "Unknown categories produce all-zero indicators for that field. "
                "Check the warnings before using results."
            )
            schema = [
                {
                    "Input": col,
                    "Accepted values": ", ".join(bundle.categories[col])
                    if col in bundle.categories
                    else " to ".join(map(str, bundle.bounds[col])),
                }
                for col in bundle.columns
            ]
            st.dataframe(pd.DataFrame(schema), hide_index=True, width="stretch")
    if upload is None:
        return
    # No cache or filesystem writes for personal uploads. Recompute in this session only.
    try:
        with st.spinner("Validating records and computing scores…"):
            results, notes = batch_results(upload.getvalue(), bundle)
    except InputError as exc:
        st.error(str(exc))
        return
    except (ValueError, TypeError, OverflowError, MemoryError):
        st.error(
            "This file could not be scored. Check its values against the sample and try a smaller batch."
        )
        return
    for note in notes:
        st.warning(note)
    high = results[PRED] == "Yes"
    count = int(high.sum())
    n = len(results)
    metrics(
        [
            ("Records scored", f"{n:,}", "All uploaded rows", "people", INDIGO),
            ("High risk", f"{count:,}", f"{count / n:.1%} predicted Yes", "exit", CORAL),
            ("Low risk", f"{n - count:,}", f"{1 - count / n:.1%} predicted No", "active", TEAL),
        ]
    )
    with st.container(border=True, key="card_results"):
        a, b = st.columns([1.5, 1], vertical_alignment="center")
        with a:
            view = segmented(["High risk", "All records"], "result_view")
        with b:
            st.download_button(
                "Download Results as CSV",
                csv_bytes(results),
                "attrition_results.csv",
                "text/csv",
                type="primary",
                icon=":material/download:",
                width="stretch",
                on_click="ignore",
            )
        shown = results.loc[high].copy() if view == "High risk" else results.copy()
        if shown.empty:
            st.info("No profiles scored above 50%. Select All records to see every result.")
        else:
            shown = shown.sort_values(PROB, ascending=False, kind="stable")
            shown.index = shown.index + 1
            shown.index.name = "Record"
            cols = [PRED, PROB] + [c for c in shown.columns if c not in (PRED, PROB)]
            st.dataframe(
                shown[cols],
                width="stretch",
                height=min(470, 38 * len(shown) + 45),
                column_config={
                    PRED: st.column_config.TextColumn("Predicted attrition", width="medium"),
                    PROB: st.column_config.ProgressColumn(
                        "Probability", min_value=0, max_value=100, format="%.2f%%", width="medium"
                    ),
                },
            )
        st.caption(
            "The download contains all rows in their original order and unrounded "
            "percentages. The model predicts Yes above 50%."
        )


# Model diagnostics ----------------------------------------------------------
def importance_table(bundle: ModelBundle, grouped: bool) -> pd.DataFrame:
    """Use the fitted transformer's output names and actual tree importances."""
    names = bundle.prep.get_feature_names_out()
    records = []
    for name, value in zip(names, bundle.model.feature_importances_, strict=True):
        _, _, feature = name.partition("__")
        source, _, category = feature.partition("_")
        title = label(source)
        if category and not grouped:
            title += " · " + CHOICE_TEXT.get(category, category)
        records.append((title, 100 * float(value)))
    table = pd.DataFrame(records, columns=["Feature", "Importance"])
    return (
        table.groupby("Feature", as_index=False)
        .Importance.sum()
        .sort_values("Importance", ascending=False, ignore_index=True)
    )


def model_page(bundle: ModelBundle) -> None:
    heading("Model insights", "Random forest performance on the original 294 held-out employees")
    truth, preds = bundle.truth, bundle.predictions
    cm = confusion_matrix(truth, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    scores = {"pos_label": 1, "zero_division": 0}
    metrics(
        [
            (
                "Accuracy",
                f"{accuracy_score(truth, preds):.2%}",
                f"{tn + tp} of {len(truth)} correct",
                "check",
                TEAL,
            ),
            (
                "Precision",
                f"{precision_score(truth, preds, **scores):.2%}",
                f"{tp} of {tp + fp} flags correct",
                "target",
                INDIGO,
            ),
            (
                "Recall",
                f"{recall_score(truth, preds, **scores):.2%}",
                f"{tp} of {tp + fn} departures found",
                "exit",
                CORAL,
            ),
            (
                "F1 score",
                f"{f1_score(truth, preds, **scores):.2%}",
                "For the departure class",
                "chart",
                "#8254C7",
            ),
        ]
    )
    caution(bundle)
    left, right = st.columns([0.91, 1.3])
    with left, st.container(border=True, key="card_matrix"):
        panel("Confusion matrix", "Actual outcomes by row and predictions by column")
        # Shade by row so minority class performance remains visible.
        shares = cm / cm.sum(axis=1, keepdims=True)
        fig = go.Figure(
            go.Heatmap(
                z=shares,
                x=["Predicted stay", "Predicted leave"],
                y=["Stayed", "Left"],
                colorscale=[[0, "#F0F6F7"], [1, TEAL]],
                zmin=0,
                zmax=1,
                showscale=False,
                customdata=cm,
                xgap=5,
                ygap=5,
                hovertemplate="%{y} · %{x}<br>%{customdata} records (%{z:.1%} of row)<extra></extra>",
            )
        )
        for i, name in enumerate(["Stayed", "Left"]):
            for j, pred in enumerate(["Predicted stay", "Predicted leave"]):
                fig.add_annotation(
                    x=pred,
                    y=name,
                    showarrow=False,
                    align="center",
                    text=f"<b>{cm[i, j]}</b><br><span style='font-size:12px'>{shares[i, j]:.1%}</span>",
                    font_size=21,
                    font_color="white" if shares[i, j] > 0.55 else INK,
                )
        fig.update_yaxes(autorange="reversed", automargin=True)
        fig.update_xaxes(automargin=True)
        plot(fig, 299, "matrix")
        st.caption("Each cell shows a count and its share of the actual outcome.")
        baseline = (tn + fp) / len(truth)
        insight(
            f"Always predicting that employees stay gives {baseline:.2%} accuracy. "
            f"The forest correctly classified {tp - fp} more employees on this test set."
        )
    with right, st.container(border=True, key="card_importance"):
        panel("Feature importance", "Share of the forest's total reduction in node impurity")
        mode = segmented(["Original inputs", "Encoded features"], "importance_mode")
        table = importance_table(bundle, mode == "Original inputs")
        show_all = st.checkbox(f"Show all {len(table)} features", key="all_importances")
        visible = table if show_all else table.head(10)
        names = visible.Feature.to_list()
        short = [s if len(s) <= 27 else s[:25] + "…" for s in names]
        # Give truncated names unique y-coordinates for related indicator variables.
        fig = horizontal(
            visible.Importance,
            [str(i) for i in range(len(visible))],
            [f"{v:.1f}%" for v in visible.Importance],
            [f"{escape(name)}<br>{v:.3f}%" for name, v in zip(names, visible.Importance, strict=True)],
            TEAL,
        )
        fig.update_yaxes(tickmode="array", tickvals=[str(i) for i in range(len(visible))], ticktext=short)
        plot(fig, 35 * len(visible) + 15, "importance", margin={"l": 2, "r": 26, "t": 2, "b": 0})
        st.caption(
            "Original inputs sum one-hot categories. Importance describes model use, "
            "without showing direction, causality or an individual's reasons for leaving."
        )
    with st.expander("Training and evaluation details"):
        st.write(
            "The split used 1,176 training and 294 test records, with random state 42 "
            "and no stratification. Sidebar filters never change the test set."
        )
        st.write(
            "Seven categorical inputs use most-frequent imputation and 28 one-hot indicators. "
            "The other 23 inputs use median imputation and standard scaling. "
            "No is class 0 and Yes is class 1. The model uses 100 Gini trees of maximum depth 5."
        )
        st.write(
            "Age, gender and marital status are included to reproduce the supplied model. "
            "Review bias, subgroup performance and calibration before operational use."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Position (zero-based)": range(bundle.model.n_features_in_),
                    "Transformed column": bundle.prep.get_feature_names_out(),
                }
            ),
            width="stretch",
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="PeopleLens | HR Employee Attrition Analytics",
        page_icon=":material/monitoring:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(STYLES)
    try:
        df = load_data(file_version(DATA))
        bundle = get_bundle()
    except FileNotFoundError as exc:
        st.error(
            f"Missing {Path(exc.filename).name}. Put HR.csv, preprocessor_tree.pkl and "
            "random_forest_model.pkl alongside app.py, then reload."
        )
        return
    except InputError as exc:
        st.error(str(exc))
        return
    except (
        OSError,
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
        ImportError,
        pickle.UnpicklingError,
        EOFError,
    ):
        st.error(
            "Could not initialize the dashboard. Check the three project assets and install "
            "requirements.txt with Python 3.12 before restarting."
        )
        return

    # Real page routes with a shared sidebar, all in a single deployable Python file.
    pages = [
        st.Page(
            lambda: overview(df, selected, bundle),
            title="Executive overview",
            icon=":material/grid_view:",
            default=True,
            url_path="overview",
        ),
        st.Page(
            lambda: employee_form(df, bundle),
            title="Individual predictor",
            icon=":material/person_search:",
            url_path="predict",
        ),
        st.Page(
            lambda: batch_page(df, bundle),
            title="Batch prediction",
            icon=":material/upload_file:",
            url_path="batch",
        ),
        st.Page(
            lambda: model_page(bundle),
            title="Model insights",
            icon=":material/query_stats:",
            url_path="model",
        ),
    ]
    current = st.navigation(pages, position="hidden")
    selected = sidebar(pages, df, bundle, current)
    try:
        current.run()
    except InputError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()

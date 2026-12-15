from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import SimpleExpSmoothing

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="CNPH Pharmacy Monthly Consumption & Demand Predictor",
    layout="wide",
)

# Strict Palette + Requested Model Bar Colors (#FAC55B, #FFF8B6, #20655F) + Blue Sidebar Sliders + Bold Lines
st.markdown(
    """
    <style>
        :root {
            --primary-color: #0d6efd;
        }
        .stApp {
            background-color: #ffffff;
            color: #111111;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 2px solid #0f5132;
            color: #111111;
        }
        /* Force all sidebar sliders (track, active bar, thumb, and labels) to blue */
        [data-testid="stSidebar"] [data-testid="stSlider"],
        [data-testid="stSidebar"] .stSlider {
            --primary-color: #0d6efd !important;
        }
        [data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div,
        [data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div,
        [data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"],
        [data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
            background-color: #0d6efd !important;
            border-color: #0d6efd !important;
        }
        [data-testid="stSidebar"] [data-testid="stSlider"] label,
        [data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid="stMarkdownContainer"] p {
            color: #111111 !important;
        }
        [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: #0d6efd !important;
            font-weight: 700 !important;
        }
        input[type="range"] {
            accent-color: #0d6efd !important;
        }

        /* Show Plotly modebar icons + background pill ONLY when hovering over the chart */
        .js-plotly-plot .plotly .modebar {
            top: 4px !important;
            right: 8px !important;
            opacity: 0 !important;
            pointer-events: none !important;
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
            transition: opacity 0.15s ease-in-out;
            z-index: 20 !important;
        }
        .js-plotly-plot:hover .plotly .modebar,
        .plotly:hover .modebar {
            opacity: 1 !important;
            pointer-events: auto !important;
            background-color: rgba(255, 255, 255, 0.96) !important;
            border: 1px solid #d8dee4 !important;
            border-radius: 6px !important;
            padding: 2px 6px !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
        }

        .dash-card {
            background-color: #ffffff;
            border: none;
            border-top: 3px solid #0f5132;
            border-bottom: 3px solid #0f5132;
            border-radius: 0px;
            padding: 10px 8px;
            margin-top: 8px;
            margin-bottom: 14px;
            color: #111111;
            text-align: center;
        }
        .dash-card-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #0f5132;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
            text-align: center;
        }
        .dash-card-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #111111;
            line-height: 1.2;
            text-align: center;
        }
        .dash-card-sub {
            font-size: 0.8rem;
            color: #111111;
            margin-top: 2px;
            text-align: center;
        }
        .bold-divider {
            border: none;
            border-top: 3px solid #0f5132;
            margin: 12px 0;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 18px;
            padding: 6px 12px 8px 12px;
            margin-bottom: 8px;
            border-bottom: 3px solid #0f5132;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent !important;
            border: none !important;
            padding: 10px 20px;
            color: #111111;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: transparent !important;
            color: #0f5132 !important;
            font-weight: 800 !important;
            border-bottom: 3px solid #0d6efd !important;
        }

        /* Compact scrollable table container (shows ~10-12 rows at once with vertical & horizontal scroll) */
        .table-scroll-wrap {
            width: 100%;
            max-height: 430px;
            overflow-x: auto;
            overflow-y: auto;
            border-top: 3px solid #0f5132;
            border-bottom: 3px solid #0f5132;
            margin: 8px 0 14px 0;
            background-color: #ffffff;
        }
        table.cnph-comp-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
            color: #111111;
            background-color: #ffffff;
        }
        table.cnph-comp-table th {
            position: sticky;
            top: 0;
            z-index: 5;
            background-color: #f4f6f5;
            color: #0f5132;
            font-weight: 700;
            text-align: left;
            padding: 8px 10px;
            border-bottom: 2px solid #0f5132;
            white-space: nowrap;
        }
        table.cnph-comp-table td {
            padding: 8px 10px;
            border-bottom: 1px solid #d8dee4;
            vertical-align: middle;
        }
        table.cnph-comp-table td.nowrap-col {
            white-space: nowrap;
        }
        table.cnph-comp-table td.med-col {
            min-width: 210px;
            max-width: 300px;
            word-break: break-word;
        }
        .acc-bar-wrap {
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 145px;
            white-space: nowrap;
        }
        .acc-bar-track {
            width: 85px;
            flex: 0 0 85px;
            height: 10px;
            background-color: #eceff1;
            border-radius: 999px;
            overflow: hidden;
            border: 1px solid #9aa5b1;
        }
        .acc-bar-fill-ma {
            height: 100%;
            background-color: #FAC55B;
        }
        .acc-bar-fill-es {
            height: 100%;
            background-color: #FFF8B6;
        }
        .acc-bar-fill-arima {
            height: 100%;
            background-color: #20655F;
        }
        .acc-bar-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #111111;
            white-space: nowrap;
        }

        /* Summary Results Table */
        .summary-badge {
            display: inline-block;
            background-color: #e9f7ef;
            color: #0f5132;
            font-weight: 600;
            font-size: 0.82rem;
            padding: 4px 10px;
            border-radius: 6px;
            margin-bottom: 8px;
        }
        .summary-table-wrap {
            width: 100%;
            overflow-x: auto;
            border-top: 2px solid #0f5132;
            border-bottom: 2px solid #0f5132;
            background-color: #ffffff;
            margin: 6px 0 18px 0;
        }
        table.cnph-summary-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: #111111;
            background-color: #ffffff;
        }
        table.cnph-summary-table th {
            background-color: #ffffff;
            color: #111111;
            font-weight: 700;
            text-align: left;
            padding: 10px 10px;
            border-bottom: 2px solid #0f5132;
            vertical-align: bottom;
            line-height: 1.25;
        }
        table.cnph-summary-table td {
            padding: 12px 10px;
            border-bottom: 1px solid #e2e8f0;
            vertical-align: top;
            line-height: 1.35;
        }
        .sum-main {
            font-weight: 700;
            color: #111111;
            display: block;
        }
        .sum-sub {
            font-size: 0.77rem;
            color: #52606d;
            display: block;
            margin-top: 2px;
        }
        .sec-title {
            font-size: 1.35rem;
            font-weight: 800;
            color: #111111;
            margin: 10px 0 10px 0;
            line-height: 1.25;
        }
        .date-teal {
            color: #111111;
            background-color: #FFF8B6;
            font-weight: 700;
            padding: 1px 5px;
            border-radius: 4px;
            border: 1px solid #FAC55B;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Inject JS helper to enforce blue color on BaseWeb slider tracks/thumbs even when inline styles are set
st.components.v1.html(
    """
    <script>
    (function() {
        const BLUE = "#0d6efd";
        function applyBlueSliders() {
            const doc = window.parent.document;
            const sidebar = doc.querySelector('[data-testid="stSidebar"]');
            if (!sidebar) return;

            const sliders = sidebar.querySelectorAll('[data-testid="stSlider"], .stSlider');
            sliders.forEach((slider) => {
                const thumbVal = slider.querySelector('[data-testid="stThumbValue"]');
                if (thumbVal) {
                    thumbVal.style.setProperty("color", BLUE, "important");
                }

                const roleSlider = slider.querySelector('[role="slider"]');
                if (roleSlider) {
                    roleSlider.style.setProperty("background-color", BLUE, "important");
                    roleSlider.style.setProperty("border-color", BLUE, "important");
                }

                const bw = slider.querySelector('[data-baseweb="slider"]');
                if (bw) {
                    const divs = bw.querySelectorAll("div");
                    divs.forEach((d) => {
                        const bg = (d.style.backgroundColor || d.style.background || "").toLowerCase();
                        const h = parseFloat(d.getBoundingClientRect().height || 0);
                        const w = parseFloat(d.getBoundingClientRect().width || 0);
                        if (
                            d.getAttribute("role") === "slider" ||
                            (h > 0 && h <= 8 && w > 0 && bg && bg !== "transparent" && !bg.includes("230") && !bg.includes("220") && !bg.includes("240"))
                        ) {
                            d.style.setProperty("background-color", BLUE, "important");
                        }
                    });
                }
            });
        }

        applyBlueSliders();
        const observer = new MutationObserver(applyBlueSliders);
        observer.observe(window.parent.document.body, { childList: true, subtree: true });
        setInterval(applyBlueSliders, 400);
    })();
    </script>
    """,
    height=0,
)

CSV_FILENAME = "CNPH_Official_Datas.csv"

PALETTE = ["#198754", "#0f5132", "#ffc107", "#dc3545"]

PATIENT_COLORS = {
    "Inpatient": "#198754",
    "Outpatient": "#ffc107",
}

SERVICE_WEIGHTS = {
    "Emergency, Trauma & Animal Bite (ABTC)": 1.20,
    "Inpatient Wards, ICU & Surgery": 1.15,
    "OB-Gyne & Pediatrics": 1.10,
    "General & Outpatient": 1.00,
}

VEN_DEFAULT_Z = {
    "Vital (V - Never Stockout)": 3.09,
    "Essential (E - High Priority)": 2.33,
    "Non-Essential (N - Standard)": 1.65,
}

# Hemodialysis removed per groupmate feedback
PATIENT_TYPE_OPTIONS = [
    "All Patients",
    "Inpatient",
    "Outpatient",
]

# Clean ink-on-cream combination readable over both white and dark green bars
DATE_LABEL_COLOR = "#111111"
MINT_LINE_COLOR = "#111111"
TEAL_DARK_STROKE = "#111111"
DATE_BADGE_BG = "#FFF8B6"


def _date_text(text: str) -> str:
    return f"<span class='date-teal'>{text}</span>"


def _clean_text_series(series: pd.Series, fallback: str = "UNSPECIFIED") -> pd.Series:
    cleaned = series.fillna(fallback).astype(str).str.strip()
    cleaned = cleaned.replace({"": fallback, "nan": fallback, "NaN": fallback, "None": fallback, "none": fallback})
    return cleaned


def normalize_dosage_form(med_name: str, dosage_form: str) -> str:
    """Standardize dosage forms, unify Ampoule/Ampule, fix D5050/Valsartan/Donation Paracetamol."""
    med_low = str(med_name).strip().lower()
    raw = str(dosage_form).strip()
    low = raw.lower()

    # Unify Ampoule and Ampule immediately
    if low in ("ampoule", "ampule", "ampoules", "ampules") or "ampoule" in low or "ampule" in low:
        return "AMPOULE"

    # Explicit medicine overrides requested by groupmates
    if "valsartan" in med_low:
        return "TABLET"
    if "paracetamol" in med_low and ("10mg/ml" in med_low or "100m" in med_low or "donation" in med_low):
        return "SOLUTION"

    # Fix Unspecified D5050 -> I.V. FLUID
    if "d5050" in med_low or "d50/50" in med_low or "dextrose 50%" in med_low:
        return "I.V. FLUID"

    # Explicit mappings requested for medicines appearing as UNSPECIFIED
    if any(k in med_low for k in ["budesonide", "aminozyre", "amino acid + sorbitol", "tenofovir", "ketorolac", "fentanyl", "ketamine", "propofol", "suxamethonium", "rosuvastatin"]):
        if "budesonide" in med_low:
            return "SUSPENSION"
        if "rosuvastatin" in med_low or "tenofovir" in med_low:
            return "TABLET"
        if "fentanyl" in med_low or "propofol" in med_low or "ketorolac" in med_low:
            return "VIAL"
        if "ketamine" in med_low:
            return "SOLUTION"
        if "suxamethonium" in med_low:
            return "AMPOULE"
        if "aminozyre" in med_low or "amino acid + sorbitol" in med_low:
            return "I.V. FLUID"

    if low in ("", "nan", "none", "unspecified", "n/a"):
        if "rapihaler" in med_low:
            return "RAPIHALER"
        if "respule" in med_low:
            return "RESPULE"
        if "effervescent" in med_low:
            return "EFFERVESCENT TABLET"
        if "chewable" in med_low:
            return "CHEWABLE TABLET"
        if "softgel" in med_low:
            return "SOFTGEL CAPSULE"
        if any(k in med_low for k in ["d5lr", "d5nss", "pnss", "plrs", "d5w", "d10w", "iv fluid", "saline", "lactated ringer"]):
            return "I.V. FLUID"
        if "suspension" in med_low:
            return "SUSPENSION"
        if "tablet" in med_low or "tab" in med_low:
            return "TABLET"
        if "vial" in med_low:
            return "VIAL"
        if "ampoule" in med_low or "ampule" in med_low:
            return "AMPOULE"
        if "solution" in med_low:
            return "SOLUTION"
        return "UNSPECIFIED"

    # Preserve distinct forms before generic tablet/capsule/inhaler checks
    if low == "eneme":
        return "ENEMA"
    if "rapihaler" in low or "rapihaler" in med_low:
        return "RAPIHALER"
    if "respule" in low or "respule" in med_low:
        return "RESPULE"
    if "effervescent" in low or "effervescent" in med_low:
        return "EFFERVESCENT TABLET"
    if "chewable" in low or "chewable" in med_low:
        return "CHEWABLE TABLET"
    if "softgel" in low or "softgel" in med_low:
        return "SOFTGEL CAPSULE"
    if low in ("piece", "pieces", "pc", "pcs"):
        return "PIECE"
    if "pre-filled" in low or "prefilled" in low:
        return "PRE-FILLED SYRINGE"
    if "50ml/vial" in low or low == "vial" or "vial" in low:
        return "VIAL"
    if low == "bag" or "iv bag" in low or "infusion bag" in low:
        return "BAG"
    if low == "solution" or "oral solution" in low:
        return "SOLUTION"
    if any(k in low for k in ["iv fluid", "i.v fluid", "i.v. fluid", "infusion"]):
        return "I.V. FLUID"

    return raw.upper()


def classify_patient_type(med_name: str, dosage_form: str) -> str:
    """Strictly separate Inpatient and Outpatient (Hemodialysis removed)."""
    med_low = str(med_name).lower()
    form_low = str(dosage_form).strip().lower()
    text = f"{med_low} {form_low}"

    outpatient_leaning_forms = {
        "bag", "bottle", "capsule", "cream", "dental carpule", "drops",
        "enema", "eye drops", "eye ointment", "inhaler", "ointment",
        "pre-filled syringe", "sachet", "suppository", "suspension",
        "syrup", "tablet", "unspecified", "chewable tablet",
        "effervescent tablet", "piece", "rapihaler", "respule",
        "softgel capsule", "solution",
    }
    if form_low in outpatient_leaning_forms:
        return "Outpatient"

    inpatient_markers = [
        "vial", "ampoule", "ampule", "i.v", "iv ", "intravenous", "infusion",
        "injection", "inj", "nebul", "icu", "ward", "dextrose",
        "normal saline", "lactated ringer", "dopamine", "d5050",
        "norepinephrine", "epinephrine", "atropine", "tetanus", "rabies",
        "fentanyl", "ketamine", "propofol", "suxamethonium", "ketorolac",
    ]
    if any(k in text for k in inpatient_markers):
        return "Inpatient"
    return "Outpatient"


def get_dosage_risk_tier(dosage_form: str) -> str:
    df_low = str(dosage_form).lower()
    if any(k in df_low for k in ["i.v", "iv", "fluid", "bag", "solution"]):
        return "I.V. Fluid / Reject & Damage Risk"
    if any(k in df_low for k in ["vial", "ampoule", "pre-filled"]):
        return "Vial / Breakage & Empty Vial Risk"
    return "Standard / Expiry & Budget Risk"


def auto_classify_medicine(med_name: str, dosage_form: str) -> tuple[str, str, str, str, float]:
    """Infer default VEN tier, service, care focus, patient type, and estimated unit price (₱)."""
    text = f"{med_name} {dosage_form}".lower()
    patient_type = classify_patient_type(med_name, dosage_form)

    vital_keywords = [
        "rabies", "vaccine", "tetanus", "epinephrine", "adrenaline",
        "insulin", "heparin", "atropine", "dopamine", "norepinephrine",
        "antivenom", "anti-venom", "immunoglobulin", "dextrose", "normal saline",
        "lactated ringer", "oxygen", "d5050", "fentanyl", "ketamine", "propofol", "suxamethonium",
    ]
    inpatient_keywords = [
        "vial", "ampoule", "ampule", "i.v", "iv", "intravenous", "infusion",
        "injection", "inj", "respule", "icu", "ward", "ketorolac",
    ]

    if any(k in text for k in vital_keywords):
        ven = "Vital (V - Never Stockout)"
        service = (
            "Emergency, Trauma & Animal Bite (ABTC)"
            if any(w in text for w in ["rabies", "tetanus", "epinephrine", "antivenom"])
            else "Inpatient Wards, ICU & Surgery"
        )
        care_focus = "Inpatient & ER Priority"
        est_price = 320.0
    elif any(k in text for k in inpatient_keywords) or patient_type == "Inpatient":
        ven = "Essential (E - High Priority)"
        service = "Inpatient Wards, ICU & Surgery"
        care_focus = "Inpatient & ER Priority"
        est_price = 140.0
    else:
        ven = "Essential (E - High Priority)"
        service = "General & Outpatient"
        care_focus = "Outpatient / General"
        est_price = 35.0

    return ven, service, care_focus, patient_type, est_price


def _matches_patient_filter(patient_type: str, patient_filter: str) -> bool:
    if patient_filter == "All Patients":
        return patient_type in ("Inpatient", "Outpatient")
    return patient_type == patient_filter


def calculate_mape(actual, forecasted):
    actual = np.array(actual, dtype=float)
    forecasted = np.array(forecasted, dtype=float)
    mask = (actual != 0) & (~np.isnan(actual)) & (~np.isnan(forecasted))
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((actual[mask] - forecasted[mask]) / actual[mask])) * 100)


def resolve_csv_path(filename: str) -> Path | None:
    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    candidates = [
        script_dir / filename,
        script_dir / "data" / filename,
        cwd / filename,
        cwd / "data" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


@st.cache_data
def load_and_clean_data(csv_source) -> pd.DataFrame:
    df = pd.read_csv(csv_source)
    df.columns = [
        str(col).replace("\ufeff", "").replace('"', "").replace("'", "").strip()
        for col in df.columns
    ]

    col_mapping = {}
    for col in df.columns:
        lower_col = col.lower()
        if "item" in lower_col and "code" in lower_col:
            col_mapping["Item Code"] = col
        elif "qty" in lower_col or "quantity" in lower_col:
            col_mapping["Qty."] = col
        elif "yyyy" in lower_col or "month" in lower_col or "date" in lower_col:
            col_mapping["YYYY-MM"] = col

    df = df.rename(columns={v: k for k, v in col_mapping.items()})

    required_cols = ["Item Code", "Qty.", "YYYY-MM"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}. Found: {df.columns.tolist()}")

    df = df.dropna(subset=required_cols).copy()
    df["Item Code"] = df["Item Code"].astype(str).str.strip()
    df["Qty."] = pd.to_numeric(df["Qty."], errors="coerce")
    df = df.dropna(subset=["Qty."])

    # Exclude duplicate Furosemide item code SK1914 (keeping EK8895)
    df = df[df["Item Code"] != "SK1914"].copy()

    parsed_dates = pd.to_datetime(df["YYYY-MM"].astype(str).str.strip(), errors="coerce")
    df = df.assign(Month_Period=parsed_dates.dt.to_period("M")).dropna(subset=["Month_Period"]).copy()
    df["Month_Str"] = df["Month_Period"].astype(str)
    df["Month_Start"] = df["Month_Period"].dt.to_timestamp(how="start")

    name_col = next(
        (
            c
            for c in df.columns
            if any(k in c.lower() for k in ["brand", "generic", "drug", "medicine"])
        ),
        df.columns[1],
    )
    dosage_col = next(
        (c for c in df.columns if "dosage" in c.lower() or "form" in c.lower()),
        df.columns[2],
    )
    status_col = next(
        (c for c in df.columns if "status" in c.lower()),
        df.columns[-1],
    )

    df = df.rename(
        columns={
            name_col: "Medicine_Name",
            dosage_col: "Dosage_Form",
            status_col: "Status",
        }
    )
    df["Medicine_Name"] = _clean_text_series(df["Medicine_Name"], "UNKNOWN MEDICINE")
    df["Dosage_Form"] = [
        normalize_dosage_form(m, d)
        for m, d in zip(df["Medicine_Name"], df["Dosage_Form"])
    ]
    df["Status"] = _clean_text_series(df["Status"], "N/A")
    df["Patient_Type"] = [
        classify_patient_type(m, d)
        for m, d in zip(df["Medicine_Name"], df["Dosage_Form"])
    ]

    meta_df = (
        df.sort_values("Month_Period")
        .groupby("Item Code", as_index=False)
        .agg(
            Medicine_Name=("Medicine_Name", "last"),
            Dosage_Form=("Dosage_Form", "last"),
            Status=("Status", "last"),
            Patient_Type=("Patient_Type", "last"),
        )
    )

    monthly_df = (
        df.groupby(["Item Code", "Month_Period", "Month_Str", "Month_Start"], as_index=False)["Qty."]
        .sum()
        .merge(meta_df, on="Item Code", how="left")
    )
    monthly_df["Medicine_Name"] = _clean_text_series(monthly_df["Medicine_Name"], "UNKNOWN MEDICINE")
    monthly_df["Dosage_Form"] = [
        normalize_dosage_form(m, d)
        for m, d in zip(monthly_df["Medicine_Name"], monthly_df["Dosage_Form"])
    ]
    monthly_df["Status"] = _clean_text_series(monthly_df["Status"], "N/A")
    monthly_df["Patient_Type"] = [
        classify_patient_type(m, d)
        for m, d in zip(monthly_df["Medicine_Name"], monthly_df["Dosage_Form"])
    ]
    return monthly_df


def get_top_by_dosage_form(
    monthly_df: pd.DataFrame,
    target_month_str: str,
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
    patient_filter: str = "All Patients",
    top_n: int = 10,
) -> pd.DataFrame:
    sub = monthly_df[monthly_df["Month_Str"] == target_month_str].copy()
    sub = sub[sub["Qty."] > 0].copy()
    if dosage_form_filter != "All Dosage Forms (Grouped)":
        sub = sub[sub["Dosage_Form"] == dosage_form_filter].copy()

    mask = sub["Patient_Type"].apply(lambda pt: _matches_patient_filter(pt, patient_filter))
    sub = sub[mask].copy()

    ranked = (
        sub.groupby(["Item Code", "Medicine_Name", "Dosage_Form", "Patient_Type", "Status"], as_index=False)["Qty."]
        .sum()
        .rename(columns={"Qty.": "Monthly_Consumption"})
    )
    if ranked.empty:
        return ranked

    if dosage_form_filter == "All Dosage Forms (Grouped)":
        ranked = (
            ranked.sort_values(["Dosage_Form", "Monthly_Consumption"], ascending=[True, False])
            .groupby("Dosage_Form", as_index=False, group_keys=False)
            .head(top_n)
            .copy()
        )
        ranked["Rank"] = ranked.groupby("Dosage_Form").cumcount() + 1
        cols = [
            "Dosage_Form",
            "Rank",
            "Item Code",
            "Medicine_Name",
            "Patient_Type",
            "Status",
            "Monthly_Consumption",
        ]
        return ranked[cols].reset_index(drop=True)

    ranked = (
        ranked.sort_values("Monthly_Consumption", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    ranked.insert(0, "Rank", ranked.index + 1)
    return ranked


def get_dosage_summary_by_patient(
    monthly_df: pd.DataFrame,
    target_month_str: str,
    patient_type: str,
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
) -> pd.DataFrame:
    sub = monthly_df[
        (monthly_df["Month_Str"] == target_month_str)
        & (monthly_df["Patient_Type"] == patient_type)
        & (monthly_df["Qty."] > 0)
    ].copy()
    if dosage_form_filter != "All Dosage Forms (Grouped)":
        sub = sub[sub["Dosage_Form"] == dosage_form_filter].copy()
    if sub.empty:
        return pd.DataFrame(columns=["Dosage_Form", "Total_Units"])
    return (
        sub.groupby("Dosage_Form", as_index=False)["Qty."]
        .sum()
        .rename(columns={"Qty.": "Total_Units"})
        .sort_values("Total_Units", ascending=True)
    )


@st.cache_data
def forecast_all_medicines(monthly_df: pd.DataFrame, max_horizon: int = 36) -> dict:
    """Forecast monthly consumption past the latest dataset month."""
    latest_period = monthly_df["Month_Period"].max()
    future_periods = pd.period_range(start=latest_period + 1, periods=max_horizon, freq="M")
    future_dates = future_periods.to_timestamp(how="start")
    future_strs = future_periods.astype(str)

    all_periods = pd.period_range(start=monthly_df["Month_Period"].min(), end=latest_period, freq="M")
    all_dates = all_periods.to_timestamp(how="start")

    catalog = (
        monthly_df.sort_values("Month_Period")
        .groupby("Item Code", as_index=False)
        .agg(
            Medicine_Name=("Medicine_Name", "last"),
            Dosage_Form=("Dosage_Form", "last"),
            Status=("Status", "last"),
        )
    )

    results = {}
    for _, item in catalog.iterrows():
        code = item["Item Code"]
        item_sub = (
            monthly_df[monthly_df["Item Code"] == code]
            .groupby("Month_Period")["Qty."]
            .sum()
        )
        full_series = item_sub.reindex(all_periods, fill_value=0.0).astype(float)

        train_series = full_series.tail(12)
        y = train_series.values.astype(float)
        n = len(y)

        if n < 4:
            ma_mape = 0.0
            es_mape = 0.0
            arima_mape = 0.0
            best_model = "Moving Average"
            mape = 0.0
            mean_val = float(np.mean(y)) if n > 0 and not np.isnan(np.mean(y)) else 0.0
            preds = np.full(max_horizon, max(0.0, mean_val), dtype=float)
        else:
            train_part = y[:-2] if n >= 6 else y[:-1]
            test_part = y[-2:] if n >= 6 else y[-1:]

            ma_pred = [np.mean(train_part[-3:])] * len(test_part)
            ma_mape = calculate_mape(test_part, ma_pred)

            try:
                es_fit = SimpleExpSmoothing(train_part, initialization_method="estimated").fit()
                es_mape = calculate_mape(test_part, es_fit.forecast(len(test_part)))
            except Exception:
                es_mape = 999.0

            try:
                arima_fit = ARIMA(train_part, order=(1, 1, 1)).fit()
                arima_mape = calculate_mape(test_part, arima_fit.forecast(len(test_part)))
            except Exception:
                arima_mape = 999.0

            scores = {
                "Moving Average": ma_mape,
                "Exponential Smoothing": es_mape,
                "ARIMA": arima_mape,
            }
            best_model = min(scores, key=scores.get)
            mape = scores[best_model]
            if np.isnan(mape) or mape > 900:
                best_model = "Moving Average"
                mape = 0.0

            if best_model == "Moving Average":
                raw_pred = np.full(max_horizon, np.mean(y[-3:]), dtype=float)
            elif best_model == "Exponential Smoothing":
                try:
                    raw_pred = SimpleExpSmoothing(y, initialization_method="estimated").fit().forecast(max_horizon)
                except Exception:
                    raw_pred = np.full(max_horizon, np.mean(y[-3:]), dtype=float)
            else:
                try:
                    raw_pred = ARIMA(y, order=(1, 1, 1)).fit().forecast(max_horizon)
                except Exception:
                    raw_pred = np.full(max_horizon, np.mean(y[-3:]), dtype=float)

            fallback = float(np.mean(y)) if not np.isnan(np.mean(y)) else 0.0
            preds = np.maximum(0.0, np.nan_to_num(raw_pred, nan=fallback))

        hist_df = pd.DataFrame(
            {
                "Month_Period": all_periods,
                "Month_Str": all_periods.astype(str),
                "Date": all_dates,
                "Consumption": full_series.values,
            }
        )
        fc_df = pd.DataFrame(
            {
                "Month_Period": future_periods,
                "Month_Str": future_strs,
                "Date": future_dates,
                "Predicted_Consumption": preds,
            }
        )

        train_std = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
        if np.isnan(train_std) or train_std == 0.0:
            train_std = max(float(np.mean(preds[:3])) * 0.15, 1.0)

        default_ven, default_service, default_care, default_patient_type, est_price = auto_classify_medicine(
            str(item["Medicine_Name"]), str(item["Dosage_Form"])
        )

        results[code] = {
            "Item Code": code,
            "Medicine_Name": item["Medicine_Name"],
            "Dosage_Form": item["Dosage_Form"],
            "Status": item["Status"],
            "Default_VEN": default_ven,
            "Default_Service": default_service,
            "Default_Care": default_care,
            "Default_Patient_Type": default_patient_type,
            "Default_Price": est_price,
            "Dosage_Risk_Tier": get_dosage_risk_tier(str(item["Dosage_Form"])),
            "MA_MAPE": round(float(ma_mape), 2) if not np.isnan(ma_mape) else 999.0,
            "ES_MAPE": round(float(es_mape), 2) if not np.isnan(es_mape) else 999.0,
            "ARIMA_MAPE": round(float(arima_mape), 2) if not np.isnan(arima_mape) else 999.0,
            "Best_Model": best_model,
            "MAPE": round(float(mape), 2),
            "Demand_Std": train_std,
            "History": hist_df,
            "Forecast": fc_df,
        }

    return results


def _acc_bar_html(pct: float, css_class: str) -> str:
    val = max(0.0, min(100.0, float(pct)))
    return (
        f'<div class="acc-bar-wrap">'
        f'<div class="acc-bar-track"><div class="{css_class}" style="width:{val:.1f}%;"></div></div>'
        f'<span class="acc-bar-label">{val:.1f}%</span>'
        f'</div>'
    )


def build_model_comparison_for_range(
    forecast_dict: dict,
    start_month_str: str,
    end_month_str: str,
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
    patient_filter: str = "All Patients",
    top_n: int = 10,
) -> pd.DataFrame:
    rows = []
    for code, info in forecast_dict.items():
        if dosage_form_filter != "All Dosage Forms (Grouped)" and info["Dosage_Form"] != dosage_form_filter:
            continue
        if not _matches_patient_filter(info["Default_Patient_Type"], patient_filter):
            continue
        fc_sub = info["Forecast"][
            (info["Forecast"]["Month_Str"] >= start_month_str)
            & (info["Forecast"]["Month_Str"] <= end_month_str)
        ]
        if fc_sub.empty:
            continue
        pred_val = float(fc_sub["Predicted_Consumption"].sum())
        if pred_val <= 0:
            continue

        ma_mape = 100.0 if info["MA_MAPE"] > 900 else float(info["MA_MAPE"])
        es_mape = 100.0 if info["ES_MAPE"] > 900 else float(info["ES_MAPE"])
        arima_mape = 100.0 if info["ARIMA_MAPE"] > 900 else float(info["ARIMA_MAPE"])

        ma_acc = max(0.0, min(100.0, 100.0 - ma_mape))
        es_acc = max(0.0, min(100.0, 100.0 - es_mape))
        arima_acc = max(0.0, min(100.0, 100.0 - arima_mape))

        rows.append(
            {
                "Dosage_Form": info["Dosage_Form"],
                "Item Code": code,
                "Medicine_Name": info["Medicine_Name"],
                "Patient_Type": info["Default_Patient_Type"],
                "Predicted_Consumption": round(pred_val, 1),
                "Best_Model": info["Best_Model"],
                "MAPE (%)": info["MAPE"],
                "MA Accuracy (%)": _acc_bar_html(ma_acc, "acc-bar-fill-ma"),
                "ES Accuracy (%)": _acc_bar_html(es_acc, "acc-bar-fill-es"),
                "ARIMA Accuracy (%)": _acc_bar_html(arima_acc, "acc-bar-fill-arima"),
            }
        )

    df_comp = pd.DataFrame(rows)
    if df_comp.empty:
        return df_comp

    if dosage_form_filter == "All Dosage Forms (Grouped)":
        df_comp = (
            df_comp.sort_values(["Dosage_Form", "Predicted_Consumption"], ascending=[True, False])
            .groupby("Dosage_Form", as_index=False, group_keys=False)
            .head(top_n)
            .copy()
        )
        df_comp["Rank"] = df_comp.groupby("Dosage_Form").cumcount() + 1
        cols = [
            "Dosage_Form",
            "Rank",
            "Item Code",
            "Medicine_Name",
            "Patient_Type",
            "Predicted_Consumption",
            "Best_Model",
            "MAPE (%)",
            "MA Accuracy (%)",
            "ES Accuracy (%)",
            "ARIMA Accuracy (%)",
        ]
        return df_comp[cols].reset_index(drop=True)

    df_comp = (
        df_comp.sort_values("Predicted_Consumption", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    df_comp.insert(0, "Rank", df_comp.index + 1)
    return df_comp


def predict_top_by_dosage_form_range(
    forecast_dict: dict,
    start_month_str: str,
    end_month_str: str,
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
    patient_filter: str = "All Patients",
    top_n: int = 10,
) -> pd.DataFrame:
    rows = []
    for code, info in forecast_dict.items():
        if dosage_form_filter != "All Dosage Forms (Grouped)" and info["Dosage_Form"] != dosage_form_filter:
            continue
        if not _matches_patient_filter(info["Default_Patient_Type"], patient_filter):
            continue
        fc_sub = info["Forecast"][
            (info["Forecast"]["Month_Str"] >= start_month_str)
            & (info["Forecast"]["Month_Str"] <= end_month_str)
        ]
        if not fc_sub.empty:
            pred_val = float(fc_sub["Predicted_Consumption"].sum())
            if pred_val <= 0:
                continue
            rows.append(
                {
                    "Item Code": code,
                    "Medicine_Name": info["Medicine_Name"],
                    "Dosage_Form": info["Dosage_Form"],
                    "Patient_Type": info["Default_Patient_Type"],
                    "VEN Tier": info["Default_VEN"].split(" ")[0],
                    "Primary Service": info["Default_Service"],
                    "Best_Model": info["Best_Model"],
                    "MAPE (%)": info["MAPE"],
                    "Predicted_Consumption": round(pred_val, 1),
                }
            )

    df_pred = pd.DataFrame(rows)
    if df_pred.empty:
        return df_pred

    if dosage_form_filter == "All Dosage Forms (Grouped)":
        df_pred = (
            df_pred.sort_values(["Dosage_Form", "Predicted_Consumption"], ascending=[True, False])
            .groupby("Dosage_Form", as_index=False, group_keys=False)
            .head(top_n)
            .copy()
        )
        df_pred["Rank"] = df_pred.groupby("Dosage_Form").cumcount() + 1
        cols = [
            "Dosage_Form",
            "Rank",
            "Item Code",
            "Medicine_Name",
            "Patient_Type",
            "VEN Tier",
            "Primary Service",
            "Best_Model",
            "MAPE (%)",
            "Predicted_Consumption",
        ]
        return df_pred[cols].reset_index(drop=True)

    df_pred = (
        df_pred.sort_values("Predicted_Consumption", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    df_pred.insert(0, "Rank", df_pred.index + 1)
    return df_pred


def get_predicted_dosage_summary_by_patient(
    forecast_dict: dict,
    start_month_str: str,
    end_month_str: str,
    patient_type: str,
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
) -> pd.DataFrame:
    agg_map = {}
    for _, info in forecast_dict.items():
        if info["Default_Patient_Type"] != patient_type:
            continue
        df_form = info["Dosage_Form"]
        if dosage_form_filter != "All Dosage Forms (Grouped)" and df_form != dosage_form_filter:
            continue
        fc_sub = info["Forecast"][
            (info["Forecast"]["Month_Str"] >= start_month_str)
            & (info["Forecast"]["Month_Str"] <= end_month_str)
        ]
        if not fc_sub.empty:
            val = float(fc_sub["Predicted_Consumption"].sum())
            if val > 0:
                agg_map[df_form] = agg_map.get(df_form, 0.0) + val

    if not agg_map:
        return pd.DataFrame(columns=["Dosage_Form", "Predicted_Units"])
    return (
        pd.DataFrame([{"Dosage_Form": k, "Predicted_Units": round(v, 1)} for k, v in agg_map.items()])
        .sort_values("Predicted_Units", ascending=True)
    )


def _format_cell_value(col: str, val) -> str:
    if isinstance(val, float):
        if "MAPE" in col or "%" in col:
            return f"{val:.2f}"
        return f"{val:,.1f}"
    if isinstance(val, (int, np.integer)) and col != "Rank":
        return f"{val:,}"
    return str(val)


def render_clean_comparison_table(df_comp: pd.DataFrame) -> str:
    nowrap_cols = {
        "Rank",
        "Item Code",
        "Dosage_Form",
        "Patient_Type",
        "Status",
        "VEN Tier",
        "Best_Model",
        "MA MAPE (%)",
        "ES MAPE (%)",
        "ARIMA MAPE (%)",
        "MAPE (%)",
        "Monthly_Consumption",
        "Predicted_Consumption",
    }
    bar_cols = {"MA Accuracy (%)", "ES Accuracy (%)", "ARIMA Accuracy (%)"}

    headers_html = "".join(f"<th>{col}</th>" for col in df_comp.columns)
    body_rows = []
    for _, row in df_comp.iterrows():
        cells = []
        for col in df_comp.columns:
            val = row[col]
            if col in bar_cols:
                cells.append(f'<td class="nowrap-col">{val}</td>')
            elif col in nowrap_cols:
                cells.append(f'<td class="nowrap-col">{_format_cell_value(col, val)}</td>')
            elif col == "Medicine_Name":
                cells.append(f'<td class="med-col">{_format_cell_value(col, val)}</td>')
            else:
                cells.append(f"<td>{_format_cell_value(col, val)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        '<div class="table-scroll-wrap">'
        '<table class="cnph-comp-table">'
        f"<thead><tr>{headers_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
    )


def render_monte_carlo_summary_table(
    window_short_label: str,
    window_range_label: str,
    chosen_code: str,
    med_name: str,
    dosage_form: str,
    patient_type: str,
    safety_stock: int,
    shrinkage_pct: float,
    rop: int,
    priority_reserve: int,
    required_budget: float,
    inflation_pct: float,
    stockout_risk: float,
    overstock_risk: float,
    balanced_cushion: float,
    reorder_date_str: str,
    start_stock_date_str: str,
    starting_inv: int,
) -> str:
    """Render clean summary table for Monte Carlo & Forecast results."""
    return f"""
    <div class="summary-badge">Camarines Norte Provincial Hospital (CNPH) Pharmacy Consumption &amp; Demand Predictor</div>
    <div class="summary-table-wrap">
        <table class="cnph-summary-table">
            <thead>
                <tr>
                    <th>Forecast<br>Window</th>
                    <th>Medicine Name</th>
                    <th>Extra Backup<br>Stock</th>
                    <th>Reorder Level<br>(ROP)</th>
                    <th>{patient_type}<br>Reserve</th>
                    <th>Required<br>Budget</th>
                    <th>Risk of<br>Stockout</th>
                    <th>Risk of<br>Expiry</th>
                    <th>Balanced<br>Cushion</th>
                    <th>Reorder Timing<br>(Month &amp; Day)</th>
                    <th>Starting Stock<br>(Month &amp; Day)</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>
                        <span class="sum-main">{_date_text(window_short_label)}</span>
                        <span class="sum-sub" style="margin-top:3px;">{_date_text(window_range_label)}</span>
                    </td>
                    <td>
                        <span class="sum-main">{chosen_code} — {med_name}</span>
                        <span class="sum-sub">({dosage_form} · {patient_type})</span>
                    </td>
                    <td>
                        <span class="sum-main">{safety_stock:,} units</span>
                        <span class="sum-sub">+{shrinkage_pct:.1f}% wastage</span>
                    </td>
                    <td>
                        <span class="sum-main">{rop:,} units</span>
                        <span class="sum-sub">Trigger threshold</span>
                    </td>
                    <td>
                        <span class="sum-main">{priority_reserve:,} units</span>
                        <span class="sum-sub">Ring-fenced ({patient_type})</span>
                    </td>
                    <td>
                        <span class="sum-main">₱{required_budget:,.0f}</span>
                        <span class="sum-sub">+{inflation_pct:.1f}%/yr inflation</span>
                    </td>
                    <td>
                        <span class="sum-main">{stockout_risk:.1f}%</span>
                        <span class="sum-sub">Chance of Running Out</span>
                    </td>
                    <td>
                        <span class="sum-main">{overstock_risk:.1f}%</span>
                        <span class="sum-sub">Chance of Expiry / Excess</span>
                    </td>
                    <td>
                        <span class="sum-main">{balanced_cushion:.1f}%</span>
                        <span class="sum-sub">Safe balance</span>
                    </td>
                    <td>
                        <span class="sum-main">When stock drops to {rop:,} units</span>
                        <span class="sum-sub" style="margin-top:3px;">{_date_text(f"~{reorder_date_str}")}</span>
                    </td>
                    <td>
                        <span class="sum-main">{starting_inv:,} units</span>
                        <span class="sum-sub" style="margin-top:3px;">{_date_text(start_stock_date_str)}</span>
                    </td>
                </tr>
            </tbody>
        </table>
    </div>
    """


def build_combined_monte_carlo_reorder_chart(
    total_sim_demand: np.ndarray,
    window_label: str,
    chosen_code: str,
    med_name: str,
    selected_pt_type: str,
    start_period: pd.Period,
    eff_months: int,
    monthly_mean: float,
    starting_inv: int,
    rop: int,
    start_stock_date_str: str,
    reorder_date_str: str,
) -> tuple[go.Figure, list[str]]:
    """Build unified chart with high-contrast cream-backed (#FFF8B6) dark-ink (#111111) date labels."""
    months_idx = np.arange(1, eff_months + 1)
    month_short_labels = [
        (start_period + (i - 1)).to_timestamp(how="start").strftime("%b %Y")
        for i in months_idx
    ]
    cum_demand_by_month = np.cumsum(np.full(eff_months, monthly_mean))
    rem_stock_by_month = np.maximum(0.0, starting_inv - cum_demand_by_month)

    demand_min = float(np.min(total_sim_demand)) if len(total_sim_demand) > 0 else 0.0
    demand_max = float(np.max(total_sim_demand)) if len(total_sim_demand) > 0 else 100.0
    x_left_limit = min(max(0.0, demand_min * 0.9), float(rop) * 0.35)
    x_right_limit = max(demand_max * 1.05, float(starting_inv) * 1.15, float(rop) * 1.15, 100.0)

    if eff_months == 1:
        traj_x = [min(x_right_limit * 0.92, float(rop) + (float(starting_inv) - float(rop)) * 0.5)]
    else:
        x_start_pt = min(x_right_limit * 0.92, max(float(rop) * 1.05, demand_max * 0.65))
        x_end_pt = min(x_right_limit * 0.96, float(rop) * 0.98)
        traj_x = np.linspace(x_start_pt, x_end_pt, eff_months).tolist()

    hist_counts, _ = np.histogram(total_sim_demand, bins=45)
    max_hist_y = max(int(np.max(hist_counts)) if len(hist_counts) > 0 else 100, 100)

    top_stock_ref = max(float(starting_inv), float(rop), 1.0)
    y_upper_target = max_hist_y * 1.08
    stock_to_y = y_upper_target / top_stock_ref
    traj_y = [max(max_hist_y * 0.14, s * stock_to_y) for s in rem_stock_by_month]

    rop_y = max(max_hist_y * 0.14, float(rop) * stock_to_y)
    rop_x = float(rop)
    start_x = min(x_right_limit * 0.98, float(starting_inv))

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=total_sim_demand,
            nbinsx=45,
            name="Scenario Frequency",
            marker_color="#198754",
            opacity=0.92,
        )
    )

    fig.add_vline(
        x=rop_x,
        line_dash="dot",
        line_color="#dc3545",
        line_width=2,
        name=f"Reorder Level ({rop:,} units)",
    )
    fig.add_vline(
        x=start_x,
        line_dash="dash",
        line_color="#ffc107",
        line_width=3,
        name=f"Starting Stock ({starting_inv:,} units) · {start_stock_date_str}",
    )

    traj_date_labels = [
        f"{lbl}: Stock ~{int(round(val)):,} units"
        for lbl, val in zip(month_short_labels, rem_stock_by_month)
    ]

    fig.add_trace(
        go.Scatter(
            x=traj_x,
            y=traj_y,
            mode="lines+markers",
            name="Monthly Stock Trajectory",
            line=dict(color=MINT_LINE_COLOR, width=3),
            marker=dict(color=DATE_BADGE_BG, size=9, line=dict(color=DATE_LABEL_COLOR, width=2)),
            hovertemplate="%{text}<extra></extra>",
            text=traj_date_labels,
        )
    )

    for px_val, py_val, lbl_txt in zip(traj_x, traj_y, traj_date_labels):
        fig.add_annotation(
            x=px_val,
            y=py_val,
            yshift=14,
            text=f"<b>{lbl_txt}</b>",
            showarrow=False,
            bgcolor=DATE_BADGE_BG,
            bordercolor="#FAC55B",
            borderwidth=1,
            font=dict(size=10, color=DATE_LABEL_COLOR),
            xanchor="center",
        )

    fig.add_trace(
        go.Scatter(
            x=[rop_x],
            y=[rop_y],
            mode="markers",
            name=f"Reorder Date: ~{reorder_date_str} (Triggered when stock drops to {rop:,} units)",
            marker=dict(color="#dc3545", size=12, symbol="circle"),
            hovertemplate=f"Reorder Date: ~{reorder_date_str}<br>Triggered when stock drops to {rop:,} units<extra></extra>",
        )
    )

    fig.add_annotation(
        x=start_x,
        y=y_upper_target * 0.94,
        text=(
            f"<span style='color:#111111;'><b>Starting Stock ({starting_inv:,} units) · </b></span>"
            f"<span style='color:{DATE_LABEL_COLOR};'><b>{start_stock_date_str}</b></span>"
        ),
        showarrow=False,
        bgcolor="#FFF8B6",
        bordercolor="#FAC55B",
        borderwidth=1.2,
        font=dict(size=10, color="#111111"),
        xanchor="center",
    )

    fig.add_annotation(
        x=rop_x,
        y=min(y_upper_target * 0.72, max(rop_y * 1.45, y_upper_target * 0.42)),
        xshift=-8,
        yshift=0,
        xanchor="right",
        align="left",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=1.5,
        arrowcolor="#dc3545",
        bgcolor="#e03131",
        bordercolor="#c92a2a",
        borderwidth=1,
        font=dict(size=10, color="#ffffff"),
        text=(
            f"<b>ESTIMATED REORDER POINT:</b><br>"
            f"<span style='color:#FFF8B6;'><b>~{reorder_date_str}</b></span><br>"
            f"Stock drops to {rop:,} units<br>"
            f"▲ REORDER TRIGGERED"
        ),
    )

    fig.update_layout(
        title=dict(
            text=(
                f"Simulated <span style='background-color:{DATE_BADGE_BG}; color:{DATE_LABEL_COLOR}; padding:1px 5px;'>{window_label}</span> Demand Distribution & Monthly Reorder Points<br>"
                f"<span style='font-size:12px; color:#52606d;'>Scenario Analysis: Demand Surge, Supply Delay, Stock Loss & Budget Constraints "
                f"({chosen_code} — {med_name} · {selected_pt_type})</span>"
            ),
            x=0.0,
            y=0.96,
            yanchor="top",
            font=dict(size=16, color="#111111"),
        ),
        xaxis=dict(
            title=f"Simulated {window_label} Demand (Units)",
            range=[x_left_limit, x_right_limit],
            gridcolor="#e5e5e5",
            zerolinecolor="#111111",
            tickfont=dict(color="#111111"),
            title_font=dict(color="#111111"),
        ),
        yaxis=dict(
            title="Number of Scenarios",
            range=[0, y_upper_target * 1.06],
            gridcolor="#e5e5e5",
            zerolinecolor="#111111",
            tickfont=dict(color="#111111"),
            title_font=dict(color="#111111"),
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.88,
            xanchor="left",
            x=1.01,
            bgcolor="#ffffff",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=10, color="#111111"),
        ),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=440,
        margin=dict(t=95, b=55, l=150, r=240),
    )

    timeline_bullets = [
        f"<span style='color:#d4a017; font-weight:700;'>■</span> Starting Stock ({starting_inv:,} units) · {_date_text(start_stock_date_str)}"
    ]
    for lbl, val in zip(month_short_labels, rem_stock_by_month):
        timeline_bullets.append(
            f"<span style='color:#111111; font-weight:700;'>●</span> {_date_text(lbl)}<span style='font-weight:600;'>: Stock ~{int(round(val)):,} units</span>"
        )
    timeline_bullets.append(
        f"<span style='color:#dc3545; font-weight:700;'>▲</span> {_date_text(f'~{reorder_date_str}')}<span style='font-weight:600;'>: Reorder Triggered at {rop:,} units</span>"
    )
    timeline_bullets.append(
        f"<span style='color:#dc3545; font-weight:700;'>●</span> Reorder Level: {rop:,} units — Reorder Date: {_date_text(f'~{reorder_date_str}')}"
    )

    return fig, timeline_bullets


def _tier_color_67_34_0(pct_value: float) -> str:
    """Green: 100% to 67%, Yellow: 66% to 34%, Red: 33% to 0%."""
    if pct_value >= 67.0:
        return "#198754"
    if pct_value >= 34.0:
        return "#ffc107"
    return "#dc3545"


def make_ring_gauge(pct_value: float, title: str, color: str | None = None) -> go.Figure:
    val = max(0.0, min(100.0, float(pct_value)))
    active_color = color if color is not None else _tier_color_67_34_0(val)
    fig = go.Figure(
        data=[
            go.Pie(
                values=[val, 100.0 - val],
                hole=0.72,
                sort=False,
                direction="clockwise",
                marker=dict(colors=[active_color, "#ffffff"], line=dict(color="#111111", width=1)),
                textinfo="none",
                hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{val:.1f}%</b>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color="#111111"),
        showarrow=False,
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=13, color="#111111")),
        showlegend=False,
        margin=dict(t=42, b=8, l=8, r=8),
        height=180,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def style_chart_theme(
    fig: go.Figure,
    height: int = 360,
    top_margin: int = 78,
    title_y: float = 0.95,
    date_x_axis: bool = False,
) -> go.Figure:
    safe_y = max(-2.0, min(3.0, float(title_y)))
    x_tick_color = DATE_LABEL_COLOR if date_x_axis else "#111111"
    fig.update_layout(
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#111111"),
        title=dict(x=0.0, y=safe_y, yanchor="top", pad=dict(b=12), font=dict(color="#111111")),
        legend=dict(font=dict(color="#111111")),
        xaxis=dict(
            gridcolor="#e5e5e5",
            zerolinecolor="#111111",
            tickfont=dict(color=x_tick_color),
            title_font=dict(color="#111111"),
        ),
        yaxis=dict(
            gridcolor="#e5e5e5",
            zerolinecolor="#111111",
            tickfont=dict(color="#111111"),
            title_font=dict(color="#111111"),
        ),
        margin=dict(t=max(68, int(top_margin)), b=36, l=24, r=24),
    )
    return fig


st.markdown(
    """
    <div style="border-left: 6px solid #0f5132; border-bottom: 3px solid #0f5132; padding: 8px 14px; margin-bottom: 12px;">
        <div style="font-size:1.5rem; font-weight:800; color:#0f5132;">
            Camarines Norte Provincial Hospital (CNPH) Pharmacy Consumption &amp; Demand Predictor
        </div>
        <div style="font-size:0.88rem; color:#111111; margin-top:2px;">
            Monthly consumption by dosage form &amp; separated patient type (Inpatient &amp; Outpatient), multi-model forecasting, and Monte Carlo simulation
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

resolved_path = resolve_csv_path(CSV_FILENAME)
uploaded_csv = None
if resolved_path is None:
    st.warning(f"Could not find `{CSV_FILENAME}` automatically. Upload the CSV file below to continue.")
    uploaded_csv = st.file_uploader("Upload Pharmacy Consumption CSV", type=["csv"], key="csv_uploader_main")

data_source = resolved_path if resolved_path is not None else uploaded_csv
if data_source is None:
    st.stop()

try:
    monthly_df = load_and_clean_data(data_source)
except Exception as exc:
    st.error(f"Error loading CSV: {exc}")
    st.stop()

if monthly_df.empty:
    st.warning("No valid rows remained after cleaning the dataset.")
    st.stop()

forecast_dict = forecast_all_medicines(monthly_df, max_horizon=36)

latest_hist_period = monthly_df["Month_Period"].max()
current_period = pd.Period(pd.Timestamp.now().strftime("%Y-%m"), freq="M")
cutoff_period = max(latest_hist_period, current_period)

available_hist_months = sorted(monthly_df["Month_Str"].dropna().unique().tolist())
available_dosage_forms = sorted(_clean_text_series(monthly_df["Dosage_Form"], "UNSPECIFIED").unique().tolist())
dosage_form_options = ["All Dosage Forms (Grouped)"] + available_dosage_forms

fc_sample = next(iter(forecast_dict.values()))["Forecast"]
future_only_df = fc_sample[fc_sample["Month_Period"] > cutoff_period]
available_pred_months = sorted(future_only_df["Month_Str"].dropna().unique().tolist())

st.sidebar.header("Consumption & Prediction Controls")
selected_hist_month = st.sidebar.selectbox(
    "Past Month to View (Consumed)",
    options=available_hist_months,
    index=len(available_hist_months) - 1,
    help="Pick a recorded month to see top consumed medicines by dosage form and patient type.",
    key="sb_hist_month",
)

if not available_pred_months:
    st.sidebar.warning(f"No forecast months available after {cutoff_period}.")
    selected_pred_start = None
    selected_pred_end = None
    pred_range_months = 1
else:
    col_m1, col_m2 = st.sidebar.columns(2)
    with col_m1:
        selected_pred_start = st.selectbox(
            "Predict From (Year-Month)",
            options=available_pred_months,
            index=0,
            key="sb_pred_start",
        )
    valid_end_months = [m for m in available_pred_months if m >= selected_pred_start]
    default_end_idx = min(2, len(valid_end_months) - 1)
    with col_m2:
        selected_pred_end = st.selectbox(
            "Predict Until (Year-Month)",
            options=valid_end_months,
            index=default_end_idx,
            key="sb_pred_end",
        )
    pred_range_months = max(1, len([m for m in available_pred_months if selected_pred_start <= m <= selected_pred_end]))

st.sidebar.divider()
st.sidebar.markdown("### Patient Type & Dosage Form Filters")
selected_patient_filter = st.sidebar.selectbox(
    "Patient Category (Separated)",
    options=PATIENT_TYPE_OPTIONS,
    index=0,
    help="Inpatient and Outpatient are separated.",
    key="sb_patient_filter",
)
selected_dosage_form = st.sidebar.selectbox(
    "Dosage Form Category",
    options=dosage_form_options,
    index=0,
    help="Group by all dosage forms or filter to a specific dosage form.",
    key="sb_dosage_form",
)

suggested_top_n = 20 if any(w in selected_dosage_form.lower() for w in ["i.v", "iv", "fluid"]) else 10
top_n_per_form = st.sidebar.slider(
    "Top N per Dosage Form",
    min_value=1,
    max_value=30,
    value=suggested_top_n,
    step=1,
    key="sl_top_n",
)

st.sidebar.divider()
st.sidebar.markdown("### Monte Carlo Simulation")
mc_window_options = list(range(1, min(12, len(available_pred_months)) + 1)) if available_pred_months else list(range(1, 13))
default_mc_idx = (
    mc_window_options.index(min(pred_range_months, max(mc_window_options)))
    if pred_range_months in mc_window_options
    else min(2, len(mc_window_options) - 1)
)


def _format_mc_window_with_year(m: int) -> str:
    if available_pred_months and selected_pred_start:
        start_idx = available_pred_months.index(selected_pred_start)
        end_idx = min(start_idx + m - 1, len(available_pred_months) - 1)
        m_start = available_pred_months[start_idx]
        m_end = available_pred_months[end_idx]
        if m == 1 or m_start == m_end:
            return f"1 Month ({m_start})"
        return f"{m} Months ({m_start} to {m_end})"
    return "1 Month" if m == 1 else f"{m} Months"


mc_horizon_months = st.sidebar.selectbox(
    "Monte Carlo Forecast Window (1–12 Months)",
    options=mc_window_options,
    index=default_mc_idx,
    format_func=_format_mc_window_with_year,
    key="sb_mc_horizon",
)
n_sims = st.sidebar.slider(
    "Number of Possible Risks",
    1000,
    30000,
    10000,
    step=1000,
    key="sl_n_sims",
)
avg_lead_days = st.sidebar.slider(
    "Usual Delivery Time (Days)",
    1.0,
    21.0,
    5.0,
    step=0.5,
    key="sl_avg_lead",
)
std_lead_days = st.sidebar.slider(
    "Delivery Delay Variation (Days)",
    0.5,
    7.0,
    1.5,
    step=0.5,
    key="sl_std_lead",
)
base_z_score = st.sidebar.slider(
    "Stockout Protection Level (Safety Cushion)",
    1.0,
    5.0,
    1.65,
    step=0.05,
    key="sl_base_z",
)

st.sidebar.markdown("#### Emergency & Seasonal Spike")
surge_uplift_pct = st.sidebar.slider(
    "Seasonal / Outbreak Demand Spike (%)",
    0,
    100,
    25,
    step=5,
    key="sl_surge_uplift",
)
outbreak_prob_pct = st.sidebar.slider(
    "Likelihood of Outbreak / Spike (%)",
    0,
    100,
    30,
    step=5,
    key="sl_outbreak_prob",
)

st.sidebar.divider()
st.sidebar.markdown("### Operational & Budget Risks")
shrinkage_rate_pct = st.sidebar.slider(
    "Stock Loss & Wastage Rate (%)",
    0.0,
    100.0,
    3.5,
    step=0.5,
    key="sl_shrinkage",
)
shelf_life_months = st.sidebar.slider(
    "Shelf-Life / Expiry Window (Months)",
    3,
    60,
    12,
    step=1,
    key="sl_shelf_life",
)
enforce_half_year_cap = st.sidebar.toggle(
    "Enforce 50% Half-Year Budget Limit",
    value=False,
    key="tg_half_year_cap",
)
annual_inflation_pct = st.sidebar.slider(
    "Estimated Annual Inflation (%)",
    0.0,
    30.0,
    5.2,
    step=0.2,
    key="sl_inflation",
)
exempt_prio_from_cap = st.sidebar.checkbox(
    "Prioritize Inpatient (Exempt from Budget Cap)",
    value=True,
    key="cb_exempt_cap",
)

form_tag = "By Dosage Form" if selected_dosage_form == "All Dosage Forms (Grouped)" else selected_dosage_form
patient_tag = selected_patient_filter
pred_range_label = (
    f"{selected_pred_start} to {selected_pred_end}"
    if selected_pred_start and selected_pred_end
    else "Unavailable"
)

pred_tab_label = (
    f"Predicted Top {top_n_per_form} · {patient_tag} · {form_tag} ({pred_range_label})"
    if selected_pred_start
    else "Predicted Top (Unavailable)"
)
tab1, tab2, tab3 = st.tabs(
    [
        f"Top {top_n_per_form} Consumed · {patient_tag} · {form_tag} ({selected_hist_month})",
        pred_tab_label,
        "Specific Medicine Forecast & Stockout Risk",
    ]
)

with tab1:
    st.markdown(
        f"<div class='sec-title'>Top {top_n_per_form} Consumed Medicines ({patient_tag} · {form_tag}) · Consumed {_date_text(selected_hist_month)}</div>",
        unsafe_allow_html=True,
    )

    top_hist = get_top_by_dosage_form(
        monthly_df,
        selected_hist_month,
        dosage_form_filter=selected_dosage_form,
        patient_filter=selected_patient_filter,
        top_n=top_n_per_form,
    )
    if top_hist.empty:
        st.info(
            f"No recorded consumption (> 0 units) for {selected_hist_month} under `{patient_tag}` and `{form_tag}`."
        )
    else:
        st.markdown(
            render_clean_comparison_table(top_hist),
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="bold-divider">', unsafe_allow_html=True)
    st.markdown("#### Inpatient & Outpatient Summary per Dosage Form (Consumed)")
    c_in, c_out = st.columns(2)
    in_hist_df = get_dosage_summary_by_patient(monthly_df, selected_hist_month, "Inpatient", selected_dosage_form)
    out_hist_df = get_dosage_summary_by_patient(monthly_df, selected_hist_month, "Outpatient", selected_dosage_form)

    with c_in:
        if not in_hist_df.empty:
            fig_in_hist = px.bar(
                in_hist_df,
                x="Total_Units",
                y="Dosage_Form",
                orientation="h",
                title=f"Inpatient Consumed per Dosage Form ({selected_hist_month})",
                labels={"Total_Units": "Units Consumed", "Dosage_Form": "Dosage Form"},
                color_discrete_sequence=["#198754"],
            )
            st.plotly_chart(
                style_chart_theme(fig_in_hist, height=365, top_margin=78, title_y=0.95),
                width="stretch",
                key="bar_inpatient_consumed",
            )
        else:
            st.caption("No Inpatient consumed data for this month/filter.")

    with c_out:
        if not out_hist_df.empty:
            fig_out_hist = px.bar(
                out_hist_df,
                x="Total_Units",
                y="Dosage_Form",
                orientation="h",
                title=f"Outpatient Consumed per Dosage Form ({selected_hist_month})",
                labels={"Total_Units": "Units Consumed", "Dosage_Form": "Dosage Form"},
                color_discrete_sequence=["#ffc107"],
            )
            st.plotly_chart(
                style_chart_theme(fig_out_hist, height=365, top_margin=78, title_y=0.95),
                width="stretch",
                key="bar_outpatient_consumed",
            )
        else:
            st.caption("No Outpatient consumed data for this month/filter.")

with tab2:
    if not selected_pred_start or not selected_pred_end:
        st.info(f"No future months available after {cutoff_period}.")
    else:
        st.markdown(
            f"<div class='sec-title'>Model Comparison of Predicted Medicines · {patient_tag} · {form_tag} {_date_text(pred_range_label)}</div>",
            unsafe_allow_html=True,
        )
        model_comp_df = build_model_comparison_for_range(
            forecast_dict,
            selected_pred_start,
            selected_pred_end,
            dosage_form_filter=selected_dosage_form,
            patient_filter=selected_patient_filter,
            top_n=top_n_per_form,
        )
        if model_comp_df.empty:
            st.info("No model comparison records with > 0 predicted units for this range and filter.")
        else:
            st.markdown(
                render_clean_comparison_table(model_comp_df),
                unsafe_allow_html=True,
            )

        st.markdown('<hr class="bold-divider">', unsafe_allow_html=True)
        st.markdown(
            f"<div class='sec-title'>Predicted Top {top_n_per_form} Medicines to Consume · {patient_tag} · {form_tag} {_date_text(pred_range_label)}</div>",
            unsafe_allow_html=True,
        )
        top_pred = predict_top_by_dosage_form_range(
            forecast_dict,
            selected_pred_start,
            selected_pred_end,
            dosage_form_filter=selected_dosage_form,
            patient_filter=selected_patient_filter,
            top_n=top_n_per_form,
        )
        if top_pred.empty:
            st.info("Selected prediction range has no predicted items (> 0 units) for this filter.")
        else:
            st.markdown(
                render_clean_comparison_table(top_pred),
                unsafe_allow_html=True,
            )

        st.markdown('<hr class="bold-divider">', unsafe_allow_html=True)
        st.markdown("#### Inpatient & Outpatient Summary per Dosage Form (Predicted)")
        p_in, p_out = st.columns(2)
        in_pred_df = get_predicted_dosage_summary_by_patient(
            forecast_dict, selected_pred_start, selected_pred_end, "Inpatient", selected_dosage_form
        )
        out_pred_df = get_predicted_dosage_summary_by_patient(
            forecast_dict, selected_pred_start, selected_pred_end, "Outpatient", selected_dosage_form
        )

        with p_in:
            if not in_pred_df.empty:
                fig_in_pred = px.bar(
                    in_pred_df,
                    x="Predicted_Units",
                    y="Dosage_Form",
                    orientation="h",
                    title=f"Inpatient Predicted per Dosage Form ({pred_range_label})",
                    labels={"Predicted_Units": "Predicted Units", "Dosage_Form": "Dosage Form"},
                    color_discrete_sequence=["#198754"],
                )
                st.plotly_chart(
                    style_chart_theme(fig_in_pred, height=365, top_margin=78, title_y=0.95),
                    width="stretch",
                    key="bar_inpatient_predicted",
                )
            else:
                st.caption("No Inpatient predicted data for this range/filter.")

        with p_out:
            if not out_pred_df.empty:
                fig_out_pred = px.bar(
                    out_pred_df,
                    x="Predicted_Units",
                    y="Dosage_Form",
                    orientation="h",
                    title=f"Outpatient Predicted per Dosage Form ({pred_range_label})",
                    labels={"Predicted_Units": "Predicted Units", "Dosage_Form": "Dosage Form"},
                    color_discrete_sequence=["#ffc107"],
                )
                st.plotly_chart(
                    style_chart_theme(fig_out_pred, height=365, top_margin=78, title_y=0.95),
                    width="stretch",
                    key="bar_outpatient_predicted",
                )
            else:
                st.caption("No Outpatient predicted data for this range/filter.")

with tab3:
    top_for_default = (
        predict_top_by_dosage_form_range(
            forecast_dict,
            selected_pred_start,
            selected_pred_end,
            dosage_form_filter=selected_dosage_form,
            patient_filter=selected_patient_filter,
            top_n=top_n_per_form,
        )
        if selected_pred_start and selected_pred_end
        else pd.DataFrame()
    )
    med_options = {
        f"{code} — {info['Medicine_Name']} ({info['Dosage_Form']} · {info['Default_Patient_Type']})": code
        for code, info in forecast_dict.items()
    }
    default_code = (
        top_for_default["Item Code"].iloc[0]
        if not top_for_default.empty
        else next(iter(forecast_dict))
    )
    default_label = next(
        (k for k, v in med_options.items() if v == default_code),
        next(iter(med_options)),
    )

    chosen_label = st.selectbox(
        "Select Medicine to Inspect",
        options=list(med_options.keys()),
        index=list(med_options.keys()).index(default_label),
        key="sb_inspect_med",
    )
    chosen_code = med_options[chosen_label]
    info = forecast_dict[chosen_code]

    st.markdown('<hr class="bold-divider">', unsafe_allow_html=True)
    st.markdown("#### Hospital Priority, Patient Type & VEN Policy Settings")
    p1, p2, p3, p4, p5 = st.columns(5)
    pt_choices = ["Inpatient", "Outpatient"]
    default_pt = info["Default_Patient_Type"] if info["Default_Patient_Type"] in pt_choices else "Outpatient"
    with p1:
        selected_pt_type = st.selectbox(
            "Patient Type",
            options=pt_choices,
            index=pt_choices.index(default_pt),
            key="sb_med_pt_type",
        )
    ven_options = list(VEN_DEFAULT_Z.keys())
    with p2:
        selected_ven = st.selectbox(
            "VEN Classification",
            options=ven_options,
            index=ven_options.index(info["Default_VEN"]),
            key="sb_med_ven",
        )
    service_options = list(SERVICE_WEIGHTS.keys())
    default_srv = info["Default_Service"] if info["Default_Service"] in service_options else service_options[-1]
    with p3:
        selected_service = st.selectbox(
            "Hospital Service Priority",
            options=service_options,
            index=service_options.index(default_srv),
            key="sb_med_service",
        )
    care_options = [
        "Inpatient & ER Priority",
        "Balanced (Inpatient + Outpatient)",
        "Outpatient / General",
    ]
    default_care_idx = care_options.index(info["Default_Care"]) if info["Default_Care"] in care_options else 1
    with p4:
        selected_care = st.selectbox(
            "Patient Care Focus",
            options=care_options,
            index=default_care_idx,
            key="sb_med_care",
        )
    default_floor = 30 if "Vital" in selected_ven else (15 if selected_pt_type == "Inpatient" else 5)
    with p5:
        min_emergency_floor = st.number_input(
            "Minimum Emergency Floor (Units)",
            min_value=0,
            max_value=5000,
            value=default_floor,
            step=5,
            key="ni_med_floor",
        )

    u1, u2 = st.columns(2)
    with u1:
        unit_price_php = st.number_input(
            "Unit Price (₱)",
            min_value=0.0,
            max_value=500000.0,
            value=float(info["Default_Price"]),
            step=5.0,
            key="ni_med_price",
        )
    with u2:
        st.text_input(
            "Dosage Risk Tier (Auto)",
            value=f"{info['Dosage_Form']} · {info['Dosage_Risk_Tier']}",
            disabled=True,
            key="ti_med_dosage_risk",
        )

    is_prio_item = "Vital" in selected_ven
    inpatient_prio_mult = 1.15 if selected_pt_type == "Inpatient" else 1.00

    if is_prio_item:
        effective_z = max(base_z_score, 3.09)
    elif "Essential" in selected_ven:
        effective_z = max(base_z_score, 2.33 if "Inpatient" in selected_care else 2.05)
    else:
        effective_z = base_z_score

    service_mult = SERVICE_WEIGHTS[selected_service]
    care_mult = (
        1.15 if selected_care == "Inpatient & ER Priority"
        else (1.05 if "Balanced" in selected_care else 1.0)
    ) * inpatient_prio_mult
    inpatient_share = 0.75 if selected_pt_type == "Inpatient" else 0.25

    fc_plot = info["Forecast"][info["Forecast"]["Month_Period"] > cutoff_period].copy()
    if selected_pred_start and selected_pred_end:
        range_fc = fc_plot[
            (fc_plot["Month_Str"] >= selected_pred_start)
            & (fc_plot["Month_Str"] <= selected_pred_end)
        ]
        if not range_fc.empty:
            base_pred_unit = float(range_fc["Predicted_Consumption"].sum())
            surge_adjusted_unit = (
                base_pred_unit
                * inpatient_prio_mult
                * (1.0 + (surge_uplift_pct / 100.0) * (outbreak_prob_pct / 100.0))
            )
            rounded_val = int(round(surge_adjusted_unit))
            unit_label = "unit" if rounded_val == 1 else "units"
            pred_need_text = f"{rounded_val:,} {unit_label}"
        else:
            pred_need_text = "N/A"
    else:
        pred_need_text = "N/A"

    hist_plot = info["History"].copy()
    hist_plot["Units"] = hist_plot["Consumption"]

    pred_fc = fc_plot.reset_index(drop=True)
    if not pred_fc.empty and selected_pred_start and selected_pred_end:
        sel_fc = pred_fc[
            (pred_fc["Month_Str"] >= selected_pred_start)
            & (pred_fc["Month_Str"] <= selected_pred_end)
        ]["Predicted_Consumption"].values
        window_fc = sel_fc if len(sel_fc) > 0 else np.zeros(1)
    else:
        window_fc = np.zeros(1)

    eff_months = max(1, mc_horizon_months)
    window_demand = float(np.sum(window_fc)) * service_mult * care_mult
    monthly_mean = window_demand / float(max(1, len(window_fc)))
    monthly_std = info["Demand_Std"] * (1.0 + (surge_uplift_pct / 100.0) * 0.5)

    daily_demand = monthly_mean / 30.0
    daily_demand_std = monthly_std / np.sqrt(30.0)
    var_term = max(
        0.0,
        (avg_lead_days * (daily_demand_std**2))
        + (((daily_demand * eff_months) ** 2) * (std_lead_days**2)),
    )
    shrinkage_factor = 1.0 - (shrinkage_rate_pct / 100.0)
    safe_shrinkage = max(0.01, shrinkage_factor)

    raw_safety_stock = max(min_emergency_floor, np.ceil(effective_z * np.sqrt(var_term)))
    safety_stock = int(np.ceil(raw_safety_stock / safe_shrinkage))
    rop = int(max(min_emergency_floor, np.ceil((daily_demand * avg_lead_days * eff_months + safety_stock) / safe_shrinkage)))
    priority_ringfence = int(np.ceil(rop * inpatient_share))

    inflation_mult = 1.0 + (annual_inflation_pct / 100.0) * (float(eff_months) / 12.0)
    full_order_units = max(0.0, window_demand + safety_stock - priority_ringfence * 0.25)
    required_budget_php = full_order_units * unit_price_php * inflation_mult

    half_year_cap_php = (monthly_mean * 6.0 * unit_price_php) * 0.50 * (float(eff_months) / 6.0)
    is_exempt_from_cap = exempt_prio_from_cap and (is_prio_item or selected_pt_type == "Inpatient")

    if enforce_half_year_cap and not is_exempt_from_cap and unit_price_php > 0:
        affordable_units = half_year_cap_php / (unit_price_php * inflation_mult)
        effective_order_units = min(full_order_units, max(0.0, affordable_units))
        budget_note = "Capped by 50% Half-Year Budget"
    else:
        effective_order_units = full_order_units
        budget_note = "Exempt (Inpatient/Vital)" if (enforce_half_year_cap and is_exempt_from_cap) else "Full Order Target"

    starting_inv = int(round(effective_order_units + safety_stock))

    if selected_pred_start:
        start_period = pd.Period(selected_pred_start, freq="M")
    else:
        start_period = cutoff_period + 1
    start_stock_dt = start_period.to_timestamp(how="start")
    end_period = start_period + (eff_months - 1)
    end_stock_dt = end_period.to_timestamp(how="end")

    total_window_days = max(1.0, float(eff_months) * 30.0)
    units_to_rop = max(0.0, float(starting_inv - rop))
    if window_demand > 0:
        days_until_rop = (units_to_rop / window_demand) * total_window_days
    else:
        days_until_rop = total_window_days
    days_until_rop = max(0.0, min(total_window_days, days_until_rop))
    reorder_dt = start_stock_dt + pd.Timedelta(days=int(round(days_until_rop)))

    start_stock_date_str = start_stock_dt.strftime("%b %d, %Y")
    reorder_date_str = reorder_dt.strftime("%b %d, %Y")

    np.random.seed(42)
    sim_monthly = np.maximum(0.0, np.random.normal(monthly_mean, monthly_std, (n_sims, eff_months)))
    outbreak_draws = np.random.rand(n_sims) < (outbreak_prob_pct / 100.0)
    surge_factors = np.where(outbreak_draws, 1.0 + (surge_uplift_pct / 100.0), 1.0)
    total_sim_demand = np.sum(sim_monthly, axis=1) * surge_factors

    sim_lt = np.maximum(1.0, np.random.normal(avg_lead_days, std_lead_days, n_sims))
    delay_extra = np.maximum(0.0, (sim_lt - 7.0) * 0.05 * (total_sim_demand / float(eff_months)))
    total_sim_demand = total_sim_demand + delay_extra

    sim_shrink = np.clip(
        np.random.normal(shrinkage_rate_pct / 100.0, max(0.005, (shrinkage_rate_pct / 100.0) * 0.35), n_sims),
        0.0,
        0.99,
    )
    usable_starting_inv = starting_inv * (1.0 - sim_shrink)

    outcomes = usable_starting_inv - total_sim_demand
    stockout_risk = float(np.mean(outcomes < 0) * 100)

    shelf_ratio = max(1.0, shelf_life_months / float(eff_months))
    expiry_horizon_demand = total_sim_demand * shelf_ratio
    expiry_mask = outcomes > (starting_inv * 0.5)
    overstock_risk = float(np.mean(expiry_mask) * 100)
    projected_expired_units = int(round(np.mean(np.maximum(0.0, starting_inv - expiry_horizon_demand))))
    balanced_cushion = max(0.0, 100.0 - stockout_risk - overstock_risk)
    model_acc_pct = max(0.0, min(100.0, 100.0 - info["MAPE"]))

    window_label = _format_mc_window_with_year(eff_months)
    window_short_label = (
        f"{start_stock_dt.strftime('%b')} – {end_stock_dt.strftime('%b %Y')}"
        if start_period != end_period
        else start_stock_dt.strftime("%b %Y")
    )
    window_range_label = f"{start_period} to {end_period}"

    st.markdown('<hr class="bold-divider">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title">Best Forecast Formula</div>
                <div class="dash-card-value">{info['Best_Model']}</div>
                <div class="dash-card-sub">{selected_pt_type} | Priority Z: {effective_z:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title">Past Forecast Error (MAPE)</div>
                <div class="dash-card-value">{info['MAPE']:.2f}%</div>
                <div class="dash-card-sub">Lower percentage means closer fit</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title">Surge-Aware Need ({_date_text(pred_range_label)})</div>
                <div class="dash-card-value">{pred_need_text}</div>
                <div class="dash-card-sub">Adj. {_date_text(window_label)} Demand: {window_demand:,.0f} units</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_ts = px.line(
        hist_plot,
        x="Date",
        y="Units",
        markers=True,
        title=f"Historical Monthly Consumption: {chosen_label}",
        labels={"Units": "Units Consumed", "Date": "Month"},
        color_discrete_sequence=["#198754"],
    )
    st.plotly_chart(
        style_chart_theme(fig_ts, height=355, top_margin=78, title_y=0.95, date_x_axis=True),
        width="stretch",
        key="chart_med_ts_hist_only",
    )

    st.markdown('<hr class="bold-divider">', unsafe_allow_html=True)
    st.markdown(
        f"<div class='sec-title'>{_date_text(window_label)} Stock Risk Summary, Priority Reserve & Inflation-Adjusted Budget</div>",
        unsafe_allow_html=True,
    )

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title">Extra Backup Stock (Safety Stock)</div>
                <div class="dash-card-value">{safety_stock:,} units</div>
                <div class="dash-card-sub">+{shrinkage_rate_pct:.1f}% Stock Loss &amp; Wastage Buffer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title">Reorder Level (ROP)</div>
                <div class="dash-card-value">{rop:,} units</div>
                <div class="dash-card-sub">Est. Reorder Date: {_date_text(f"~{reorder_date_str}")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title" style="color:#dc3545;">{selected_pt_type} Reserve</div>
                <div class="dash-card-value" style="color:#dc3545;">{priority_ringfence:,} units</div>
                <div class="dash-card-sub">Ring-fenced ({selected_pt_type})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b4:
        st.markdown(
            f"""
            <div class="dash-card">
                <div class="dash-card-title">Required Budget (w/ Inflation)</div>
                <div class="dash-card-value">₱{required_budget_php:,.0f}</div>
                <div class="dash-card-sub">{budget_note} (+{annual_inflation_pct:.1f}%/yr)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.plotly_chart(
            make_ring_gauge(model_acc_pct, "Model Accuracy"),
            width="stretch",
            key="gauge_model_acc",
        )
    with g2:
        st.plotly_chart(
            make_ring_gauge(stockout_risk, "Chance of Running Out"),
            width="stretch",
            key="gauge_stockout",
        )
    with g3:
        st.plotly_chart(
            make_ring_gauge(overstock_risk, "Chance of Expiry / Excess"),
            width="stretch",
            key="gauge_overstock",
        )
    with g4:
        st.plotly_chart(
            make_ring_gauge(balanced_cushion, "Balanced Cushion"),
            width="stretch",
            key="gauge_cushion",
        )

    st.caption(
        f"Estimated unused/expired stock over {shelf_life_months}-month shelf-life window: ~{projected_expired_units:,} units. · Start Stock: {starting_inv:,} units ({start_stock_date_str}) · Est. Reorder Timing: ~{reorder_date_str} (ROP: {rop:,} units). (Color scale: Green 100%–67%, Yellow 66%–34%, Red 33%–0%)"
    )

    st.markdown(
        render_monte_carlo_summary_table(
            window_short_label=window_short_label,
            window_range_label=window_range_label,
            chosen_code=chosen_code,
            med_name=info["Medicine_Name"],
            dosage_form=info["Dosage_Form"],
            patient_type=selected_pt_type,
            safety_stock=safety_stock,
            shrinkage_pct=shrinkage_rate_pct,
            rop=rop,
            priority_reserve=priority_ringfence,
            required_budget=required_budget_php,
            inflation_pct=annual_inflation_pct,
            stockout_risk=stockout_risk,
            overstock_risk=overstock_risk,
            balanced_cushion=balanced_cushion,
            reorder_date_str=reorder_date_str,
            start_stock_date_str=start_stock_date_str,
            starting_inv=starting_inv,
        ),
        unsafe_allow_html=True,
    )

    fig_mc, timeline_bullets = build_combined_monte_carlo_reorder_chart(
        total_sim_demand=total_sim_demand,
        window_label=window_label,
        chosen_code=chosen_code,
        med_name=info["Medicine_Name"],
        selected_pt_type=selected_pt_type,
        start_period=start_period,
        eff_months=eff_months,
        monthly_mean=monthly_mean,
        starting_inv=starting_inv,
        rop=rop,
        start_stock_date_str=start_stock_date_str,
        reorder_date_str=reorder_date_str,
    )
    chart_col, status_col = st.columns([4.2, 1.3])
    with chart_col:
        st.plotly_chart(
            fig_mc,
            width="stretch",
            key="chart_mc_combined_reorder",
        )
    with status_col:
        st.markdown(
            "<div style='padding-top:70px; font-size:0.8rem; color:#111111; line-height:1.65;'>"
            "<div style='font-weight:700; margin-bottom:6px;'>Stock Timeline Status (Right Side)</div>"
            + "".join(f"<div style='margin-bottom:4px;'>{item}</div>" for item in timeline_bullets)
            + "</div>",
            unsafe_allow_html=True,
        )

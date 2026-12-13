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

# Strict Palette: Green (#198754), Dark Green (#0f5132), Yellow (#ffc107), Red (#dc3545), White (#ffffff), Black (#111111)
st.markdown(
    """
    <style>
        .stApp {
            background-color: #ffffff;
            color: #111111;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 2px solid #0f5132;
            color: #111111;
        }
        .dash-card {
            background-color: #ffffff;
            border: 1px solid #198754;
            border-radius: 12px;
            padding: 20px 22px;
            margin-top: 6px;
            margin-bottom: 16px;
            color: #111111;
        }
        .dash-card-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #0f5132;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }
        .dash-card-value {
            font-size: 1.5rem;
            font-weight: 800;
            color: #111111;
            line-height: 1.2;
        }
        .dash-card-sub {
            font-size: 0.8rem;
            color: #111111;
            margin-top: 4px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 18px;
            padding: 6px 12px 8px 12px;
            margin-bottom: 8px;
            border-bottom: 2px solid #198754;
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
            border-bottom: 3px solid #ffc107 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

CSV_FILENAME = "CNPH_Official_Datas.csv"

# Only Green, Dark Green, Yellow, Red
PALETTE = ["#198754", "#0f5132", "#ffc107", "#dc3545"]

MODEL_COLORS = {
    "ARIMA": "#198754",
    "Exponential Smoothing": "#0f5132",
    "Moving Average": "#ffc107",
}

PATIENT_COLORS = {
    "Inpatient": "#198754",
    "Hemodialysis": "#dc3545",
    "Outpatient": "#ffc107",
}

SERVICE_WEIGHTS = {
    "Hemodialysis / Renal Care (Priority)": 1.22,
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

PATIENT_TYPE_OPTIONS = [
    "All Patients",
    "Inpatient",
    "Hemodialysis",
    "Outpatient",
]


def _clean_text_series(series: pd.Series, fallback: str = "UNSPECIFIED") -> pd.Series:
    cleaned = series.fillna(fallback).astype(str).str.strip()
    cleaned = cleaned.replace({"": fallback, "nan": fallback, "NaN": fallback, "None": fallback, "none": fallback})
    return cleaned


def normalize_dosage_form(med_name: str, dosage_form: str) -> str:
    """Standardize duplicate/buggy dosage forms and fix Unspecified D5050 -> I.V. FLUID."""
    med_low = str(med_name).strip().lower()
    raw = str(dosage_form).strip()
    low = raw.lower()

    # Fix Unspecified D5050 -> I.V. FLUID
    if "d5050" in med_low or "d50/50" in med_low or "dextrose 50%" in med_low:
        return "I.V. FLUID"

    if low in ("", "nan", "none", "unspecified", "n/a"):
        if any(k in med_low for k in ["d5lr", "d5nss", "pnss", "plrs", "d5w", "d10w", "iv fluid", "saline", "lactated ringer"]):
            return "I.V. FLUID"
        return "UNSPECIFIED"

    # Merge case & variant duplicates reported in Top 10 Consumed
    if "pre-filled" in low or "prefilled" in low:
        return "PRE-FILLED SYRINGE"
    if "50ml/vial" in low or low == "vial" or "vial" in low:
        return "VIAL"
    if "respule" in low:
        return "RESPULE"
    if low == "bag" or "iv bag" in low or "infusion bag" in low:
        return "BAG"
    if "rapihaler" in low:
        return "RAPIHALER"
    if "effervescent" in low:
        return "EFFERVESCENT TABLET"
    if "chewable" in low:
        return "CHEWABLE TABLET"
    if "softgel" in low:
        return "SOFTGEL CAPSULE"
    if low in ("piece", "pieces", "pc", "pcs"):
        return "PIECE"
    if low == "solution" or "oral solution" in low:
        return "SOLUTION"
    if any(k in low for k in ["iv fluid", "i.v fluid", "i.v. fluid", "infusion"]):
        return "I.V. FLUID"

    return raw.upper()


def is_hemodialysis_med(med_name: str, dosage_form: str) -> bool:
    text = f"{med_name} {dosage_form}".lower()
    hemo_keywords = [
        "hemodialysis", "haemodialysis", "dialysis", "renal", "epoetin",
        "erythropoietin", "bicarbonate", "acid concentrate", "iron sucrose",
        "sevelamer", "calcium acetate", "calcitriol", "heparin",
    ]
    return any(k in text for k in hemo_keywords)


def classify_patient_type(med_name: str, dosage_form: str) -> str:
    """Strictly separate Hemodialysis, Inpatient, and Outpatient."""
    if is_hemodialysis_med(med_name, dosage_form):
        return "Hemodialysis"

    text = f"{med_name} {dosage_form}".lower()
    inpatient_markers = [
        "vial", "ampoule", "ampule", "i.v", "iv ", "intravenous", "infusion",
        "injection", "inj", "nebul", "respule", "icu", "ward", "dextrose",
        "normal saline", "lactated ringer", "dopamine", "d5050",
        "norepinephrine", "epinephrine", "atropine", "tetanus", "rabies",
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
        "lactated ringer", "oxygen", "d5050",
    ]
    inpatient_keywords = [
        "vial", "ampoule", "ampule", "i.v", "iv", "intravenous", "infusion",
        "injection", "inj", "respule", "icu", "ward",
    ]

    if patient_type == "Hemodialysis":
        ven = "Vital (V - Never Stockout)"
        service = "Hemodialysis / Renal Care (Priority)"
        care_focus = "Hemodialysis Priority"
        est_price = 850.0
    elif any(k in text for k in vital_keywords):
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
        return True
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


def predict_top_by_dosage_form(
    forecast_dict: dict,
    target_month_str: str,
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
        fc_sub = info["Forecast"][info["Forecast"]["Month_Str"] == target_month_str]
        if not fc_sub.empty:
            pred_val = float(fc_sub["Predicted_Consumption"].iloc[0])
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


def build_combined_patient_series(
    monthly_df: pd.DataFrame,
    forecast_dict: dict,
    cutoff_period: pd.Period,
    patient_filter: str = "All Patients",
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
) -> pd.DataFrame:
    """Single combined historical + predicted monthly consumption dataset grouped per Patient Type."""
    hist_sub = monthly_df.copy()
    if dosage_form_filter != "All Dosage Forms (Grouped)":
        hist_sub = hist_sub[hist_sub["Dosage_Form"] == dosage_form_filter]
    if patient_filter != "All Patients":
        hist_sub = hist_sub[hist_sub["Patient_Type"] == patient_filter]

    hist_agg = (
        hist_sub.groupby(["Month_Start", "Patient_Type"], as_index=False)["Qty."]
        .sum()
        .rename(columns={"Month_Start": "Date", "Qty.": "Units"})
    )
    hist_agg["Stage"] = "Consumed (Historical)"

    fc_rows = []
    for _, info in forecast_dict.items():
        if dosage_form_filter != "All Dosage Forms (Grouped)" and info["Dosage_Form"] != dosage_form_filter:
            continue
        if patient_filter != "All Patients" and info["Default_Patient_Type"] != patient_filter:
            continue
        f_sub = info["Forecast"][info["Forecast"]["Month_Period"] > cutoff_period].head(12)
        for _, r in f_sub.iterrows():
            fc_rows.append(
                {
                    "Date": r["Date"],
                    "Patient_Type": info["Default_Patient_Type"],
                    "Units": float(r["Predicted_Consumption"]),
                    "Stage": "Predicted (Forecast)",
                }
            )

    if fc_rows:
        fc_agg = (
            pd.DataFrame(fc_rows)
            .groupby(["Date", "Patient_Type", "Stage"], as_index=False)["Units"]
            .sum()
        )
        return pd.concat([hist_agg, fc_agg], ignore_index=True)

    return hist_agg


def build_model_comparison_for_month(
    forecast_dict: dict,
    target_month_str: str,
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
        fc_sub = info["Forecast"][info["Forecast"]["Month_Str"] == target_month_str]
        if not fc_sub.empty:
            pred_val = float(fc_sub["Predicted_Consumption"].iloc[0])
            if pred_val <= 0:
                continue
            ma_acc = round(max(0.0, min(100.0, 100.0 - info["MA_MAPE"])), 1)
            es_acc = round(max(0.0, min(100.0, 100.0 - info["ES_MAPE"])), 1)
            arima_acc = round(max(0.0, min(100.0, 100.0 - info["ARIMA_MAPE"])), 1)
            rows.append(
                {
                    "Item Code": code,
                    "Medicine_Name": info["Medicine_Name"],
                    "Dosage_Form": info["Dosage_Form"],
                    "Patient_Type": info["Default_Patient_Type"],
                    "_sort_consumption": round(pred_val, 1),
                    "MA MAPE (%)": info["MA_MAPE"],
                    "MA Accuracy (%)": ma_acc,
                    "ES MAPE (%)": info["ES_MAPE"],
                    "ES Accuracy (%)": es_acc,
                    "ARIMA MAPE (%)": info["ARIMA_MAPE"],
                    "ARIMA Accuracy (%)": arima_acc,
                    "Best_Model": info["Best_Model"],
                }
            )

    df_comp = pd.DataFrame(rows)
    if df_comp.empty:
        return df_comp

    if dosage_form_filter == "All Dosage Forms (Grouped)":
        df_comp = (
            df_comp.sort_values(["Dosage_Form", "_sort_consumption"], ascending=[True, False])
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
            "MA MAPE (%)",
            "MA Accuracy (%)",
            "ES MAPE (%)",
            "ES Accuracy (%)",
            "ARIMA MAPE (%)",
            "ARIMA Accuracy (%)",
            "Best_Model",
        ]
        return df_comp[cols].reset_index(drop=True)

    df_comp = (
        df_comp.sort_values("_sort_consumption", ascending=False)
        .head(top_n)
        .drop(columns=["_sort_consumption"])
        .reset_index(drop=True)
    )
    df_comp.insert(0, "Rank", df_comp.index + 1)
    return df_comp


def make_ring_gauge(pct_value: float, title: str, color: str) -> go.Figure:
    val = max(0.0, min(100.0, float(pct_value)))
    fig = go.Figure(
        data=[
            go.Pie(
                values=[val, 100.0 - val],
                hole=0.72,
                sort=False,
                direction="clockwise",
                marker=dict(colors=[color, "#ffffff"], line=dict(color="#111111", width=1)),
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
        margin=dict(t=36, b=8, l=8, r=8),
        height=175,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def style_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#111111"),
        title_font=dict(color="#111111"),
        legend=dict(font=dict(color="#111111")),
        xaxis=dict(gridcolor="#e5e5e5", zerolinecolor="#111111", tickfont=dict(color="#111111"), title_font=dict(color="#111111")),
        yaxis=dict(gridcolor="#e5e5e5", zerolinecolor="#111111", tickfont=dict(color="#111111"), title_font=dict(color="#111111")),
        margin=dict(t=46, b=36, l=24, r=24),
    )
    return fig


st.markdown(
    """
    <div class="dash-card" style="border-left: 6px solid #0f5132;">
        <div style="font-size:1.5rem; font-weight:800; color:#0f5132;">
            Camarines Norte Provincial Hospital (CNPH) Pharmacy Consumption &amp; Demand Predictor
        </div>
        <div style="font-size:0.88rem; color:#111111; margin-top:4px;">
            Monthly consumption by dosage form &amp; separated patient type (Inpatient, Hemodialysis, Outpatient), multi-model forecasting, and Monte Carlo simulation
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

st.sidebar.header("Selection & Simulation Controls")
selected_hist_month = st.sidebar.selectbox(
    "Past Month to View (Consumed)",
    options=available_hist_months,
    index=len(available_hist_months) - 1,
    help="Pick a recorded month to see top consumed medicines by dosage form and patient type.",
    key="sb_hist_month",
)

if not available_pred_months:
    st.sidebar.warning(f"No forecast months available after {cutoff_period}.")
    selected_pred_month = None
else:
    selected_pred_month = st.sidebar.selectbox(
        f"Future Month to Forecast (After {cutoff_period})",
        options=available_pred_months,
        index=0,
        help="Pick an upcoming month to see predicted medicine demand.",
        key="sb_pred_month",
    )

st.sidebar.divider()
st.sidebar.markdown("### Patient Type & Dosage Form Filters")
selected_patient_filter = st.sidebar.selectbox(
    "Patient Category (Separated)",
    options=PATIENT_TYPE_OPTIONS,
    index=0,
    help="Inpatient and Hemodialysis are strictly separated from Outpatient.",
    key="sb_patient_filter",
)
selected_dosage_form = st.sidebar.selectbox(
    "Dosage Form Category",
    options=dosage_form_options,
    index=0,
    help="Group by all dosage forms or filter to a specific dosage form (e.g., VIAL, I.V. FLUID, TABLET).",
    key="sb_dosage_form",
)

suggested_top_n = 20 if any(w in selected_dosage_form.lower() for w in ["i.v", "iv", "fluid"]) else 10
top_n_per_form = st.sidebar.slider(
    "Top N per Dosage Form",
    min_value=1,
    max_value=30,
    value=suggested_top_n,
    step=1,
    help="Set how many top medicines to show per dosage form (e.g., Top 20 for I.V. Fluids, Top 10 for others).",
    key="sl_top_n",
)

st.sidebar.divider()
st.sidebar.markdown("### Seasonal / Outbreak Surge Scenario")
surge_uplift_pct = st.sidebar.slider(
    "Seasonal / Outbreak Demand Spike (%)",
    0,
    150,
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
st.sidebar.markdown("### Monte Carlo Simulation")
mc_horizon_months = st.sidebar.selectbox(
    "Monte Carlo Forecast Window (Months)",
    options=[1, 3, 6, 12],
    index=1,
    format_func=lambda m: "1 Month (Per Month)" if m == 1 else f"{m} Months",
    help="Choose 1 Month (Per Month) or multi-month window for stockout & buffer simulation.",
    key="sb_mc_horizon",
)
n_sims = st.sidebar.slider(
    "Number of 'What-If' Scenarios",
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
    "Base Safety Stock Z-Score",
    1.0,
    3.09,
    1.65,
    step=0.05,
    key="sl_base_z",
)

st.sidebar.divider()
st.sidebar.markdown("### Operational & Budget Risks")
shrinkage_rate_pct = st.sidebar.slider(
    "Supply Shrinkage & Defect Rate (%)",
    0.0,
    25.0,
    3.5,
    step=0.5,
    help="Combined loss from Damaged delivery, Returned & Recalled batches, Empty Vials, and Rejected Fluids.",
    key="sl_shrinkage",
)
shelf_life_months = st.sidebar.slider(
    "Shelf-Life / Expiry Window (Months)",
    3,
    36,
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
    "Prioritize Inpatient & Hemodialysis (Exempt from Budget Cap)",
    value=True,
    key="cb_exempt_cap",
)

form_tag = "By Dosage Form" if selected_dosage_form == "All Dosage Forms (Grouped)" else selected_dosage_form
patient_tag = selected_patient_filter

pred_tab_label = (
    f"Predicted Top {top_n_per_form} · {patient_tag} · {form_tag} ({selected_pred_month})"
    if selected_pred_month
    else "Predicted Top (Unavailable)"
)
tab1, tab2, tab3 = st.tabs(
    [
        f"Top {top_n_per_form} Consumed · {patient_tag} · {form_tag} ({selected_hist_month})",
        pred_tab_label,
        "Specific Medicine Forecast & Stockout Risk",
    ]
)

combined_pt_df = build_combined_patient_series(
    monthly_df,
    forecast_dict,
    cutoff_period=cutoff_period,
    patient_filter=selected_patient_filter,
    dosage_form_filter=selected_dosage_form,
)

with tab1:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader(f"Combined Consumed & Predicted Trend per Patient Type ({form_tag})")
    if not combined_pt_df.empty:
        fig_combined_1 = px.line(
            combined_pt_df,
            x="Date",
            y="Units",
            color="Patient_Type",
            line_dash="Stage",
            markers=True,
            color_discrete_map=PATIENT_COLORS,
            title="Monthly Consumption (Consumed vs. Predicted) per Patient Type",
            labels={"Units": "Total Units", "Date": "Month", "Patient_Type": "Patient Type"},
        )
        st.plotly_chart(
            style_chart_theme(fig_combined_1, height=340),
            width="stretch",
            key="chart_combined_pt_tab1",
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader(
        f"Top {top_n_per_form} Consumed Medicines ({patient_tag} · {form_tag}) in {selected_hist_month}"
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
            f"No recorded consumption (> 0 units) for {selected_hist_month} under `{patient_tag}` and `{form_tag}`. "
            "If a category has no data in this month, 0 units were dispensed/logged in the CSV."
        )
    else:
        st.dataframe(top_hist, width="stretch", hide_index=True, key="df_top_hist")
    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    if not selected_pred_month:
        st.info(f"No future months available after {cutoff_period}.")
    else:
        st.markdown('<div class="dash-card">', unsafe_allow_html=True)
        st.subheader(f"Combined Consumed & Predicted Trend per Patient Type ({form_tag})")
        if not combined_pt_df.empty:
            fig_combined_2 = px.line(
                combined_pt_df,
                x="Date",
                y="Units",
                color="Patient_Type",
                line_dash="Stage",
                markers=True,
                color_discrete_map=PATIENT_COLORS,
                title="Monthly Consumption (Consumed vs. Predicted) per Patient Type",
                labels={"Units": "Total Units", "Date": "Month", "Patient_Type": "Patient Type"},
            )
            st.plotly_chart(
                style_chart_theme(fig_combined_2, height=340),
                width="stretch",
                key="chart_combined_pt_tab2",
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="dash-card">', unsafe_allow_html=True)
        st.subheader(
            f"Model Comparison of Predicted Medicines · {patient_tag} · {form_tag} ({selected_pred_month})"
        )
        model_comp_df = build_model_comparison_for_month(
            forecast_dict,
            selected_pred_month,
            dosage_form_filter=selected_dosage_form,
            patient_filter=selected_patient_filter,
            top_n=top_n_per_form,
        )
        if model_comp_df.empty:
            st.info("No model comparison records with > 0 predicted units for this target month and filter.")
        else:
            st.dataframe(
                model_comp_df,
                width="stretch",
                hide_index=True,
                key="df_model_comp",
                column_config={
                    "MA Accuracy (%)": st.column_config.ProgressColumn(
                        "MA Accuracy (%)",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    ),
                    "ES Accuracy (%)": st.column_config.ProgressColumn(
                        "ES Accuracy (%)",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    ),
                    "ARIMA Accuracy (%)": st.column_config.ProgressColumn(
                        "ARIMA Accuracy (%)",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    ),
                },
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="dash-card">', unsafe_allow_html=True)
        st.subheader(
            f"Predicted Top {top_n_per_form} Medicines to Consume · {patient_tag} · {form_tag} ({selected_pred_month})"
        )
        top_pred = predict_top_by_dosage_form(
            forecast_dict,
            selected_pred_month,
            dosage_form_filter=selected_dosage_form,
            patient_filter=selected_patient_filter,
            top_n=top_n_per_form,
        )
        if top_pred.empty:
            st.info("Target month has no predicted items (> 0 units) for this filter.")
        else:
            st.dataframe(top_pred, width="stretch", hide_index=True, key="df_top_pred")
        st.markdown("</div>", unsafe_allow_html=True)

with tab3:
    top_for_default = (
        predict_top_by_dosage_form(
            forecast_dict,
            selected_pred_month,
            dosage_form_filter=selected_dosage_form,
            patient_filter=selected_patient_filter,
            top_n=top_n_per_form,
        )
        if selected_pred_month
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

    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    chosen_label = st.selectbox(
        "Select Medicine to Inspect",
        options=list(med_options.keys()),
        index=list(med_options.keys()).index(default_label),
        key="sb_inspect_med",
    )
    chosen_code = med_options[chosen_label]
    info = forecast_dict[chosen_code]

    st.markdown("#### Hospital Priority, Patient Type & VEN Policy Settings")
    p1, p2, p3, p4, p5 = st.columns(5)
    pt_choices = ["Inpatient", "Hemodialysis", "Outpatient"]
    with p1:
        selected_pt_type = st.selectbox(
            "Patient Type",
            options=pt_choices,
            index=pt_choices.index(info["Default_Patient_Type"]),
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
    with p3:
        selected_service = st.selectbox(
            "Hospital Service Priority",
            options=service_options,
            index=service_options.index(info["Default_Service"]),
            key="sb_med_service",
        )
    care_options = [
        "Hemodialysis Priority",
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
    default_floor = 30 if selected_pt_type == "Hemodialysis" or "Vital" in selected_ven else (15 if selected_pt_type == "Inpatient" else 5)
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

    is_prio_item = (
        selected_pt_type == "Hemodialysis"
        or "Hemodialysis" in selected_service
        or "Vital" in selected_ven
    )
    inpatient_prio_mult = 1.20 if selected_pt_type == "Hemodialysis" else (1.15 if selected_pt_type == "Inpatient" else 1.00)

    if is_prio_item:
        effective_z = 3.09
    elif "Essential" in selected_ven:
        effective_z = max(base_z_score, 2.33 if "Inpatient" in selected_care else 2.05)
    else:
        effective_z = base_z_score

    service_mult = SERVICE_WEIGHTS[selected_service]
    care_mult = (
        1.18 if selected_care == "Hemodialysis Priority"
        else (1.15 if selected_care == "Inpatient & ER Priority" else (1.05 if "Balanced" in selected_care else 1.0))
    ) * inpatient_prio_mult
    inpatient_share = 0.85 if selected_pt_type == "Hemodialysis" else (0.75 if selected_pt_type == "Inpatient" else 0.25)

    if selected_pred_month:
        pred_target_val = info["Forecast"].loc[
            info["Forecast"]["Month_Str"] == selected_pred_month, "Predicted_Consumption"
        ].values
        if len(pred_target_val):
            base_pred_unit = float(pred_target_val[0])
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
    hist_plot["Series"] = "Historical"
    hist_plot["Units"] = hist_plot["Consumption"]

    fc_plot = info["Forecast"][info["Forecast"]["Month_Period"] > cutoff_period].copy()
    fc_plot["Series"] = "Forecast"
    fc_plot["Units"] = fc_plot["Predicted_Consumption"]

    combined_plot = pd.concat(
        [hist_plot[["Date", "Units", "Series"]], fc_plot[["Date", "Units", "Series"]]],
        ignore_index=True,
    )

    pred_fc = fc_plot.reset_index(drop=True)
    if not pred_fc.empty and selected_pred_month:
        start_idx_matches = pred_fc.index[pred_fc["Month_Str"] == selected_pred_month].tolist()
        start_idx = start_idx_matches[0] if start_idx_matches else 0
        window_fc = pred_fc.iloc[start_idx : start_idx + mc_horizon_months]["Predicted_Consumption"].values
        if len(window_fc) < mc_horizon_months:
            pad_val = float(window_fc[-1]) if len(window_fc) > 0 else 0.0
            window_fc = np.pad(window_fc, (0, mc_horizon_months - len(window_fc)), constant_values=pad_val)
    else:
        window_fc = np.zeros(mc_horizon_months)

    window_demand = float(np.sum(window_fc)) * service_mult * care_mult
    monthly_mean = window_demand / float(mc_horizon_months)
    monthly_std = info["Demand_Std"] * (1.0 + (surge_uplift_pct / 100.0) * 0.5)

    daily_demand = monthly_mean / 30.0
    daily_demand_std = monthly_std / np.sqrt(30.0)
    var_term = max(
        0.0,
        (avg_lead_days * (daily_demand_std**2))
        + (((daily_demand * mc_horizon_months) ** 2) * (std_lead_days**2)),
    )
    shrinkage_factor = 1.0 - (shrinkage_rate_pct / 100.0)
    safe_shrinkage = max(0.50, shrinkage_factor)

    raw_safety_stock = max(min_emergency_floor, np.ceil(effective_z * np.sqrt(var_term)))
    safety_stock = int(np.ceil(raw_safety_stock / safe_shrinkage))
    rop = int(max(min_emergency_floor, np.ceil((daily_demand * avg_lead_days * mc_horizon_months + safety_stock) / safe_shrinkage)))
    priority_ringfence = int(np.ceil(rop * inpatient_share))

    inflation_mult = 1.0 + (annual_inflation_pct / 100.0) * (float(mc_horizon_months) / 12.0)
    full_order_units = max(0.0, window_demand + safety_stock - priority_ringfence * 0.25)
    required_budget_php = full_order_units * unit_price_php * inflation_mult

    half_year_cap_php = (monthly_mean * 6.0 * unit_price_php) * 0.50 * (float(mc_horizon_months) / 6.0)
    is_exempt_from_cap = exempt_prio_from_cap and (is_prio_item or selected_pt_type in ("Inpatient", "Hemodialysis"))

    if enforce_half_year_cap and not is_exempt_from_cap and unit_price_php > 0:
        affordable_units = half_year_cap_php / (unit_price_php * inflation_mult)
        effective_order_units = min(full_order_units, max(0.0, affordable_units))
        budget_note = "Capped by 50% Half-Year Budget"
    else:
        effective_order_units = full_order_units
        budget_note = "Exempt (Inpatient/Hemo/Vital)" if (enforce_half_year_cap and is_exempt_from_cap) else "Full Order Target"

    starting_inv = int(round(effective_order_units + safety_stock))

    np.random.seed(42)
    sim_monthly = np.maximum(0.0, np.random.normal(monthly_mean, monthly_std, (n_sims, mc_horizon_months)))
    outbreak_draws = np.random.rand(n_sims) < (outbreak_prob_pct / 100.0)
    surge_factors = np.where(outbreak_draws, 1.0 + (surge_uplift_pct / 100.0), 1.0)
    total_sim_demand = np.sum(sim_monthly, axis=1) * surge_factors

    sim_lt = np.maximum(1.0, np.random.normal(avg_lead_days, std_lead_days, n_sims))
    delay_extra = np.maximum(0.0, (sim_lt - 7.0) * 0.05 * (total_sim_demand / float(mc_horizon_months)))
    total_sim_demand = total_sim_demand + delay_extra

    sim_shrink = np.clip(
        np.random.normal(shrinkage_rate_pct / 100.0, max(0.005, (shrinkage_rate_pct / 100.0) * 0.35), n_sims),
        0.0,
        0.50,
    )
    usable_starting_inv = starting_inv * (1.0 - sim_shrink)

    outcomes = usable_starting_inv - total_sim_demand
    stockout_risk = float(np.mean(outcomes < 0) * 100)

    shelf_ratio = max(1.0, shelf_life_months / float(mc_horizon_months))
    expiry_horizon_demand = total_sim_demand * shelf_ratio
    expiry_mask = outcomes > (starting_inv * 0.5)
    overstock_risk = float(np.mean(expiry_mask) * 100)
    projected_expired_units = int(round(np.mean(np.maximum(0.0, starting_inv - expiry_horizon_demand))))
    balanced_cushion = max(0.0, 100.0 - stockout_risk - overstock_risk)
    model_acc_pct = max(0.0, min(100.0, 100.0 - info["MAPE"]))

    window_label = "1-Month" if mc_horizon_months == 1 else f"{mc_horizon_months}-Month"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="dash-card" style="margin-bottom:10px;">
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
            <div class="dash-card" style="margin-bottom:10px;">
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
            <div class="dash-card" style="margin-bottom:10px;">
                <div class="dash-card-title">Surge-Aware Need ({selected_pred_month or 'N/A'})</div>
                <div class="dash-card-value">{pred_need_text}</div>
                <div class="dash-card-sub">Adj. {window_label} Demand: {window_demand:,.0f} units</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_ts = px.line(
        combined_plot,
        x="Date",
        y="Units",
        color="Series",
        markers=True,
        color_discrete_map={"Historical": "#198754", "Forecast": "#dc3545"},
        title=f"Historical vs. Forecasted Monthly Consumption: {chosen_label}",
    )
    st.plotly_chart(
        style_chart_theme(fig_ts, height=330),
        width="stretch",
        key="chart_med_ts",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader(f"{window_label} Stock Risk Summary, Priority Reserve & Inflation-Adjusted Budget")

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown(
            f"""
            <div class="dash-card" style="margin-bottom:12px;">
                <div class="dash-card-title">Extra Backup Stock (Safety Stock)</div>
                <div class="dash-card-value">{safety_stock:,} units</div>
                <div class="dash-card-sub">+{shrinkage_rate_pct:.1f}% Shrinkage Buffer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"""
            <div class="dash-card" style="margin-bottom:12px;">
                <div class="dash-card-title">Reorder Level (ROP)</div>
                <div class="dash-card-value">{rop:,} units</div>
                <div class="dash-card-sub">{selected_service}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f"""
            <div class="dash-card" style="margin-bottom:12px; border-color:#dc3545;">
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
            <div class="dash-card" style="margin-bottom:12px;">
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
            make_ring_gauge(model_acc_pct, "Model Accuracy", "#198754"),
            width="stretch",
            key="gauge_model_acc",
        )
    with g2:
        st.plotly_chart(
            make_ring_gauge(stockout_risk, "Chance of Running Out", "#dc3545"),
            width="stretch",
            key="gauge_stockout",
        )
    with g3:
        st.plotly_chart(
            make_ring_gauge(overstock_risk, "Chance of Expiry / Excess", "#ffc107"),
            width="stretch",
            key="gauge_overstock",
        )
    with g4:
        st.plotly_chart(
            make_ring_gauge(balanced_cushion, "Balanced Cushion", "#0f5132"),
            width="stretch",
            key="gauge_cushion",
        )

    st.caption(
        f"Estimated unused/expired stock over {shelf_life_months}-month shelf-life window: ~{projected_expired_units:,} units."
    )

    fig_mc = go.Figure()
    fig_mc.add_trace(
        go.Histogram(
            x=total_sim_demand,
            nbinsx=45,
            name=f"Simulated {window_label} Demand",
            marker_color="#198754",
        )
    )
    fig_mc.add_vline(
        x=rop,
        line_dash="dot",
        line_color="#dc3545",
        annotation_text=f"Reorder Level ({rop:,})",
        annotation_position="top left",
        annotation_font_color="#111111",
    )
    fig_mc.add_vline(
        x=starting_inv,
        line_dash="dash",
        line_color="#ffc107",
        line_width=3,
        annotation_text=f"Starting Stock ({starting_inv:,})",
        annotation_position="top right",
        annotation_font_color="#111111",
    )
    fig_mc.update_layout(
        title=f"Simulated {window_label} Demand Distribution ('What-If' Surge, Delay, Shrinkage & Budget Runs)",
        xaxis_title=f"Simulated {window_label} Demand (Units)",
        yaxis_title="Number of Scenarios",
    )
    st.plotly_chart(
        style_chart_theme(fig_mc, height=340),
        width="stretch",
        key="chart_mc_hist",
    )
    st.markdown("</div>", unsafe_allow_html=True)

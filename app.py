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

# CNPH Logo Palette (Lightened): Hospital Green (#198754 / #005a2b), Crimson Red (#c82333), Soft Sage Tints
st.markdown(
    """
    <style>
        .stApp {
            background-color: #f4f7f5;
            color: #1a2e22;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ebf2ed 0%, #dfece3 100%);
            border-right: 1px solid #c5d6ca;
        }
        .dash-card {
            background-color: #ffffff;
            border: 1px solid #dce7df;
            border-radius: 14px;
            padding: 20px 22px;
            box-shadow: 0 2px 10px rgba(25, 135, 84, 0.04);
            margin-top: 6px;
            margin-bottom: 16px;
        }
        .dash-card-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #546e5e;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }
        .dash-card-value {
            font-size: 1.5rem;
            font-weight: 800;
            color: #13291c;
            line-height: 1.2;
        }
        .dash-card-sub {
            font-size: 0.8rem;
            color: #607a6a;
            margin-top: 4px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 18px;
            padding: 6px 12px 8px 12px;
            margin-bottom: 8px;
            border-bottom: 1px solid #dce7df;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            padding: 10px 20px;
            color: #3f5c4a;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: transparent !important;
            background-color: transparent !important;
            color: #146c43 !important;
            font-weight: 700 !important;
            border: none !important;
            border-bottom: none !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: transparent !important;
            height: 0px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

CSV_FILENAME = "CNPH_Official_Datas.csv"

PALETTE = ["#198754", "#dc3545", "#2ea069", "#e35d6a", "#0f683e", "#6c757d"]

MODEL_COLORS = {
    "ARIMA": "#82ccfa",
    "Exponential Smoothing": "#0069c8",
    "Moving Average": "#ffaba9",
}

SERVICE_WEIGHTS = {
    "Emergency, Trauma & Animal Bite (ABTC)": 1.20,
    "Inpatient Wards, ICU & Surgery": 1.15,
    "OB-Gyne & Pediatrics": 1.10,
    "General & Outpatient": 1.00,
}

VEN_DEFAULT_Z = {
    "Vital (V - Never Stockout)": 3.09,      # ~99.9% service target
    "Essential (E - High Priority)": 2.33,    # ~99.0% service target
    "Non-Essential (N - Standard)": 1.65,     # ~95.0% service target
}

PATIENT_TYPE_OPTIONS = [
    "All (Inpatient & Outpatient)",
    "Inpatient (Naka-confine - Priority)",
    "Outpatient (Lumabas / Bumibili)",
]


def _clean_text_series(series: pd.Series, fallback: str = "Unspecified") -> pd.Series:
    cleaned = series.fillna(fallback).astype(str).str.strip()
    cleaned = cleaned.replace({"": fallback, "nan": fallback, "NaN": fallback, "None": fallback})
    return cleaned


def classify_patient_type(med_name: str, dosage_form: str) -> str:
    """Classify medicine as Inpatient (admitted/ward/ER) or Outpatient (discharge/take-home/clinic)."""
    text = f"{med_name} {dosage_form}".lower()
    inpatient_markers = [
        "vial", "ampoule", "ampule", "iv", "intravenous", "infusion",
        "injection", "inj", "nebul", "icu", "ward", "dextrose",
        "normal saline", "lactated ringer", "heparin", "dopamine",
        "norepinephrine", "epinephrine", "atropine", "tetanus", "rabies",
    ]
    if any(k in text for k in inpatient_markers):
        return "Inpatient"
    return "Outpatient"


def auto_classify_medicine(med_name: str, dosage_form: str) -> tuple[str, str, str, str]:
    """Infer default VEN tier, primary hospital service, inpatient priority, and patient type."""
    text = f"{med_name} {dosage_form}".lower()
    patient_type = classify_patient_type(med_name, dosage_form)

    vital_keywords = [
        "rabies", "vaccine", "tetanus", "epinephrine", "adrenaline",
        "insulin", "heparin", "atropine", "dopamine", "norepinephrine",
        "antivenom", "anti-venom", "immunoglobulin", "dextrose", "normal saline",
        "lactated ringer", "oxygen",
    ]
    inpatient_keywords = [
        "vial", "ampoule", "ampule", "iv", "intravenous", "infusion",
        "injection", "inj", "nebul", "icu", "ward",
    ]

    if any(k in text for k in vital_keywords):
        ven = "Vital (V - Never Stockout)"
        service = (
            "Emergency, Trauma & Animal Bite (ABTC)"
            if any(w in text for w in ["rabies", "tetanus", "epinephrine", "antivenom"])
            else "Inpatient Wards, ICU & Surgery"
        )
        care_focus = "Inpatient & ER Priority"
    elif any(k in text for k in inpatient_keywords) or patient_type == "Inpatient":
        ven = "Essential (E - High Priority)"
        service = "Inpatient Wards, ICU & Surgery"
        care_focus = "Inpatient & ER Priority"
    else:
        ven = "Essential (E - High Priority)"
        service = "General & Outpatient"
        care_focus = "Outpatient / General"

    return ven, service, care_focus, patient_type


def _matches_patient_filter(patient_type: str, patient_filter: str) -> bool:
    if patient_filter == "All (Inpatient & Outpatient)":
        return True
    if patient_filter.startswith("Inpatient"):
        return patient_type == "Inpatient"
    if patient_filter.startswith("Outpatient"):
        return patient_type == "Outpatient"
    return True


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

    # Normalize Month / YYYY-MM period strings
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
    df["Medicine_Name"] = _clean_text_series(df["Medicine_Name"], "Unknown Medicine")
    df["Dosage_Form"] = _clean_text_series(df["Dosage_Form"], "Unspecified")
    df["Status"] = _clean_text_series(df["Status"], "N/A")
    df["Patient_Type"] = [
        classify_patient_type(m, d)
        for m, d in zip(df["Medicine_Name"], df["Dosage_Form"])
    ]

    # Latest metadata per Item Code so each (Item Code, Month_Period) is strictly unique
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
    monthly_df["Medicine_Name"] = _clean_text_series(monthly_df["Medicine_Name"], "Unknown Medicine")
    monthly_df["Dosage_Form"] = _clean_text_series(monthly_df["Dosage_Form"], "Unspecified")
    monthly_df["Status"] = _clean_text_series(monthly_df["Status"], "N/A")
    monthly_df["Patient_Type"] = _clean_text_series(monthly_df["Patient_Type"], "Outpatient")
    return monthly_df


def get_top_by_dosage_form(
    monthly_df: pd.DataFrame,
    target_month_str: str,
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
    patient_filter: str = "All (Inpatient & Outpatient)",
    top_n: int = 10,
) -> pd.DataFrame:
    sub = monthly_df[monthly_df["Month_Str"] == target_month_str].copy()
    if dosage_form_filter != "All Dosage Forms (Grouped)":
        sub = sub[sub["Dosage_Form"] == dosage_form_filter].copy()

    mask = sub["Patient_Type"].apply(lambda pt: _matches_patient_filter(pt, patient_filter))
    sub = sub[mask].copy()

    # Per-medicine aggregation & sorting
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

        # Use up to the most recent 12 months as the training window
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

        default_ven, default_service, default_care, default_patient_type = auto_classify_medicine(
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
    patient_filter: str = "All (Inpatient & Outpatient)",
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


def build_model_comparison_for_month(
    forecast_dict: dict,
    target_month_str: str,
    dosage_form_filter: str = "All Dosage Forms (Grouped)",
    patient_filter: str = "All (Inpatient & Outpatient)",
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
                marker=dict(colors=[color, "#e2e8f0"]),
                textinfo="none",
                hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{val:.1f}%</b>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color="#13291c"),
        showarrow=False,
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=13, color="#1a2e22")),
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
        font=dict(color="#1a2e22"),
        xaxis=dict(gridcolor="#eef3ef", zerolinecolor="#cbd5e1"),
        yaxis=dict(gridcolor="#eef3ef", zerolinecolor="#cbd5e1"),
        margin=dict(t=46, b=36, l=24, r=24),
    )
    return fig


st.markdown(
    """
    <div class="dash-card" style="border-left: 6px solid #198754;">
        <div style="font-size:1.5rem; font-weight:800; color:#146c43;">
            Camarines Norte Provincial Hospital (CNPH) Pharmacy Consumption &amp; Demand Predictor
        </div>
        <div style="font-size:0.88rem; color:#546e5e; margin-top:4px;">
            Monthly consumption tracking by dosage form &amp; patient type, multi-model forecasting, inpatient priority, and outbreak-aware Monte Carlo risk simulation
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

resolved_path = resolve_csv_path(CSV_FILENAME)
uploaded_csv = None
if resolved_path is None:
    st.warning(f"Could not find `{CSV_FILENAME}` automatically. Upload the CSV file below to continue.")
    uploaded_csv = st.file_uploader("Upload Pharmacy Consumption CSV", type=["csv"])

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
available_dosage_forms = sorted(_clean_text_series(monthly_df["Dosage_Form"], "Unspecified").unique().tolist())
dosage_form_options = ["All Dosage Forms (Grouped)"] + available_dosage_forms

# Only allow months strictly after both the latest historical month AND the current real-world month
fc_sample = next(iter(forecast_dict.values()))["Forecast"]
future_only_df = fc_sample[fc_sample["Month_Period"] > cutoff_period]
available_pred_months = sorted(future_only_df["Month_Str"].dropna().unique().tolist())

st.sidebar.header("Selection & Simulation Controls")
selected_hist_month = st.sidebar.selectbox(
    "Past Month to View (Consumed)",
    options=available_hist_months,
    index=len(available_hist_months) - 1,
    help="Pick a recorded month to see top consumed medicines by dosage form and patient type.",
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
    )

st.sidebar.divider()
st.sidebar.markdown("### Patient Type & Dosage Form Filters")
selected_patient_filter = st.sidebar.selectbox(
    "Patient Category (Inpatient vs. Outpatient)",
    options=PATIENT_TYPE_OPTIONS,
    index=0,
    help="Inpatient = naka-confine sa hospital (priority); Outpatient = nakalabas na o bumibili sa pharmacy.",
)
selected_dosage_form = st.sidebar.selectbox(
    "Dosage Form Category",
    options=dosage_form_options,
    index=0,
    help="Group by all dosage forms or filter to a specific dosage form (e.g., VIAL, TABLET, CAPSULE).",
)
top_n_per_form = st.sidebar.slider(
    "Top N per Dosage Form",
    min_value=1,
    max_value=30,
    value=10,
    step=1,
    help="Set how many top medicines to show per dosage form (e.g., 8 for vials, 20 for meds).",
)

st.sidebar.divider()
st.sidebar.markdown("### Seasonal / Outbreak Surge Scenario")
st.sidebar.caption("Simulate disease spikes or seasonal surges beyond historical consumption.")

surge_uplift_pct = st.sidebar.slider(
    "Seasonal / Outbreak Demand Spike (%)",
    0,
    150,
    25,
    step=5,
    help="Extra percentage demand during seasonal illness or outbreak spikes (e.g., dengue, flu, animal bites).",
)
outbreak_prob_pct = st.sidebar.slider(
    "Likelihood of Outbreak / Spike (%)",
    0,
    100,
    30,
    step=5,
    help="Percentage of simulated scenarios where a seasonal spike occurs over the next 3 months.",
)

st.sidebar.divider()
st.sidebar.markdown("### Monte Carlo Simulation")
st.sidebar.subheader("Stock Risk & Buffer Settings (Next 3 Months)")
st.sidebar.caption("Adjust these to test how delivery delays, VEN priority, and safety cushions affect stock.")

n_sims = st.sidebar.slider(
    "Number of 'What-If' Scenarios",
    1000,
    30000,
    10000,
    step=1000,
    help="How many random demand and delivery scenarios the system simulates. 10,000 is recommended.",
)
avg_lead_days = st.sidebar.slider(
    "Usual Delivery Time (Days)",
    1.0,
    21.0,
    5.0,
    step=0.5,
    help="Average number of days it takes for a restock order to arrive after ordering.",
)
std_lead_days = st.sidebar.slider(
    "Delivery Delay Variation (Days)",
    0.5,
    7.0,
    1.5,
    step=0.5,
    help="How much arrival times can bounce around (early or late) compared to the usual delivery time.",
)
base_z_score = st.sidebar.slider(
    "Base Safety Stock Z-Score (Non-Essential / General)",
    1.0,
    2.58,
    1.65,
    step=0.05,
    help="Baseline buffer factor used when not overridden by Vital or Inpatient priority rules.",
)

form_tag = "By Dosage Form" if selected_dosage_form == "All Dosage Forms (Grouped)" else selected_dosage_form
patient_tag = (
    "All Patients"
    if selected_patient_filter == "All (Inpatient & Outpatient)"
    else ("Inpatient Priority" if selected_patient_filter.startswith("Inpatient") else "Outpatient")
)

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

with tab1:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader(
        f"Top {top_n_per_form} Consumed Medicines ({patient_tag} · {form_tag}) in {selected_hist_month}"
    )
    if selected_patient_filter.startswith("Inpatient"):
        st.caption("Prioritized view: Naka-confine / Inpatient medicines sorted per medicine by consumption.")
    elif selected_patient_filter.startswith("Outpatient"):
        st.caption("Outpatient view: Nakalabas na / take-home medicines sorted per medicine by consumption.")

    top_hist = get_top_by_dosage_form(
        monthly_df,
        selected_hist_month,
        dosage_form_filter=selected_dosage_form,
        patient_filter=selected_patient_filter,
        top_n=top_n_per_form,
    )
    if top_hist.empty:
        st.info("No consumption records found for this month, patient category, and dosage form selection.")
    else:
        st.dataframe(top_hist, width="stretch", hide_index=True)
        if selected_dosage_form == "All Dosage Forms (Grouped)":
            for df_name, grp in top_hist.groupby("Dosage_Form", sort=True):
                fig_grp = px.bar(
                    grp,
                    x="Monthly_Consumption",
                    y="Medicine_Name",
                    orientation="h",
                    color="Item Code",
                    color_discrete_sequence=PALETTE,
                    title=f"Top {len(grp)} {df_name} ({patient_tag}) Dispensed in {selected_hist_month}",
                    labels={"Monthly_Consumption": "Units Dispensed", "Medicine_Name": "Medicine"},
                )
                fig_grp.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(style_chart_theme(fig_grp, height=max(240, 42 * len(grp) + 90)), width="stretch")
        else:
            fig_hist = px.bar(
                top_hist,
                x="Monthly_Consumption",
                y="Medicine_Name",
                orientation="h",
                color="Item Code",
                color_discrete_sequence=PALETTE,
                title=f"Top {len(top_hist)} {selected_dosage_form} ({patient_tag}) Dispensed in {selected_hist_month}",
                labels={"Monthly_Consumption": "Units Dispensed", "Medicine_Name": "Medicine"},
            )
            fig_hist.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(style_chart_theme(fig_hist), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    if not selected_pred_month:
        st.info(f"No future months available after {cutoff_period}.")
    else:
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
            st.info("No model comparison records available for this target month and filter.")
        else:
            st.dataframe(
                model_comp_df,
                width="stretch",
                hide_index=True,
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
            st.info("Target month is outside the forecast horizon or has no items for this filter.")
        else:
            st.dataframe(top_pred, width="stretch", hide_index=True)
            if selected_dosage_form == "All Dosage Forms (Grouped)":
                for df_name, grp in top_pred.groupby("Dosage_Form", sort=True):
                    fig_pgrp = px.bar(
                        grp,
                        x="Predicted_Consumption",
                        y="Medicine_Name",
                        orientation="h",
                        color="Best_Model",
                        color_discrete_map=MODEL_COLORS,
                        title=f"Predicted Top {len(grp)} {df_name} ({patient_tag}) Consumption for {selected_pred_month}",
                        labels={"Predicted_Consumption": "Predicted Units", "Medicine_Name": "Medicine"},
                    )
                    fig_pgrp.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(style_chart_theme(fig_pgrp, height=max(240, 42 * len(grp) + 90)), width="stretch")
            else:
                fig_pred = px.bar(
                    top_pred,
                    x="Predicted_Consumption",
                    y="Medicine_Name",
                    orientation="h",
                    color="Best_Model",
                    color_discrete_map=MODEL_COLORS,
                    title=f"Predicted Top {len(top_pred)} {selected_dosage_form} ({patient_tag}) Consumption for {selected_pred_month}",
                    labels={"Predicted_Consumption": "Predicted Units", "Medicine_Name": "Medicine"},
                )
                fig_pred.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(style_chart_theme(fig_pred), width="stretch")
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
    )
    chosen_code = med_options[chosen_label]
    info = forecast_dict[chosen_code]

    st.markdown("#### Hospital Priority, Patient Type & VEN Policy Settings")
    p1, p2, p3, p4, p5 = st.columns(5)
    pt_choices = ["Inpatient", "Outpatient"]
    with p1:
        selected_pt_type = st.selectbox(
            "Patient Type",
            options=pt_choices,
            index=pt_choices.index(info["Default_Patient_Type"]),
            help="Inpatient = naka-confine (priority); Outpatient = nakalabas na / bumibili sa pharmacy.",
        )
    ven_options = list(VEN_DEFAULT_Z.keys())
    with p2:
        selected_ven = st.selectbox(
            "VEN Classification",
            options=ven_options,
            index=ven_options.index(info["Default_VEN"]),
            help="Vital = cannot run out (e.g., anti-rabies vaccine, life-saving drugs); Essential = core hospital care; Non-Essential = standard/supportive.",
        )
    service_options = list(SERVICE_WEIGHTS.keys())
    with p3:
        selected_service = st.selectbox(
            "Hospital Service Priority",
            options=service_options,
            index=service_options.index(info["Default_Service"]),
            help="Prioritizes medicines tied to active CNPH clinical services.",
        )
    care_options = [
        "Inpatient & ER Priority",
        "Balanced (Inpatient + Outpatient)",
        "Outpatient / General",
    ]
    default_care_idx = 0 if selected_pt_type == "Inpatient" else care_options.index(info["Default_Care"])
    with p4:
        selected_care = st.selectbox(
            "Patient Care Focus",
            options=care_options,
            index=default_care_idx,
            help="Admitted inpatients and emergency patients receive higher stock protection than routine outpatients.",
        )
    default_floor = 25 if "Vital" in selected_ven else (15 if selected_pt_type == "Inpatient" else 5)
    with p5:
        min_emergency_floor = st.number_input(
            "Minimum Emergency Floor (Units)",
            min_value=0,
            max_value=5000,
            value=default_floor,
            step=5,
            help="Minimum reserve threshold so critical items never drop too low even during low-usage months.",
        )

    # Effective Z-score and multipliers from VEN, Service, Patient Type, and Care priority
    inpatient_prio_mult = 1.15 if selected_pt_type == "Inpatient" else 1.00
    if "Vital" in selected_ven:
        effective_z = 3.09
    elif selected_pt_type == "Inpatient" or "Essential" in selected_ven:
        effective_z = max(base_z_score, 2.33 if (selected_pt_type == "Inpatient" or "Inpatient" in selected_care) else 2.05)
    else:
        effective_z = base_z_score

    service_mult = SERVICE_WEIGHTS[selected_service]
    care_mult = (1.15 if selected_care == "Inpatient & ER Priority" else (1.05 if "Balanced" in selected_care else 1.0)) * inpatient_prio_mult
    inpatient_share = 0.75 if selected_pt_type == "Inpatient" else (0.50 if "Balanced" in selected_care else 0.25)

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
        window_fc = pred_fc.iloc[start_idx : start_idx + 3]["Predicted_Consumption"].values
        if len(window_fc) < 3:
            pad_val = float(window_fc[-1]) if len(window_fc) > 0 else 0.0
            window_fc = np.pad(window_fc, (0, 3 - len(window_fc)), constant_values=pad_val)
    else:
        window_fc = np.array([0.0, 0.0, 0.0])

    next_3m_demand = float(np.sum(window_fc)) * service_mult * care_mult
    monthly_mean = next_3m_demand / 3.0
    monthly_std = info["Demand_Std"] * (1.0 + (surge_uplift_pct / 100.0) * 0.5)

    daily_demand = monthly_mean / 30.0
    daily_demand_std = monthly_std / np.sqrt(30.0)
    var_term = max(
        0.0,
        (avg_lead_days * (daily_demand_std**2))
        + (((daily_demand * 3) ** 2) * (std_lead_days**2)),
    )
    safety_stock = int(max(min_emergency_floor, np.ceil(effective_z * np.sqrt(var_term))))
    rop = int(max(min_emergency_floor, np.ceil(daily_demand * avg_lead_days * 3 + safety_stock)))
    inpatient_ringfence = int(np.ceil(rop * inpatient_share))
    starting_inv = int(rop + safety_stock)

    # Monte Carlo simulation incorporating seasonal/outbreak surge shocks + delivery delay
    np.random.seed(42)
    sim_monthly = np.maximum(0.0, np.random.normal(monthly_mean, monthly_std, (n_sims, 3)))
    outbreak_draws = np.random.rand(n_sims) < (outbreak_prob_pct / 100.0)
    surge_factors = np.where(outbreak_draws, 1.0 + (surge_uplift_pct / 100.0), 1.0)
    total_sim_demand = np.sum(sim_monthly, axis=1) * surge_factors

    sim_lt = np.maximum(1.0, np.random.normal(avg_lead_days, std_lead_days, n_sims))
    delay_extra = np.maximum(0.0, (sim_lt - 7.0) * 0.05 * (total_sim_demand / 3.0))
    total_sim_demand = total_sim_demand + delay_extra

    outcomes = starting_inv - total_sim_demand
    stockout_risk = float(np.mean(outcomes < 0) * 100)
    overstock_risk = float(np.mean(outcomes > starting_inv * 0.5) * 100)
    balanced_cushion = max(0.0, 100.0 - stockout_risk - overstock_risk)
    model_acc_pct = max(0.0, min(100.0, 100.0 - info["MAPE"]))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="dash-card" style="margin-bottom:10px; background:#f8fbf9;">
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
            <div class="dash-card" style="margin-bottom:10px; background:#f8fbf9;">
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
            <div class="dash-card" style="margin-bottom:10px; background:#f8fbf9;">
                <div class="dash-card-title">Surge-Aware Need ({selected_pred_month or 'N/A'})</div>
                <div class="dash-card-value">{pred_need_text}</div>
                <div class="dash-card-sub">Adj. 3M Demand: {next_3m_demand:,.0f} units</div>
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
    st.plotly_chart(style_chart_theme(fig_ts, height=330), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.subheader("3-Month Stock Risk Summary, Inpatient Reserve & Buffer Levels")

    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            f"""
            <div class="dash-card" style="margin-bottom:12px; background:#f8fbf9;">
                <div class="dash-card-title">Extra Backup Stock (Safety Stock)</div>
                <div class="dash-card-value">{safety_stock:,} units</div>
                <div class="dash-card-sub">Floor: {min_emergency_floor:,} units</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"""
            <div class="dash-card" style="margin-bottom:12px; background:#f8fbf9;">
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
            <div class="dash-card" style="margin-bottom:12px; background:#fff7f7; border-color:#f5c2c7;">
                <div class="dash-card-title" style="color:#c82333;">Inpatient / Vital Reserve Alert</div>
                <div class="dash-card-value" style="color:#c82333;">{inpatient_ringfence:,} units</div>
                <div class="dash-card-sub">Ring-fence for {selected_pt_type.lower()} care</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.plotly_chart(
            make_ring_gauge(model_acc_pct, "Model Accuracy", "#198754"),
            width="stretch",
        )
    with g2:
        st.plotly_chart(
            make_ring_gauge(stockout_risk, "Chance of Running Out", "#dc3545"),
            width="stretch",
        )
    with g3:
        st.plotly_chart(
            make_ring_gauge(overstock_risk, "Chance of Excess Stock", "#2ea069"),
            width="stretch",
        )
    with g4:
        st.plotly_chart(
            make_ring_gauge(balanced_cushion, "Balanced Cushion", "#0f683e"),
            width="stretch",
        )

    fig_mc = go.Figure()
    fig_mc.add_trace(
        go.Histogram(
            x=total_sim_demand,
            nbinsx=45,
            name="Simulated 3-Month Demand (With Surge)",
            marker_color="#198754",
        )
    )
    fig_mc.add_vline(
        x=rop,
        line_dash="dot",
        line_color="#dc3545",
        annotation_text=f"Reorder Level ({rop:,})",
        annotation_position="top left",
    )
    fig_mc.add_vline(
        x=starting_inv,
        line_dash="dash",
        line_color="#0f683e",
        annotation_text=f"Starting Stock ({starting_inv:,})",
        annotation_position="top right",
    )
    fig_mc.update_layout(
        title="Simulated 3-Month Demand Distribution ('What-If' Outbreak & Delay Runs)",
        xaxis_title="Simulated 3-Month Demand (Units)",
        yaxis_title="Number of Scenarios",
    )
    st.plotly_chart(style_chart_theme(fig_mc, height=340), width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

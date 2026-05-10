import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    from scipy.stats import poisson
except Exception:
    poisson = None

try:
    import plotly.express as px
except Exception:
    px = None

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="Smart-Ttareungyi Ops",
    page_icon="🚲",
    layout="wide",
)

@st.cache_data
def load_data():
    hourly = pd.read_csv(DATA_DIR / "hourly_usage.csv")
    station = pd.read_csv(DATA_DIR / "station_usage.csv")
    station_hour = pd.read_csv(DATA_DIR / "station_hour_usage.csv")
    daily = pd.read_csv(DATA_DIR / "daily_usage.csv")
    age = pd.read_csv(DATA_DIR / "age_group.csv")
    gender = pd.read_csv(DATA_DIR / "gender.csv")
    pass_type = pd.read_csv(DATA_DIR / "pass_type.csv")
    return hourly, station, station_hour, daily, age, gender, pass_type

hourly, station, station_hour, daily, age, gender, pass_type = load_data()

# ---------- constants from actual dataset ----------
TOTAL_ROWS = 1_845_271
TOTAL_STATIONS = 2_770
TOTAL_USAGE = 1_965_139
ROW_MEAN_DURATION = 18.95
WEIGHTED_MEAN_DURATION = 20.03
ROW_MEAN_DISTANCE_M = 1968.60
WEIGHTED_MEAN_DISTANCE_M = 2103.31
LOWEST_HOUR = 4
LOWEST_HOUR_USAGE = 13_135
PEAK_HOUR = 8
PEAK_HOUR_USAGE = 191_119
EVENING_PEAK_HOUR = 18
EVENING_PEAK_USAGE = 174_696
TOTAL_CARBON = 838_570.74
TOTAL_DISTANCE_KM = 3_632_591.80
DAYS_IN_MONTH = 31

# ---------- OM functions ----------
def safe_poisson_shortage(lam: float, current_bikes: int) -> float:
    """P(Demand > current bikes)."""
    lam = max(float(lam), 0.0)
    current_bikes = max(int(current_bikes), 0)
    if poisson is not None:
        return float(1 - poisson.cdf(current_bikes, lam))
    # Normal approximation fallback
    if lam == 0:
        return 0.0
    z = (current_bikes + 0.5 - lam) / math.sqrt(lam)
    return float(1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))


def required_bikes_for_service(lam: float, service_level: float) -> int:
    """Smallest bike stock s satisfying P(Demand <= s) >= service_level."""
    lam = max(float(lam), 0.0)
    service_level = min(max(service_level, 0.5), 0.999)
    if poisson is not None:
        return int(poisson.ppf(service_level, lam))
    return int(math.ceil(lam + 1.65 * math.sqrt(max(lam, 1))))


def queue_metrics(lam: float, avg_duration_min: float, current_bikes: int, target_service_level: float):
    mu = 60 / avg_duration_min if avg_duration_min > 0 else 0
    capacity = current_bikes * mu
    utilization = lam / capacity if capacity > 0 else float("inf")
    shortage_prob = safe_poisson_shortage(lam, current_bikes)
    recommended_bikes = required_bikes_for_service(lam, target_service_level)
    additional_needed = max(0, recommended_bikes - current_bikes)
    return {
        "lambda": lam,
        "mu": mu,
        "capacity": capacity,
        "utilization": utilization,
        "shortage_probability": shortage_prob,
        "recommended_bikes": recommended_bikes,
        "additional_needed": additional_needed,
    }


def exponential_smoothing(series, alpha=0.35):
    values = list(series)
    if not values:
        return 0
    forecast = values[0]
    for actual in values[1:]:
        forecast = alpha * actual + (1 - alpha) * forecast
    return float(forecast)


def greedy_redistribution(demand_need: int, donor_table: pd.DataFrame):
    moves = []
    remaining = int(demand_need)
    for _, row in donor_table.iterrows():
        if remaining <= 0:
            break
        qty = min(int(row["estimated_surplus"]), remaining)
        if qty > 0:
            moves.append({
                "donor_station": row["대여소명"],
                "move_bikes": qty,
                "estimated_hourly_demand": round(float(row["lambda_per_hour"]), 2),
                "logic": "low expected demand donor"
            })
            remaining -= qty
    return pd.DataFrame(moves), remaining

# ---------- UI ----------
st.title("🚲 Smart-Ttareungyi Ops")
st.caption("수요예측 + 대기행렬 + 재배치 최적화 기반 서울시 공공자전거 운영관리 의사결정 도구")

with st.expander("데이터셋 핵심 수치", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총 행 수", f"{TOTAL_ROWS:,}")
    c2.metric("대여소 수", f"{TOTAL_STATIONS:,}")
    c3.metric("총 이용건수", f"{TOTAL_USAGE:,}")
    c4.metric("피크 시간", f"{PEAK_HOUR}:00", f"{PEAK_HOUR_USAGE:,}건")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("평균 이용시간", f"{WEIGHTED_MEAN_DURATION:.2f}분")
    c6.metric("평균 이동거리", f"{WEIGHTED_MEAN_DISTANCE_M/1000:.2f}km")
    c7.metric("총 탄소 절감량", f"{TOTAL_CARBON:,.0f}")
    c8.metric("8시/4시 수요비", f"{PEAK_HOUR_USAGE/LOWEST_HOUR_USAGE:.1f}배")

st.divider()

left, right = st.columns([1, 2])
with left:
    st.subheader("1) 운영 조건 입력")
    selected_hour = st.slider("분석 시간대", 0, 23, 8)
    service_level = st.slider("목표 서비스 수준", 0.80, 0.99, 0.95, 0.01)
    current_bikes = st.number_input("현재 보유 자전거 수", min_value=0, max_value=300, value=20, step=1)
    avg_duration_min = st.number_input("평균 이용시간(분)", min_value=1.0, max_value=90.0, value=WEIGHTED_MEAN_DURATION, step=0.5)

    station_options = station[["대여소번호", "대여소명"]].copy()
    station_options["label"] = station_options["대여소번호"].astype(str) + " | " + station_options["대여소명"]
    default_idx = int(station_options.index[station_options["대여소번호"].eq(2715)][0]) if (station_options["대여소번호"] == 2715).any() else 0
    selected_label = st.selectbox("분석 대여소", station_options["label"], index=default_idx)
    selected_station_id = int(selected_label.split(" | ")[0])

selected_station_name = station.loc[station["대여소번호"] == selected_station_id, "대여소명"].iloc[0]

# Station-hour monthly demand -> average hourly demand per day
row = station_hour[(station_hour["대여소번호"] == selected_station_id) & (station_hour["대여시간"] == selected_hour)]
monthly_hour_usage = int(row["usage"].sum()) if len(row) else 0
lambda_per_hour = monthly_hour_usage / DAYS_IN_MONTH
metrics = queue_metrics(lambda_per_hour, avg_duration_min, current_bikes, service_level)

with right:
    st.subheader("2) 대여소 서비스 수준 진단")
    st.write(f"선택 대여소: **{selected_station_name}** / 분석 시간: **{selected_hour}:00**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("예상 도착률 λ", f"{metrics['lambda']:.2f}건/시간")
    k2.metric("회전율 μ", f"{metrics['mu']:.2f}회/시간/대")
    k3.metric("가동률 ρ", f"{metrics['utilization']:.2f}")
    k4.metric("부족 확률", f"{metrics['shortage_probability']*100:.1f}%")

    if metrics["shortage_probability"] > (1-service_level):
        st.error(f"재배치 필요: 목표 서비스 수준 {service_level:.0%} 기준 추가 {metrics['additional_needed']}대 권장")
    else:
        st.success("현재 재고로 목표 서비스 수준을 대체로 충족합니다.")

    st.info(
        f"해석: 이 시간대 월간 이용 {monthly_hour_usage:,}건을 31일로 나누어 λ를 추정했습니다. "
        f"목표 서비스 수준 {service_level:.0%}를 만족하려면 최소 {metrics['recommended_bikes']}대가 필요합니다."
    )

st.divider()

st.subheader("3) 시간대별 전체 수요 패턴")
if px:
    fig = px.bar(hourly, x="대여시간", y="usage", text="usage", title="시간대별 이용건수")
    fig.update_traces(texttemplate="%{text:.2s}", textposition="outside")
    fig.update_layout(xaxis_title="대여시간", yaxis_title="이용건수")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.bar_chart(hourly.set_index("대여시간")["usage"])

st.subheader("4) 재배치 추천 엔진")
# Donor candidates = stations with low predicted demand at selected hour and high total usage capacity proxy
current_hour = station_hour[station_hour["대여시간"] == selected_hour].copy()
current_hour["lambda_per_hour"] = current_hour["usage"] / DAYS_IN_MONTH
# Estimate surplus: low demand stations can release bikes; demo assumes operational surplus inversely related to expected demand.
current_hour = current_hour.merge(station[["대여소번호", "usage"]].rename(columns={"usage":"monthly_total_usage"}), on="대여소번호", how="left")
current_hour["estimated_surplus"] = np.maximum(0, np.floor(8 - current_hour["lambda_per_hour"]))
donor_candidates = current_hour[current_hour["대여소번호"] != selected_station_id].sort_values(
    ["estimated_surplus", "lambda_per_hour"], ascending=[False, True]
).head(10)

if metrics["additional_needed"] > 0:
    plan, remaining = greedy_redistribution(metrics["additional_needed"], donor_candidates)
    if not plan.empty:
        st.write("아래는 실제 위치 좌표가 없는 상태에서, 해당 시간대 예상 수요가 낮은 대여소를 공급 후보로 잡은 재배치 추천안입니다.")
        st.dataframe(plan, use_container_width=True)
        if remaining > 0:
            st.warning(f"아직 {remaining}대 부족합니다. 추가 공급 후보 또는 차량 증편이 필요합니다.")
    else:
        st.warning("충분한 공급 후보를 찾지 못했습니다. 실제 앱에서는 실시간 재고 API 또는 좌표 데이터가 필요합니다.")
else:
    st.success("현재 선택 조건에서는 재배치가 필요하지 않습니다.")

st.divider()

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("5) Top 대여소")
    st.dataframe(station.head(15), use_container_width=True)
with col_b:
    st.subheader("6) 이용자 세그먼트")
    if px:
        fig_age = px.pie(age, names="연령대코드", values="이용건수", title="연령대별 이용건수")
        st.plotly_chart(fig_age, use_container_width=True)
    else:
        st.dataframe(age)

st.divider()
st.subheader("7) 운영관리 모델 설명")
st.markdown(
    """
- Forecasting: 시간대·대여소별 과거 이용량으로 다음 시간 수요를 예측합니다.
- Queueing / Service Level: 예상 수요 λ와 현재 자전거 수를 비교해 자전거 부족 확률을 계산합니다.
- Inventory Safety Stock: 목표 서비스 수준을 만족하는 최소 자전거 수를 안전재고로 정의합니다.
- Redistribution Optimization: 부족 대여소와 공급 가능 대여소를 연결해 이동 수량을 추천합니다.

핵심 의사결정 기준:
- 부족 확률이 목표 허용치보다 높으면 재배치 알림 발생
- 목표 서비스 수준 95%라면, P(Demand ≤ Stock) ≥ 0.95가 되도록 최소 자전거 수 산정
"""
)

st.caption("주의: 이 버전은 월별 시간대 이용 데이터 기반의 의사결정 도구 프로토타입입니다. 실제 운영 수준으로 확장하려면 실시간 재고, 대여소 좌표, 차량 용량, 날씨 데이터를 추가하면 됩니다.")

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Sales Forecasting",
    page_icon="📈",
    layout="wide"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
    .main-title {
        font-size: 36px;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 16px;
        color: gray;
        margin-bottom: 25px;
    }
    .card {
        padding: 18px;
        border-radius: 16px;
        background: #ffffff;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.08);
    }
    .small-text {
        color: gray;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# ---------- LOAD DATA + MODEL ----------
df = pd.read_csv("sales_features.csv")   # if your file is in main folder
df["date"] = pd.to_datetime(df["date"])

model = joblib.load("models/sales_model.pkl")

features = [
    "promo", "holiday",
    "year", "month", "day", "day_of_week", "is_weekend",
    "lag_1", "lag_7",
    "rolling_mean_7"
]

# ---------- HEADER ----------
st.markdown('<div class="main-title">📈 Retail Sales Forecasting Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Predict future sales for Store × Item using ML (RandomForest)</div>', unsafe_allow_html=True)

# ---------- SIDEBAR ----------
st.sidebar.header("⚙️ Input Settings")

stores = sorted(df["store_id"].unique())
items = sorted(df["item_id"].unique())

store_id = st.sidebar.selectbox("Select Store", stores)
item_id = st.sidebar.selectbox("Select Item", items)

future_date = st.sidebar.date_input("Select Future Date")

promo = st.sidebar.selectbox("Promo Running?", [0, 1])
holiday = st.sidebar.selectbox("Holiday?", [0, 1])

predict_btn = st.sidebar.button("✅ Predict Sales")

# ---------- MAIN AREA ----------
col1, col2 = st.columns([1.3, 1])

with col1:
    st.markdown("### 📌 Store-Item Sales Trend")

    temp = df[(df["store_id"] == store_id) & (df["item_id"] == item_id)].sort_values("date")

    if temp.empty:
        st.warning("No data found for this Store-Item combination.")
    else:
        last_30 = temp.tail(30)

        st.line_chart(last_30.set_index("date")["sales"])

        st.markdown("### 📋 Recent Data (Last 5 Records)")
        st.dataframe(temp.tail(5)[["date", "store_id", "item_id", "sales", "promo", "holiday"]], use_container_width=True)

with col2:
    st.markdown("### 🔮 Prediction Result")

    if predict_btn:
        temp = df[(df["store_id"] == store_id) & (df["item_id"] == item_id)].sort_values("date")

        if temp.empty:
            st.error("No matching store-item data found.")
        else:
            last_row = temp.iloc[-1]

            row = {
                "promo": promo,
                "holiday": holiday,
                "year": future_date.year,
                "month": future_date.month,
                "day": future_date.day,
                "day_of_week": future_date.weekday(),
                "is_weekend": int(future_date.weekday() >= 5),
                "lag_1": last_row["sales"],
                "lag_7": last_row["lag_7"],
                "rolling_mean_7": last_row["rolling_mean_7"]
            }

            X = pd.DataFrame([row])[features]
            pred = model.predict(X)[0]

            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.metric("✅ Predicted Sales", f"{pred:.2f}")
            st.metric("📌 Last Day Sales (lag_1)", f"{last_row['sales']:.0f}")
            st.metric("📊 Rolling Mean (7 Days)", f"{last_row['rolling_mean_7']:.2f}")

            st.markdown('<div class="small-text">Tip: Try enabling Promo = 1 to see increased predicted sales.</div>',
                        unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.info("Click **Predict Sales ** from sidebar to get output.")

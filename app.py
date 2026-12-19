import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Smartphone Analytics Dashboard",
    page_icon="📱",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("smartphone_price_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("smartphones.csv", encoding="utf-8-sig")

model = load_model()
df = load_data()
schema = joblib.load("schema.pkl")

st.sidebar.title("📱 Smartphone Analytics")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Data Analytics",
     "Price Prediction", "Dataset Explorer"]
)

st.sidebar.divider()
st.sidebar.info("Machine Learning - Random Forest")

# OVERVIEW
if page == "Overview":

    st.title("Smartphone Analytics Dashboard")
    st.write("Smartphone Price Prediction using Machine Learning")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Smartphones", len(df))
    c2.metric("Total Brands", df["brand_name"].nunique())
    c3.metric("Average Price", f"₹{df['price'].mean():,.0f}")
    c4.metric("Maximum Price", f"₹{df['price'].max():,.0f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        brand = df["brand_name"].value_counts().head(10).reset_index()
        brand.columns = ["Brand", "Count"]

        fig = px.bar(
            brand, x="Brand", y="Count",
            color="Brand",
            title="Top 10 Smartphone Brands"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df, x="price", nbins=30,
            title="Price Distribution",
            color_discrete_sequence=["#2563EB"]
        )
        st.plotly_chart(fig, use_container_width=True)

# DATA ANALYTICS
elif page == "Data Analytics":

    st.title("Smartphone Data Analytics")

    brands = st.multiselect(
        "Select Brands",
        sorted(df["brand_name"].dropna().unique())
    )

    filtered = df[df["brand_name"].isin(brands)] if brands else df

    avg = filtered.groupby("brand_name")["price"].mean().reset_index()

    fig = px.bar(
        avg, x="brand_name", y="price",
        color="brand_name",
        title="Average Price by Brand"
    )
    st.plotly_chart(fig, use_container_width=True)

    numeric = df.select_dtypes(include="number").columns.tolist()

    feature = st.selectbox(
        "Select Feature for Comparison",
        [c for c in numeric if c != "price"]
    )

    fig = px.scatter(
        filtered, x=feature, y="price",
        color="brand_name",
        title=f"{feature} vs Price"
    )
    st.plotly_chart(fig, use_container_width=True)

# PRICE PREDICTION
elif page == "Price Prediction":

    st.title("Smartphone Price Prediction")
    st.write("Enter your smartphone specifications.")

    user_input = {}

    with st.form("prediction_form"):

        cols = st.columns(3)

        for i, (feature, details) in enumerate(schema.items()):

            label = feature.replace("_", " ").title()

            with cols[i % 3]:

                if details["type"] == "number":

                    user_input[feature] = st.number_input(
                        label,
                        min_value=float(details["min"]) if "min" in details else None,
                        max_value=float(details["max"]) if "max" in details else None,
                        value=float(details.get("default", 0))
                    )

                else:

                    user_input[feature] = st.selectbox(
                        label, details["choices"]
                    )

        submitted = st.form_submit_button(
            "Predict Smartphone Price",
            use_container_width=True
        )

    if submitted:

        try:
            phone = pd.DataFrame(
                [user_input],
                columns=list(schema.keys())
            )

            prediction = model.predict(phone)[0]

            st.success("Prediction Successful!")

            st.metric(
                "Estimated Smartphone Price",
                f"₹{prediction:,.2f}"
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

# DATASET EXPLORER
elif page == "Dataset Explorer":

    st.title("Smartphone Dataset Explorer")

    search = st.text_input("Search Smartphone Brand or Model")

    result = df

    if search:
        result = df[
            df.astype(str).apply(
                lambda row: row.str.contains(
                    search, case=False, regex=False
                ).any(), axis=1
            )
        ]

    st.write("Total Records:", len(result))

    st.dataframe(result, use_container_width=True)

    st.download_button(
        "Download Dataset",
        result.to_csv(index=False),
        "smartphone_data.csv",
        "text/csv"
    )

st.divider()
st.caption("Smartphone Price Analytics | Machine Learning Dashboard")
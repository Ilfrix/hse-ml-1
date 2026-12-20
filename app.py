import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import joblib

st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Прогноз цены автомобиля")

@st.cache_resource
def load_model(path="model.pkl"):
    return joblib.load(path)

model = load_model("model_ridge_pipeline.pkl")



DATA_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'

@st.cache_data
def load_data(path="df_train.csv"):
    return pd.read_csv(path)

try:
    df = load_data(DATA_URL)
    has_data = True
except Exception:
    has_data = False
    st.warning(f"По ссылке {DATA_URL} датасет не обнаружен - EDA-графики недоступны.")

# ---------- боковая панель ----------
st.sidebar.header("Навигация")
section = st.sidebar.radio("Раздел", ["EDA", "Прогноз (CSV)", "Прогноз (вручную)", "Веса модели"])

if section == "EDA" and has_data:
    st.header("Разведочный анализ данных")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Распределение цены")
        fig, ax = plt.subplots()
        sns.histplot(df["selling_price"], bins=50, kde=True, ax=ax)
        ax.set_xlabel("selling_price")
        st.pyplot(fig)

    with col2:
        st.subheader("Цена по типу топлива")
        fig, ax = plt.subplots()
        sns.boxplot(x="fuel", y="selling_price", data=df, ax=ax)
        ax.tick_params(axis="x", rotation=30)
        st.pyplot(fig)

    st.subheader("Корреляция числовых признаков")
    num_cols = df.select_dtypes(include="number").columns
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)

elif section == "Прогноз (CSV)":
    st.header("📁 Загрузка CSV с признаками")
    uploaded = st.file_uploader("Загрузите CSV", type=["csv"])

    if uploaded is not None:
        data = pd.read_csv(uploaded)
        st.write("Загружено строк:", len(data))
        st.dataframe(data.head())

        if st.button("Сделать прогноз"):
            try:
                preds = model.predict(data)
                data["predicted_price"] = preds
                st.success("Прогноз готов!")
                st.dataframe(data[["predicted_price"]].head(20))
                st.download_button(
                    "Скачать результат",
                    data.to_csv(index=False).encode("utf-8"),
                    "predictions.csv",
                    "text/csv",
                )
            except Exception as e:
                st.error(f"Ошибка при прогнозе: {e}")
                st.info("Убедитесь, что колонки CSV совпадают с признаками модели.")

elif section == "Прогноз (вручную)":
    st.header("Ввод признаков вручную")

    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Название (например, Maruti Swift Dzire VDI)",
                             value="Maruti Swift Dzire VDI")
        year = st.number_input("Год выпуска", min_value=1990, max_value=2025, value=2018)
        km_driven = st.number_input("Пробег, км", min_value=0, value=50000, step=1000)
        engine = st.number_input("Объём двигателя", min_value=0.0, value=1.2, step=0.1)
        max_power = st.number_input("Мощность, л.с.", min_value=0.0, value=80.0, step=1.0)
        mileage = st.number_input("Расход, км/л", min_value=0.0, value=18.0, step=0.1)
    with col2:
        seats = st.selectbox("Мест", [2, 4, 5, 6, 7, 8], index=2)
        torque = st.number_input("Крутящий момент, Нм", min_value=0.0, value=190.0, step=10.0)
        max_torque_rpm = st.number_input("Макс. обороты момента, rpm", min_value=0.0, value=2000.0, step=100.0)
        fuel = st.selectbox("Топливо", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
        seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("Коробка", ["Manual", "Automatic"])
        owner = st.selectbox(
            "Владелец",
            ["First Owner", "Second Owner", "Third Owner",
             "Fourth & Above Owner", "Test Drive Car"],
            index=0,
        )

    if st.button("Предсказать"):
        row = pd.DataFrame([{
            "name": name,
            "year": year, "km_driven": km_driven, "engine": engine,
            "max_power": max_power, "mileage": mileage,
            "seats": seats, "torque": torque, "max_torque_rpm": max_torque_rpm,
            "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
            "owner": owner,
        }])
        try:
            pred = model.predict(row)[0]
            st.success(f"Прогноз цены: **{pred:,.0f}**")
        except Exception as e:
            st.error(f"Ошибка: {e}")
            st.info("Проверьте, что все признаки из модели присутствуют и в том же формате.")

elif section == "Веса модели":
    st.header("Коэффициенты модели")

    if hasattr(model, "named_steps"):
        last_step = list(model.named_steps.values())[-1]
        coefs = last_step.coef_
    else:
        coefs = model.coef_

    try:
        feature_names = model.named_steps["preprocessor"].get_feature_names_out() \
            if "preprocessor" in getattr(model, "named_steps", {}) \
            else None
    except Exception:
        feature_names = None

    if feature_names is None or len(feature_names) != len(coefs):
        feature_names = [f"f{i}" for i in range(len(coefs))]

    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    coef_df = coef_df.sort_values("coef", key=abs, ascending=False).head(30)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x="coef", y="feature", data=coef_df, ax=ax)
    ax.set_title("Топ-30 коэффициентов по модулю")
    st.pyplot(fig)

    st.dataframe(coef_df)
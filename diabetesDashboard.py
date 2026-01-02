import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Diabetes Prediction Dashboard",
    layout="wide"
)

model = joblib.load("diabetesModel.pkl")
preprocessor = joblib.load("preprocessor.pkl")
df = pd.read_csv("diabetes.csv")

FEATURES = [
    f for f in [
        "stab.glu", "ratio", "age", "chol", "hdl", "gender",
        "height", "weight", "frame", "bp.1s", "bp.1d", "waist", "hip", "time.ppn"
    ] if f in df.columns
]
NUMERIC_FEATURES = [f for f in FEATURES if df[f].dtype != 'O']
numeric_df =df.select_dtypes(include=[np.number])

st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Select Page",
    ["Home", "Dataset", "EDA", "Model Accuracy", "Predict Diabetes", "About", "References"]
)

df_clean = df.drop(columns=["bp.2s", "bp.2d", "id", "location"])
essential_cols = [
    "stab.glu", "ratio", "age", "chol", "hdl",
    "height", "weight", "waist", "hip", "time.ppn"
]

df_clean = df_clean.dropna(subset=essential_cols)

if page == "Home":
    st.title("Diabetes Prediction Dashboard")
    st.write("Predict diabetes risk using machine learning.")
    st.image("img/diabetes_pic.jpg", width=700)

    st.write(
        """
        **Project Overview**


        Diabetes adalah kondisi kesehatan kronis yang ditandai dengan tingginya kadar gula dalam darah.
        Kasus diabetes terus meningkat secara global, menjadikan salah satu masalah kesehatan utama  di dunia.
        Menurut Internation Diabetes Federation, pada tahun 2024, terdapat 589 juta orang dewasa
        dari umur 20 hingga 79 tahun yang hidup dengan diabetes. Tidak
        hanya itu, jumlah orang yang hidup dengan diabetes diprediksi akan meningkat menjadi
        853 juta pada tahun 2050.
        Jika tidak ditangani, diabetes dapat menyebabkan komplikasi serius seperti penyakit jantung, kerusakan saraf, gangguan penglihatan, dan masalah ginjal.

        Proyek ini berfokus pada analisa data klinis dan demografis untuk mengidentifikasi
        indikator utama dari risiko diabetes. Dataset yang digunakan
        mencakup beberapa fitur seperti tingkat glukosa, kolestrol, hingga umur. Dataset yang digunakan adalah dataset diabetes dari [Kaggle Diabetes Dataset](https://www.kaggle.com/datasets/imtkaggleteam/diabetes).
        """
    )

    st.write(
        """
        **Objective**

        
        Berdasarkan analisis data dan model, objektif utama dari proyek ini adalah:

        1. Deteksi dini dengan prediksi tingkat risiko diabetes pada seseorang berdasarkan kriteria tertentu.
        2. Identifikasi faktor risiko utama yang berkontribusi terhadap perkembangan diabetes pada seseorang.
        """
    )


elif page == "Dataset":
    st.title("Dataset Overview")
    st.subheader("Raw Data")
    st.dataframe(df)
    st.write(df.shape)

    st.subheader("Cleaned Data")
    st.dataframe(df_clean)
    st.write(df_clean.shape)

    st.subheader("Data Dictionary")
    data_info = {
        "stab.glu": "Stablized glucose level",
        "ratio": "Ratio of waist to hip circumference",
        "age": "Age of the patient",
        "chol": "Cholesterol level",
        "hdl": "High density lipoprotein cholestrol level",
        "gender": "Gender of the patient",
        "height": "Height in cm",
        "weight": "Weight in kg",
        "frame": "Body frame size",
        "bp.1s": "First systolic blood pressure",
        "bp.1d": "First diastolic blood pressure",
        "waist": "Waist circumference",
        "hip": "hybrid insulin peptides",
        "time.ppn": "Partial parenteral nutrition",
        "glyhb": "Glycated hemoglobin"
    }
    st.write(pd.DataFrame.from_dict(data_info, orient="index", columns=["Description"]))

elif page == "EDA":
    st.title("Exploratory Data Analysis (EDA)")

    st.subheader("Summary Statistics")
    st.write(df[NUMERIC_FEATURES].describe())
    st.write(""" 
    **Insights:**
    - Melihat ringkasan statistik dari fitur numerik untuk memahami distribusi data.
    - Mendeteksi adanya outlier atau nilai ekstrim pada fitur tertentu.
             """)

    st.subheader("Distribution")
    feature = st.selectbox("Select Feature", NUMERIC_FEATURES)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df[feature], kde=True, ax=ax)
    st.pyplot(fig)
    st.write(f"""
    **Insights:** Distribusi dari fitur **{feature}** menunjukkan pola tertentu yang dapat membantu dalam memahami karakteristik pada seseorang.
             """)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(15, 10))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", ax=ax, annot=True)
    st.pyplot(fig)
    st.write("""
        **Insights:**
        - Mengetahui korelasi-korelasi antar fitur untuk membantu dalam pemilihan fitur pada model.
        - Fitur dengan korelasi tinggi terhadap target (glybh) dapat menjadi indikator penting pada prediksi risiko diabetes.
        """)


elif page == "Model Accuracy":
    st.title("Model Performance")

    model_choice = st.select_slider(
        "Select Model",
        ["Random Forest", "Decision Tree", "Summary"]
    )

    if model_choice == "Random Forest":
        st.subheader("Random Forest")

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", "93.2%")
        col2.metric("Precision", "94%")
        col3.metric("Recall", "98%")

        st.success("Model dengan performa yang lebih baik.")

    elif model_choice == "Decision Tree":
        st.subheader("Decision Tree")

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", "90.5%")
        col2.metric("Precision", "95%")
        col3.metric("Recall", "94%")

        st.info("Model yang lebih simple, tetapi dengan akurasi yang lebih rendah.")

    else: 
        st.subheader("Model Comparison Summary")

        summary_df = pd.DataFrame({
            "Model": ["Random Forest", "Decision Tree"],
            "Accuracy (%)": [93.2, 90.5],
            "Precision (%)": [94, 95],
            "Recall (%)": [98, 94]
        })

        st.dataframe(summary_df, use_container_width=True)

        st.markdown("""
        ### **Conclusion**
                    
        Random Forest memiliki performa yang lebih baik dibandingkan dengan decision tree.
        """)
    
    st.write(""" 
    **Note:** 
    - Accuracy: Rasio prediksi yang benar dari semua prediksi
    - Precision: Rasio prediksi positif yang benar dari semua prediksi positif
    - Recall: Rasio prediksi positif yang benar""")

elif page == "Predict Diabetes":
    st.title("Predict Diabetes")

    st.sidebar.subheader("Input patient data")
    input_data = {}

    for feature in FEATURES:
        if feature == "gender":
            input_data[feature] = st.sidebar.selectbox(
                feature, ["male", "female"]
            )
        elif feature == "frame":
            input_data[feature] = st.sidebar.selectbox(
                feature, df[feature].dropna().unique() if feature in df.columns else ["medium"]
            )
        else:
            if feature in df.columns:
                input_data[feature] = st.sidebar.slider(
                    feature,
                    float(df[feature].min()),
                    float(df[feature].max()),
                    float(df[feature].mean())
                )
            else:
                input_data[feature] = 0.0

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("Predict"):
            try:
                input_df = pd.DataFrame([input_data])

                if isinstance(model, Pipeline):
                    prediction = model.predict(input_df)[0]

                else:
                    processed = preprocessor.transform(input_df)
                    prediction = model.predict(processed)[0]

                if prediction == 1:
                    st.error("High risk of diabetes")
                else:
                    st.success("Low risk of diabetes")

            except Exception as e:
                st.exception(e)

    with col2:
        st.subheader("Feature Importance")

        try:
            if isinstance(model, Pipeline):
                classifier = model.named_steps.get("classifier", None)
                preproc = model.named_steps.get("preprocessor", None)
            else:
                classifier = model
                preproc = preprocessor

            if classifier is None or not hasattr(classifier, "feature_importances_"):
                st.info("Feature importance not available for this model.")
            else:
                feature_names = preproc.get_feature_names_out()
                feature_names = [
                    name.replace("num__", "").replace("cat__", "")
                    for name in feature_names
                ]

                importance_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": classifier.feature_importances_
                }).sort_values(by="Importance", ascending=False)

                fig, ax = plt.subplots()
                sns.barplot(
                    x="Importance",
                    y="Feature",
                    data=importance_df.head(10),
                    ax=ax
                )
                plt.title("Top Feature Importances")
                st.pyplot(fig)

        except Exception as e:
            st.warning("Feature importance can't be displayed.")
            st.exception(e)


elif page == "About":
    st.title("About Me")
    st.image("img/gitProfile.png", width=200)
    st.write("""
    **Celine Yovela**
             
    Saya adalah seorang mahasiswi di salah satu perguruan tinggi di Indonesia dan mengambil jurusan Computer Science. Saat ini,
             saya memiliki minat besar dalam bidang data science dan machine learning. Saya senang 
             mengeksplor data untuk menambahkan wawasan baru dan membangun model machine learning yang bermanfaat. Saya telah 
             mengikuti kelas Machine Learning & AI di DQLab Academy untuk memperdalam pengetahuan saya. Berikut adalah capstone
             project saya.
             """)
    st.write("""
             Connect with me:
             - [LinkedIn](https://www.linkedin.com/in/celine-y-a78041326/)
             - [GitHub](https://github.com/aRandomUser1107)
             - [Instagram](https://www.instagram.com/celine_yo19/)
             """)
    
elif page == "References":
    st.title("References")
    st.write("""
    - Kaggle Diabetes Dataset: https://www.kaggle.com/datasets/imtkaggleteam/diabetes
    - https://www.alodokter.com/diabetes
    - https://diabetesatlas.org/ 
             """)
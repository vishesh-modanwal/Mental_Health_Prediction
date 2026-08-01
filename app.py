# ==========================================
# IMPORT LIBRARIES
# ==========================================

import streamlit as st
import plotly.express as px
import pandas as pd
import joblib
from PIL import Image

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MentalScore",
    page_icon="assets/mindset.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("CleanDataset/cleaned_data.csv")

model = joblib.load("models/mental_health_knn_pipeline.pkl")


# ==========================================
# DATASET INFORMATION
# ==========================================

total_records = len(df)
total_features = df.shape[1]

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main{
    background-color:#F7F9FC;
}

.hero{
    background:linear-gradient(90deg,#2563EB,#1E40AF);
    padding:35px;
    border-radius:18px;
    color:white;
    text-align:center;
    margin-bottom:25px;
}

.card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 12px rgba(0,0,0,.08);
    text-align:center;
}

.tech{
    background:#EEF4FF;
    border-radius:12px;
    padding:15px;
    text-align:center;
    font-weight:bold;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.title("Best Model")
    
    st.caption("Mental Health Prediction System")

    st.markdown("---")
    
    st.metric(
    label="Dataset",
    value=f"{total_records:,}"
    )

    st.metric(
        label="Features",
        value=total_features
    )

    st.metric(
        label="Algorithm",
        value="Tuned KNN"
    )

    st.metric(
        label="Accuracy",
        value="91.10%"
    )

# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
 
<h1> MindWell AI</h1>

<h3>Mental Health Score Prediction using Machine Learning</h3>


Predict mental health score based on lifestyle,
sleep habits, work-life balance, and stress indicators.
 


""", unsafe_allow_html=True)
# ==========================================
# TABS
# ==========================================

home_tab, dashboard_tab, prediction_tab, model_tab, about_tab = st.tabs(
    [
        "🏠 Home",
        "📊 Dashboard",
        "🤖 Prediction",
        "📈 Model",
        "ℹ️ About"
    ]
)
# ==========================================
# HOME TAB
# ==========================================

 

with home_tab:

    # -------------------------------
    # Hero Banner
    # -------------------------------

    st.write("")

    # -------------------------------
    # Information Cards
    # -------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="📊 Total Records",
            value=f"{total_records:,}"
        )

    with col2:
        st.metric(
            label="🤖 Best Model",
            value="Tuned KNN"
        )

    with col3:
        st.metric(
            label="🎯 Model Accuracy",
            value="91.10%"
        )

    st.divider()

    # -------------------------------
    # About Project
    # -------------------------------

    st.subheader("📖 About the Project")

    st.write("""
    **MindWell AI** is a machine learning application that predicts a student's
    mental health score based on social media usage, lifestyle habits,
    sleep quality, work-life balance, and stress indicators.

    The project follows a complete machine learning pipeline including:
    - Basic Inspection
    - Data Cleaning
    - Exploratory Data Analysis (EDA)
    - Feature Engineering
    - Model Training
    - Hyperparameter Tuning
    - Performance Evaluation
    - Interactive Web Application
    """)

    st.divider()

    # -------------------------------
    # Technologies
    # -------------------------------

    st.subheader("🚀 Technologies Used")

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.info("🐍\n\nPython")

    with c2:
        st.info("📊\n\nPandas")

    with c3:
        st.info("🤖\n\nScikit-Learn")

    with c4:
        st.info("📈\n\nPlotly")

    with c5:
        st.info("🎨\n\nStreamlit")

    st.divider()

    # -------------------------------
    # Features
    # -------------------------------

    st.subheader(" Application Features")

    left, right = st.columns(2)

    with left:

        st.success("Interactive Dashboard")

        st.success("Mental Health Prediction")

        st.success("Exploratory Data Analysis")

        st.success("Model Performance Comparison")

    with right:

        st.success("Modern User Interface")

        st.success("Real-Time Predictions")

        st.success("Data Visualization")

        st.success("Easy to Use")

    st.divider()

    # -------------------------------
    # Dataset Summary
    # -------------------------------

    st.subheader("📊 Dataset Summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Rows", f"{total_records:,}")

    with c2:
        st.metric("Columns", total_features)

    with c3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    st.write("")

    st.dataframe(df.head(), use_container_width=True)

    st.divider()

    # -------------------------------
    # Footer
    # -------------------------------

    st.markdown(
        """
        <div class="footer">

        🧠 <b>MindWell AI</b><br>

        Built with ❤️ using Streamlit | Scikit-Learn | Plotly

        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# DASHBOARD TAB
# ==========================================

 

with dashboard_tab:

    st.header("📊 Interactive Dashboard")
    st.write("Explore the dataset using interactive visualizations.")

    st.divider()

    # =====================================
    # KPI CARDS
    # =====================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            " Total Students",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            " Avg Mental Health",
            round(df["Mental_Health_Score"].mean(),2)
        )

    with col3:
        st.metric(
            " Avg Sleep Hours",
            round(df["Sleep_Hours_Per_Night"].mean(),2)
        )

    with col4:
        st.metric(
            "📱 Avg Social Media",
            round(df["Avg_Daily_Usage_Hours"].mean(),2)
        )

    st.divider()
    
    
    st.subheader(" Age Distribution")

    fig = px.histogram(
        df,
        x="Age",
        color='Age',
        nbins=20,
    )

    fig.update_layout(height=420)

    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader(" Country Distribution")



    country = (
        df["Country"]
        .value_counts()
        .reset_index()
    )

    country.columns = ["Country","Count"]

    fig = px.bar(
        country,
        x="Country",
        y="Count",
        color="Count"
    )

    fig.update_layout(height=450)

    st.plotly_chart(fig, use_container_width=True)



    st.subheader("Sleep Hours Distribution")

    fig = px.histogram(
        df,
        x="Sleep_Hours_Per_Night",
        nbins=150,
        color_discrete_sequence=["#14B8A6"]
    )

    fig.update_layout(height=420)

    st.plotly_chart(fig, use_container_width=True)
    
    
    st.subheader("📱 Social Media Usage")

    fig = px.histogram(
        df, 
        x="Avg_Daily_Usage_Hours", 
        y="Avg_Daily_Usage_Hours",  
        histfunc="avg", 
        color="Gender", 
        barmode="group",
        text_auto=".2f",
        nbins=10
    )

   
    fig.update_traces(textposition="outside")

    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    
    
    
    
    st.subheader("Stress Level Distribution")

    fig = px.histogram(
        df,
        x="Stress_Level",
        color="Gender",
        barmode="group",
        text_auto=".2f",
    )

    fig.update_layout(height=420)
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)
    
    
    st.subheader(" Stress Level by Gender")

    fig = px.sunburst(
        df,
        path=[ "Stress_Level","Gender"]
    )

    fig.update_layout(height=500)

    st.plotly_chart(fig, use_container_width=True)
    
 
        
# ==========================================
# PREDICTION TAB
# ==========================================

with prediction_tab:

    st.header("🤖 Mental Health Score Prediction")
    st.write(
        "Fill in the details below and click **Predict** to estimate the Mental Health Score."
    )

    st.divider()

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.slider("Age", 16, 40, 20)

            study = st.slider("Study Hours", 0.0, 12.0, 5.0)

            usage = st.slider(
                "Average Daily Usage Hours",
                0.0,
                15.0,
                5.0
            )

            unlocks = st.number_input(
                "Daily Unlocks",
                min_value=0,
                value=60
            )

            activity = st.slider(
                "Physical Activity Hours",
                0.0,
                5.0,
                1.5
            )

            sleep = st.slider(
                "Sleep Hours",
                3.0,
                10.0,
                7.0
            )

        with col2:

            gender = st.selectbox(
                "Gender",
                sorted(df["Gender"].unique())
            )

            academic = st.selectbox(
                "Academic Level",
                sorted(df["Academic_Level"].unique())
            )

            platform = st.selectbox(
                "Most Used Platform",
                sorted(df["Most_Used_Platform"].unique())
            )

            purpose = st.selectbox(
                "Purpose of Use",
                sorted(df["Purpose_Of_Use"].unique())
            )

            country = st.selectbox(
                "Country Group",
                sorted(df["Group_country"].unique())
            )

            stress = st.selectbox(
                "Stress Level",
                ["Low", "Medium", "High", "Very High"]
            )

        predict = st.form_submit_button(
            "🔍 Predict Mental Health Score"
        )

    if predict:

        input_df = pd.DataFrame({

            "Age":[age],
            "Study_Hours":[study],
            "Avg_Daily_Usage_Hours":[usage],
            "Daily_Unlocks":[unlocks],
            "Physical_Activity_Hours":[activity],
            "Sleep_Hours_Per_Night":[sleep],

            "Gender":[gender],
            "Academic_Level":[academic],
            "Most_Used_Platform":[platform],
            "Purpose_Of_Use":[purpose],
            "Group_country":[country],

            "Stress_Level":[stress]

        })

        prediction = model.predict(input_df)[0]

        st.divider()

        st.subheader(" Prediction Result")

        st.metric(
            "Mental Health Score",
            f"{prediction:.2f}/10"
        )

        if prediction >= 8:

            st.success(" Excellent Mental Health")

            st.write("""
            - Continue your healthy routine.
            - Maintain your sleep schedule.
            - Stay physically active.
            """)

        elif prediction >= 6:

            st.warning(" Moderate Mental Health")

            st.write("""
        - Reduce screen time.
        - Improve sleep quality.
        - Exercise regularly.
        """)

        else:

            st.error("⚠ Needs Attention")

            st.write("""
        - Prioritize adequate sleep.
        - Practice stress management.
        - Consider speaking with a trusted person or a qualified mental health professional if concerns persist.
        """)
            
            
            
# ==========================================
# MODEL PERFORMANCE TAB
# ==========================================
with model_tab:

    st.header("📈 Model Performance")

    st.write(
        "Inspect the trained machine learning pipeline and understand how predictions are generated."
    )

    st.divider()

    regressor = model.named_steps["regressor"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Algorithm",
            regressor.__class__.__name__
        )

    with col2:
        st.metric(
            "Metric",
            regressor.metric
        )

    with col3:
        st.metric(
            "Neighbors",
            regressor.n_neighbors
        )
        
    st.subheader(" Pipeline Architecture")

    for name, step in model.named_steps.items():

        st.success(f"✅ {name} → {step.__class__.__name__}")
        
        
    preprocessor = model.named_steps["preprocessor"]

    st.subheader(" Data Preprocessing")
    
    for name, transformer, columns in preprocessor.transformers:

        st.info(f"""Pipeline : {name} 
                Columns :{", ".join(columns)}""")
        
        
 
    
    st.subheader("Why KNN?")

    st.info("""
    During model development, multiple regression algorithms were trained and evaluated
    to identify the best-performing model for this dataset.

    The models tested included:
    • Linear Regression
    • Random Forest Regressor
    • XGBoost Regressor
    • K-Nearest Neighbors (KNN) Regressor

    Performance comparison showed that:
    • Linear Regression achieved an R² score of approximately 72%.
    • Random Forest Regressor achieved an R² score between 88% and 88.7%.
    • XGBoost Regressor produced performance similar to Random Forest.
    • The Tuned KNN Regressor achieved the highest R² score of approximately 91.1%.

    Based on these results, the Tuned KNN Regressor was selected as the final model because
    it provided the best predictive performance on the dataset.

    KNN works on a simple and intuitive principle:
    • Predictions are made by finding the most similar neighboring data points.
    • It requires minimal setup compared to many other algorithms.
    • The primary hyperparameters are the number of neighbors (K) and the distance metric.
    • After hyperparameter tuning (K = 2, Manhattan distance, distance weighting), it
    outperformed all other evaluated models.
    """)



# ==========================================
# ABOUT TAB
# ==========================================

# ==========================================
# ABOUT TAB
# ==========================================

with about_tab:

    st.header("About Mental Score Check")

    st.write("""
    **MindWell AI** is an end-to-end Machine Learning application that predicts
    a student's mental health score using behavioral, lifestyle, and academic
    factors.

    The application combines data analysis, feature engineering,
    machine learning, and interactive visualization into one platform.
    """)

    st.divider()

    # --------------------------------------
    # Developer
    # --------------------------------------

    st.subheader(" Developer")

    st.info("""
    **Name:** Vishesh Modanwal

    **Role:**  Data Analyst 

    **Focus Areas:**
    - Machine Learning
    - Data Analytics
    - Artificial Intelligence
    - Streamlit Dashboard Development
    """)

    st.divider()

    # --------------------------------------
    # Dataset
    # --------------------------------------

    st.subheader("📂 Dataset Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Records", f"{len(df):,}")

    with c2:
        st.metric("Features", df.shape[1])

    with c3:
        st.metric("Target", "Mental Health Score")

    st.write("""
    The dataset contains demographic, academic, and lifestyle information
    collected to analyze factors influencing mental health.
    """)

    st.divider()

    # --------------------------------------
    # Technology Stack
    # --------------------------------------

    st.subheader("Technology Stack")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.success("🐍 Python")
        st.success("📊 Pandas")
        st.success("🔢 NumPy")

    with tech2:
        st.success("🤖 Scikit-learn")
        st.success("📈 Plotly Express")
        st.success("🎨 Streamlit")

    with tech3:
        st.success("📉 Matplotlib")
        st.success("📚 Seaborn")
        st.success("📋 Machine Learning Pipeline")

    st.divider()

    # --------------------------------------
    # Features
    # --------------------------------------

    st.subheader("🎯 Project Features")

    st.checkbox("Interactive Dashboard", value=True, disabled=True)
    st.checkbox("Exploratory Data Analysis", value=True, disabled=True)
    st.checkbox("Machine Learning Prediction", value=True, disabled=True)
    st.checkbox("Model Performance Analysis", value=True, disabled=True)
    st.checkbox("Professional Streamlit Interface", value=True, disabled=True)

    st.divider()

    # --------------------------------------
    # Workflow
    # --------------------------------------

    st.subheader("📈 Machine Learning Workflow")

    st.markdown("""
    ```
    Dataset
        │
        ▼
    Data Cleaning
        │
        ▼
    Feature Engineering
        │
        ▼
    Data Preprocessing
        │
        ▼
    Model Training
        │
        ▼
    Hyperparameter Tuning
        │
        ▼
    Model Evaluation
        │
        ▼
    Streamlit Deployment
    ```
    """)

    st.divider()

     
 

    # --------------------------------------
    # Disclaimer
    # --------------------------------------

    st.subheader(" Disclaimer")

    st.warning("""
    This application is developed for educational and research purposes only.

    Predictions generated by this model should not be considered as
    professional medical advice or a clinical diagnosis.
    """)

    st.divider()

    # --------------------------------------
    # Connect
    # --------------------------------------

    st.subheader(" Connect With Me")

    st.write("GitHub: https://github.com/vishesh-modanwal/")

    st.write("LinkedIn: https://www.linkedin.com/in/vishesh-kr-modanwal-b7363a31b/")
 
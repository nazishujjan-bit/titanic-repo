import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sys

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

@st.cache_resource
def load_models():
    """Load ML models with error handling"""
    try:
        model = joblib.load('titanic_model.pkl')
        scaler = joblib.load('scaler.pkl')
        pca = joblib.load('pca.pkl')
        features = joblib.load('features.pkl')
        return model, scaler, pca, features
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()

# Load models
model, scaler, pca, features = load_models()

st.title("🚢 Titanic Survival Prediction")
st.markdown("Predict whether a passenger would survive the Titanic disaster")

# Sidebar for inputs
with st.sidebar:
    st.header("Passenger Details")
    st.markdown("Enter passenger information:")
    
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox("Class", [1, 2, 3], help="1 = First, 2 = Second, 3 = Third")
        age = st.number_input("Age", min_value=0, max_value=100, value=30)
        sibsp = st.number_input("Siblings/Spouses", 0, 8, 0)
    
    with col2:
        sex = st.radio("Sex", ["Female", "Male"])
        parch = st.number_input("Parents/Children", 0, 6, 0)
        fare = st.number_input("Fare (£)", min_value=0.0, value=32.0, step=1.0)
    
    embarked = st.selectbox("Port of Embarkation", 
                          ["Southampton", "Cherbourg", "Queenstown"],
                          help="S = Southampton, C = Cherbourg, Q = Queenstown")
    
    embarked_map = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}
    embarked_code = embarked_map[embarked]

# Convert input to DataFrame
input_dict = {
    'pclass': [pclass],
    'age': [age],
    'sibsp': [sibsp],
    'parch': [parch],
    'fare': [fare],
    'sex_male': [1 if sex == "Male" else 0],
    'embarked_Q': [1 if embarked_code == "Q" else 0],
    'embarked_S': [1 if embarked_code == "S" else 0]
}

input_df = pd.DataFrame(input_dict)

# Ensure all features are present
for feature in features:
    if feature not in input_df.columns:
        input_df[feature] = 0

input_df = input_df[features]

# Prediction button
if st.button("Predict Survival", type="primary"):
    with st.spinner("Making prediction..."):
        try:
            # Transform data
            scaled_data = scaler.transform(input_df)
            pca_data = pca.transform(scaled_data)
            
            # Make prediction
            prediction = model.predict(pca_data)[0]
            proba = model.predict_proba(pca_data)[0]
            
            # Display results
            st.divider()
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.success("🎉 **Survived**")
                    st.metric("Survival Probability", f"{proba[1]*100:.1f}%")
                else:
                    st.error("❌ **Did Not Survive**")
                    st.metric("Death Probability", f"{proba[0]*100:.1f}%")
            
            with col2:
                st.info("**Prediction Details**")
                st.write(f"Class: {pclass}")
                st.write(f"Age: {age}")
                st.write(f"Sex: {sex}")
                st.write(f"Fare: £{fare:.2f}")
            
            # Show explanation
            with st.expander("What influenced this prediction?"):
                st.write("""
                - **Class 1 passengers** had higher survival rates
                - **Women and children** were prioritized for lifeboats
                - **Higher fare** often indicated better cabin location
                - **Embarking from Cherbourg** had better survival odds
                """)
                
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

# Footer
st.divider()
st.caption("""
This model is based on the Titanic dataset and achieves ~80% accuracy. 
Note: This is for educational purposes only.
""")

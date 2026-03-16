import streamlit as st
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
encoder= joblib.load('sex_encoder.pkl')

# application title and description
st.title("Titanic Survival Prediction")
st.write("This app predicts the survival of passengers on the Titanic based on their characteristics.")

st.write("Please enter the passenger's details below:") 
# Input fields for user to enter passenger details
pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=1, max_value=100, value=30)
sibsp = st.slider("Number of Siblings/Spouses Aboard", 0, 10, 0)
parch = st.slider("Number of Parents/Children Aboard", 0, 10, 0)
fare = st.slider("Fare", 0.0, 500.0, 32.20)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

#sex encoding
sex_encoder = encoder.transform([[sex]])[0]

#embarked encoding
embarked_Q = 1 if embarked == "Q" else 0
embarked_S = 1 if embarked == "S" else 0

#button prediction from array
if st.button("Predict Survival"):
    # Create array for prediction
    input_data = [[pclass, sex_encoder, age, sibsp, parch, fare, embarked_Q, embarked_S]]
    # Scale the input data
    input_data_scaled = scaler.transform(input_data)
    # Make prediction    
    prediction = model.predict(input_data_scaled)
    # Display prediction
    if prediction[0] == 1:
        st.success("The passenger is predicted to have survived.")
    else:
        st.error("The passenger is predicted to have not survived.")

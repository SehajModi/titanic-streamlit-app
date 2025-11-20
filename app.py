import streamlit as st
import joblib
import pandas as pd

# Load the saved model
model = joblib.load('titanic_model.pkl')

st.title("Titanic Survival Predictor")

# Create inputs for the user
pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.slider("Age", 0, 100, 25)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10)
parch = st.number_input("Parents/Children Aboard", 0, 10)

# Button to predict
if st.button("Predict"):
    # Map 'Male' to 0 and 'Female' to 1 to match training
    sex_num = 0 if sex == 'Male' else 1
    
    # Create a dataframe with the inputs
    input_data = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex_num],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch]
    })
    
    # Predict
    prediction = model.predict(input_data)[0]
    
    if prediction == 1:
        st.success("Passenger Survived!")
    else:
        st.error("Passenger Died.")
#streamlit UI
import os
import pickle
import pandas as pd
import streamlit as st

#page configuration
st.set_page_config(page_title="Loan Approval Classification",
                   page_icon="logo.png" if os.path.exists("logo.png") else "🏦",layout="wide")

#sidebar
with st.sidebar:
    st.title("Loan Approval Classification")
    if os.path.exists("logo.png"):
        st.image("logo.png")

#load the model
with open("best_model_pipeline.pkl","rb") as file:
    best_pipeline = pickle.load(file)

#load cleaned dataset
df = pd.read_csv("loan_data.csv")


#user input
col1,col2,col3,col4 = st.columns(4,border=True)

with col1:
    person_age = st.slider("Age: ", min_value=20, max_value=80, value=26)
    person_income = st.number_input("Annual income: ", min_value=8000,
                                    max_value=1000000, value=67000, step=1000)
    person_emp_exp = st.slider("Experience: ", min_value=0, max_value=50, value=4)
    loan_amnt = st.number_input("Loan amount: ", min_value=500,
                                max_value=35000, value=8000, step=500)

with col2:
    person_gender = st.radio("Gender: ",
                            options=df["person_gender"].unique(),
                            horizontal=True)
    loan_int_rate = st.slider("Loan Interest rate: ",
                          min_value=5.4,
                          max_value=20.0, value=11.0)
    # calculated from the two values above, as in the dataset
    loan_percent_income = round(loan_amnt / person_income, 2)
    st.metric("Loan Percent Income", loan_percent_income)
    cb_person_cred_hist_length = st.slider("Credit Hist length: ",
                                       min_value=2.0,
                                       max_value=30.0, value=4.0)
    credit_score = st.slider("Credit Score: ",
                         min_value=390,
                         max_value=850, value=640)

with col3:
    previous_loan_defaults_on_file = st.selectbox("Loan Defaults: ",
                                                options=df["previous_loan_defaults_on_file"].unique())
    loan_intent = st.selectbox("Loan Intent: ",
                            options=df["loan_intent"].unique())
    person_home_ownership = st.selectbox("Home Ownership: ",
                                        options=df["person_home_ownership"].unique())
    person_education = st.selectbox("Education: ",
                                    options=df["person_education"].unique())


#new data
new_data = {'person_age':person_age, 'person_gender':person_gender, 'person_education':person_education, 'person_income':person_income,
       'person_emp_exp':person_emp_exp, 'person_home_ownership':person_home_ownership, 'loan_amnt':loan_amnt, 'loan_intent':loan_intent,
       'loan_int_rate':loan_int_rate, 'loan_percent_income':loan_percent_income, 'cb_person_cred_hist_length':cb_person_cred_hist_length,
       'credit_score':credit_score, 'previous_loan_defaults_on_file':previous_loan_defaults_on_file}

new_data = pd.DataFrame(new_data,index=[0])

#predictions
with col4:
    if st.button("Predict Loan Status"):
        prediction = best_pipeline.predict(new_data)[0]
        if prediction==0:
            st.error("Loan Rejected")
        else:
            st.success("Loan Approved")

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Load the dataset
file_path = r"diabetes_dataset.csv"
df = pd.read_csv(file_path)

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Convert categorical data to numerical
if 'gender' in df.columns:
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

# List of columns that might contain 'Yes'/'No' answers
binary_columns = ['polyuria', 'polydipsia', 'sudden_weight_loss', 'weakness', 'polyphagia',
                  'genital_thrush', 'visual_blurring', 'itching', 'irritability',
                  'delayed_healing', 'partial_paresis', 'muscle_stiffness',
                  'alopecia', 'obesity']

# Convert binary columns to numerical
for col in binary_columns:
    if col in df.columns:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
    else:
        st.write(f"Column '{col}' not found in dataset, skipping conversion.")

# Convert 'outcome' to numerical
df['outcome'] = df['outcome'].map({'Positive': 1, 'Negative': 0})

# Drop rows with NaN values in 'outcome' if any
df.dropna(subset=['outcome'], inplace=True)

# Ensure 'outcome' is not empty and is correctly separated
if df['outcome'].isna().sum() > 0:
    st.error("The 'Outcome' column contains NaN values after processing.")
else:
    x = df.drop(['outcome'], axis=1)
    y = df['outcome']

    # Split the dataset into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

    # Streamlit app title and description
    st.title('Early Diabetes Detection System')
    st.sidebar.header('Patient Data')
    st.subheader('Training Data Status')
    st.write(df.describe())

    # Function to collect user input
    def user_report():
        age = st.sidebar.slider('Age', 0, 120, 30)
        gender = st.sidebar.selectbox('Gender', ['Male', 'Female'])
        polyuria = st.sidebar.selectbox('Polyuria(frequent urination)', ['No', 'Yes'])
        polydipsia = st.sidebar.selectbox('Polydipsia(increased thrist)', ['No', 'Yes'])
        sudden_weight_loss = st.sidebar.selectbox('Sudden Weight Loss', ['No', 'Yes'])
        weakness = st.sidebar.selectbox('Weakness', ['No', 'Yes'])
        polyphagia = st.sidebar.selectbox('Polyphagia(increased appetite)', ['No', 'Yes'])
        genital_thrush = st.sidebar.selectbox('Genital Thrush', ['No', 'Yes'])
        visual_blurring = st.sidebar.selectbox('Visual Blurring', ['No', 'Yes'])
        itching = st.sidebar.selectbox('Itching', ['No', 'Yes'])
        irritability = st.sidebar.selectbox('Irritability', ['No', 'Yes'])
        delayed_healing = st.sidebar.selectbox('Delayed Healing', ['No', 'Yes'])
        partial_paresis = st.sidebar.selectbox('Partial Paresis(muscle weakness)', ['No', 'Yes'])
        muscle_stiffness = st.sidebar.selectbox('Muscle Stiffness', ['No', 'Yes'])
        alopecia = st.sidebar.selectbox('Alopecia(hair loss)', ['No', 'Yes'])
        obesity = st.sidebar.selectbox('Obesity', ['No', 'Yes'])

        user_report_data = {
            'age': age,
            'gender': 1 if gender == 'Male' else 0,
            'polyuria': 1 if polyuria == 'Yes' else 0,
            'polydipsia': 1 if polydipsia == 'Yes' else 0,
            'sudden_weight_loss': 1 if sudden_weight_loss == 'Yes' else 0,
            'weakness': 1 if weakness == 'Yes' else 0,
            'polyphagia': 1 if polyphagia == 'Yes' else 0,
            'genital_thrush': 1 if genital_thrush == 'Yes' else 0,
            'visual_blurring': 1 if visual_blurring == 'Yes' else 0,
            'itching': 1 if itching == 'Yes' else 0,
            'irritability': 1 if irritability == 'Yes' else 0,
            'delayed_healing': 1 if delayed_healing == 'Yes' else 0,
            'partial_paresis': 1 if partial_paresis == 'Yes' else 0,
            'muscle_stiffness': 1 if muscle_stiffness == 'Yes' else 0,
            'alopecia': 1 if alopecia == 'Yes' else 0,
            'obesity': 1 if obesity == 'Yes' else 0,
        }
        report_data = pd.DataFrame(user_report_data, index=[0])
        return report_data

    # Collect patient data
    user_data = user_report()
    st.subheader('Patient Data')
    st.write(user_data)

    # Train the Random Forest Classifier
    rf = RandomForestClassifier(random_state=42)
    rf.fit(x_train, y_train)

    # Calculate the accuracy score on the test set
    y_pred = rf.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Create a Predict button
    if st.sidebar.button('Predict'):
        user_result = rf.predict(user_data)

        # Display the final output with custom styling
        result_text = "You are Diabetic" if user_result[0] == 1 else "You are not Diabetic"
        st.markdown(
            f"## <span style='color:green;'>**{result_text}**</span>",
            unsafe_allow_html=True)

        # Display the model's accuracy with custom styling
        st.markdown(f"### <span style='color:green;'>**Model Accuracy: {accuracy * 100:.2f}%**</span>",
                    unsafe_allow_html=True)

        # Visualization based on patient data
        st.title('Visualized Patient Report')

        # Define a function for plotting histograms
        def plot_histogram(attribute, title):
            fig, ax = plt.subplots()
            sns.histplot(df[attribute], kde=True, bins=30, color='blue', label='Dataset')
            plt.axvline(user_data[attribute].values[0], color='red', linestyle='--', label='Your Value')
            plt.title(title)
            plt.xlabel(attribute)
            plt.ylabel('Frequency')
            plt.legend()
            st.pyplot(fig)

        # Plot histogram for 'age'
        if 'age' in df.columns:
            plot_histogram('age', 'Age Distribution (Dataset vs Your Data)')
        else:
            st.write("Column 'age' not found in dataset, skipping histogram plot.")

        # Plot a heatmap for the correlation matrix
        st.title('Correlation Heatmap')
        numeric_df = df.select_dtypes(include=[np.number])
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', ax=ax)
        ax.set_title('Correlation Heatmap of Features')
        st.pyplot(fig)

        # # Bubble plot for selected attributes
        # st.title('Bubble Plot of Attributes')
        # fig, ax = plt.subplots(figsize=(10, 6))
        # sns.scatterplot(data=df, x='polyuria', y='sudden_weight_loss', size='age', hue='visual_blurring', alpha=0.6,
        #                 sizes=(20, 200), ax=ax)
        # ax.set_xlabel('Polyuria')
        # ax.set_ylabel('Sudden Weight Loss')
        # ax.setTitle('Bubble Plot: Polyuria vs Sudden Weight Loss (Bubble Size: Age, Color: Visual Blurring)')
        # st.pyplot(fig)

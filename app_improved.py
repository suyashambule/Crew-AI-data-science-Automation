import streamlit as st
import pandas as pd
from crewai import Agent, Task, Crew, Process
from langchain_openai.chat_models import ChatOpenAI
from dotenv import load_dotenv
import os
import time

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model_name="gpt-3.5-turbo", 
    api_key=openai_api_key,
    temperature=0.1,
)

from notebookExecutor import NotebookCodeExecutor, NotebookCodeExecutorSchema

def main():
    st.title("CrewAI Data Science Automation")
    st.write("Upload your CSV file to start automated data analysis and machine learning modeling.")

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file is not None:
        st.write("✅ File uploaded successfully!")
        
        # Load data
        try:
            shared_df = pd.read_csv(uploaded_file)
            st.write("📊 Preview of the uploaded data:")
            st.write(shared_df.head())
            st.write(f"📈 Dataset shape: {shared_df.shape}")
            
            # Show basic info
            st.write("📋 Dataset Info:")
            st.write(f"- Columns: {list(shared_df.columns)}")
            st.write(f"- Missing values: {shared_df.isnull().sum().sum()}")
            
        except Exception as e:
            st.error(f"❌ Error loading file: {e}")
            return
        
        execution_namespace = globals().copy()
        execution_namespace['shared_df'] = shared_df
        
        notebook_executor_tool = NotebookCodeExecutor(namespace=execution_namespace)
        
        analyst_agent = Agent(
            role="Data Analyst",
            goal=(
                "Perform comprehensive data preprocessing and preparation for machine learning. "
                "Focus on data cleaning, feature engineering, and creating proper train/test splits. "
                "Ensure all global variables (X_train, X_test, y_train, y_test) are properly created."
            ),
            backstory=(
                "An experienced data analyst specializing in preparing datasets for machine learning. "
                "You are methodical and thorough, ensuring data quality and proper preprocessing steps."
            ),
            tools=[notebook_executor_tool],
            llm=llm,
            verbose=True,
            allow_delegation=False,
            max_iter=3,
            max_rpm=10
        )

        planner_agent = Agent(
            role="Lead Data Scientist and Project Planner",
            goal=(
                "Create a clear, actionable plan for regression analysis. "
                "Focus on practical steps that can be executed by other agents. "
                "Ensure the plan is specific and includes all necessary preprocessing steps."
            ),
            backstory=(
                "A senior data scientist with expertise in planning ML workflows. "
                "You create practical, executable plans that lead to successful model development."
            ),
            llm=llm,
            allow_delegation=False,
            verbose=True,
            max_iter=2,
            max_rpm=10
        )

        modeler_evaluator_agent = Agent(
            role="Machine Learning Modeler and Evaluator",
            goal=(
                "Train and evaluate machine learning models efficiently. "
                "Focus on RandomForestRegressor with proper hyperparameters. "
                "Provide comprehensive evaluation metrics and feature importance analysis."
            ),
            backstory=(
                "A skilled ML engineer with expertise in regression modeling. "
                "You are efficient and thorough in model training and evaluation."
            ),
            llm=llm,
            tools=[notebook_executor_tool],
            allow_delegation=False,
            verbose=True,
            max_iter=5,
            max_rpm=15
        )

        planning_task = Task(
            description=(
                "Create a clear 3-step plan for regression analysis:\n"
                "1. Data preprocessing (inspection, cleaning, encoding)\n"
                "2. Model training (RandomForestRegressor)\n"
                "3. Model evaluation (metrics and feature importance)\n"
                "Keep the plan simple and actionable."
            ),
            expected_output="A numbered list of 3 main steps for the regression analysis workflow.",
            agent=planner_agent
        )
        
        data_analysis_preprocessing_task = Task(
            description=(
                "Execute the data preprocessing step:\n"
                "1. Inspect shared_df (shape, info, missing values)\n"
                "2. Preprocess: convert Date to datetime, drop Date and Product Name, encode Platform\n"
                "3. Create X, y variables and split into train/test sets\n"
                "4. Verify all variables are created correctly\n"
                "Use the Notebook Code Executor for all code execution."
            ),
            expected_output="Confirmation that preprocessing is complete and all variables (X_train, X_test, y_train, y_test) are created.",
            agent=analyst_agent
        )

        modeling_evaluation_task = Task(
            description=(
                "EXECUTE the following code using the Notebook Code Executor:\n"
                "```python\n"
                "from sklearn.ensemble import RandomForestRegressor\n"
                "from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error\n"
                "import numpy as np\n"
                "\n"
                "# Train model\n"
                "trained_model = RandomForestRegressor(n_estimators=100, random_state=42)\n"
                "trained_model.fit(X_train, y_train)\n"
                "\n"
                "# Training predictions\n"
                "train_pred = trained_model.predict(X_train)\n"
                "train_r2 = r2_score(y_train, train_pred)\n"
                "print(f'Training R² Score: {train_r2:.3f}')\n"
                "\n"
                "# Test predictions\n"
                "test_pred = trained_model.predict(X_test)\n"
                "test_r2 = r2_score(y_test, test_pred)\n"
                "mae = mean_absolute_error(y_test, test_pred)\n"
                "mse = mean_squared_error(y_test, test_pred)\n"
                "rmse = np.sqrt(mse)\n"
                "\n"
                "print(f'Test R² Score: {test_r2:.3f}')\n"
                "print(f'MAE: {mae:.2f}')\n"
                "print(f'MSE: {mse:.2f}')\n"
                "print(f'RMSE: {rmse:.2f}')\n"
                "\n"
                "# Feature importance\n"
                "feature_importance = pd.DataFrame({\n"
                "    'feature': X_train.columns,\n"
                "    'importance': trained_model.feature_importances_\n"
                "}).sort_values('importance', ascending=False)\n"
                "print('\\nTop 10 Feature Importances:')\n"
                "print(feature_importance.head(10))\n"
                "```\n"
                "Execute this code and return the results."
            ),
            expected_output="Model training results with R² scores, MAE, MSE, RMSE, and feature importances.",
            agent=modeler_evaluator_agent
        )

        regression_crew = Crew(
            agents=[planner_agent, analyst_agent, modeler_evaluator_agent],
            tasks=[planning_task, data_analysis_preprocessing_task, modeling_evaluation_task],
            process=Process.sequential,
            verbose=True,
            output_log_file=True
        )

        if st.button("🚀 Run CrewAI Analysis"):
            with st.spinner("🤖 Running CrewAI agents..."):
                try:
                    start_time = time.time()
                    result = regression_crew.kickoff()
                    end_time = time.time()
                    
                    st.success(f"✅ Analysis completed in {end_time - start_time:.2f} seconds!")
                    
                    st.write("## 🎯 Model Results")
                    
                    if hasattr(result, 'raw') and result.raw:
                        output_text = result.raw
                        
                        import re
        
                        train_r2_match = re.search(r'Training R² Score: ([\d.]+)', output_text)
                        test_r2_match = re.search(r'Test R² Score: ([\d.]+)', output_text)
        
                        mae_match = re.search(r'MAE: ([\d.]+)', output_text)
                        mse_match = re.search(r'MSE: ([\d.]+)', output_text)
                        rmse_match = re.search(r'RMSE: ([\d.]+)', output_text)
        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("### 📊 Accuracy Metrics")
                            if train_r2_match:
                                st.metric("Training Accuracy (R²)", f"{float(train_r2_match.group(1)):.3f}")
                            if test_r2_match:
                                st.metric("Test Accuracy (R²)", f"{float(test_r2_match.group(1)):.3f}")
                        
                        with col2:
                            st.write("### 📈 Error Metrics")
                            if mae_match:
                                st.metric("MAE", f"{float(mae_match.group(1)):.2f}")
                            if mse_match:
                                st.metric("MSE", f"{float(mse_match.group(1)):.2f}")
                            if rmse_match:
                                st.metric("RMSE", f"{float(rmse_match.group(1)):.2f}")
                        
                        st.write("### ⚙️ Model Parameters")
                        st.write("- **Algorithm**: RandomForestRegressor")
                        st.write("- **n_estimators**: 100")
                        st.write("- **random_state**: 42")
                        st.write("- **Test split**: 20%")
                        

                    
                except Exception as e:
                    st.error(f"❌ Error during CrewAI execution: {e}")
                    st.write("💡 Tip: Try uploading a different file or check your OpenAI API key.")

if __name__ == "__main__":
    main() 
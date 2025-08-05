# CrewAI Data Science Automation

A streamlined Streamlit application that automates data science workflows using CrewAI agents. This project demonstrates AI agent collaboration for end-to-end machine learning analysis.

## 🚀 Features

- **Automated Data Analysis**: AI agents handle data preprocessing and feature engineering
- **Machine Learning Pipeline**: Automated RandomForest model training and evaluation
- **Clean Results Display**: Organized metrics without verbose output
- **Real-time Progress**: Watch agents work collaboratively

## 📊 Results

The application provides clean, organized results:

### 📈 Accuracy Metrics
- **Training Accuracy (R²)**: Model performance on training data
- **Test Accuracy (R²)**: Model performance on unseen test data

### 📉 Error Metrics
- **MAE**: Mean Absolute Error
- **MSE**: Mean Squared Error  
- **RMSE**: Root Mean Squared Error

### ⚙️ Model Parameters
- **Algorithm**: RandomForestRegressor
- **n_estimators**: 100
- **random_state**: 42
- **Test split**: 20%

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- OpenAI API key

### Setup
1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd linkedin-project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   echo "OPENAI_API_KEY=your_actual_api_key_here" > .env
   ```

## 🎯 Usage

### Run the Application
```bash
streamlit run app_improved.py
```

### How to Use
1. Upload your CSV file through the Streamlit interface
2. Click "🚀 Run CrewAI Analysis"
3. Watch AI agents collaborate on analysis
4. View clean, organized results

## 📁 Project Structure

```
├── app_improved.py              # Main Streamlit application
├── notebookExecutor.py          # Custom tool for code execution
├── requirements.txt             # Python dependencies
├── Supplement_Sales_Weekly.csv  # Sample dataset
└── README.md                   # This file
```

## 🤖 How It Works

### Agent Architecture
1. **Lead Data Scientist**: Plans the analysis workflow
2. **Data Analyst**: Preprocesses and prepares the data
3. **ML Modeler**: Trains and evaluates the model

### Workflow
1. **Data Upload**: Upload CSV file through Streamlit interface
2. **Agent Planning**: Lead Data Scientist creates analysis plan
3. **Data Preprocessing**: Data Analyst cleans and prepares data
4. **Model Training**: ML Modeler trains RandomForest model
5. **Results Display**: Clean, organized metrics are shown

## 📈 Expected Results

When working correctly, you should see:
- ✅ File upload confirmation
- ✅ Data preview and basic info
- ✅ Agent execution progress
- ✅ Clean model performance metrics

## 🔧 Troubleshooting

### Common Issues

**1. Missing OpenAI API Key**
```bash
echo "OPENAI_API_KEY=your_key_here" > .env
```

**2. Import Errors**
```bash
pip install -r requirements.txt
```

**3. Streamlit Not Starting**
```bash
streamlit run app_improved.py --server.port 8501
```

### Testing
```bash
# Test imports
python -c "import streamlit, crewai, langchain_openai; print('✅ All imports successful')"

# Test data loading
python -c "import pandas as pd; df = pd.read_csv('Supplement_Sales_Weekly.csv'); print(f'✅ Data loaded: {df.shape}')"
```

## 📊 Sample Results

Example output from the application:

```
📊 Accuracy Metrics
Training Accuracy (R²): 0.987
Test Accuracy (R²): 0.912

📈 Error Metrics  
MAE: 3.45
MSE: 25.67
RMSE: 5.07

⚙️ Model Parameters
Algorithm: RandomForestRegressor
n_estimators: 100
random_state: 42
Test split: 20%
```

## 🎯 Use Cases

- **Data Science Automation**: Automate repetitive ML workflows
- **Educational Tool**: Learn AI agent collaboration
- **Rapid Prototyping**: Quick model evaluation
- **Data Analysis**: Automated EDA and preprocessing

## 📞 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Ensure all dependencies are installed
3. Verify your OpenAI API key is valid

## 📄 License

This project is open source and available under the MIT License.

---

**Happy Data Science Automation! 🚀** 
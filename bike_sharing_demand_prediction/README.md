# Bike Sharing Demand Prediction 🚲

This project predicts hourly rental demand for a bike sharing service based on historical data and weather information using machine learning.

## 🚀 Quick Start

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Get Dataset**
   - Download from [Kaggle Bike Sharing Demand](https://www.kaggle.com/c/bike-sharing-demand/data)
   - Place `train.csv` and `test.csv` in `data/` folder

3. **Train Model**
```bash
jupyter notebook notebooks/bike_demand_workflow.ipynb
```

4. **Run Prediction App**
```bash
cd app
streamlit run streamlit_app.py
```

## 📁 Project Structure

```
bike_sharing_demand_prediction/
├── data/                    # 📊 Dataset files
│   ├── README.txt          # Dataset instructions
│   ├── train.csv           # Training data (download from Kaggle)
│   └── test.csv            # Test data (download from Kaggle)
├── notebooks/               # 📓 Jupyter notebooks
│   └── bike_demand_workflow.ipynb
├── models/                  # 🤖 Trained models
│   ├── bike_demand_pipeline.pkl    # Final trained model
│   └── model_info.pkl             # Model metadata
├── app/                     # 🌐 Streamlit web app
│   └── streamlit_app.py
├── src/                     # 🔧 Helper functions
│   ├── __init__.py
│   └── helpers.py
├── requirements.txt         # 📦 Dependencies
└── README.md               # 📖 This file
```

## 🔬 Machine Learning Workflow

### 1. Data Exploration & EDA
- Load and explore the bike sharing dataset
- Analyze rental patterns by time, weather, and season
- Visualize correlations and distributions

### 2. Feature Engineering
- Extract datetime features (hour, day, month, year)
- Create cyclical encodings for time features
- Generate additional temporal features

### 3. Model Training
- Time-based train/validation split (not random)
- Compare multiple algorithms:
  - Linear Regression (baseline)
  - Random Forest
  - Gradient Boosting
- Evaluate using RMSE, MAE, and R²

### 4. Hyperparameter Tuning
- Use RandomizedSearchCV for optimization
- Cross-validation for robust evaluation
- Select best performing model

### 5. Model Export
- Save final trained model as `.pkl` file
- Export model metadata and feature information

## 🌐 Web Application Features

- **Single Prediction**: Enter weather/time features for instant demand prediction
- **24-Hour Forecast**: Generate hourly demand forecast with interactive chart
- **Feature Importance**: View which factors most influence predictions
- **Model Information**: Check model type, performance metrics

## 📊 Dataset Information

**Source**: [Kaggle Bike Sharing Demand Competition](https://www.kaggle.com/c/bike-sharing-demand/data)

**Features**:
- `datetime`: Hourly timestamp
- `season`: 1=spring, 2=summer, 3=fall, 4=winter
- `holiday`: Holiday indicator  
- `workingday`: Working day indicator
- `weather`: Weather situation (1=clear to 4=heavy rain)
- `temp`: Temperature in Celsius
- `atemp`: "Feels like" temperature
- `humidity`: Relative humidity
- `windspeed`: Wind speed
- `count`: **Target variable** - total bike rentals

## 🛠️ Technical Details

- **Language**: Python 3.8+
- **ML Framework**: scikit-learn
- **Web Framework**: Streamlit
- **Visualization**: matplotlib, seaborn, plotly
- **Data Processing**: pandas, numpy

## 🎯 Model Performance

The trained model achieves strong performance with:
- Time-aware validation (no data leakage)
- Feature importance analysis
- Hyperparameter optimization
- Robust error metrics (RMSE, MAE, R²)

## 🤝 Contributing

This project is designed for learning and experimentation. Feel free to:
- Try different algorithms (XGBoost, LightGBM)
- Add more feature engineering
- Improve the Streamlit UI
- Deploy to cloud platforms

## 📚 Learning Resources

- [Kaggle Competition Details](https://www.kaggle.com/c/bike-sharing-demand)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

---

**Created for learning ML best practices and end-to-end project development** 🎓

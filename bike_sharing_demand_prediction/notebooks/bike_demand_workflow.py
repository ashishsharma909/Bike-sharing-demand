# Bike Sharing Demand Prediction - Complete ML Workflow
# This notebook provides a step-by-step guide to building a machine learning model

# ===============================================================================
# 1. IMPORTS AND SETUP
# ===============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Machine Learning libraries
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# Set style for plots
plt.style.use('default')
sns.set_palette('husl')

# Display settings
pd.set_option('display.max_columns', None)
np.random.seed(42)

print("🚀 Environment setup complete!")

# ===============================================================================
# 2. HELPER FUNCTIONS
# ===============================================================================

def preprocess_datetime_features(df):
    """Extract datetime features from datetime column"""
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Extract time features
    df['hour'] = df['datetime'].dt.hour
    df['day'] = df['datetime'].dt.day
    df['month'] = df['datetime'].dt.month
    df['year'] = df['datetime'].dt.year
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['quarter'] = df['datetime'].dt.quarter

    # Create cyclical features for hour and month
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    return df

def get_feature_columns():
    """Get list of feature columns for model training"""
    return [
        'season', 'holiday', 'workingday', 'weather',
        'temp', 'atemp', 'humidity', 'windspeed',
        'hour', 'day', 'month', 'year', 'dayofweek', 'quarter',
        'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
    ]

def create_time_based_split(df, test_size=0.2):
    """Create time-based train/test split (not random)"""
    df_sorted = df.sort_values('datetime')
    split_idx = int(len(df_sorted) * (1 - test_size))

    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()

    return train_df, test_df

def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

print("🔧 Helper functions defined!")

# ===============================================================================
# 3. DATA LOADING AND EXPLORATION
# ===============================================================================

# Load the training data
try:
    train_df = pd.read_csv('../data/train.csv')
    test_df = pd.read_csv('../data/test.csv')
    print("✅ Data loaded successfully!")
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
except FileNotFoundError:
    print("❌ Dataset not found!")
    print("Please download train.csv and test.csv from Kaggle and place them in the data/ folder.")
    print("Dataset URL: https://www.kaggle.com/c/bike-sharing-demand/data")
    # Create sample data for demonstration (remove this in production)
    train_df = pd.DataFrame({
        'datetime': pd.date_range('2011-01-01', periods=1000, freq='H'),
        'season': np.random.randint(1, 5, 1000),
        'holiday': np.random.randint(0, 2, 1000),
        'workingday': np.random.randint(0, 2, 1000),
        'weather': np.random.randint(1, 5, 1000),
        'temp': np.random.uniform(0, 40, 1000),
        'atemp': np.random.uniform(0, 50, 1000),
        'humidity': np.random.uniform(0, 100, 1000),
        'windspeed': np.random.uniform(0, 70, 1000),
        'count': np.random.randint(1, 1000, 1000)
    })
    test_df = train_df.sample(200).drop('count', axis=1)
    print("📝 Using sample data for demonstration")

# Display basic information about the dataset
print("\n📋 Training Data Info:")
print(train_df.info())
print("\n👀 First 5 rows:")
print(train_df.head())

# Check for missing values
print("\n🔍 Missing values in training data:")
print(train_df.isnull().sum())

print("\n📊 Basic statistics:")
print(train_df.describe())

# ===============================================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ===============================================================================

print("\n🔍 Starting Exploratory Data Analysis...")

# Convert datetime column
train_df['datetime'] = pd.to_datetime(train_df['datetime'])

# Create EDA visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Distribution of target variable (count)
axes[0, 0].hist(train_df['count'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0, 0].set_title('📊 Distribution of Bike Rental Count', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Count')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].grid(True, alpha=0.3)

# Count by season
season_counts = train_df.groupby('season')['count'].mean()
season_labels = ['Spring', 'Summer', 'Fall', 'Winter']
bars1 = axes[0, 1].bar(range(1, 5), season_counts, color=['lightgreen', 'orange', 'brown', 'lightblue'], alpha=0.8)
axes[0, 1].set_title('🌿 Average Bike Rental by Season', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Season')
axes[0, 1].set_ylabel('Average Count')
axes[0, 1].set_xticks(range(1, 5))
axes[0, 1].set_xticklabels(season_labels)
axes[0, 1].grid(True, alpha=0.3)

# Count by weather
weather_counts = train_df.groupby('weather')['count'].mean()
weather_labels = ['Clear', 'Mist', 'Light Rain', 'Heavy Rain']
bars2 = axes[1, 0].bar(range(1, len(weather_counts)+1), weather_counts, 
                       color=['gold', 'lightgray', 'lightcoral', 'darkblue'], alpha=0.8)
axes[1, 0].set_title('🌤️ Average Bike Rental by Weather', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Weather')
axes[1, 0].set_ylabel('Average Count')
axes[1, 0].set_xticks(range(1, len(weather_counts)+1))
axes[1, 0].set_xticklabels(weather_labels[:len(weather_counts)], rotation=45)
axes[1, 0].grid(True, alpha=0.3)

# Temperature vs Count scatter plot
scatter = axes[1, 1].scatter(train_df['temp'], train_df['count'], alpha=0.6, color='red', s=20)
axes[1, 1].set_title('🌡️ Temperature vs Bike Rental Count', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Temperature (°C)')
axes[1, 1].set_ylabel('Count')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Time-based analysis
train_df['hour'] = train_df['datetime'].dt.hour
train_df['day'] = train_df['datetime'].dt.day
train_df['month'] = train_df['datetime'].dt.month
train_df['year'] = train_df['datetime'].dt.year

# Hourly patterns
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
hourly_avg = train_df.groupby('hour')['count'].mean()
plt.plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=3, markersize=6, color='blue')
plt.title('🕐 Average Bike Rentals by Hour', fontsize=14, fontweight='bold')
plt.xlabel('Hour of Day')
plt.ylabel('Average Count')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
monthly_avg = train_df.groupby('month')['count'].mean()
plt.plot(monthly_avg.index, monthly_avg.values, marker='s', linewidth=3, markersize=8, color='orange')
plt.title('📅 Average Bike Rentals by Month', fontsize=14, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Average Count')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
yearly_avg = train_df.groupby('year')['count'].mean()
plt.bar(yearly_avg.index, yearly_avg.values, color=['lightcoral', 'lightblue'], alpha=0.8)
plt.title('📈 Average Bike Rentals by Year', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Average Count')

plt.tight_layout()
plt.show()

# Correlation matrix
plt.figure(figsize=(12, 8))

# Select numeric columns for correlation
numeric_cols = ['season', 'holiday', 'workingday', 'weather', 'temp', 'atemp', 'humidity', 'windspeed', 'count']
correlation_matrix = train_df[numeric_cols].corr()

# Create heatmap
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": .8})
plt.title('🔗 Feature Correlation Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

print("✅ EDA completed!")

# ===============================================================================
# 5. FEATURE ENGINEERING
# ===============================================================================

print("\n⚙️ Starting Feature Engineering...")

# Apply datetime feature engineering
train_processed = preprocess_datetime_features(train_df.copy())
test_processed = preprocess_datetime_features(test_df.copy())

print("✅ Feature engineering completed!")
print(f"New training data shape: {train_processed.shape}")
print(f"New test data shape: {test_processed.shape}")

# Display new features
print("\n🆕 New datetime features created:")
new_features = ['hour', 'day', 'month', 'year', 'dayofweek', 'quarter', 'hour_sin', 'hour_cos', 'month_sin', 'month_cos']
print(train_processed[new_features].head())

# ===============================================================================
# 6. TIME-BASED TRAIN/TEST SPLIT
# ===============================================================================

print("\n📊 Creating time-based train/validation split...")

# Create time-based split (80-20 split)
train_data, val_data = create_time_based_split(train_processed, test_size=0.2)

print(f"Training set: {train_data.shape[0]} samples")
print(f"Validation set: {val_data.shape[0]} samples")
print(f"Training period: {train_data['datetime'].min()} to {train_data['datetime'].max()}")
print(f"Validation period: {val_data['datetime'].min()} to {val_data['datetime'].max()}")

# Get feature columns
feature_cols = get_feature_columns()
print(f"\nUsing {len(feature_cols)} features: {feature_cols}")

# Prepare training and validation sets
X_train = train_data[feature_cols]
y_train = train_data['count']
X_val = val_data[feature_cols]
y_val = val_data['count']

print(f"\nData shapes:")
print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_val shape: {X_val.shape}")
print(f"y_val shape: {y_val.shape}")

# ===============================================================================
# 7. MODEL TRAINING AND EVALUATION
# ===============================================================================

print("\n🤖 Starting Model Training and Evaluation...")

# Initialize models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

# Train and evaluate models
model_results = {}

for name, model in models.items():
    print(f"\n🔄 Training {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)

    # Calculate metrics
    train_metrics = calculate_metrics(y_train, y_train_pred)
    val_metrics = calculate_metrics(y_val, y_val_pred)

    # Store results
    model_results[name] = {
        'model': model,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics
    }

    # Print results
    print(f"📈 Training - RMSE: {train_metrics['RMSE']:.2f}, MAE: {train_metrics['MAE']:.2f}, R2: {train_metrics['R2']:.3f}")
    print(f"📉 Validation - RMSE: {val_metrics['RMSE']:.2f}, MAE: {val_metrics['MAE']:.2f}, R2: {val_metrics['R2']:.3f}")

# Compare model performance
results_df = []
for name, results in model_results.items():
    results_df.append({
        'Model': name,
        'Train_RMSE': results['train_metrics']['RMSE'],
        'Val_RMSE': results['val_metrics']['RMSE'],
        'Train_MAE': results['train_metrics']['MAE'],
        'Val_MAE': results['val_metrics']['MAE'],
        'Train_R2': results['train_metrics']['R2'],
        'Val_R2': results['val_metrics']['R2']
    })

results_df = pd.DataFrame(results_df)
print("\n📊 Model Comparison:")
print(results_df.round(3))

# Visualize model performance
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

metrics = ['RMSE', 'MAE', 'R2']
colors = ['skyblue', 'lightcoral']

for i, metric in enumerate(metrics):
    train_col = f'Train_{metric}'
    val_col = f'Val_{metric}'

    x = np.arange(len(results_df))
    width = 0.35

    axes[i].bar(x - width/2, results_df[train_col], width, label='Train', alpha=0.8, color=colors[0])
    axes[i].bar(x + width/2, results_df[val_col], width, label='Validation', alpha=0.8, color=colors[1])

    axes[i].set_title(f'📊 {metric} Comparison', fontsize=14, fontweight='bold')
    axes[i].set_xlabel('Models')
    axes[i].set_ylabel(metric)
    axes[i].set_xticks(x)
    axes[i].set_xticklabels(results_df['Model'], rotation=45)
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ===============================================================================
# 8. HYPERPARAMETER TUNING
# ===============================================================================

print("\n🎯 Starting Hyperparameter Tuning...")

# Select best performing model for hyperparameter tuning
best_model_name = results_df.loc[results_df['Val_RMSE'].idxmin(), 'Model']
print(f"🏆 Best model based on validation RMSE: {best_model_name}")

# Define hyperparameter search space
if best_model_name == 'Random Forest':
    param_dist = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None]
    }
    base_model = RandomForestRegressor(random_state=42)

elif best_model_name == 'Gradient Boosting':
    param_dist = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'min_samples_split': [2, 5, 10]
    }
    base_model = GradientBoostingRegressor(random_state=42)

else:
    print("📝 Using Linear Regression - no hyperparameters to tune")
    best_model = LinearRegression()
    best_model.fit(X_train, y_train)

# Perform hyperparameter tuning (if not Linear Regression)
if best_model_name != 'Linear Regression':
    print(f"🔍 Performing hyperparameter tuning for {best_model_name}...")

    # RandomizedSearchCV
    random_search = RandomizedSearchCV(
        base_model,
        param_distributions=param_dist,
        n_iter=20,  # Number of parameter settings sampled
        cv=3,       # 3-fold cross validation
        scoring='neg_mean_squared_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    # Fit the random search
    random_search.fit(X_train, y_train)

    # Get best model
    best_model = random_search.best_estimator_

    print(f"\n🎯 Best parameters: {random_search.best_params_}")
    print(f"🏅 Best cross-validation score (RMSE): {np.sqrt(-random_search.best_score_):.2f}")

# Evaluate tuned model
y_train_pred_tuned = best_model.predict(X_train)
y_val_pred_tuned = best_model.predict(X_val)

# Calculate final metrics
final_train_metrics = calculate_metrics(y_train, y_train_pred_tuned)
final_val_metrics = calculate_metrics(y_val, y_val_pred_tuned)

print(f"\n🏆 Final Tuned Model Performance:")
print(f"📈 Training - RMSE: {final_train_metrics['RMSE']:.2f}, MAE: {final_train_metrics['MAE']:.2f}, R2: {final_train_metrics['R2']:.3f}")
print(f"📉 Validation - RMSE: {final_val_metrics['RMSE']:.2f}, MAE: {final_val_metrics['MAE']:.2f}, R2: {final_val_metrics['R2']:.3f}")

# Plot predictions vs actual values
plt.figure(figsize=(15, 5))

# Training set
plt.subplot(1, 3, 1)
plt.scatter(y_train, y_train_pred_tuned, alpha=0.6, color='blue', s=20)
plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title(f'📈 Training Set\nR² = {final_train_metrics["R2"]:.3f}', fontweight='bold')
plt.grid(True, alpha=0.3)

# Validation set
plt.subplot(1, 3, 2)
plt.scatter(y_val, y_val_pred_tuned, alpha=0.6, color='orange', s=20)
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title(f'📉 Validation Set\nR² = {final_val_metrics["R2"]:.3f}', fontweight='bold')
plt.grid(True, alpha=0.3)

# Residuals
plt.subplot(1, 3, 3)
residuals = y_val - y_val_pred_tuned
plt.scatter(y_val_pred_tuned, residuals, alpha=0.6, color='green', s=20)
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('Predicted')
plt.ylabel('Residuals')
plt.title('🎯 Residual Plot', fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Feature importance (if available)
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)

    plt.figure(figsize=(10, 8))
    bars = plt.barh(range(len(feature_importance)), feature_importance['importance'], color='steelblue', alpha=0.8)
    plt.yticks(range(len(feature_importance)), feature_importance['feature'])
    plt.xlabel('Feature Importance')
    plt.title('🎯 Feature Importance from Best Model', fontsize=16, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.show()

    print("\n🏆 Top 10 Most Important Features:")
    print(feature_importance.head(10))

# ===============================================================================
# 9. FINAL MODEL EXPORT
# ===============================================================================

print("\n💾 Training final model and exporting...")

# Train final model on full training dataset
print("🔄 Training final model on complete training dataset...")

# Use all training data for final model
X_full = train_processed[feature_cols]
y_full = train_processed['count']

# Fit the best model on full training data
final_model = best_model
final_model.fit(X_full, y_full)

# Make predictions on full training set for final evaluation
y_full_pred = final_model.predict(X_full)
full_metrics = calculate_metrics(y_full, y_full_pred)

print(f"✅ Final model trained on full dataset:")
print(f"📊 Full Training - RMSE: {full_metrics['RMSE']:.2f}, MAE: {full_metrics['MAE']:.2f}, R2: {full_metrics['R2']:.3f}")

# Save the final model
import os

# Create models directory if it doesn't exist
os.makedirs('../models', exist_ok=True)

# Save model
model_path = '../models/bike_demand_pipeline.pkl'
joblib.dump(final_model, model_path)

print(f"\n💾 Final model saved to: {model_path}")
print(f"🤖 Model type: {type(final_model).__name__}")

# Save feature columns and model info for reference
feature_info = {
    'feature_columns': feature_cols,
    'model_type': type(final_model).__name__,
    'final_metrics': full_metrics,
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'total_training_samples': len(X_full)
}

joblib.dump(feature_info, '../models/model_info.pkl')
print("📋 Model information saved to: ../models/model_info.pkl")

# Test loading the saved model
print("\n🧪 Testing model loading...")
try:
    loaded_model = joblib.load(model_path)
    loaded_info = joblib.load('../models/model_info.pkl')

    # Make a test prediction
    test_prediction = loaded_model.predict(X_full[:5])
    print(f"🔮 Test predictions: {test_prediction}")
    print("✅ Model successfully saved and loaded!")

    print(f"\n📋 Model Summary:")
    print(f"- 🤖 Model Type: {loaded_info['model_type']}")
    print(f"- 🔧 Features Used: {len(loaded_info['feature_columns'])}")
    print(f"- 📊 Final Training RMSE: {loaded_info['final_metrics']['RMSE']:.2f}")
    print(f"- 🎯 Final Training R²: {loaded_info['final_metrics']['R2']:.3f}")
    print(f"- 📅 Training Date: {loaded_info['training_date']}")
    print(f"- 📈 Total Samples: {loaded_info['total_training_samples']:,}")

except Exception as e:
    print(f"❌ Error testing model: {e}")

print("\n" + "="*80)
print("🎉 PROJECT COMPLETE!")
print("="*80)
print("""
✅ What we accomplished:

1. 📊 Data Exploration: Loaded and explored the bike sharing dataset
2. 🔍 EDA: Analyzed patterns in demand by time, weather, and season
3. ⚙️ Feature Engineering: Created datetime features and cyclical encodings
4. 📅 Time-based Split: Used proper temporal validation (not random)
5. 🤖 Model Training: Compared Linear Regression, Random Forest, and Gradient Boosting
6. 🎯 Hyperparameter Tuning: Optimized the best performing model
7. 💾 Model Export: Saved the final trained model as bike_demand_pipeline.pkl

🚀 Next Steps:
- Run the Streamlit app in the app/ folder to make predictions
- Use the saved model to make predictions on new data
- Try additional feature engineering or different models
- Deploy the model to production

The model is now ready for use in the Streamlit application! 🎊
""")

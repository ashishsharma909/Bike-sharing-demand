"""
Helper functions for bike sharing demand prediction project
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def preprocess_datetime_features(df):
    """
    Extract datetime features from datetime column

    Args:
        df (pd.DataFrame): DataFrame with datetime column

    Returns:
        pd.DataFrame: DataFrame with additional datetime features
    """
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
    """
    Get list of feature columns for model training

    Returns:
        list: List of feature column names
    """
    return [
        'season', 'holiday', 'workingday', 'weather',
        'temp', 'atemp', 'humidity', 'windspeed',
        'hour', 'day', 'month', 'year', 'dayofweek', 'quarter',
        'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
    ]

def create_time_based_split(df, test_size=0.2):
    """
    Create time-based train/test split (not random)

    Args:
        df (pd.DataFrame): DataFrame with datetime column
        test_size (float): Proportion of data for testing

    Returns:
        tuple: (train_df, test_df)
    """
    df_sorted = df.sort_values('datetime')
    split_idx = int(len(df_sorted) * (1 - test_size))

    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()

    return train_df, test_df

def calculate_metrics(y_true, y_pred):
    """
    Calculate regression metrics

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        dict: Dictionary with RMSE, MAE, and R2 scores
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

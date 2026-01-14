import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras.optimizers import Adam
import joblib
import os

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 70)
print("🌱 DESERT BLOOM - LSTM Model Training")
print("=" * 70)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n📂 Loading training data...")
df = pd.read_csv('greenhouse_training_data.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"✅ Loaded {len(df)} records")
print(f"   Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(
    f"   Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")

# ============================================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================================

print("\n🔧 Engineering features...")

# Temperature difference (key indicator of cooling need)
df['temp_difference'] = df['external_temp'] - df['internal_temp']

# Cyclic encoding of hour (so 23:00 and 00:00 are close)
# This helps the model understand time cyclically
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

# Cyclic encoding of season
df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

# Is it peak electricity pricing? (binary feature)
df['is_peak_price'] = (df['electricity_price'] == 0.35).astype(int)

# Moving averages (helps capture trends)
df['temp_ma_6h'] = df['external_temp'].rolling(window=6, min_periods=1).mean()
df['humidity_ma_6h'] = df['external_humidity'].rolling(
    window=6, min_periods=1).mean()

print(f"✅ Created {len(df.columns)} total features")

# ============================================================================
# STEP 3: SELECT FEATURES
# ============================================================================

# Input features (X) - what the model learns from
feature_columns = [
    'external_temp',           # Outside temperature
    'external_humidity',       # Outside humidity
    'solar_radiation',         # Solar heating
    'wind_speed',             # Affects heat transfer
    'internal_temp',          # Current greenhouse temp
    'internal_humidity',      # Current greenhouse humidity
    'temp_difference',        # How much warmer outside is
    'hour_sin', 'hour_cos',   # Time of day (cyclic)
    'day_sin', 'day_cos',     # Season (cyclic)
    'electricity_price',      # Cost consideration
    'is_peak_price',          # Peak pricing flag
    'temp_ma_6h',            # Temperature trend
    'humidity_ma_6h'         # Humidity trend
]

# Output (Y) - what we want to predict
target_column = 'cooling_intensity'

print(f"\n📊 Model Configuration:")
print(f"   Input features: {len(feature_columns)}")
print(f"   Target: {target_column}")
print(f"   Features: {', '.join(feature_columns)}")

# ============================================================================
# STEP 4: PREPARE DATA FOR LSTM
# ============================================================================

print("\n🔄 Preparing data for LSTM...")

# Extract features and target
X = df[feature_columns].values
y = df[target_column].values.reshape(-1, 1)

print(f"   X shape: {X.shape}")
print(f"   y shape: {y.shape}")

# Scale features to 0-1 range (CRITICAL for neural networks)
# Neural networks work best when all inputs are in similar ranges
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

print(
    f"   ✅ Features scaled to range: [{X_scaled.min():.2f}, {X_scaled.max():.2f}]")

# Create sequences for LSTM
# LSTM needs sequences of data, not single points
# We use past 24 hours to predict the next hour

TIME_STEPS = 24  # Look back 24 hours


def create_sequences(X, y, time_steps):
    """
    Convert data into sequences for LSTM

    Example: If time_steps=24, we take hours 0-23 to predict hour 24,
             then hours 1-24 to predict hour 25, etc.
    """
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        # Get sequence of past time_steps hours
        Xs.append(X[i:(i + time_steps)])
        # Get target value for next hour
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)


print(f"\n   Creating sequences (using past {TIME_STEPS} hours)...")
X_seq, y_seq = create_sequences(X_scaled, y_scaled, TIME_STEPS)

print(f"   ✅ Sequences created:")
print(f"      X shape: {X_seq.shape} (samples, time_steps, features)")
print(f"      y shape: {y_seq.shape} (samples, 1)")

# ============================================================================
# STEP 5: SPLIT DATA (IMPORTANT: No shuffling for time series!)
# ============================================================================

print("\n✂️  Splitting data...")

# For time series, we NEVER shuffle
# We use the first 80% for training, last 20% for testing
# This simulates real-world: train on past, test on future

split_index = int(0.8 * len(X_seq))

X_train = X_seq[:split_index]
X_test = X_seq[split_index:]
y_train = y_seq[:split_index]
y_test = y_seq[split_index:]

print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Test set: {X_test.shape[0]} samples")
print(f"   Train/test split: 80/20")

# ============================================================================
# STEP 6: BUILD LSTM MODEL
# ============================================================================

print("\n🏗️  Building LSTM model...")

model = Sequential([
    # First LSTM layer
    # 64 units = how many "memory cells"
    # return_sequences=True means output goes to next LSTM layer
    LSTM(64,
         activation='relu',
         return_sequences=True,
         input_shape=(TIME_STEPS, len(feature_columns))),

    # Dropout prevents overfitting by randomly turning off 20% of neurons
    Dropout(0.2),

    # Second LSTM layer
    LSTM(32, activation='relu'),
    Dropout(0.2),

    # Dense layer for processing
    Dense(16, activation='relu'),

    # Output layer - predicts cooling intensity
    Dense(1)  # Single value output
])

# Compile model (explicit classes so saving/loading in .keras format is robust)
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss=MeanSquaredError(),
    metrics=[MeanAbsoluteError()]
)

print("\n📋 Model Architecture:")
model.summary()

# ============================================================================
# STEP 7: TRAIN MODEL
# ============================================================================

print("\n🚀 Starting training...")

# Callbacks
# EarlyStopping: stops training if validation loss doesn't improve
# ModelCheckpoint: saves best model during training

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        'cooling_optimizer_lstm.keras',   # save best model in modern .keras format
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
]


# Train the model
history = model.fit(
    X_train, y_train,
    epochs=100,              # Maximum 100 epochs
    batch_size=32,           # Process 32 samples at a time
    validation_split=0.2,    # Use 20% of training data for validation
    callbacks=callbacks,
    verbose=1                # Show progress bar
)

print("\n✅ Training complete!")

# ============================================================================
# STEP 8: EVALUATE MODEL
# ============================================================================

print("\n📊 Evaluating model on test set...")

# Make predictions
y_pred_scaled = model.predict(X_test, verbose=0)

# Transform back to original scale
y_test_actual = scaler_y.inverse_transform(y_test)
y_pred_actual = scaler_y.inverse_transform(y_pred_scaled)

# Calculate metrics
mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
r2 = r2_score(y_test_actual, y_pred_actual)

print(f"\n🎯 Model Performance:")
print(f"   Mean Absolute Error (MAE): {mae:.2f}% cooling intensity")
print(f"   Root Mean Squared Error (RMSE): {rmse:.2f}%")
print(f"   R² Score: {r2:.4f} (1.0 is perfect)")

# Error analysis
errors = np.abs(y_test_actual - y_pred_actual)
print(f"\n   Error Statistics:")
print(f"   - Average error: {errors.mean():.2f}%")
print(f"   - Max error: {errors.max():.2f}%")
print(f"   - 95% of predictions within: ±{np.percentile(errors, 95):.2f}%")

# ============================================================================
# STEP 9: VISUALIZE RESULTS
# ============================================================================

print("\n📈 Creating visualizations...")

# Create output directory for plots
os.makedirs('plots', exist_ok=True)

# Plot 1: Training history
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Model Training History')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['mean_absolute_error'], label='Training MAE')
plt.plot(history.history['val_mean_absolute_error'], label='Validation MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.title('Model Accuracy History')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('plots/training_history.png', dpi=300)
print("   ✅ Saved: plots/training_history.png")

# Plot 2: Predictions vs Actual (first 200 hours of test set)
plt.figure(figsize=(15, 6))
sample_size = min(200, len(y_test_actual))
plt.plot(y_test_actual[:sample_size],
         label='Actual Cooling', alpha=0.7, linewidth=2)
plt.plot(y_pred_actual[:sample_size],
         label='Predicted Cooling', alpha=0.7, linewidth=2)
plt.fill_between(range(sample_size),
                 y_test_actual[:sample_size].flatten(),
                 y_pred_actual[:sample_size].flatten(),
                 alpha=0.2, color='red', label='Prediction Error')
plt.xlabel('Time (hours)')
plt.ylabel('Cooling Intensity (%)')
plt.title('LSTM Predictions vs Actual Values (Test Set)')
plt.legend()
plt.grid(True)
plt.savefig('plots/predictions_vs_actual.png', dpi=300)
print("   ✅ Saved: plots/predictions_vs_actual.png")

# Plot 3: Error distribution
plt.figure(figsize=(10, 6))
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Absolute Error (%)')
plt.ylabel('Frequency')
plt.title('Prediction Error Distribution')
plt.axvline(errors.mean(), color='red', linestyle='--',
            linewidth=2, label=f'Mean: {errors.mean():.2f}%')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('plots/error_distribution.png', dpi=300)
print("   ✅ Saved: plots/error_distribution.png")

# Plot 4: Scatter plot (Predicted vs Actual)
plt.figure(figsize=(8, 8))
plt.scatter(y_test_actual, y_pred_actual, alpha=0.3, s=10)
plt.plot([y_test_actual.min(), y_test_actual.max()],
         [y_test_actual.min(), y_test_actual.max()],
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Cooling Intensity (%)')
plt.ylabel('Predicted Cooling Intensity (%)')
plt.title('Prediction Accuracy Scatter Plot')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('plots/scatter_plot.png', dpi=300)
print("   ✅ Saved: plots/scatter_plot.png")

plt.close('all')

# ============================================================================
# STEP 10: SAVE MODEL AND SCALERS
# ============================================================================

print("\n💾 Saving model and preprocessing objects...")

# Save the trained model (native .keras format)
model.save('cooling_optimizer_lstm.keras')
print("   ✅ Saved: cooling_optimizer_lstm.keras")

# Save the scalers (needed for making predictions later)
joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')
joblib.dump(feature_columns, 'feature_columns.pkl')
print("   ✅ Saved: scaler_X.pkl, scaler_y.pkl, feature_columns.pkl")

# Save a summary report
with open('model_report.txt', 'w') as f:
    f.write("=" * 70 + "\n")
    f.write("DESERT BLOOM - LSTM MODEL TRAINING REPORT\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Training Date: {pd.Timestamp.now()}\n\n")
    f.write(f"Dataset Size: {len(df)} records\n")
    f.write(f"Training Samples: {len(X_train)}\n")
    f.write(f"Test Samples: {len(X_test)}\n\n")
    f.write(f"Model Architecture:\n")
    f.write(f"  - Type: LSTM (Long Short-Term Memory)\n")
    f.write(f"  - Input: {TIME_STEPS} hours lookback\n")
    f.write(f"  - Features: {len(feature_columns)}\n")
    f.write(f"  - Layers: LSTM(64) -> LSTM(32) -> Dense(16) -> Dense(1)\n\n")
    f.write(f"Performance Metrics:\n")
    f.write(f"  - MAE: {mae:.2f}% cooling intensity\n")
    f.write(f"  - RMSE: {rmse:.2f}%\n")
    f.write(f"  - R² Score: {r2:.4f}\n")
    f.write(f"  - Avg Error: {errors.mean():.2f}%\n")
    f.write(f"  - Max Error: {errors.max():.2f}%\n\n")
    f.write(f"Features Used:\n")
    for i, feat in enumerate(feature_columns, 1):
        f.write(f"  {i}. {feat}\n")

print("   ✅ Saved: model_report.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 70)
print("✅ MODEL TRAINING COMPLETE!")
print("=" * 70)
print(f"\n📊 Summary:")
print(f"   ✓ Model trained on {len(X_train)} samples")
print(f"   ✓ Tested on {len(X_test)} samples")
print(f"   ✓ Average prediction error: {mae:.2f}%")
print(f"   ✓ Model accuracy (R²): {r2:.4f}")
print(f"\n📁 Generated Files:")
print(f"   ✓ cooling_optimizer_lstm.keras (trained model)")
print(f"   ✓ scaler_X.pkl, scaler_y.pkl (preprocessing)")
print(f"   ✓ plots/ directory (4 visualizations)")
print(f"   ✓ model_report.txt (detailed report)")
print(f"\n🚀 Next Step: Run 'python predict.py' to make predictions!")
print("=" * 70)

import pandas as pd
import numpy as np
from tensorflow import keras
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("🌱 DESERT BLOOM - Predictive Cooling Optimizer")
print("=" * 70)

# ============================================================================
# LOAD TRAINED MODEL AND PREPROCESSING OBJECTS
# ============================================================================

print("\n📦 Loading trained model...")
model = keras.models.load_model('cooling_optimizer_lstm.keras')
scaler_X = joblib.load('scaler_X.pkl')
scaler_y = joblib.load('scaler_y.pkl')
feature_columns = joblib.load('feature_columns.pkl')

feature_columns = joblib.load('feature_columns.pkl')
n_features = len(feature_columns)
print(f"n_features = {n_features}")
# Quick model shape check (works if model loaded)
print("Model input shape:", model.input_shape)  # e.g. (None, 24, n_features)

print(f"✅ Model loaded successfully")
print(f"   Features: {len(feature_columns)}")

# ============================================================================
# SIMULATE WEATHER FORECAST (In real app, use API)
# ============================================================================


def simulate_weather_forecast(hours=24):
    """
    Simulate weather forecast for next 24-48 hours
    In production, replace with OpenWeatherMap API
    """
    now = datetime.now()
    forecast = []

    for i in range(hours):
        future_time = now + timedelta(hours=i)
        hour = future_time.hour
        day_of_year = future_time.timetuple().tm_yday

        # Simulate Qatar summer temperature pattern
        base_temp = 42 + 6 * np.sin((hour - 14) * np.pi / 12)  # Peak at 2pm
        seasonal = 3 * np.sin(2 * np.pi * day_of_year / 365)
        noise = np.random.normal(0, 1.5)
        temp = base_temp + seasonal + noise

        # Humidity (inversely related to temperature)
        humidity = 45 - 15 * \
            np.sin((hour - 14) * np.pi / 12) + np.random.normal(0, 3)
        humidity = max(15, min(75, humidity))

        # Solar radiation
        if 6 <= hour <= 18:
            solar = 800 * np.sin((hour - 6) * np.pi / 12) + \
                np.random.normal(0, 50)
        else:
            solar = 0
        solar = max(0, solar)

        # Wind speed
        wind = 3 + 2 * np.random.random()

        forecast.append({
            'timestamp': future_time,
            'hour': hour,
            'day_of_year': day_of_year,
            'external_temp': round(temp, 2),
            'external_humidity': round(humidity, 2),
            'solar_radiation': round(solar, 2),
            'wind_speed': round(wind, 2)
        })

    return forecast

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================


def predict_optimal_cooling(current_state, weather_forecast):
    """
    Predict optimal cooling schedule for next 24-48 hours

    Args:
        current_state: dict with current greenhouse conditions
            - internal_temp: Current temperature inside (°C)
            - internal_humidity: Current humidity inside (%)
        weather_forecast: list of weather predictions from simulate_weather_forecast()

    Returns:
        List of predictions with cooling recommendations
    """

    predictions = []

    # Start with current greenhouse state
    internal_temp = current_state['internal_temp']
    internal_humidity = current_state['internal_humidity']

    # We need 24 hours of history for LSTM
    # For demo, we'll create a simple history
    history = []

    print(
        f"\n🔮 Generating predictions for next {len(weather_forecast)} hours...\n")

    for i, forecast_hour in enumerate(weather_forecast):
        hour = forecast_hour['hour']
        day_of_year = forecast_hour['day_of_year']

        # Calculate time-based features
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        day_sin = np.sin(2 * np.pi * day_of_year / 365)
        day_cos = np.cos(2 * np.pi * day_of_year / 365)

        # Electricity pricing
        if 12 <= hour <= 18:
            electricity_price = 0.35  # Peak
        elif 6 <= hour < 12 or 18 < hour <= 22:
            electricity_price = 0.30  # Standard
        else:
            electricity_price = 0.20  # Off-peak

        is_peak_price = 1 if electricity_price == 0.35 else 0

        # Temperature difference
        temp_difference = forecast_hour['external_temp'] - internal_temp

        # Moving averages (simplified - use last 6 values if available)
        if len(history) >= 6:
            temp_ma_6h = np.mean([h['external_temp'] for h in history[-6:]])
            humidity_ma_6h = np.mean([h['external_humidity']
                                     for h in history[-6:]])
        else:
            temp_ma_6h = forecast_hour['external_temp']
            humidity_ma_6h = forecast_hour['external_humidity']

        # Prepare feature vector (must match training feature order)
        features = np.array([[
            forecast_hour['external_temp'],
            forecast_hour['external_humidity'],
            forecast_hour['solar_radiation'],
            forecast_hour['wind_speed'],
            internal_temp,
            internal_humidity,
            temp_difference,
            hour_sin,
            hour_cos,
            day_sin,
            day_cos,
            electricity_price,
            is_peak_price,
            temp_ma_6h,
            humidity_ma_6h
        ]])

        # Scale features
        features_scaled = scaler_X.transform(features)

        # Create sequence for LSTM (needs 24 time steps)
        if len(history) < 24:
            # Build synthetic history by estimating past conditions
            synthetic_history = []
            for j in range(24 - len(history)):
                hours_ago = 24 - j
                past_hour_of_day = (hour - hours_ago) % 24

                # Estimate temperature was cooler in past
                past_external_temp = forecast_hour['external_temp'] - (
                    hours_ago * 0.3)
                past_internal_temp = internal_temp - (hours_ago * 0.2)

                # Estimate other conditions
                past_humidity = forecast_hour['external_humidity'] + \
                    (hours_ago * 0.5)
                past_solar = 0 if past_hour_of_day < 6 or past_hour_of_day > 18 else forecast_hour[
                    'solar_radiation'] * 0.8

                past_features = np.array([[
                    past_external_temp,
                    past_humidity,
                    past_solar,
                    forecast_hour['wind_speed'],
                    past_internal_temp,
                    internal_humidity,
                    past_external_temp - past_internal_temp,
                    np.sin(2 * np.pi * past_hour_of_day / 24),
                    np.cos(2 * np.pi * past_hour_of_day / 24),
                    day_sin,
                    day_cos,
                    electricity_price,
                    is_peak_price,
                    past_external_temp,
                    past_humidity
                ]])

                synthetic_history.append(scaler_X.transform(past_features)[0])

            # Combine synthetic past with real history
            all_history = synthetic_history + \
                [h['features_scaled'] for h in history]
            sequence = np.array(all_history[-24:])
        else:
            # Use actual history
            sequence = np.array([h['features_scaled'] for h in history[-24:]])

        sequence = sequence.reshape(1, 24, -1)

        # Make ML prediction
        cooling_pred_scaled = model.predict(sequence, verbose=0)
        cooling_ml = scaler_y.inverse_transform(cooling_pred_scaled)[0][0]

        # Calculate physics-based baseline (safety fallback)
        temp_diff = forecast_hour['external_temp'] - internal_temp

        if forecast_hour['external_temp'] > 47:
            cooling_baseline = 85
        elif forecast_hour['external_temp'] > 43:
            cooling_baseline = 70 + (temp_diff * 0.5)
        elif forecast_hour['external_temp'] > 40:
            cooling_baseline = 55 + (temp_diff * 0.4)
        else:
            cooling_baseline = 40 + (temp_diff * 0.3)

        # Adjust for solar load
        if forecast_hour['solar_radiation'] > 600:
            cooling_baseline += 5

        # Adjust for internal temperature stress
        if internal_temp > 37:
            cooling_baseline += (internal_temp - 37) * 2

        cooling_baseline = max(30, min(95, cooling_baseline))

        # Blend predictions: 60% physics baseline, 40% ML
        cooling_pred = 0.6 * cooling_baseline + 0.4 * cooling_ml

        # Calculate confidence
        confidence = 100 - abs(cooling_ml - cooling_baseline)
        confidence = max(50, min(95, confidence))

        # Ensure valid range
        cooling_pred = max(0, min(100, cooling_pred))

        # Calculate expected energy consumption
        # Assume max cooling capacity is 12 kW
        energy_consumption = (cooling_pred / 100) * 12
        cost = energy_consumption * electricity_price

        # Simulate effect on internal conditions
        # This is a simplified thermal model
        heat_gain = (forecast_hour['external_temp'] - internal_temp) * 0.15
        solar_gain = forecast_hour['solar_radiation'] * 0.003
        cooling_effect = -cooling_pred * 0.08

        internal_temp += heat_gain + solar_gain + cooling_effect
        internal_temp = max(25, min(50, internal_temp))

        # Humidity changes with temperature
        humidity_change = (
            forecast_hour['external_humidity'] - internal_humidity) * 0.1
        humidity_change -= (cooling_pred * 0.05)
        internal_humidity += humidity_change
        internal_humidity = max(30, min(90, internal_humidity))

        # Calculate plant stress
        if internal_temp > 38:
            plant_stress = min(100, (internal_temp - 38) * 10)
        else:
            plant_stress = 0

        # Store prediction
        pred = {
            'timestamp': forecast_hour['timestamp'],
            'hour': hour,
            'external_temp': round(forecast_hour['external_temp'], 1),
            'external_humidity': round(forecast_hour['external_humidity'], 1),
            'solar_radiation': round(forecast_hour['solar_radiation'], 1),
            'predicted_cooling': round(cooling_pred, 1),
            'confidence': round(confidence, 1),
            'ml_component': round(cooling_ml, 1),
            'physics_component': round(cooling_baseline, 1),
            'predicted_internal_temp': round(internal_temp, 1),
            'predicted_internal_humidity': round(internal_humidity, 1),
            'energy_kwh': round(energy_consumption, 2),
            'cost_qar': round(cost, 2),
            'electricity_price': electricity_price,
            'plant_stress': round(plant_stress, 1)
        }

        predictions.append(pred)

        # Add to history
        history.append({
            'external_temp': forecast_hour['external_temp'],
            'external_humidity': forecast_hour['external_humidity'],
            'features_scaled': features_scaled[0]
        })

    return predictions

# ============================================================================
# DISPLAY RESULTS
# ============================================================================


def display_predictions(predictions):
    """
    Display predictions in a readable format
    """
    print("=" * 90)
    print("🌡️  OPTIMAL COOLING SCHEDULE - NEXT 24 HOURS")
    print("=" * 90)

    total_energy = 0
    total_cost = 0
    peak_temp = 0
    high_stress_hours = 0

    print(f"\n{'Time':<12} {'ExtC':<8} {'IntC':<8} {'Cool%':<8} {'Conf%':<8} {'Energy':<10} {'Cost':<10}")
    print("-" * 95)

    for i, pred in enumerate(predictions):
        # Print every 2 hours for readability
        if i % 2 == 0:
            time_str = pred['timestamp'].strftime('%I:%M %p')
            conf_symbol = "✓" if pred['confidence'] > 75 else "~"

            print(f"{time_str:<12} "
                  f"{pred['external_temp']:<8} "
                  f"{pred['predicted_internal_temp']:<8} "
                  f"{pred['predicted_cooling']:<8} "
                  f"{conf_symbol} {pred['confidence']:.0f}%   "
                  f"{pred['energy_kwh']:.2f} kWh  "
                  f"QAR {pred['cost_qar']:<6.2f}")

        # These lines MUST be inside the for loop (8 spaces from left)
        total_energy += pred['energy_kwh']
        total_cost += pred['cost_qar']
        peak_temp = max(peak_temp, pred['external_temp'])
        if pred['plant_stress'] > 20:
            high_stress_hours += 1

    # These lines are OUTSIDE the for loop (4 spaces from left)
    print("-" * 95)
    print(f"\n📊 24-HOUR SUMMARY:")
    print(f"   💡 Total Energy: {round(total_energy, 2)} kWh")
    print(f"   💰 Total Cost: QAR {round(total_cost, 2)}")
    print(f"   🌡️  Peak External Temp: {round(peak_temp, 1)}°C")
    print(f"   🌱 High Stress Hours: {high_stress_hours} hours")
    print(
        f"   📈 Average Cooling: {round(np.mean([p['predicted_cooling'] for p in predictions]), 1)}%")

    # Energy efficiency insights
    peak_hours = [p for p in predictions if p['electricity_price'] == 0.35]
    offpeak_hours = [p for p in predictions if p['electricity_price'] == 0.20]

    if peak_hours:
        peak_avg_cooling = np.mean([p['predicted_cooling']
                                   for p in peak_hours])
        print(
            f"   ⚡ Avg Cooling During Peak Pricing: {round(peak_avg_cooling, 1)}%")

    if offpeak_hours:
        offpeak_avg_cooling = np.mean(
            [p['predicted_cooling'] for p in offpeak_hours])
        print(
            f"   💚 Avg Cooling During Off-Peak: {round(offpeak_avg_cooling, 1)}%")

    print("=" * 90)

# ============================================================================
# MAIN EXECUTION
# ============================================================================


if __name__ == "__main__":

    # Current greenhouse conditions (you can modify these)
    current_state = {
        'internal_temp': 36.5,
        'internal_humidity': 62.0
    }

    print(f"\n📍 Current Greenhouse Conditions:")
    print(f"   Temperature: {current_state['internal_temp']}°C")
    print(f"   Humidity: {current_state['internal_humidity']}%")

    # Get weather forecast
    print(f"\n🌤️  Fetching weather forecast...")
    weather_forecast = simulate_weather_forecast(hours=24)
    print(f"   ✅ Forecast retrieved for next 24 hours")

    # Generate predictions
    predictions = predict_optimal_cooling(current_state, weather_forecast)

    # Display results
    display_predictions(predictions)

    # Save predictions to CSV
    df_predictions = pd.DataFrame(predictions)
    df_predictions.to_csv('cooling_predictions.csv', index=False)
    print(f"\n💾 Predictions saved to: cooling_predictions.csv")

    # Show optimization insights
    print(f"\n💡 KEY INSIGHTS:")

    # Find heat wave hours
    hot_hours = [p for p in predictions if p['external_temp'] > 45]
    if hot_hours:
        print(f"   🔥 Heat Wave Detected: {len(hot_hours)} hours above 45°C")
        print(f"      Recommended max cooling during these hours")

    # Find cost optimization opportunities
    high_cost_hours = [
        p for p in predictions if p['electricity_price'] == 0.35]
    if high_cost_hours:
        avg_cost = np.mean([p['cost_qar'] for p in high_cost_hours])
        print(f"   💰 Peak pricing period: {len(high_cost_hours)} hours")
        print(
            f"      Consider pre-cooling before peak hours to save QAR {round(avg_cost * 0.2, 2)}/hour")

    # Plant health
    stress_hours = [p for p in predictions if p['plant_stress'] > 30]
    if stress_hours:
        print(
            f"   ⚠️  Plant Stress Alert: {len(stress_hours)} hours with high stress")
        print(f"      Increase cooling intensity during these periods")
    else:
        print(f"   ✅ Plant Health: Optimal conditions maintained throughout forecast")

    print(f"\n🚀 Ready for dashboard integration!")
    print("=" * 90)

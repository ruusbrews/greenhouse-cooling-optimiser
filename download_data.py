import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import zipfile
import os


def download_uci_energy_dataset():
    """
    Download UCI Appliances Energy dataset
    This has temperature, humidity, and energy consumption data
    """
    print("📥 Downloading UCI Energy Dataset...")

    url = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"

    try:
        # Download
        response = requests.get(url, stream=True)
        with open('energy_data.zip', 'wb') as f:
            f.write(response.content)

        # Extract
        with zipfile.ZipFile('energy_data.zip', 'r') as zip_ref:
            zip_ref.extractall('raw_data')

        print("✅ Dataset downloaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error downloading: {e}")
        return False


def prepare_greenhouse_data():
    """
    Convert UCI energy data into greenhouse-like format
    """
    print("\n🔄 Converting to greenhouse format...")

    # Read the UCI dataset
    # It should be in raw_data folder after extraction
    try:
        df = pd.read_csv('raw_data/energydata_complete.csv')
    except:
        # If file structure different, try to find it
        for root, dirs, files in os.walk('raw_data'):
            for file in files:
                if file.endswith('.csv'):
                    df = pd.read_csv(os.path.join(root, file))
                    break

    print(f"Original data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # Rename columns to match greenhouse terminology
    # UCI dataset has: date, Appliances (energy), lights, T1-T9 (temps), RH_1-RH_9 (humidity), etc.

    df_greenhouse = pd.DataFrame()

    # Parse timestamp
    df_greenhouse['timestamp'] = pd.to_datetime(df['date'])

    # External conditions (use outdoor temp and humidity if available)
    # T6 is typically outdoor temp in this dataset
    if 'T6' in df.columns:
        df_greenhouse['external_temp'] = df['T6']
    else:
        df_greenhouse['external_temp'] = df[[
            col for col in df.columns if col.startswith('T')]].mean(axis=1)

    # Scale temperature to Middle East range (original is in Celsius, ~5-30°C)
    # We'll shift it to 35-50°C range to simulate Qatar
    df_greenhouse['external_temp'] = df_greenhouse['external_temp'] + 20

    # External humidity
    if 'RH_6' in df.columns:
        df_greenhouse['external_humidity'] = df['RH_6']
    else:
        df_greenhouse['external_humidity'] = df[[
            col for col in df.columns if col.startswith('RH')]].mean(axis=1)

    # Internal conditions (use indoor measurements)
    if 'T1' in df.columns:
        df_greenhouse['internal_temp'] = df['T1'] + \
            15  # Shift to greenhouse range
    else:
        df_greenhouse['internal_temp'] = df_greenhouse['external_temp'] - 5

    if 'RH_1' in df.columns:
        df_greenhouse['internal_humidity'] = df['RH_1']
    else:
        df_greenhouse['internal_humidity'] = df_greenhouse['external_humidity'] + 10

    # Energy consumption (Appliances column)
    if 'Appliances' in df.columns:
        # Scale to typical greenhouse cooling range (0-20 kWh)
        df_greenhouse['energy_consumption'] = df['Appliances'] / 100
    else:
        df_greenhouse['energy_consumption'] = 10  # Default value

    # Add time features
    df_greenhouse['hour'] = df_greenhouse['timestamp'].dt.hour
    df_greenhouse['day_of_year'] = df_greenhouse['timestamp'].dt.dayofyear
    df_greenhouse['month'] = df_greenhouse['timestamp'].dt.month

    # Calculate solar radiation (estimated from time of day)
    df_greenhouse['solar_radiation'] = df_greenhouse['hour'].apply(
        lambda h: 800 * np.sin((h - 6) * np.pi / 12) if 6 <= h <= 18 else 0
    )

    # Wind speed (simulate)
    df_greenhouse['wind_speed'] = 3 + 2 * np.random.random(len(df_greenhouse))

# Calculate cooling intensity with realistic complexity
    base_cooling = (df_greenhouse['energy_consumption'] / 12) * 100

    # Add realistic variations:
    # 1. Equipment degradation (random 2% of time)
    equipment_mask = np.random.random(len(df_greenhouse)) < 0.02
    equipment_efficiency = np.where(
        equipment_mask, np.random.uniform(0.6, 0.85, len(df_greenhouse)), 1.0)

    # 2. Cost-conscious adjustments during peak hours
    peak_reduction = np.where(
        (df_greenhouse['hour'] >= 12) & (df_greenhouse['hour'] <= 18) & (
            np.random.random(len(df_greenhouse)) < 0.3),
        0.9,
        1.0
    )

    # 3. Farmer manual overrides (5% random)
    override_mask = np.random.random(len(df_greenhouse)) < 0.05
    override_values = np.random.uniform(30, 95, len(df_greenhouse))

    # 4. Emergency cooling for high internal temps
    emergency_boost = np.where(
        df_greenhouse['internal_temp'] > 38, (df_greenhouse['internal_temp'] - 38) * 3, 0)

    # Combine all factors
    df_greenhouse['cooling_intensity'] = base_cooling * \
        equipment_efficiency * peak_reduction + emergency_boost
    df_greenhouse['cooling_intensity'] = np.where(
        override_mask, override_values, df_greenhouse['cooling_intensity'])

    # Add sensor noise
    df_greenhouse['cooling_intensity'] += np.random.normal(
        0, 1.5, len(df_greenhouse))

    df_greenhouse['cooling_intensity'] = df_greenhouse['cooling_intensity'].clip(
        0, 100)

    # Electricity price (time-of-use pricing)
    def get_electricity_price(hour):
        if 12 <= hour <= 18:
            return 0.35  # Peak
        elif 6 <= hour < 12 or 18 < hour <= 22:
            return 0.30  # Standard
        else:
            return 0.20  # Off-peak

    df_greenhouse['electricity_price'] = df_greenhouse['hour'].apply(
        get_electricity_price)

    # Plant stress indicator (simplified)
    df_greenhouse['plant_stress'] = df_greenhouse['internal_temp'].apply(
        lambda t: min(100, max(0, (t - 38) * 10)) if t > 38 else 0
    )

    # Remove any rows with missing values
    df_greenhouse = df_greenhouse.dropna()

    print(f"\n✅ Greenhouse data prepared: {df_greenhouse.shape}")
    print(f"\nData preview:")
    print(df_greenhouse.head())
    print(f"\nData summary:")
    print(df_greenhouse.describe())

    # Save processed data
    df_greenhouse.to_csv('greenhouse_training_data.csv', index=False)
    print(f"\n💾 Saved to greenhouse_training_data.csv")

    return df_greenhouse


def add_weather_api_data(df, api_key=None):
    """
    Optional: Enhance with real weather data from OpenWeatherMap
    """
    if not api_key:
        print("\n⚠️  No weather API key provided. Skipping weather enhancement.")
        print("   Get free key at: https://openweathermap.org/api")
        return df

    print("\n🌤️  Fetching real weather data...")

    # This would fetch historical weather data
    # For now, we'll skip this and use the UCI data

    return df


# Main execution
if __name__ == "__main__":
    print("=" * 60)
    print("🌱 DESERT BLOOM - Data Preparation")
    print("=" * 60)

    # Download dataset
    success = download_uci_energy_dataset()

    if success:
        # Process data
        df = prepare_greenhouse_data()

        print("\n" + "=" * 60)
        print("✅ DATA PREPARATION COMPLETE!")
        print("=" * 60)
        print(f"\nTotal records: {len(df)}")
        print(
            f"Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(
            f"Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")

        # Save a sample for quick inspection
        df.head(100).to_csv('data_sample.csv', index=False)
        print(f"\n📄 Sample saved to data_sample.csv")
    else:
        print("\n⚠️  Dataset download failed.")
        print("Please download manually from:")
        print("https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction")
        print("And place the CSV file in the project folder")

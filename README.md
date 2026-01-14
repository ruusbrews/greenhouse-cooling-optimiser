# 🌱 Desert Bloom - Predictive Cooling Optimizer

An intelligent cooling optimization system for greenhouses in desert environments, using LSTM neural networks to predict and minimize cooling energy consumption while considering electricity pricing.

## 📋 Overview

This project implements a machine learning solution to optimize cooling systems in greenhouses, particularly suited for desert climates like Qatar. The system uses historical weather data, internal conditions, and electricity pricing to forecast cooling needs and provide cost-effective cooling schedules.

### Key Features
- **LSTM-based Prediction**: 24-hour lookback model for accurate cooling intensity forecasting
- **Cost Optimization**: Considers peak/off-peak electricity pricing ($0.35 vs $0.25/kWh)
- **Feature Engineering**: Cyclic time encoding, moving averages, and temperature differentials
- **Real-time Simulation**: Weather forecast integration (API-ready)
- **Performance Metrics**: MAE: 6.72%, RMSE: 13.87%

## 🛠 Tech Stack

- **Language**: Python 3.8+
- **Machine Learning**: TensorFlow/Keras (LSTM), Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Utilities**: Joblib, Requests

## 📁 Project Structure

```
desert-bloom-cooling/
├── cooling_optimizer_lstm.keras    # Trained LSTM model
├── cooling_predictions.csv         # Model prediction outputs
├── data_sample.csv                 # Sample dataset
├── download_data.py                # Data acquisition script
├── greenhouse_training_data.csv    # Processed training data
├── model_report.txt                # Training performance report
├── predict.py                      # Prediction and optimization script
├── train_model.py                  # Model training script
├── plots/                          # Generated visualizations
├── raw_data/
│   └── energydata_complete.csv     # Raw UCI energy dataset
└── README.md                       # This file
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- Virtual environment (recommended)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/ruusbrews/greenhouse-cooling-optimiser.git
   cd greenhouse-cooling-optimiser
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install tensorflow pandas numpy scikit-learn matplotlib seaborn joblib requests
   ```

4. **Download training data**
   ```bash
   python download_data.py
   ```

## 📊 Usage

### Training the Model
```bash
python train_model.py
```
This will:
- Load and preprocess greenhouse training data
- Train the LSTM model with 24-hour sequences
- Save the trained model and scalers
- Generate performance reports and plots

### Making Predictions
```bash
python predict.py
```
This will:
- Load the trained model
- Simulate 24-hour weather forecast
- Generate optimized cooling schedule
- Output predictions to CSV

## 🤖 Model Details

### Architecture
- **Input**: 24-hour sequences with 15 features
- **Layers**: Bidirectional LSTM (64 units) → LSTM (32 units) → Dense (16) → Dense (1)
- **Output**: Cooling intensity percentage (0-100%)

### Features Used
1. External temperature & humidity
2. Solar radiation & wind speed
3. Internal temperature & humidity
4. Temperature difference
5. Cyclic time encodings (hour/day)
6. Electricity pricing & peak flags
7. 6-hour moving averages

### Performance
- **Dataset**: 19,735 records (80/20 train/test split)
- **MAE**: 6.72% cooling intensity
- **RMSE**: 13.87%
- **R² Score**: 0.0321

## 🔧 Configuration

### Model Hyperparameters
- Sequence length: 24 hours
- Batch size: 32
- Epochs: Up to 100 (with early stopping)
- Learning rate: 0.001 (Adam optimizer)
- Dropout: 0.2

### Data Sources
- Primary: UCI Appliances Energy Prediction Dataset
- Adapted for greenhouse cooling simulation
- Electricity pricing: Qatar summer rates ($0.35 peak, $0.25 off-peak)

## 📈 Results & Visualization

Training generates several plots in the `plots/` directory:
- Loss curves during training
- Prediction vs actual comparisons
- Feature importance analysis
- Error distribution histograms

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the energy dataset
- TensorFlow/Keras for the deep learning framework

---</content>

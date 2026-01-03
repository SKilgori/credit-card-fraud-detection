# Advanced Credit Card Fraud Detection

This project implements a robust machine learning pipeline for detecting fraudulent credit card transactions. It leverages state-of-the-art algorithms and best practices in data science to provide a high-performance solution for financial security.

## Features

- **Advanced Modeling**: Utilizes XGBoost for high-accuracy classification.
- **Scalable Pipeline**: Clean and modular code structure for data preprocessing, training, and evaluation.
- **Comprehensive Evaluation**: Uses ROC-AUC, Precision-Recall AUC, and detailed classification reports to assess performance.
- **Synthetic Data Generation**: Includes a script to generate realistic transaction data for testing and development.

## Project Structure

```text
credit_card_fraud_detection/
├── data/               # Dataset storage
├── models/             # Saved model artifacts
├── notebooks/          # Exploratory Data Analysis and experimentation
├── src/                # Source code for the pipeline
│   ├── data_generator.py # Synthetic data generation
│   └── train.py        # Model training and evaluation
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## Getting Started

### Prerequisites

- Python 3.8+
- Virtual environment (recommended)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

1. Generate synthetic data:
   ```bash
   python src/data_generator.py
   ```

2. Train the model:
   ```bash
   python src/train.py
   ```

## Future Enhancements

- **Explainable AI (XAI)**: Integrate SHAP for model interpretability.
- **Hyperparameter Tuning**: Implement Optuna for automated optimization.
- **Real-time Inference**: Develop a FastAPI wrapper for real-time fraud detection.

## License

This project is licensed under the MIT License.

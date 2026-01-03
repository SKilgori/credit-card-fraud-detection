import pandas as pd
import numpy as np

def generate_synthetic_data(n_samples=10000):
    """
    Generates synthetic credit card transaction data mimicking the 2023 Kaggle dataset.
    """
    np.random.seed(42)
    
    # Generate V1-V28 features (normally distributed)
    v_features = np.random.randn(n_samples, 28)
    
    # Generate Amount (log-normal distribution)
    amount = np.random.lognormal(mean=2, sigma=1, size=n_samples)
    
    # Generate Class (balanced for the 2023 version)
    # In the 2023 dataset, it's balanced, so we'll do 50/50
    y = np.random.randint(0, 2, size=n_samples)
    
    # Create DataFrame
    columns = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    data = np.column_stack((v_features, amount, y))
    df = pd.DataFrame(data, columns=columns)
    
    # Add an ID column
    df.insert(0, 'id', range(n_samples))
    
    return df

if __name__ == "__main__":
    df = generate_synthetic_data(20000)
    df.to_csv('credit_card_fraud_detection/data/creditcard_2023.csv', index=False)
    print(f"Generated synthetic data with {len(df)} rows.")

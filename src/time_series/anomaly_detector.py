import pandas as pd
from sklearn.ensemble import IsolationForest

class VolumeAnomalyDetector:
    def __init__(self, contamination: float = 0.05):
        # contamination: Expected anomaly rate (5%)
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.is_trained = False

    def train_and_predict(self, df: pd.DataFrame, feature_col: str = 'ticket_volume') -> pd.DataFrame:
        """Trains the anomaly model on the given column and returns predictions."""
        print("The anomaly detection model is being trained...")
        X = df[[feature_col]]
        
        # Fit and predict
        df['anomaly_score'] = self.model.fit_predict(X)
        
        # Isolation forest marks -1s as anomalies and 1s as normal. 
        # to make true/false
        df['is_anomaly'] = df['anomaly_score'] == -1
        self.is_trained = True
        print(f"Number of anomalies detected: {df['is_anomaly'].sum()}")
        
        return df

if __name__ == "__main__":
    # Test 
    data_path = 'data/processed/time_series_data.csv'  
    try:
        ts_df = pd.read_csv(data_path)
        detector = VolumeAnomalyDetector()
        results_df = detector.train_and_predict(ts_df)
        print("First 5 after anomaly detection:")
        print(results_df[results_df['is_anomaly']].head())
    except FileNotFoundError:
        print("Please first run the data_processor.py file to generate the data.")
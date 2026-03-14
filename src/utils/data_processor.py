import pandas as pd
import os

class CustomerDataProcessor:
    def __init__(self, raw_data_path: str, processed_data_path: str, target_company: str = 'AppleSupport'):
        self.raw_data_path = raw_data_path
        self.processed_data_path = processed_data_path
        self.target_company = target_company
        self.df = None

    def load_and_filter_data(self):
        """Uploads raw data and filters it according to the target company."""
        print(f"Loading data and filtering for {self.target_company} ...")
        # We save memory by only taking the necessary columns
        cols_to_use = ['tweet_id', 'author_id', 'inbound', 'created_at', 'text']
        self.df = pd.read_csv(self.raw_data_path, usecols=cols_to_use)
        
        # Only tweets received by the target company (inbound=True) or tweets written by the company
        # For the sake of simplicity, texts containing the target company name
        self.df = self.df[self.df['text'].str.contains(self.target_company, na=False, case=False)]
        
    def preprocess_time_series(self):
        """It groups the data on an hourly basis for time series and anomaly detection."""
        if self.df is None:
            raise ValueError("First, you must run the load_and_filter_data() method.")
            
        print("Time series data is being prepared...")
        self.df['created_at'] = pd.to_datetime(self.df['created_at'])
        
        # Calculating hourly ticket/demand volume
        time_series_df = self.df.set_index('created_at').resample('h').size().reset_index(name='ticket_volume')
        
        # Saving processed data
        output_file = os.path.join(self.processed_data_path, 'time_series_data.csv')
        time_series_df.to_csv(output_file, index=False)
        print(f"Time series data recorded: {output_file}")
        
    def save_text_data_for_agents(self, sample_size: int = 500):
        """Records sample texts for analysis of agents (psychological/sociological)."""
        if self.df is None:
            raise ValueError("First, you must run the load_and_filter_data() method.")
            
        print(f"{sample_size} text data points are being allocated for agents...")
        agent_data = self.df[self.df['inbound'] == True].head(sample_size)[['created_at', 'text']]
        
        output_file = os.path.join(self.processed_data_path, 'agent_texts.csv')
        agent_data.to_csv(output_file, index=False)
        print(f"Agent text data saved: {output_file}")

# To test when run directly
if __name__ == "__main__":
    processor = CustomerDataProcessor(
        raw_data_path='data/raw/twcs.csv', 
        processed_data_path='data/processed/' 
    )
    processor.load_and_filter_data()
    processor.preprocess_time_series()
    processor.save_text_data_for_agents()
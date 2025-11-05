"""
Data Loading and Preprocessing Utilities for COVID-19 Analysis
Handles efficient loading and preprocessing of COVID-19 dataset for LLM analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json


class COVIDDataLoader:
    """
    Efficient loader for COVID-19 dataset with token-aware preprocessing
    """
    
    def __init__(self, data_path: str = "../data/public/data/owid-covid-data.csv"):
        """
        Initialize the data loader
        
        Args:
            data_path: Path to the COVID-19 CSV file
        """
        self.data_path = Path(data_path)
        self.df = None
        self.metadata = {}
        
    def load_data(self, sample_size: Optional[int] = None, 
                  countries: Optional[List[str]] = None,
                  date_range: Optional[Tuple[str, str]] = None) -> pd.DataFrame:
        """
        Load COVID-19 data with optional filtering for token efficiency
        
        Args:
            sample_size: Limit number of rows (for token efficiency)
            countries: Filter specific countries by ISO code
            date_range: Tuple of (start_date, end_date) in YYYY-MM-DD format
            
        Returns:
            Filtered DataFrame
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
            
        print(f"Loading data from {self.data_path}...")
        
        # Load data in chunks if very large
        chunk_size = 100000
        chunks = []
        
        try:
            for chunk in pd.read_csv(self.data_path, chunksize=chunk_size, low_memory=False):
                # Apply filters if specified
                if countries:
                    chunk = chunk[chunk['iso_code'].isin(countries)]
                
                if date_range:
                    chunk['date'] = pd.to_datetime(chunk['date'])
                    start_date, end_date = date_range
                    chunk = chunk[(chunk['date'] >= start_date) & (chunk['date'] <= end_date)]
                
                chunks.append(chunk)
                
                if sample_size and len(pd.concat(chunks)) >= sample_size:
                    break
            
            self.df = pd.concat(chunks, ignore_index=True)
            
            # Sample if requested
            if sample_size and len(self.df) > sample_size:
                self.df = self.df.sample(n=sample_size, random_state=42)
            
            # Convert date column
            if 'date' in self.df.columns:
                self.df['date'] = pd.to_datetime(self.df['date'])
            
            print(f"Loaded {len(self.df)} rows and {len(self.df.columns)} columns")
            return self.df
            
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def get_summary_stats(self, max_rows: int = 1000) -> Dict:
        """
        Generate summary statistics for efficient token usage
        Returns key statistics without loading full dataset into prompt
        
        Args:
            max_rows: Maximum rows to analyze for summary
            
        Returns:
            Dictionary with summary statistics
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        df_sample = self.df.head(max_rows) if len(self.df) > max_rows else self.df
        
        summary = {
            'total_rows': len(self.df),
            'sample_rows_analyzed': len(df_sample),
            'date_range': {
                'start': str(df_sample['date'].min()) if 'date' in df_sample.columns else None,
                'end': str(df_sample['date'].max()) if 'date' in df_sample.columns else None
            },
            'countries': df_sample['location'].nunique() if 'location' in df_sample.columns else 0,
            'total_countries_in_dataset': self.df['location'].nunique() if 'location' in self.df.columns else 0,
            'key_metrics': {}
        }
        
        # Key metrics to summarize
        key_columns = ['total_cases', 'total_deaths', 'total_vaccinations', 
                      'new_cases', 'new_deaths', 'icu_patients']
        
        for col in key_columns:
            if col in df_sample.columns:
                summary['key_metrics'][col] = {
                    'mean': float(df_sample[col].mean()) if df_sample[col].dtype in ['float64', 'int64'] else None,
                    'max': float(df_sample[col].max()) if df_sample[col].dtype in ['float64', 'int64'] else None,
                    'non_null_count': int(df_sample[col].notna().sum())
                }
        
        return summary
    
    def detect_anomalies(self, metric: str = 'new_cases', 
                        threshold_std: float = 3.0,
                        country: Optional[str] = None) -> pd.DataFrame:
        """
        Detect anomalies in COVID-19 data using statistical methods
        
        Args:
            metric: Column name to analyze
            threshold_std: Number of standard deviations for anomaly detection
            country: Optional country filter
            
        Returns:
            DataFrame with anomalies marked
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        df_analysis = self.df.copy()
        
        if country:
            df_analysis = df_analysis[df_analysis['location'] == country]
        
        if metric not in df_analysis.columns:
            raise ValueError(f"Metric '{metric}' not found in dataset")
        
        # Remove nulls for calculation
        df_metric = df_analysis[df_analysis[metric].notna()].copy()
        
        if len(df_metric) == 0:
            return pd.DataFrame()
        
        # Calculate z-score
        mean = df_metric[metric].mean()
        std = df_metric[metric].std()
        
        if std == 0:
            return pd.DataFrame()
        
        df_metric['z_score'] = (df_metric[metric] - mean) / std
        df_metric['is_anomaly'] = abs(df_metric['z_score']) > threshold_std
        
        # Return only anomalies
        anomalies = df_metric[df_metric['is_anomaly']].copy()
        
        return anomalies[['location', 'date', metric, 'z_score']].head(20)
    
    def get_country_timeline(self, country: str, 
                            metrics: List[str] = None) -> Dict:
        """
        Get country-specific timeline data for efficient prompting
        
        Args:
            country: Country name
            metrics: List of metrics to include
            
        Returns:
            Dictionary with country timeline data
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        default_metrics = ['new_cases', 'new_deaths', 'total_vaccinations', 
                          'icu_patients', 'new_tests']
        
        if metrics is None:
            metrics = default_metrics
        
        df_country = self.df[self.df['location'] == country].copy()
        
        if len(df_country) == 0:
            return {}
        
        # Sort by date
        df_country = df_country.sort_values('date')
        
        # Get recent data (last 30 days) for token efficiency
        recent_data = df_country.tail(30)
        
        timeline = {
            'country': country,
            'total_records': len(df_country),
            'date_range': {
                'start': str(df_country['date'].min()),
                'end': str(df_country['date'].max())
            },
            'recent_data': []
        }
        
        # Format recent data
        for _, row in recent_data.iterrows():
            record = {
                'date': str(row['date'].date()) if pd.notna(row['date']) else None
            }
            for metric in metrics:
                if metric in row and pd.notna(row[metric]):
                    record[metric] = float(row[metric])
            timeline['recent_data'].append(record)
        
        # Add summary stats
        timeline['summary'] = {}
        for metric in metrics:
            if metric in df_country.columns:
                col_data = df_country[metric].dropna()
                if len(col_data) > 0:
                    timeline['summary'][metric] = {
                        'latest': float(col_data.iloc[-1]) if len(col_data) > 0 else None,
                        'peak': float(col_data.max()) if len(col_data) > 0 else None,
                        'average': float(col_data.mean()) if len(col_data) > 0 else None
                    }
        
        return timeline
    
    def export_for_llm(self, data: Dict, max_tokens: int = 2000) -> str:
        """
        Export data in LLM-friendly format with token limit consideration
        
        Args:
            data: Data dictionary to export
            max_tokens: Approximate token limit
            
        Returns:
            JSON string formatted for LLM consumption
        """
        # Convert to JSON and truncate if needed
        json_str = json.dumps(data, indent=2, default=str)
        
        # Rough token estimation (1 token ≈ 4 characters)
        if len(json_str) > max_tokens * 4:
            # Truncate intelligently
            json_str = json_str[:max_tokens * 4]
            json_str += "\n... (truncated for token efficiency)"
        
        return json_str


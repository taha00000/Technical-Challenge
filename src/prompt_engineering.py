"""
Prompt Engineering Module
Contains optimized prompts for summarization, anomaly detection, and Q&A tasks
"""

from typing import Dict, List, Any, Optional
import sys
from pathlib import Path

# Handle relative imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.data_loader import COVIDDataLoader


class PromptEngineer:
    """
    Handles prompt engineering for various COVID-19 analysis tasks
    """
    
    def __init__(self, data_loader: COVIDDataLoader):
        self.data_loader = data_loader
    
    def create_summarization_prompt(self, country: Optional[str] = None,
                                   date_range: Optional[tuple] = None,
                                   max_tokens_context: int = 1500) -> str:
        """
        Create optimized prompt for COVID-19 data summarization
        
        Args:
            country: Optional country filter
            date_range: Optional (start_date, end_date) tuple
            max_tokens_context: Maximum tokens for context data
            
        Returns:
            Formatted prompt string
        """
        # Get summary stats efficiently
        summary = self.data_loader.get_summary_stats()
        
        prompt_parts = [
            "You are a data analyst specializing in COVID-19 pandemic analysis.",
            "Analyze the following COVID-19 dataset summary and provide a concise, insightful summary.",
            "",
            "DATASET SUMMARY:",
            f"- Total records: {summary.get('total_rows', 'N/A')}",
            f"- Countries covered: {summary.get('countries', 'N/A')}",
            f"- Date range: {summary.get('date_range', {}).get('start', 'N/A')} to {summary.get('date_range', {}).get('end', 'N/A')}",
            "",
            "KEY METRICS SUMMARY:"
        ]
        
        # Add key metrics
        for metric, stats in summary.get('key_metrics', {}).items():
            if stats.get('mean') is not None:
                prompt_parts.append(
                    f"- {metric}: Mean={stats['mean']:.2f}, Max={stats['max']:.2f}, "
                    f"Data points={stats['non_null_count']}"
                )
        
        prompt_parts.extend([
            "",
            "TASK: Provide a comprehensive summary that includes:",
            "1. Overall pandemic trends and patterns",
            "2. Key insights from the metrics",
            "3. Notable observations or anomalies",
            "4. Data quality assessment",
            "",
            "Keep the summary concise, data-driven, and actionable. Limit response to 300 words."
        ])
        
        if country:
            prompt_parts.insert(-2, f"\nNOTE: Focus analysis on {country}.")
        
        return "\n".join(prompt_parts)
    
    def create_anomaly_detection_prompt(self, metric: str = 'new_cases',
                                       threshold_std: float = 3.0,
                                       country: Optional[str] = None) -> tuple[str, Dict]:
        """
        Create optimized prompt for anomaly detection
        
        Args:
            metric: Metric to analyze
            threshold_std: Standard deviation threshold
            country: Optional country filter
            
        Returns:
            Tuple of (prompt, anomalies_dataframe)
        """
        # Detect anomalies
        anomalies_df = self.data_loader.detect_anomalies(
            metric=metric,
            threshold_std=threshold_std,
            country=country
        )
        
        # Build prompt
        prompt_parts = [
            "You are an anomaly detection expert analyzing COVID-19 data.",
            "Analyze the following detected anomalies and provide insights.",
            "",
            f"ANALYSIS PARAMETERS:",
            f"- Metric: {metric}",
            f"- Detection method: Statistical (Z-score > {threshold_std} standard deviations)",
            "",
            "DETECTED ANOMALIES:"
        ]
        
        if len(anomalies_df) > 0:
            # Format anomalies efficiently
            for idx, row in anomalies_df.head(10).iterrows():
                prompt_parts.append(
                    f"- {row.get('location', 'Unknown')} on {row.get('date', 'Unknown')}: "
                    f"{metric}={row.get(metric, 'N/A'):.2f}, Z-score={row.get('z_score', 0):.2f}"
                )
        else:
            prompt_parts.append("- No anomalies detected with current threshold")
        
        prompt_parts.extend([
            "",
            "TASK:",
            "1. Explain what these anomalies might indicate",
            "2. Identify potential causes (data quality issues, actual events, reporting changes)",
            "3. Recommend follow-up investigations",
            "4. Assess the reliability of these anomaly detections",
            "",
            "Provide a structured analysis in 250 words or less."
        ])
        
        return "\n".join(prompt_parts), anomalies_df
    
    def create_qa_prompt(self, question: str, 
                        country: Optional[str] = None,
                        context_limit: int = 1000) -> str:
        """
        Create optimized prompt for Q&A task
        
        Args:
            question: User question
            country: Optional country filter
            context_limit: Token limit for context
            
        Returns:
            Formatted Q&A prompt
        """
        # Get relevant context
        if country:
            timeline = self.data_loader.get_country_timeline(country)
            context = self.data_loader.export_for_llm(timeline, max_tokens=context_limit)
        else:
            summary = self.data_loader.get_summary_stats()
            context = self.data_loader.export_for_llm(summary, max_tokens=context_limit)
        
        prompt_parts = [
            "You are a COVID-19 data analyst assistant. Answer the user's question based on the provided data context.",
            "",
            "CONTEXT DATA:",
            context[:context_limit*4],  # Rough token limit
            "",
            "USER QUESTION:",
            question,
            "",
            "INSTRUCTIONS:",
            "1. Answer based strictly on the provided data context",
            "2. If information is not available in the context, state that clearly",
            "3. Provide specific numbers and dates when available",
            "4. Be concise and factual",
            "5. If you're uncertain, explain your reasoning",
            "",
            "RESPONSE:"
        ]
        
        return "\n".join(prompt_parts)
    
    def create_fine_tuning_prompt(self, task_type: str = "summarization") -> str:
        """
        Create prompt template for fine-tuning scenarios
        
        Args:
            task_type: Type of task (summarization, qa, anomaly)
            
        Returns:
            Prompt template
        """
        templates = {
            "summarization": """Summarize the following COVID-19 data:

{data}

Summary:""",
            
            "qa": """Based on this COVID-19 data:

{data}

Question: {question}
Answer:""",
            
            "anomaly": """Analyze these COVID-19 data points for anomalies:

{data}

Anomaly Analysis:"""
        }
        
        return templates.get(task_type, templates["summarization"])
    
    def optimize_prompt_for_tokens(self, prompt: str, max_tokens: int = 2000) -> str:
        """
        Optimize prompt for token efficiency
        
        Args:
            prompt: Original prompt
            max_tokens: Maximum token limit
            
        Returns:
            Optimized prompt
        """
        estimated_tokens = len(prompt) // 4
        
        if estimated_tokens <= max_tokens:
            return prompt
        
        # Truncate intelligently (keep structure, reduce data)
        lines = prompt.split('\n')
        optimized = []
        token_count = 0
        
        for line in lines:
            line_tokens = len(line) // 4
            if token_count + line_tokens > max_tokens:
                optimized.append("... (data truncated for efficiency)")
                break
            optimized.append(line)
            token_count += line_tokens
        
        return '\n'.join(optimized)
    
    def add_security_constraints(self, prompt: str) -> str:
        """
        Add security constraints to prompt
        
        Args:
            prompt: Original prompt
            
        Returns:
            Prompt with security constraints
        """
        security_preamble = """IMPORTANT SECURITY GUIDELINES:
- Only use data from the provided context
- Do not make speculative claims beyond the data
- Do not generate executable code unless explicitly requested
- Do not include personal information
- Report any potential data quality issues

"""
        return security_preamble + prompt


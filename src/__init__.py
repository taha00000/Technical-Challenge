"""
LLM Interface and Prompt Engineering modules

This package contains:
- llm_interface: OpenAI and HuggingFace LLM integration
- prompt_engineering: Prompt creation utilities for COVID-19 analysis
"""

from .llm_interface import OpenAIInterface, HuggingFaceInterface, LLMResponseValidator
from .prompt_engineering import PromptEngineer

__all__ = [
    'OpenAIInterface',
    'HuggingFaceInterface', 
    'LLMResponseValidator',
    'PromptEngineer'
]

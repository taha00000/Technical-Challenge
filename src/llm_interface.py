"""
LLM Interface Module
Supports both OpenAI and HuggingFace models with security, token efficiency, and reliability features
"""

import os
import json
from typing import Dict, List, Optional, Union, Any
from abc import ABC, abstractmethod
import hashlib
import time
from pathlib import Path


class LLMInterface(ABC):
    """Abstract base class for LLM interfaces"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """Generate response from LLM"""
        pass
    
    @abstractmethod
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text"""
        pass


class OpenAIInterface(LLMInterface):
    """
    OpenAI API interface with security and token efficiency features
    """
    
    def __init__(self, api_key: Optional[str] = None, 
                 model: str = "gpt-3.5-turbo",
                 max_tokens: int = 1000,
                 temperature: float = 0.7):
        """
        Initialize OpenAI interface
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: Model to use (gpt-3.5-turbo, gpt-4, etc.)
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass api_key parameter.")
        
        # Security: Validate API key format (basic check)
        if not self.api_key.startswith("sk-"):
            raise ValueError("Invalid OpenAI API key format")
        
        # Initialize OpenAI client (v1.0+ API)
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        # Cache for token efficiency
        self._cache: Dict[str, Any] = {}
        self.cache_enabled = True
        
    def _hash_prompt(self, prompt: str) -> str:
        """Create hash for prompt caching"""
        return hashlib.sha256(prompt.encode()).hexdigest()
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count (rough: 1 token ≈ 4 characters)"""
        return len(text) // 4
    
    def generate(self, prompt: str, 
                 system_prompt: Optional[str] = None,
                 use_cache: bool = True,
                 **kwargs) -> Dict[str, Any]:
        """
        Generate response from OpenAI API
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            use_cache: Whether to use cached responses
            **kwargs: Additional OpenAI API parameters
            
        Returns:
            Dictionary with response, tokens used, and metadata
        """
        # Check cache
        cache_key = self._hash_prompt(prompt + (system_prompt or ""))
        if use_cache and self.cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]
        
        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Estimate input tokens
        input_tokens = self.estimate_tokens(prompt + (system_prompt or ""))
        
        try:
            # Use OpenAI client v1.0+ API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=kwargs.get('max_tokens', self.max_tokens),
                temperature=kwargs.get('temperature', self.temperature),
                **{k: v for k, v in kwargs.items() if k not in ['max_tokens', 'temperature']}
            )
            
            result = {
                'response': response.choices[0].message.content,
                'model': self.model,
                'input_tokens': input_tokens,
                'output_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens,
                'finish_reason': response.choices[0].finish_reason,
                'cached': False
            }
            
            # Cache result
            if use_cache and self.cache_enabled:
                self._cache[cache_key] = result
            
            return result
            
        except Exception as e:
            return {
                'response': None,
                'error': str(e),
                'model': self.model,
                'input_tokens': input_tokens,
                'output_tokens': 0,
                'total_tokens': input_tokens
            }
    
    def clear_cache(self):
        """Clear response cache"""
        self._cache.clear()


class HuggingFaceInterface(LLMInterface):
    """
    HuggingFace Transformers interface with security and token efficiency features
    """
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium",
                 device: str = "cpu",
                 max_length: int = 512,
                 use_pipeline: bool = True):
        """
        Initialize HuggingFace interface
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ('cpu' or 'cuda')
            max_length: Maximum sequence length
            use_pipeline: Use transformers pipeline API
        """
        try:
            from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
            import torch
            self.transformers = __import__('transformers')
            self.torch = torch
        except ImportError:
            raise ImportError("transformers and torch required. Install with: pip install transformers torch")
        
        self.model_name = model_name
        self.device = device if self.torch.cuda.is_available() and device == "cuda" else "cpu"
        self.max_length = max_length
        self.use_pipeline = use_pipeline
        
        # Initialize model and tokenizer
        try:
            if use_pipeline:
                self.pipeline = pipeline(
                    "text-generation",
                    model=model_name,
                    device=0 if self.device == "cuda" else -1,
                    max_length=max_length,
                    do_sample=True,
                    temperature=0.7
                )
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForCausalLM.from_pretrained(model_name)
                self.model.to(self.device)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception as e:
            raise Exception(f"Error loading model {model_name}: {str(e)}")
        
        # Cache for token efficiency
        self._cache: Dict[str, Any] = {}
        self.cache_enabled = True
    
    def _hash_prompt(self, prompt: str) -> str:
        """Create hash for prompt caching"""
        return hashlib.sha256(prompt.encode()).hexdigest()
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count using tokenizer"""
        if hasattr(self, 'tokenizer'):
            return len(self.tokenizer.encode(text))
        return len(text) // 4  # Fallback estimation
    
    def generate(self, prompt: str, 
                 max_new_tokens: Optional[int] = None,
                 use_cache: bool = True,
                 **kwargs) -> Dict[str, Any]:
        """
        Generate response from HuggingFace model
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            use_cache: Whether to use cached responses
            **kwargs: Additional generation parameters
            
        Returns:
            Dictionary with response, tokens used, and metadata
        """
        # Check cache
        cache_key = self._hash_prompt(prompt)
        if use_cache and self.cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]
        
        # Estimate input tokens
        input_tokens = self.estimate_tokens(prompt)
        
        try:
            if self.use_pipeline:
                result = self.pipeline(
                    prompt,
                    max_length=min(input_tokens + (max_new_tokens or 100), self.max_length),
                    num_return_sequences=1,
                    truncation=True,
                    **kwargs
                )
                generated_text = result[0]['generated_text']
                response_text = generated_text[len(prompt):].strip()
            else:
                inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with self.torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens or 100,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=self.tokenizer.eos_token_id,
                        **kwargs
                    )
                
                response_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            
            output_tokens = self.estimate_tokens(response_text)
            
            result = {
                'response': response_text,
                'model': self.model_name,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_tokens': input_tokens + output_tokens,
                'device': self.device,
                'cached': False
            }
            
            # Cache result
            if use_cache and self.cache_enabled:
                self._cache[cache_key] = result
            
            return result
            
        except Exception as e:
            return {
                'response': None,
                'error': str(e),
                'model': self.model_name,
                'input_tokens': input_tokens,
                'output_tokens': 0,
                'total_tokens': input_tokens
            }
    
    def clear_cache(self):
        """Clear response cache"""
        self._cache.clear()


class LLMResponseValidator:
    """
    Validates and ensures reliability of LLM responses
    """
    
    @staticmethod
    def validate_json_response(response: str) -> Dict[str, Any]:
        """Validate and parse JSON response"""
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from text
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except:
                    pass
            return {'error': 'Invalid JSON response', 'raw_response': response}
    
    @staticmethod
    def check_response_completeness(response: str, min_length: int = 10) -> bool:
        """Check if response is complete and meaningful"""
        if not response or len(response.strip()) < min_length:
            return False
        return True
    
    @staticmethod
    def sanitize_response(response: str) -> str:
        """Sanitize response for security"""
        # Remove potential injection patterns
        dangerous_patterns = ['<script', 'javascript:', 'onerror=', 'onload=']
        sanitized = response
        for pattern in dangerous_patterns:
            sanitized = sanitized.replace(pattern, '')
        return sanitized


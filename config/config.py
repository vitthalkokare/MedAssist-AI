# Step 1: Create config files
#%%writefile medassistai/config.py


"""
Configuration module for MedAssist AI
Contains all system configurations, API keys, and settings
"""

import os
from typing import Dict, Any, Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

@dataclass
class GeminiConfig:
    """Gemini API Configuration"""
    api_key: str = os.getenv("GEMINI_API_KEY", "your_api_key_here")
    model_reasoning: str = "gemini-1.5-flash"
    model_clinical: str = "gemini-1.5-pro"
    model_safety: str = "gemini-1.5-flash"
    temperature_reasoning: float = 0.1
    temperature_clinical: float = 0.2
    temperature_safety: float = 0.1
    max_output_tokens: int = 2048

@dataclass
class VectorStoreConfig:
    """Vector Store Configuration"""
    store_type: str = "faiss"  # faiss, chroma, pinecone
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    persist_directory: str = "./data/vector_stores/medical_faiss"
    similarity_metric: str = "cosine"
    top_k_results: int = 3

@dataclass
class AgentConfig:
    """Agent Configuration"""
    clinical_reasoner_enabled: bool = True
    medication_safety_enabled: bool = True
    soap_specialist_enabled: bool = True
    quality_assurance_enabled: bool = True
    max_retries: int = 3
    timeout_seconds: int = 30

@dataclass
class EvaluationConfig:
    """Evaluation Configuration"""
    test_cases_path: str = "./data/test_cases.json"
    metrics_output_path: str = "./results/evaluation_metrics.json"
    evaluation_mode: str = "comprehensive"  # basic, comprehensive, expert
    human_evaluation: bool = False

@dataclass
class SystemConfig:
    """System-wide Configuration"""
    log_level: str = "INFO"
    log_file: str = "./logs/system.log"
    cache_enabled: bool = True
    cache_dir: str = "./cache"
    parallel_processing: bool = True
    max_workers: int = 4

class ConfigManager:
    """Central configuration manager"""
    
    def __init__(self):
        self.gemini = GeminiConfig()
        self.vector_store = VectorStoreConfig()
        self.agents = AgentConfig()
        self.evaluation = EvaluationConfig()
        self.system = SystemConfig()
    
    def validate(self) -> bool:
        """Validate all configurations"""
        if not self.gemini.api_key or self.gemini.api_key == "your_api_key_here":
            raise ValueError("Gemini API key not set. Please set GEMINI_API_KEY environment variable")
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert all configurations to dictionary"""
        return {
            "gemini": self.gemini.__dict__,
            "vector_store": self.vector_store.__dict__,
            "agents": self.agents.__dict__,
            "evaluation": self.evaluation.__dict__,
            "system": self.system.__dict__
        }
    
    def from_dict(self, config_dict: Dict[str, Any]):
        """Load configurations from dictionary"""
        for key, value in config_dict.items():
            if hasattr(self, key):
                config_class = getattr(self, key)
                for sub_key, sub_value in value.items():
                    if hasattr(config_class, sub_key):
                        setattr(config_class, sub_key, sub_value)

# Global configuration instance
config = ConfigManager()

# Environment variable mappings
ENV_VARS = {
    "GEMINI_API_KEY": "Gemini API Key",
    "LOG_LEVEL": "System log level (DEBUG, INFO, WARNING, ERROR)",
    "VECTOR_STORE_TYPE": "Vector store type (faiss, chroma, pinecone)",
}

def print_config_summary():
    """Print configuration summary"""
    print("=" * 60)
    print("MEDASSIST AI CONFIGURATION SUMMARY")
    print("=" * 60)
    print(f"🌐 Gemini Models: {config.gemini.model_clinical} (clinical), {config.gemini.model_reasoning} (reasoning)")
    print(f"📚 Vector Store: {config.vector_store.store_type} with {config.vector_store.embedding_model}")
    print(f"🤖 Agents Enabled: {sum([config.agents.clinical_reasoner_enabled, 
                                     config.agents.medication_safety_enabled,
                                     config.agents.soap_specialist_enabled,
                                     config.agents.quality_assurance_enabled])}/4")
    print(f"📊 Evaluation Mode: {config.evaluation.evaluation_mode}")
    print(f"⚙️  System: Log Level={config.system.log_level}, Parallel={config.system.parallel_processing}")
    print("=" * 60)

if __name__ == "__main__":
    print_config_summary()
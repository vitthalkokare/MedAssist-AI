# Step 3: Create multi-agent orchestrator
#%%writefile medassistai/agents/multi_agent_orchestrator.py
"""
Multi-Agent Orchestrator
Coordinates communication between all specialized agents
"""

import asyncio
from typing import Dict, List, Any, Optional
from datetime import datetime
import json
from dataclasses import dataclass
from enum import Enum

from ..config import config
from .clinical_reasoner import ClinicalReasonerAgent, Diagnosis
from .medication_safety import MedicationSafetyAgent
from .soap_specialist import SOAPSpecialistAgent
from .quality_assurance import QualityAssuranceAgent
from ..knowledge_base.vector_store import MedicalKnowledgeBase

class AgentStatus(Enum):
    """Agent status enumeration"""
    IDLE = "idle"
    PROCESSING = "processing"
    COMPLETED = "completed"
    ERROR = "error"
    DISABLED = "disabled"

@dataclass
class AgentMetrics:
    """Agent performance metrics"""
    agent_name: str
    total_calls: int = 0
    success_rate: float = 0.0
    avg_processing_time: float = 0.0
    last_call_timestamp: Optional[str] = None

class MultiAgentOrchestrator:
    """
    Orchestrates communication between multiple specialized agents
    Implements workflow coordination and agent communication
    """
    
    def __init__(self, knowledge_base: MedicalKnowledgeBase = None):
        self.name = "Multi_Agent_Orchestrator"
        self.description = "Coordinates communication between specialized medical agents"
        
        # Initialize knowledge base
        self.knowledge_base = knowledge_base or MedicalKnowledgeBase()
        
        # Initialize agents
        self.agents = {
            "clinical_reasoner": ClinicalReasonerAgent(self.knowledge_base),
            "medication_safety": MedicationSafetyAgent(),
            "soap_specialist": SOAPSpecialistAgent(),
            "quality_assurance": QualityAssuranceAgent()
        }
        
        # Agent status tracking
        self.agent_status = {
            name: AgentStatus.IDLE for name in self.agents.keys()
        }
        
        # Performance metrics
        self.metrics = {
            name: AgentMetrics(agent_name=name) for name in self.agents.keys()
        }
        
        # Communication history
        self.communication_history = []
        
        # Case history
        self.case_history = []
    
    def process_complete_case(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a complete medical case using all agents
        
        Args:
            case_data: Dictionary containing complete case information
                - patient_conversation: str
                - chief_complaint: str
                - vitals: Dict
                - history: Dict
                - medications: List[str]
        
        Returns:
            Comprehensive analysis results from all agents
        """
        print(f"🚀 {self.name}: Starting multi-agent case processing...")
        case_id = f"case_{len(self.case_history) + 1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        results = {
            "case_id": case_id,
            "timestamp": datetime.now().isoformat(),
            "agents_used": [],
            "processing_steps": []
        }
        
        try:
            # Step 1: Clinical Reasoning
            if config.agents.clinical_reasoner_enabled:
                print(f"   🤖 Step 1: Clinical Reasoning Agent...")
                self.agent_status["clinical_reasoner"] = AgentStatus.PROCESSING
                
                clinical_data = {
                    "chief_complaint": case_data.get("chief_complaint", ""),
                    "symptoms": self._extract_symptoms(case_data.get("patient_conversation", "")),
                    "history": case_data.get("history", {}),
                    "vitals": case_data.get("vitals", {}),
                    "labs": case_data.get("labs", {})
                }
                
                clinical_results = self.agents["clinical_reasoner"].analyze_symptoms(clinical_data)
                results["clinical_analysis"] = clinical_results
                results["agents_used"].append("clinical_reasoner")
                results["processing_steps"].append({
                    "step": "clinical_reasoning",
                    "status": "completed",
                    "timestamp": datetime.now().isoformat()
                })
                
                self._update_metrics("clinical_reasoner", success=True)
                self.agent_status["clinical_reasoner"] = AgentStatus.COMPLETED
            
            # Step 2: SOAP Note Generation
            if config.agents.soap_specialist_enabled:
                print(f"   📝 Step 2: SOAP Specialist Agent...")
                self.agent_status["soap_specialist"] = AgentStatus.PROCESSING
                
                soap_data = {
                    "conversation": case_data.get("patient_conversation", ""),
                    "clinical_findings": clinical_results if 'clinical_results' in locals() else {},
                    "vitals": case_data.get("vitals", {}),
                    "history": case_data.get("history", {})
                }
                
                soap_results = self.agents["soap_specialist"].generate_soap_note(soap_data)
                results["soap_note"] = soap_results
                results["agents_used"].append("soap_specialist")
                results["processing_steps"].append({
                    "step": "soap_generation",
                    "status": "completed",
                    "timestamp": datetime.now().isoformat()
                })
                
                self._update_metrics("soap_specialist", success=True)
                self.agent_status["soap_specialist"] = AgentStatus.COMPLETED
            
            # Step 3: Medication Safety Check
            if config.agents.medication_safety_enabled:
                print(f"   💊 Step 3: Medication Safety Agent...")
                self.agent_status["medication_safety"] = AgentStatus.PROCESSING
                
                medications = case_data.get("medications", [])
                conditions = [dx.condition for dx in clinical_results.get("differential_diagnosis", [])]
                
                safety_results = self.agents["medication_safety"].check_medication_safety(
                    medications=medications,
                    conditions=conditions
                )
                results["medication_safety"] = safety_results
                results["agents_used"].append("medication_safety")
                results["processing_steps"].append({
                    "step": "medication_safety",
                    "status": "completed",
                    "timestamp": datetime.now().isoformat()
                })
                
                self._update_metrics("medication_safety", success=True)
                self.agent_status["medication_safety"] = AgentStatus.COMPLETED
            
            # Step 4: Quality Assurance
            if config.agents.quality_assurance_enabled:
                print(f"   ✅ Step 4: Quality Assurance Agent...")
                self.agent_status["quality_assurance"] = AgentStatus.PROCESSING
                
                qa_data = {
                    "clinical_analysis": results.get("clinical_analysis", {}),
                    "soap_note": results.get("soap_note", {}),
                    "medication_safety": results.get("medication_safety", {}),
                    "case_data": case_data
                }
                
                qa_results = self.agents["quality_assurance"].perform_quality_check(qa_data)
                results["quality_assurance"] = qa_results
                results["agents_used"].append("quality_assurance")
                results["processing_steps"].append({
                    "step": "quality_assurance",
                    "status": "completed",
                    "timestamp": datetime.now().isoformat()
                })
                
                self._update_metrics("quality_assurance", success=True)
                self.agent_status["quality_assurance"] = AgentStatus.COMPLETED
            
            # Calculate overall quality score
            results["overall_quality_score"] = self._calculate_overall_quality(results)
            results["final_approval"] = qa_results.get("approval", False) if 'qa_results' in locals() else False
            
            # Store in case history
            self.case_history.append({
                "case_id": case_id,
                "summary": case_data.get("chief_complaint", ""),
                "results": results,
                "timestamp": datetime.now().isoformat()
            })
            
            print(f"✅ {self.name}: Case processing completed successfully!")
            results["status"] = "success"
            
        except Exception as e:
            print(f"❌ {self.name}: Error processing case: {str(e)}")
            results["status"] = "error"
            results["error"] = str(e)
            
            # Set error status for all agents
            for agent_name in self.agents.keys():
                if self.agent_status[agent_name] == AgentStatus.PROCESSING:
                    self.agent_status[agent_name] = AgentStatus.ERROR
                    self._update_metrics(agent_name, success=False)
        
        return results
    
    def _extract_symptoms(self, conversation: str) -> List[str]:
        """Extract symptoms from conversation (basic implementation)"""
        # This would be replaced with NLP extraction in production
        symptom_keywords = [
            'pain', 'fever', 'cough', 'headache', 'nausea', 'vomiting',
            'fatigue', 'dizziness', 'shortness of breath', 'chest pain'
        ]
        
        symptoms = []
        for keyword in symptom_keywords:
            if keyword in conversation.lower():
                symptoms.append(keyword)
        
        return symptoms[:5]  # Return top 5 symptoms
    
    def _update_metrics(self, agent_name: str, success: bool):
        """Update agent performance metrics"""
        metrics = self.metrics[agent_name]
        metrics.total_calls += 1
        if success:
            # Update success rate
            current_success_rate = metrics.success_rate
            total_successful = current_success_rate * (metrics.total_calls - 1)
            if success:
                total_successful += 1
            metrics.success_rate = total_successful / metrics.total_calls
        
        metrics.last_call_timestamp = datetime.now().isoformat()
    
    def _calculate_overall_quality(self, results: Dict[str, Any]) -> float:
        """Calculate overall quality score from all agents"""
        scores = []
        
        # Clinical reasoning quality
        if "clinical_analysis" in results:
            clinical_score = results["clinical_analysis"].get("confidence_score", 0.0)
            scores.append(clinical_score)
        
        # SOAP note quality
        if "soap_note" in results:
            soap_score = results["soap_note"].get("completeness_score", 0.0)
            scores.append(soap_score)
        
        # Medication safety quality
        if "medication_safety" in results:
            safety_score = 1.0 if results["medication_safety"].get("risk_level") == "low" else 0.5
            scores.append(safety_score)
        
        # QA score
        if "quality_assurance" in results:
            qa_score = results["quality_assurance"].get("quality_score", 0.0) / 10.0
            scores.append(qa_score)
        
        return sum(scores) / len(scores) if scores else 0.0
    
    def get_agent_status(self) -> Dict[str, str]:
        """Get current status of all agents"""
        return {name: status.value for name, status in self.agent_status.items()}
    
    def get_performance_metrics(self) -> Dict[str, Dict]:
        """Get performance metrics for all agents"""
        return {name: metrics.__dict__ for name, metrics in self.metrics.items()}
    
    def get_recent_cases(self, limit: int = 5) -> List[Dict]:
        """Get recent cases"""
        return self.case_history[-limit:]
    
    def reset_agents(self):
        """Reset all agents to idle state"""
        for agent_name in self.agents.keys():
            self.agent_status[agent_name] = AgentStatus.IDLE
    
    def agent_communication_log(self, from_agent: str, to_agent: str, message: str, data: Any = None):
        """Log agent communication"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "from": from_agent,
            "to": to_agent,
            "message": message,
            "data_type": type(data).__name__ if data else None
        }
        self.communication_history.append(log_entry)
        
        # Keep only last 1000 entries
        if len(self.communication_history) > 1000:
            self.communication_history = self.communication_history[-1000:]

# Example usage
if __name__ == "__main__":
    # Test the orchestrator
    orchestrator = MultiAgentOrchestrator()
    
    # Test case data
    test_case = {
        "patient_conversation": "Patient presents with chest pain and shortness of breath for 2 hours. History of hypertension. No known drug allergies.",
        "chief_complaint": "Chest pain and shortness of breath",
        "vitals": {"bp": "160/100", "hr": "110", "temp": "37.2", "rr": "22"},
        "history": {"hypertension": True, "diabetes": False, "smoking": True},
        "medications": ["Lisinopril 10mg daily", "Aspirin 81mg daily"],
        "labs": {}
    }
    
    print("🧪 Testing Multi-Agent Orchestrator...")
    results = orchestrator.process_complete_case(test_case)
    
    print(f"\n📊 Results Summary:")
    print(f"Case ID: {results['case_id']}")
    print(f"Agents Used: {', '.join(results['agents_used'])}")
    print(f"Overall Quality Score: {results.get('overall_quality_score', 0.0):.1%}")
    print(f"Final Approval: {'✅ Approved' if results.get('final_approval') else '❌ Not Approved'}")
    
    print(f"\n🤖 Agent Status:")
    for agent, status in orchestrator.get_agent_status().items():
        print(f"  {agent}: {status}")
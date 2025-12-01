# Step 2: Create the main agent files
#%%writefile medassistai/agents/clinical_reasoner.py

"""
Clinical Reasoner Agent
Specialized in differential diagnosis and medical reasoning
"""

from typing import Dict, List, Any, Optional
import json
import re
from dataclasses import dataclass
from ..config import config
from ..knowledge_base.vector_store import MedicalKnowledgeBase

@dataclass
class Diagnosis:
    """Structured diagnosis information"""
    condition: str
    confidence: float  # 0.0 to 1.0
    supporting_evidence: List[str]
    ruling_out_criteria: List[str]
    next_steps: List[str]
    icd10_codes: List[str] = None

class ClinicalReasonerAgent:
    """Agent specialized in clinical reasoning and diagnosis"""
    
    def __init__(self, knowledge_base: MedicalKnowledgeBase = None):
        self.name = "Clinical_Reasoner"
        self.description = "Specialized in differential diagnosis and medical reasoning"
        self.knowledge_base = knowledge_base
        self.diagnosis_history = []
        
    def analyze_symptoms(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze patient symptoms and generate differential diagnosis
        
        Args:
            patient_data: Dictionary containing patient information
                - chief_complaint: str
                - symptoms: List[str]
                - history: Dict[str, Any]
                - vitals: Dict[str, Any]
                - labs: Dict[str, Any]
        
        Returns:
            Dictionary containing diagnosis results
        """
        print(f"🔍 {self.name}: Analyzing symptoms...")
        
        # Extract key information
        chief_complaint = patient_data.get("chief_complaint", "")
        symptoms = patient_data.get("symptoms", [])
        history = patient_data.get("history", {})
        
        # Retrieve relevant medical knowledge
        evidence = self._retrieve_medical_evidence(chief_complaint, symptoms)
        
        # Generate differential diagnosis
        diagnosis = self._generate_differential_diagnosis(
            chief_complaint, symptoms, history, evidence
        )
        
        # Calculate risk assessment
        risk_assessment = self._assess_risk(diagnosis)
        
        # Store in history
        self.diagnosis_history.append({
            "patient_data": patient_data,
            "diagnosis": diagnosis,
            "timestamp": "current_time"
        })
        
        return {
            "differential_diagnosis": diagnosis,
            "evidence": evidence,
            "risk_assessment": risk_assessment,
            "confidence_score": self._calculate_confidence(diagnosis),
            "recommended_tests": self._recommend_tests(diagnosis, symptoms)
        }
    
    def _retrieve_medical_evidence(self, chief_complaint: str, symptoms: List[str]) -> List[str]:
        """Retrieve relevant medical evidence from knowledge base"""
        if not self.knowledge_base:
            return ["Knowledge base not available"]
        
        query = f"{chief_complaint} {' '.join(symptoms[:3])}"
        results = self.knowledge_base.search(
            query=query,
            top_k=config.vector_store.top_k_results,
            filters={"type": "diagnosis_guidelines"}
        )
        return [result["content"] for result in results]
    
    def _generate_differential_diagnosis(self, chief_complaint: str, symptoms: List[str], 
                                       history: Dict, evidence: List[str]) -> List[Diagnosis]:
        """Generate differential diagnosis based on symptoms and evidence"""
        
        # This would be replaced with actual Gemini API call in production
        # For demo purposes, we'll return mock diagnoses
        
        diagnoses = []
        
        # Mock diagnoses based on common complaints
        if any(word in chief_complaint.lower() for word in ['chest', 'pain', 'heart']):
            diagnoses = [
                Diagnosis(
                    condition="Acute Coronary Syndrome",
                    confidence=0.85,
                    supporting_evidence=["ST elevation on ECG", "Elevated troponin"],
                    ruling_out_criteria=["Normal ECG", "Negative troponin"],
                    next_steps=["Cardiac enzymes", "ECG monitoring", "Cardiology consult"],
                    icd10_codes=["I20.0", "I21.9"]
                ),
                Diagnosis(
                    condition="GERD (Gastroesophageal Reflux Disease)",
                    confidence=0.60,
                    supporting_evidence=["Relieved by antacids", "Worse after meals"],
                    ruling_out_criteria=["No relief with antacids", "Associated with exertion"],
                    next_steps=["PPI trial", "Endoscopy if persistent"],
                    icd10_codes=["K21.9"]
                )
            ]
        elif any(word in chief_complaint.lower() for word in ['cough', 'fever', 'chest']):
            diagnoses = [
                Diagnosis(
                    condition="Community-Acquired Pneumonia",
                    confidence=0.80,
                    supporting_evidence=["Fever", "Crackles on auscultation", "Elevated WBC"],
                    ruling_out_criteria=["Clear lung sounds", "Normal chest X-ray"],
                    next_steps=["Chest X-ray", "Sputum culture", "Antibiotics"],
                    icd10_codes=["J18.9"]
                ),
                Diagnosis(
                    condition="Acute Bronchitis",
                    confidence=0.65,
                    supporting_evidence=["Productive cough", "Normal chest X-ray"],
                    ruling_out_criteria=["Focal findings on exam", "Abnormal X-ray"],
                    next_steps=["Symptomatic treatment", "Chest X-ray if persistent"],
                    icd10_codes=["J20.9"]
                )
            ]
        
        return diagnoses
    
    def _assess_risk(self, diagnoses: List[Diagnosis]) -> Dict[str, Any]:
        """Assess risk level based on diagnoses"""
        if not diagnoses:
            return {"level": "unknown", "description": "No diagnoses available"}
        
        # Calculate average confidence
        avg_confidence = sum([d.confidence for d in diagnoses]) / len(diagnoses)
        
        # Check for emergency conditions
        emergency_conditions = ["acute coronary syndrome", "pulmonary embolism", "stroke", "sepsis"]
        has_emergency = any(
            any(ec in d.condition.lower() for ec in emergency_conditions)
            for d in diagnoses
        )
        
        risk_level = "high" if has_emergency else "medium" if avg_confidence > 0.7 else "low"
        
        return {
            "level": risk_level,
            "emergency_conditions": has_emergency,
            "average_confidence": avg_confidence,
            "recommended_action": "Emergency evaluation" if has_emergency else "Urgent evaluation" if risk_level == "medium" else "Routine follow-up"
        }
    
    def _calculate_confidence(self, diagnoses: List[Diagnosis]) -> float:
        """Calculate overall confidence score"""
        if not diagnoses:
            return 0.0
        return sum([d.confidence for d in diagnoses]) / len(diagnoses)
    
    def _recommend_tests(self, diagnoses: List[Diagnosis], symptoms: List[str]) -> List[str]:
        """Recommend diagnostic tests based on diagnoses"""
        test_recommendations = []
        
        # Common tests based on symptoms
        if any(s in ['fever', 'cough'] for s in symptoms):
            test_recommendations.extend(["CBC", "Chest X-ray", "Blood cultures if febrile"])
        
        if any(s in ['chest pain', 'shortness of breath'] for s in symptoms):
            test_recommendations.extend(["ECG", "Troponin", "BNP"])
        
        # Add specific tests from diagnoses
        for diagnosis in diagnoses:
            test_recommendations.extend(diagnosis.next_steps)
        
        return list(set(test_recommendations))  # Remove duplicates
    
    def get_diagnosis_history(self, limit: int = 10) -> List[Dict]:
        """Get diagnosis history"""
        return self.diagnosis_history[-limit:]
    
    def clear_history(self):
        """Clear diagnosis history"""
        self.diagnosis_history = []

# Example usage
if __name__ == "__main__":
    # Mock knowledge base for testing
    class MockKnowledgeBase:
        def search(self, query, top_k=3, filters=None):
            return [{"content": f"Evidence for {query}", "score": 0.9}]
    
    # Test the agent
    agent = ClinicalReasonerAgent(MockKnowledgeBase())
    
    test_patient = {
        "chief_complaint": "Chest pain",
        "symptoms": ["chest pain", "shortness of breath", "sweating"],
        "history": {"hypertension": True, "diabetes": False},
        "vitals": {"bp": "140/90", "hr": "110"},
        "labs": {}
    }
    
    results = agent.analyze_symptoms(test_patient)
    print(f"\nDiagnosis Results:")
    for dx in results["differential_diagnosis"]:
        print(f"- {dx.condition} (Confidence: {dx.confidence:.0%})")
    print(f"Risk Assessment: {results['risk_assessment']['level']}")
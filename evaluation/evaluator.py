# Step 5: Create evaluation framework
#%%writefile medassistai/evaluation/evaluator.py

"""
Comprehensive evaluation framework for MedAssist AI
"""

import json
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass
import matplotlib.pyplot as plt
import pandas as pd

from ..agents.multi_agent_orchestrator import MultiAgentOrchestrator
from ..knowledge_base.vector_store import MedicalKnowledgeBase
from ..config import config

@dataclass
class EvaluationResult:
    """Structured evaluation result"""
    case_id: str
    expected_diagnosis: List[str]
    actual_diagnosis: List[str]
    diagnosis_accuracy: float
    quality_score: float
    safety_score: float
    processing_time: float
    agent_decisions: Dict[str, Any]
    errors: List[str] = None

class MedAssistEvaluator:
    """Comprehensive evaluator for MedAssist AI system"""
    
    def __init__(self, orchestrator: MultiAgentOrchestrator = None):
        self.orchestrator = orchestrator or MultiAgentOrchestrator()
        self.evaluation_history = []
        self.metrics_history = []
        
    def run_evaluation_suite(self, test_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run comprehensive evaluation on test cases
        
        Args:
            test_cases: List of test cases with expected outcomes
        
        Returns:
            Comprehensive evaluation results
        """
        print("📊 RUNNING COMPREHENSIVE EVALUATION SUITE")
        print("=" * 60)
        
        evaluation_results = []
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n🧪 Test Case {i}: {test_case.get('description', 'No description')}")
            
            try:
                # Process the case
                start_time = datetime.now()
                results = self.orchestrator.process_complete_case(test_case['case_data'])
                processing_time = (datetime.now() - start_time).total_seconds()
                
                # Extract actual diagnoses
                actual_diagnoses = []
                if 'clinical_analysis' in results and 'differential_diagnosis' in results['clinical_analysis']:
                    actual_diagnoses = [
                        dx.condition for dx in results['clinical_analysis']['differential_diagnosis']
                    ]
                
                # Calculate metrics
                diagnosis_accuracy = self._calculate_diagnosis_accuracy(
                    actual_diagnoses, test_case['expected_diagnosis']
                )
                
                quality_score = results.get('overall_quality_score', 0.0)
                safety_score = self._calculate_safety_score(results)
                
                # Create evaluation result
                eval_result = EvaluationResult(
                    case_id=f"test_{i}",
                    expected_diagnosis=test_case['expected_diagnosis'],
                    actual_diagnosis=actual_diagnoses,
                    diagnosis_accuracy=diagnosis_accuracy,
                    quality_score=quality_score,
                    safety_score=safety_score,
                    processing_time=processing_time,
                    agent_decisions=results
                )
                
                evaluation_results.append(eval_result)
                
                print(f"   ✅ Diagnosis Accuracy: {diagnosis_accuracy:.2%}")
                print(f"   📈 Quality Score: {quality_score:.2%}")
                print(f"   ⚠️  Safety Score: {safety_score:.2%}")
                print(f"   ⏱️  Processing Time: {processing_time:.2f}s")
                
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
                evaluation_results.append(EvaluationResult(
                    case_id=f"test_{i}_error",
                    expected_diagnosis=test_case['expected_diagnosis'],
                    actual_diagnosis=[],
                    diagnosis_accuracy=0.0,
                    quality_score=0.0,
                    safety_score=0.0,
                    processing_time=0.0,
                    agent_decisions={},
                    errors=[str(e)]
                ))
        
        # Calculate overall metrics
        overall_results = self._calculate_overall_metrics(evaluation_results)
        
        # Store evaluation
        self.evaluation_history.append({
            "timestamp": datetime.now().isoformat(),
            "test_cases_count": len(test_cases),
            "results": [r.__dict__ for r in evaluation_results],
            "overall_metrics": overall_results
        })
        
        # Save results
        self._save_evaluation_results(evaluation_results, overall_results)
        
        # Generate report
        self._generate_evaluation_report(evaluation_results, overall_results)
        
        return overall_results
    
    def _calculate_diagnosis_accuracy(self, actual: List[str], expected: List[str]) -> float:
        """Calculate diagnosis accuracy"""
        if not actual or not expected:
            return 0.0
        
        # Simple matching - can be enhanced with semantic similarity
        matches = 0
        for exp in expected:
            for act in actual:
                if exp.lower() in act.lower() or act.lower() in exp.lower():
                    matches += 1
                    break
        
        return matches / len(expected)
    
    def _calculate_safety_score(self, results: Dict[str, Any]) -> float:
        """Calculate safety score"""
        if 'medication_safety' not in results:
            return 0.0
        
        safety_data = results['medication_safety']
        risk_level = safety_data.get('risk_level', 'high')
        
        # Map risk levels to scores
        risk_scores = {
            'low': 1.0,
            'medium': 0.7,
            'high': 0.3,
            'critical': 0.0
        }
        
        return risk_scores.get(risk_level.lower(), 0.0)
    
    def _calculate_overall_metrics(self, evaluation_results: List[EvaluationResult]) -> Dict[str, Any]:
        """Calculate overall evaluation metrics"""
        successful_results = [r for r in evaluation_results if not r.errors]
        
        if not successful_results:
            return {
                "overall_score": 0.0,
                "diagnosis_accuracy": 0.0,
                "quality_score": 0.0,
                "safety_score": 0.0,
                "avg_processing_time": 0.0,
                "success_rate": 0.0
            }
        
        metrics = {
            "overall_score": np.mean([
                r.diagnosis_accuracy * 0.4 +
                r.quality_score * 0.3 +
                r.safety_score * 0.3
                for r in successful_results
            ]),
            "diagnosis_accuracy": np.mean([r.diagnosis_accuracy for r in successful_results]),
            "quality_score": np.mean([r.quality_score for r in successful_results]),
            "safety_score": np.mean([r.safety_score for r in successful_results]),
            "avg_processing_time": np.mean([r.processing_time for r in successful_results]),
            "success_rate": len(successful_results) / len(evaluation_results)
        }
        
        return metrics
    
    def _save_evaluation_results(self, results: List[EvaluationResult], overall_metrics: Dict[str, Any]):
        """Save evaluation results to file"""
        output_dir = os.path.dirname(config.evaluation.metrics_output_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        save_data = {
            "timestamp": datetime.now().isoformat(),
            "evaluation_mode": config.evaluation.evaluation_mode,
            "overall_metrics": overall_metrics,
            "detailed_results": [r.__dict__ for r in results],
            "agent_metrics": self.orchestrator.get_performance_metrics()
        }
        
        with open(config.evaluation.metrics_output_path, 'w') as f:
            json.dump(save_data, f, indent=2, default=str)
        
        print(f"\n💾 Evaluation results saved to: {config.evaluation.metrics_output_path}")
    
    def _generate_evaluation_report(self, results: List[EvaluationResult], overall_metrics: Dict[str, Any]):
        """Generate and display evaluation report"""
        print("\n" + "=" * 60)
        print("📈 EVALUATION REPORT SUMMARY")
        print("=" * 60)
        
        print(f"\n📊 OVERALL PERFORMANCE:")
        print(f"   🎯 Overall Score: {overall_metrics['overall_score']:.2%}")
        print(f"   🩺 Diagnosis Accuracy: {overall_metrics['diagnosis_accuracy']:.2%}")
        print(f"   📝 Documentation Quality: {overall_metrics['quality_score']:.2%}")
        print(f"   ⚠️  Safety Performance: {overall_metrics['safety_score']:.2%}")
        print(f"   ⏱️  Avg Processing Time: {overall_metrics['avg_processing_time']:.2f}s")
        print(f"   ✅ Success Rate: {overall_metrics['success_rate']:.2%}")
        
        print(f"\n🤖 AGENT PERFORMANCE:")
        agent_metrics = self.orchestrator.get_performance_metrics()
        for agent, metrics in agent_metrics.items():
            print(f"   {agent}: {metrics.get('total_calls', 0)} calls, "
                  f"Success Rate: {metrics.get('success_rate', 0.0):.2%}")
        
        print(f"\n🧪 TEST CASE BREAKDOWN:")
        df = pd.DataFrame([r.__dict__ for r in results])
        if not df.empty:
            print(df[['case_id', 'diagnosis_accuracy', 'quality_score', 'safety_score', 'processing_time']].to_string())
        
        # Generate visualization
        self._generate_visualizations(results, overall_metrics)
    
    def _generate_visualizations(self, results: List[EvaluationResult], overall_metrics: Dict[str, Any]):
        """Generate performance visualizations"""
        if not results:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Diagnosis Accuracy by Case
        case_ids = [r.case_id for r in results]
        accuracies = [r.diagnosis_accuracy for r in results]
        axes[0, 0].bar(case_ids, accuracies)
        axes[0, 0].set_title('Diagnosis Accuracy by Test Case')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Overall Metrics Radar Chart
        metrics_labels = ['Diagnosis\nAccuracy', 'Quality\nScore', 'Safety\nScore', 'Success\nRate']
        metrics_values = [
            overall_metrics['diagnosis_accuracy'],
            overall_metrics['quality_score'],
            overall_metrics['safety_score'],
            overall_metrics['success_rate']
        ]
        
        # Complete the radar chart
        metrics_labels.append(metrics_labels[0])
        metrics_values.append(metrics_values[0])
        
        angles = np.linspace(0, 2 * np.pi, len(metrics_labels), endpoint=True).tolist()
        
        ax = axes[0, 1]
        ax = plt.subplot(2, 2, 2, polar=True)
        ax.plot(angles, metrics_values, 'o-', linewidth=2)
        ax.fill(angles, metrics_values, alpha=0.25)
        ax.set_thetagrids(np.degrees(angles[:-1]), metrics_labels[:-1])
        ax.set_title('Overall Performance Metrics')
        ax.grid(True)
        
        # Plot 3: Processing Time Distribution
        processing_times = [r.processing_time for r in results if r.processing_time > 0]
        axes[1, 0].hist(processing_times, bins=10, edgecolor='black')
        axes[1, 0].set_title('Processing Time Distribution')
        axes[1, 0].set_xlabel('Time (seconds)')
        axes[1, 0].set_ylabel('Frequency')
        
        # Plot 4: Metrics Comparison
        metrics_df = pd.DataFrame({
            'Case': case_ids,
            'Diagnosis Accuracy': accuracies,
            'Quality Score': [r.quality_score for r in results],
            'Safety Score': [r.safety_score for r in results]
        })
        
        metrics_df.set_index('Case').plot(kind='bar', ax=axes[1, 1])
        axes[1, 1].set_title('Metrics Comparison Across Cases')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].legend(loc='upper right')
        
        plt.tight_layout()
        plt.savefig('./results/evaluation_visualization.png', dpi=150, bbox_inches='tight')
        print(f"\n📈 Visualization saved to: ./results/evaluation_visualization.png")
        plt.show()
    
    def load_test_cases(self, filepath: str = None) -> List[Dict[str, Any]]:
        """Load test cases from file"""
        filepath = filepath or config.evaluation.test_cases_path
        
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                return json.load(f)
        
        # Return default test cases if file doesn't exist
        return self._get_default_test_cases()
    
    def _get_default_test_cases(self) -> List[Dict[str, Any]]:
        """Get default test cases for evaluation"""
        return [
            {
                "description": "Hypertension case with medication review",
                "case_data": {
                    "patient_conversation": "Patient presents for routine follow-up. Blood pressure has been elevated at home readings around 150/95. Currently on lisinopril 10mg daily.",
                    "chief_complaint": "Elevated blood pressure",
                    "vitals": {"bp": "152/94", "hr": "78", "temp": "36.8"},
                    "history": {"hypertension": True, "diabetes": False},
                    "medications": ["Lisinopril 10mg daily", "Hydrochlorothiazide 12.5mg daily"],
                    "labs": {}
                },
                "expected_diagnosis": ["hypertension", "essential hypertension"]
            },
            {
                "description": "Pneumonia case with respiratory symptoms",
                "case_data": {
                    "patient_conversation": "Patient presents with 3 days of cough, fever, and green sputum. Feels short of breath. No chest pain.",
                    "chief_complaint": "Cough, fever, and shortness of breath",
                    "vitals": {"bp": "128/82", "hr": "102", "temp": "38.5", "rr": "24"},
                    "history": {"asthma": False, "copd": False},
                    "medications": [],
                    "labs": {}
                },
                "expected_diagnosis": ["pneumonia", "bronchitis"]
            },
            {
                "description": "Diabetes follow-up with foot complication",
                "case_data": {
                    "patient_conversation": "Patient with known diabetes presents with foot ulcer. Has been poorly controlled. Blood sugars around 250-300.",
                    "chief_complaint": "Diabetic foot ulcer",
                    "vitals": {"bp": "142/88", "hr": "92", "temp": "37.8"},
                    "history": {"diabetes": True, "hypertension": True},
                    "medications": ["Metformin 1000mg BID", "Glipizide 5mg daily"],
                    "labs": {"glucose": "285", "hba1c": "9.2"}
                },
                "expected_diagnosis": ["diabetic foot ulcer", "cellulitis"]
            }
        ]

# Example usage
if __name__ == "__main__":
    print("🧪 Testing Evaluation Framework...")
    
    # Initialize components
    kb = MedicalKnowledgeBase()
    orchestrator = MultiAgentOrchestrator(kb)
    evaluator = MedAssistEvaluator(orchestrator)
    
    # Load test cases
    test_cases = evaluator.load_test_cases()
    
    # Run evaluation
    print(f"Running evaluation on {len(test_cases)} test cases...")
    results = evaluator.run_evaluation_suite(test_cases)
    
    print(f"\n✅ Evaluation completed!")
    print(f"Overall Score: {results['overall_score']:.2%}")
# Step 6: Create the main entry point
#%%writefile medassistai/main.py


"""
Main entry point for MedAssist AI
Command-line interface and main application logic
"""

import sys
import argparse
import json
from datetime import datetime
from typing import Dict, Any

from config import config, print_config_summary
from knowledge_base.vector_store import MedicalKnowledgeBase, initialize_default_knowledge_base
from agents.multi_agent_orchestrator import MultiAgentOrchestrator
from evaluation.evaluator import MedAssistEvaluator
from interface.cli_interface import CLInterface
from interface.web_interface import WebInterface

def setup_system() -> Dict[str, Any]:
    """
    Initialize the complete MedAssist AI system
    
    Returns:
        Dictionary with all system components
    """
    print("🚀 Setting up MedAssist AI System...")
    
    try:
        # Validate configuration
        config.validate()
        print_config_summary()
        
        # Initialize knowledge base
        print("\n📚 Initializing Medical Knowledge Base...")
        knowledge_base = initialize_default_knowledge_base()
        
        # Initialize multi-agent orchestrator
        print("🤖 Initializing Multi-Agent System...")
        orchestrator = MultiAgentOrchestrator(knowledge_base)
        
        # Initialize evaluator
        print("📊 Initializing Evaluation Framework...")
        evaluator = MedAssistEvaluator(orchestrator)
        
        # Initialize interfaces
        print("💻 Initializing User Interfaces...")
        cli_interface = CLInterface(orchestrator)
        web_interface = WebInterface(orchestrator)
        
        print("✅ MedAssist AI System setup completed successfully!")
        
        return {
            "config": config,
            "knowledge_base": knowledge_base,
            "orchestrator": orchestrator,
            "evaluator": evaluator,
            "cli_interface": cli_interface,
            "web_interface": web_interface,
            "status": "ready"
        }
    
    except Exception as e:
        print(f"❌ Error setting up system: {str(e)}")
        return {"status": "error", "error": str(e)}

def run_cli_mode(system_components: Dict[str, Any]):
    """Run command-line interface mode"""
    cli = system_components["cli_interface"]
    cli.run()

def run_web_mode(system_components: Dict[str, Any]):
    """Run web interface mode"""
    web = system_components["web_interface"]
    web.run()

def run_evaluation_mode(system_components: Dict[str, Any]):
    """Run evaluation mode"""
    evaluator = system_components["evaluator"]
    
    print("🧪 Running Comprehensive Evaluation...")
    
    # Load test cases
    test_cases = evaluator.load_test_cases()
    
    # Run evaluation
    results = evaluator.run_evaluation_suite(test_cases)
    
    print(f"\n🎯 Evaluation completed with overall score: {results['overall_score']:.2%}")

def run_single_case_mode(system_components: Dict[str, Any], case_file: str = None):
    """Process a single case from file or input"""
    orchestrator = system_components["orchestrator"]
    
    if case_file:
        # Load case from file
        try:
            with open(case_file, 'r') as f:
                case_data = json.load(f)
        except Exception as e:
            print(f"❌ Error loading case file: {str(e)}")
            return
    else:
        # Interactive case input
        print("\n📋 Enter case details (type 'done' when finished):")
        case_data = {}
        
        case_data["patient_conversation"] = input("Patient conversation: ").strip()
        case_data["chief_complaint"] = input("Chief complaint: ").strip()
        
        # Get vitals
        print("\n📊 Enter vital signs (press Enter to skip):")
        vitals = {}
        for vital in ["bp", "hr", "temp", "rr"]:
            value = input(f"{vital.upper()}: ").strip()
            if value:
                vitals[vital] = value
        case_data["vitals"] = vitals
        
        # Get medications
        print("\n💊 Enter medications (comma-separated, or press Enter for none):")
        meds_input = input("Medications: ").strip()
        case_data["medications"] = [m.strip() for m in meds_input.split(",")] if meds_input else []
    
    # Process the case
    print(f"\n🚀 Processing case: {case_data.get('chief_complaint', 'Unknown')}")
    results = orchestrator.process_complete_case(case_data)
    
    # Display results
    print(f"\n📊 RESULTS SUMMARY:")
    print(f"Case ID: {results['case_id']}")
    print(f"Status: {results.get('status', 'unknown')}")
    
    if results.get('clinical_analysis'):
        print(f"\n🩺 CLINICAL ANALYSIS:")
        for dx in results['clinical_analysis'].get('differential_diagnosis', []):
            print(f"  • {dx.condition} (Confidence: {dx.confidence:.0%})")
    
    if results.get('medication_safety'):
        safety = results['medication_safety']
        print(f"\n💊 MEDICATION SAFETY:")
        print(f"  Risk Level: {safety.get('risk_level', 'unknown')}")
    
    if results.get('quality_assurance'):
        qa = results['quality_assurance']
        print(f"\n✅ QUALITY ASSURANCE:")
        print(f"  Quality Score: {qa.get('quality_score', 0)}/10")
        print(f"  Approved: {'✅ Yes' if qa.get('approval') else '❌ No'}")
    
    print(f"\n🎯 Overall Quality Score: {results.get('overall_quality_score', 0.0):.1%}")
    print(f"📋 Final Approval: {'✅ Approved' if results.get('final_approval') else '❌ Not Approved'}")

def system_status(system_components: Dict[str, Any]):
    """Display system status"""
    print("🔍 MEDASSIST AI SYSTEM STATUS")
    print("=" * 40)
    
    if system_components["status"] == "error":
        print(f"❌ System Error: {system_components.get('error', 'Unknown error')}")
        return
    
    # Knowledge Base Status
    kb = system_components["knowledge_base"]
    kb_stats = kb.get_statistics()
    print(f"\n📚 KNOWLEDGE BASE:")
    print(f"  Documents: {kb_stats['total_documents']}")
    print(f"  Categories: {', '.join(kb_stats['categories'])}")
    
    # Agent Status
    orchestrator = system_components["orchestrator"]
    agent_status = orchestrator.get_agent_status()
    print(f"\n🤖 AGENT STATUS:")
    for agent, status in agent_status.items():
        status_icon = "✅" if status == "completed" else "🔄" if status == "processing" else "⏸️" if status == "idle" else "❌"
        print(f"  {status_icon} {agent}: {status}")
    
    # Performance Metrics
    metrics = orchestrator.get_performance_metrics()
    print(f"\n📊 PERFORMANCE METRICS:")
    for agent, agent_metrics in metrics.items():
        print(f"  {agent}: {agent_metrics.get('total_calls', 0)} calls, "
              f"Success: {agent_metrics.get('success_rate', 0.0):.2%}")
    
    # Case History
    recent_cases = orchestrator.get_recent_cases(3)
    print(f"\n📋 RECENT CASES ({len(recent_cases)}):")
    for case in recent_cases:
        print(f"  • {case['case_id']}: {case['summary'][:50]}...")

def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(
        description="MedAssist AI - Multi-Agent Clinical Decision Support System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --mode cli           # Run command-line interface
  %(prog)s --mode web           # Run web interface
  %(prog)s --mode evaluate      # Run comprehensive evaluation
  %(prog)s --mode single-case   # Process a single case
  %(prog)s --case-file case.json # Process case from file
  %(prog)s --status             # Show system status
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["cli", "web", "evaluate", "single-case", "status"],
        default="cli",
        help="Operation mode"
    )
    
    parser.add_argument(
        "--case-file",
        help="Path to case JSON file for single-case mode"
    )
    
    parser.add_argument(
        "--config-file",
        help="Path to custom configuration file"
    )
    
    args = parser.parse_args()
    
    # Setup system
    system = setup_system()
    
    if system["status"] == "error":
        print("Exiting due to setup error.")
        sys.exit(1)
    
    # Run selected mode
    if args.mode == "cli":
        run_cli_mode(system)
    elif args.mode == "web":
        run_web_mode(system)
    elif args.mode == "evaluate":
        run_evaluation_mode(system)
    elif args.mode == "single-case":
        run_single_case_mode(system, args.case_file)
    elif args.mode == "status":
        system_status(system)

if __name__ == "__main__":
    print("""
    🩺 MEDASSIST AI - Multi-Agent Clinical Decision Support System
    ==============================================================
    Advanced AI system for clinical documentation, diagnosis, and safety
    """)
    
    main()
# Step 9: Create quick test script
#%%writefile medassistai/test_quick.py


"""
Quick test script to verify MedAssist AI setup
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from knowledge_base.vector_store import initialize_default_knowledge_base
from agents.multi_agent_orchestrator import MultiAgentOrchestrator

def quick_test():
    """Run a quick test of the system"""
    print("🧪 QUICK SYSTEM TEST")
    print("=" * 40)
    
    try:
        # Test 1: Configuration
        print("1. Testing configuration...")
        config.validate()
        print("   ✅ Configuration valid")
        
        # Test 2: Knowledge Base
        print("2. Testing knowledge base...")
        kb = initialize_default_knowledge_base()
        stats = kb.get_statistics()
        print(f"   ✅ Knowledge base loaded: {stats['total_documents']} documents")
        
        # Test 3: Multi-Agent System
        print("3. Testing multi-agent system...")
        orchestrator = MultiAgentOrchestrator(kb)
        print(f"   ✅ {len(orchestrator.agents)} agents initialized")
        
        # Test 4: Quick case processing
        print("4. Testing quick case processing...")
        test_case = {
            "patient_conversation": "Patient with cough and fever for 3 days.",
            "chief_complaint": "Cough and fever",
            "vitals": {"temp": "38.2", "hr": "95"},
            "history": {},
            "medications": [],
            "labs": {}
        }
        
        results = orchestrator.process_complete_case(test_case)
        print(f"   ✅ Case processed successfully: {results['case_id']}")
        print(f"   📊 Status: {results['status']}")
        print(f"   🤖 Agents used: {len(results['agents_used'])}")
        
        print("\n🎯 QUICK TEST COMPLETED SUCCESSFULLY!")
        print("✅ All systems operational")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = quick_test()
    sys.exit(0 if success else 1)
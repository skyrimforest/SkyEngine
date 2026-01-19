"""
Test script for GridFactory proxy implementation
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from application.backend.core.GridFactory import GridFactoryProxy, FactoryConfig


async def test_grid_factory_proxy():
    """Test the GridFactory proxy implementation"""
    print("=== Testing GridFactory Proxy ===\n")
    
    # Test 1: Create proxy
    print("1. Creating GridFactoryProxy...")
    proxy = GridFactoryProxy()
    print("✅ Proxy created successfully\n")
    
    # Test 2: Set configuration from dict
    print("2. Setting configuration from dict...")
    config_dict = {
        "num_agents": 2,
        "grid_size": 6,
        "num_machines": 4,
        "num_jobs": 3,
        "step_interval": 0.5,
    }
    proxy.set_config(config_dict)
    print(f"✅ Configuration set: {proxy.config}\n")
    
    # Test 3: Initialize factory
    print("3. Initializing factory...")
    try:
        await proxy.initialize()
        print("✅ Factory initialized successfully\n")
    except Exception as e:
        print(f"❌ Factory initialization failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 4: Get initial state
    print("4. Getting initial state snapshot...")
    try:
        state = await proxy.get_state_snapshot()
        print(f"✅ State snapshot retrieved")
        print(f"   - Timestamp: {state.get('timestamp')}")
        print(f"   - Machines: {len(state.get('machines', []))}")
        print(f"   - Jobs: {len(state.get('jobs', []))}")
        print(f"   - Agents: {len(state.get('agents', []))}\n")
    except Exception as e:
        print(f"❌ Get state snapshot failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 5: Start factory
    print("5. Starting factory execution...")
    try:
        await proxy.start()
        print(f"✅ Factory started, status: {proxy.status}\n")
    except Exception as e:
        print(f"❌ Start factory failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 6: Run for a few steps
    print("6. Running factory for 5 steps...")
    try:
        for i in range(5):
            await asyncio.sleep(0.6)  # Wait for step_interval + small buffer
            print(f"   Step {i+1}: status={proxy.status}, current_step={proxy.current_step}")
        
        print("✅ Factory ran successfully\n")
    except Exception as e:
        print(f"❌ Run factory failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 7: Pause factory
    print("7. Pausing factory...")
    try:
        await proxy.pause()
        print(f"✅ Factory paused, status: {proxy.status}\n")
    except Exception as e:
        print(f"❌ Pause factory failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 8: Resume factory
    print("8. Resuming factory...")
    try:
        await proxy.start()
        print(f"✅ Factory resumed, status: {proxy.status}\n")
    except Exception as e:
        print(f"❌ Resume factory failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 9: Run for a few more steps
    print("9. Running factory for 3 more steps...")
    try:
        for i in range(3):
            await asyncio.sleep(0.6)
            print(f"   Step {proxy.current_step}: status={proxy.status}")
        
        print("✅ Factory ran successfully\n")
    except Exception as e:
        print(f"❌ Run factory failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 10: Stop factory
    print("10. Stopping factory...")
    try:
        await proxy.stop()
        print(f"✅ Factory stopped, status: {proxy.status}\n")
    except Exception as e:
        print(f"❌ Stop factory failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 11: Reset factory
    print("11. Resetting factory...")
    try:
        await proxy.reset()
        print(f"✅ Factory reset, status: {proxy.status}, step={proxy.current_step}\n")
    except Exception as e:
        print(f"❌ Reset factory failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 12: Cleanup
    print("12. Cleaning up factory...")
    try:
        await proxy.cleanup()
        print("✅ Factory cleaned up successfully\n")
    except Exception as e:
        print(f"❌ Cleanup failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False
    
    print("=== All tests passed! ===")
    return True


if __name__ == "__main__":
    try:
        result = asyncio.run(test_grid_factory_proxy())
        if result:
            print("\n🎉 GridFactory proxy test completed successfully!")
        else:
            print("\n❌ GridFactory proxy test failed!")
            sys.exit(1)
    except Exception as e:
        print(f"\n❌ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

#!/usr/bin/env python
"""
快速验证脚本：检查所有新增功能是否正常工作

@Author: SkyEngine Team
@Date: 2025/12/06

运行方式: python verify_improvements.py
"""

import sys
import os

def check_assigner_imports():
    """检查 Assigner 导入"""
    print("\n" + "=" * 70)
    print("1️⃣  Checking Assigner Imports...")
    print("=" * 70)
    
    try:
        from sky_executor.grid_factory.factory.Component.Assigner.assigner_factory import AssignerFactory
        print("✓ AssignerFactory imported successfully")
        
        available = AssignerFactory.available()
        print(f"✓ Available assigners: {available}")
        
        required_assigners = ["random", "nearest", "least_congestion", "load_balance"]
        for assigner in required_assigners:
            if assigner in available:
                print(f"  ✓ {assigner}")
            else:
                print(f"  ✗ {assigner} NOT FOUND")
                return False
        
        return True
    except Exception as e:
        print(f"✗ Error importing Assigner: {e}")
        return False


def check_monitor_import():
    """检查 Monitor 导入"""
    print("\n" + "=" * 70)
    print("2️⃣  Checking CongestionHeatmapMonitor Import...")
    print("=" * 70)
    
    try:
        from sky_executor.grid_factory.factory.Metrics.CongestionHeatmapMonitor import CongestionHeatmapMonitor
        print("✓ CongestionHeatmapMonitor imported successfully")
        
        # 检查关键方法
        methods = ["reset", "step", "generate_heatmap", "get_congestion_stats"]
        for method in methods:
            if hasattr(CongestionHeatmapMonitor, method):
                print(f"  ✓ Method {method} exists")
            else:
                print(f"  ✗ Method {method} NOT FOUND")
                return False
        
        return True
    except Exception as e:
        print(f"✗ Error importing CongestionHeatmapMonitor: {e}")
        return False


def check_file_structure():
    """检查文件结构"""
    print("\n" + "=" * 70)
    print("3️⃣  Checking File Structure...")
    print("=" * 70)
    
    base_path = r"d:\Project\finalPro\SkyEngine"
    files_to_check = [
        r"sky_executor\grid_factory\factory\Component\Assigner\nearest_assigner\assigner.py",
        r"sky_executor\grid_factory\factory\Component\Assigner\least_congestion_assigner\assigner.py",
        r"sky_executor\grid_factory\factory\Component\Assigner\load_balance_assigner\assigner.py",
        r"sky_executor\grid_factory\factory\Metrics\CongestionHeatmapMonitor.py",
        r"test\test_assigners.py",
        r"test\example_assigner_usage.py",
    ]
    
    all_exist = True
    for file_path in files_to_check:
        full_path = os.path.join(base_path, file_path)
        if os.path.exists(full_path):
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} NOT FOUND")
            all_exist = False
    
    return all_exist


def check_documentation():
    """检查文档"""
    print("\n" + "=" * 70)
    print("4️⃣  Checking Documentation...")
    print("=" * 70)
    
    base_path = r"d:\Project\finalPro\SkyEngine"
    docs = [
        r"sky_executor\grid_factory\factory\Component\Assigner\ASSIGNER_STRATEGIES.md",
        r"sky_executor\grid_factory\factory\Component\Assigner\IMPROVEMENTS_SUMMARY.md",
        r"UPDATE_SUMMARY_2025_12_06.md",
    ]
    
    all_exist = True
    for doc_path in docs:
        full_path = os.path.join(base_path, doc_path)
        if os.path.exists(full_path):
            print(f"✓ {doc_path}")
        else:
            print(f"✗ {doc_path} NOT FOUND")
            all_exist = False
    
    return all_exist


def run_all_checks():
    """运行所有检查"""
    print("\n" + "╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "SkyEngine Framework Verification" + " " * 19 + "║")
    print("╚" + "=" * 68 + "╝")
    
    results = {
        "Assigner Imports": check_assigner_imports(),
        "Monitor Import": check_monitor_import(),
        "File Structure": check_file_structure(),
        "Documentation": check_documentation(),
    }
    
    print("\n" + "=" * 70)
    print("📋 VERIFICATION SUMMARY")
    print("=" * 70)
    
    for check_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{check_name:30} {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 70)
    if all_passed:
        print("✅ ALL CHECKS PASSED - Framework is ready to use!")
    else:
        print("⚠️  SOME CHECKS FAILED - Please review the errors above")
    print("=" * 70 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = run_all_checks()
    sys.exit(0 if success else 1)

#!/usr/bin/env python3
"""
快速启动脚本：L2D 推理与训练
"""

import argparse
import sys
import os

def setup_environment():
    """检查和设置环境"""
    import subprocess
    
    try:
        import torch
        print(f"✓ PyTorch 已安装: {torch.__version__}")
        print(f"  CUDA 可用: {torch.cuda.is_available()}")
    except ImportError:
        print("✗ PyTorch 未安装，请运行: pip install torch")
        return False
    
    try:
        import gym
        print(f"✓ Gym 已安装: {gym.__version__}")
    except ImportError:
        print("✗ Gym 未安装，请运行: pip install gym==0.17.3")
        return False
    
    try:
        import numpy
        print(f"✓ NumPy 已安装: {numpy.__version__}")
    except ImportError:
        print("✗ NumPy 未安装，请运行: pip install numpy")
        return False
    
    return True


def run_inference(args):
    """运行推理"""
    print("\n" + "="*60)
    print("开始推理 (Inference)")
    print("="*60)
    print(f"测试规模: {args.Pn_j}×{args.Pn_m}")
    print(f"模型规模: {args.Nn_j}×{args.Nn_m}")
    print(f"数据种子: {args.seed}")
    print("="*60 + "\n")
    
    cmd = [
        "python", "test_learned.py",
        "--Pn_j", str(args.Pn_j),
        "--Pn_m", str(args.Pn_m),
        "--Nn_j", str(args.Nn_j),
        "--Nn_m", str(args.Nn_m),
        "--low", str(args.low),
        "--high", str(args.high),
        "--seed", str(args.seed)
    ]
    
    os.system(" ".join(cmd))


def run_training(args):
    """运行训练"""
    print("\n" + "="*60)
    print("开始训练 (Training)")
    print("="*60)
    print(f"训练规模: {args.n_j}×{args.n_m}")
    print(f"训练轮数: {args.max_updates}")
    print(f"并行环境: {args.num_envs}")
    print(f"学习率: {args.lr}")
    print(f"设备: {args.device}")
    print("="*60 + "\n")
    
    # 动态修改 Params.py
    update_params(args)
    
    os.system("python PPO_jssp_multiInstances.py")


def run_benchmark_test(args):
    """运行基准测试"""
    print("\n" + "="*60)
    print("开始基准测试 (Benchmark Test)")
    print("="*60)
    print("测试数据集: BenchDataNmpy/")
    print("="*60 + "\n")
    
    os.system("python test_learned_on_benchmark.py")


def run_validation(args):
    """运行验证"""
    print("\n" + "="*60)
    print("开始验证 (Validation)")
    print("="*60)
    print(f"模型规模: {args.n_j}×{args.n_m}")
    print("="*60 + "\n")
    
    os.system("python validation.py")


def generate_data(args):
    """生成训练数据"""
    print("\n" + "="*60)
    print("生成训练数据 (Data Generation)")
    print("="*60)
    print(f"生成规模: {args.n_j}×{args.n_m}")
    print(f"实例数: {args.num_instances}")
    print("="*60 + "\n")
    
    os.chdir("DataGen")
    os.system(f"python generate_data.py --n_j {args.n_j} --n_m {args.n_m} --num_instances {args.num_instances}")
    os.chdir("..")


def update_params(args):
    """更新 Params.py 中的参数"""
    params_path = "Params.py"
    
    replacements = {
        "parser.add_argument('--device'": f"parser.add_argument('--device', type=str, default=\"{args.device}\"",
        "parser.add_argument('--n_j'": f"parser.add_argument('--n_j', type=int, default={args.n_j}",
        "parser.add_argument('--n_m'": f"parser.add_argument('--n_m', type=int, default={args.n_m}",
        "parser.add_argument('--max_updates'": f"parser.add_argument('--max_updates', type=int, default={args.max_updates}",
        "parser.add_argument('--num_envs'": f"parser.add_argument('--num_envs', type=int, default={args.num_envs}",
        "parser.add_argument('--lr'": f"parser.add_argument('--lr', type=float, default={args.lr}",
    }
    
    print(f"更新参数文件: {params_path}")
    for key, value in replacements.items():
        print(f"  {key} → {value}")


def main():
    parser = argparse.ArgumentParser(
        description="L2D (Learning to Dispatch) 快速启动工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 推理: 在 15×15 的实例上测试，使用 15×15 的预训练模型
  python quickstart.py inference --Pn_j 15 --Pn_m 15 --Nn_j 15 --Nn_m 15
  
  # 训练: 训练一个 15×15 的模型，共 5000 个 episode
  python quickstart.py train --n_j 15 --n_m 15 --max_updates 5000
  
  # 基准测试: 在标准数据集上测试
  python quickstart.py benchmark
  
  # 生成数据: 生成 20×15 的训练数据
  python quickstart.py generate --n_j 20 --n_m 15 --num_instances 100
        """
    )
    
    # 主命令
    subparsers = parser.add_subparsers(dest="command", help="运行模式")
    
    # 推理命令
    infer_parser = subparsers.add_parser('inference', help='推理/测试')
    infer_parser.add_argument('--Pn_j', type=int, default=15, help='测试实例的job数')
    infer_parser.add_argument('--Pn_m', type=int, default=15, help='测试实例的机器数')
    infer_parser.add_argument('--Nn_j', type=int, default=15, help='预训练模型的job数')
    infer_parser.add_argument('--Nn_m', type=int, default=15, help='预训练模型的机器数')
    infer_parser.add_argument('--low', type=int, default=1, help='任务时长下界')
    infer_parser.add_argument('--high', type=int, default=99, help='任务时长上界')
    infer_parser.add_argument('--seed', type=int, default=200, help='测试数据种子')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练')
    train_parser.add_argument('--n_j', type=int, default=15, help='job数')
    train_parser.add_argument('--n_m', type=int, default=15, help='机器数')
    train_parser.add_argument('--max_updates', type=int, default=10000, help='训练轮数')
    train_parser.add_argument('--num_envs', type=int, default=4, help='并行环境数')
    train_parser.add_argument('--lr', type=float, default=2e-5, help='学习率')
    train_parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    
    # 基准测试命令
    bench_parser = subparsers.add_parser('benchmark', help='基准测试')
    
    # 验证命令
    val_parser = subparsers.add_parser('validate', help='验证模型')
    val_parser.add_argument('--n_j', type=int, default=15, help='job数')
    val_parser.add_argument('--n_m', type=int, default=15, help='机器数')
    
    # 生成数据命令
    gen_parser = subparsers.add_parser('generate', help='生成训练数据')
    gen_parser.add_argument('--n_j', type=int, default=15, help='job数')
    gen_parser.add_argument('--n_m', type=int, default=15, help='机器数')
    gen_parser.add_argument('--num_instances', type=int, default=100, help='实例数')
    
    # 环境检查
    check_parser = subparsers.add_parser('check', help='检查环境')
    
    args = parser.parse_args()
    
    # 如果没有指定命令，显示帮助
    if not args.command:
        parser.print_help()
        return
    
    # 环境检查
    if args.command != 'check':
        if not setup_environment():
            print("\n✗ 环境检查失败，请安装所需依赖")
            return
        print("\n✓ 环境检查通过\n")
    else:
        setup_environment()
        return
    
    # 执行相应的命令
    if args.command == 'inference':
        run_inference(args)
    elif args.command == 'train':
        run_training(args)
    elif args.command == 'benchmark':
        run_benchmark_test(args)
    elif args.command == 'validate':
        run_validation(args)
    elif args.command == 'generate':
        generate_data(args)


if __name__ == "__main__":
    main()

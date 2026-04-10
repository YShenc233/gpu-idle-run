#!/usr/bin/env python3
"""
GPU 空跑程序 - 保持 GPU 利用率在目标范围，支持定时自动停止
用法:
    python3 gpu_idle_run.py [选项]

选项:
    --duration      运行时长，单位: 小时，支持小数（如 1.5 表示 1.5小时）
                    不填则一直运行直到手动 Ctrl+C
    --target-util   目标 GPU 利用率百分比（默认 60，范围 10~95）
    --device        使用的 GPU 编号（默认 0）
    --check-interval 每次状态打印的间隔秒数（默认 2）

示例:
    python3 gpu_idle_run.py
    python3 gpu_idle_run.py --duration 2
    python3 gpu_idle_run.py --duration 0.5 --target-util 75
    python3 gpu_idle_run.py --duration 8 --target-util 50 --device 0
"""

import argparse
import time
import sys
import signal
import threading

try:
    import torch
except ImportError:
    print("[错误] 未找到 PyTorch，请先安装: pip install torch")
    sys.exit(1)

# ──────────────────────────────────────────────
# 全局停止标志
# ──────────────────────────────────────────────
stop_event = threading.Event()


def signal_handler(sig, frame):
    print("\n[信号] 收到中断信号，正在退出...")
    stop_event.set()


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# ──────────────────────────────────────────────
# 参数解析
# ──────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="GPU 空跑程序 - 维持 GPU 利用率并支持定时停止",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="运行时长（小时），不填则永久运行。例: 2 表示2小时，0.5 表示30分钟",
    )
    parser.add_argument(
        "--target-util",
        type=int,
        default=60,
        help="目标 GPU 利用率百分比（默认60，范围10~95）",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="使用的 GPU 编号（默认0）",
    )
    parser.add_argument(
        "--check-interval",
        type=float,
        default=2.0,
        help="状态打印间隔秒数（默认2秒）",
    )
    return parser.parse_args()


# ──────────────────────────────────────────────
# 根据目标利用率选择矩阵大小
# ──────────────────────────────────────────────
def util_to_matrix_size(target_util: int) -> int:
    """
    将目标利用率映射到矩阵尺寸（RTX 4090 参考值）。
    线性插值: 10% -> 512, 95% -> 8192
    """
    low, high = 512, 8192
    size = int(low + (high - low) * (target_util - 10) / (95 - 10))
    # 对齐到64的倍数，更高效
    size = max(512, (size // 64) * 64)
    return size


# ──────────────────────────────────────────────
# 主运行循环
# ──────────────────────────────────────────────
def run(args):
    device_id = args.device
    target_util = max(10, min(95, args.target_util))
    check_interval = args.check_interval

    if not torch.cuda.is_available():
        print("[错误] 当前环境不支持 CUDA，无法运行 GPU 空跑程序")
        sys.exit(1)

    if device_id >= torch.cuda.device_count():
        print(
            f"[错误] 不存在 GPU:{device_id}，"
            f"当前共有 {torch.cuda.device_count()} 块 GPU"
        )
        sys.exit(1)

    device = torch.device(f"cuda:{device_id}")
    gpu_name = torch.cuda.get_device_name(device_id)

    # 计算结束时间
    if args.duration is not None:
        end_time = time.time() + args.duration * 3600
        duration_str = f"{args.duration} 小时"
    else:
        end_time = None
        duration_str = "永久（手动 Ctrl+C 停止）"

    print("=" * 56)
    print("              GPU 空跑程序 启动")
    print("=" * 56)
    print(f"  GPU          : {gpu_name} (cuda:{device_id})")
    print(f"  目标利用率   : {target_util}%")
    print(f"  运行时长     : {duration_str}")
    print(f"  调整间隔     : {check_interval} 秒")
    print("=" * 56)
    print("  按 Ctrl+C 可随时手动停止")
    print("=" * 56)
    print()

    # 根据利用率目标计算矩阵尺寸
    mat_size = util_to_matrix_size(target_util)

    # 预分配固定大小矩阵（不会增长）
    a = torch.randn(mat_size, mat_size, device=device, dtype=torch.float32)
    b = torch.randn(mat_size, mat_size, device=device, dtype=torch.float32)
    c = torch.empty(mat_size, mat_size, device=device, dtype=torch.float32)

    start_time = time.time()
    iteration = 0
    last_report_time = start_time

    try:
        while not stop_event.is_set():
            now = time.time()

            # 检查定时结束
            if end_time is not None and now >= end_time:
                print(f"\n[定时] 已达到设定时长 {args.duration} 小时，自动停止。")
                break

            # 核心：GPU 矩阵乘法空跑
            torch.mm(a, b, out=c)
            torch.cuda.synchronize(device)
            iteration += 1

            # 定期打印状态
            if now - last_report_time >= check_interval:
                total_elapsed = now - start_time
                total_h = int(total_elapsed // 3600)
                total_m = int((total_elapsed % 3600) // 60)
                total_s = int(total_elapsed % 60)

                remaining_str = ""
                if end_time is not None:
                    remaining = end_time - now
                    rh = int(remaining // 3600)
                    rm = int((remaining % 3600) // 60)
                    rs = int(remaining % 60)
                    remaining_str = f" | 剩余 {rh:02d}:{rm:02d}:{rs:02d}"

                mem_alloc = torch.cuda.memory_allocated(device) / 1024 ** 2
                mem_resv = torch.cuda.memory_reserved(device) / 1024 ** 2

                print(
                    f" [运行 {total_h:02d}:{total_m:02d}:{total_s:02d}{remaining_str}]"
                    f" 矩阵: {mat_size}x{mat_size}"
                    f" 迭代: {iteration:,} 次"
                    f" 显存: {mem_alloc:.0f}/{mem_resv:.0f} MB"
                )
                last_report_time = now

    except Exception as e:
        print(f"\n[异常] {e}")
    finally:
        del a, b, c
        torch.cuda.empty_cache()

    total_elapsed = time.time() - start_time
    total_h = int(total_elapsed // 3600)
    total_m = int((total_elapsed % 3600) // 60)
    total_s = int(total_elapsed % 60)
    print()
    print("=" * 56)
    print(f" 程序已停止，共运行 {total_h:02d}:{total_m:02d}:{total_s:02d}，迭代 {iteration:,} 次")
    print("=" * 56)


# ──────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    run(args)

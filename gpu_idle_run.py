#!/usr/bin/env python3
"""GPU 空跑程序。默认单卡，多卡时每个可见设备使用独立进程。

示例
  python gpu_idle_run.py --list
  python gpu_idle_run.py --duration 0.5
  python gpu_idle_run.py --device 0 --device 2 --duration 1
  python gpu_idle_run.py --all --duration 2 --target-util 60

编号按 PyTorch 进程可见顺序排列，受 CUDA_VISIBLE_DEVICES 影响。
本程序只在选定设备上持续运行，训练前请先停止。按 Ctrl+C 可退出。
"""

import argparse
import math
import multiprocessing as mp
import signal
import sys
import time
from contextlib import contextmanager


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("请输入大于 0 的有限数值")
    return number


def duty_percent(value):
    percent = int(value)
    if not 10 <= percent <= 95:
        raise argparse.ArgumentTypeError("占空比范围为 10 至 95")
    return percent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="定时 GPU 负载，默认只使用可见设备 0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
        allow_abbrev=False,
    )
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument(
        "--device",
        action="append",
        type=int,
        metavar="N",
        help="指定可见设备编号，可重复，如 --device 0 --device 2",
    )
    devices.add_argument("--all", action="store_true", help="使用所有可见 GPU")
    devices.add_argument("--list", action="store_true", help="列出 PyTorch 可见设备后退出")
    parser.add_argument(
        "--duration",
        type=positive,
        metavar="HOURS",
        help="每张卡的运行时长（小时），省略时运行至手动停止",
    )
    parser.add_argument(
        "--target-util",
        type=duty_percent,
        default=60,
        metavar="PERCENT",
        help="计算占空比，10 至 95，默认 60。实测利用率可能不同",
    )
    parser.add_argument(
        "--check-interval",
        type=positive,
        default=2.0,
        metavar="SECONDS",
        help="进度输出间隔（秒），默认 2",
    )
    args = parser.parse_args(argv)
    if args.duration is not None and not math.isfinite(args.duration * 3600):
        parser.error("运行时长超出范围")
    return args


def selected_devices(args, count):
    if count <= 0:
        raise ValueError("未检测到可用 CUDA 设备")
    devices = list(range(count)) if args.all else (args.device or [0])
    if any(i < 0 or i >= count for i in devices):
        raise ValueError(f"设备编号超出范围，当前可见编号为 0 至 {count - 1}")
    if len(set(devices)) != len(devices):
        raise ValueError("同一设备只能指定一次")
    return devices


def util_to_matrix_size(percent):
    # 沿用原脚本的显存规模。占空比由每个周期中的计算时长决定。
    size = 512 + (8192 - 512) * (percent - 10) // 85
    return size // 64 * 64


def clock_text(seconds):
    hours, rem = divmod(int(max(0, seconds)), 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def load_gpu(index, args, stopped):
    """每次乘法后同步，避免休息时 GPU 仍有排队的计算。"""
    import torch

    device = torch.device(f"cuda:{index}")
    size = util_to_matrix_size(args.target_util)
    tag = f"[{device}]"
    with torch.no_grad():
        a = torch.full((size, size), 1.0 / size, dtype=torch.float32, device=device)
        b = torch.ones_like(a)
        c = torch.empty_like(a)
        torch.cuda.synchronize(device)
        start = time.monotonic()
        end = start + args.duration * 3600 if args.duration is not None else math.inf
        report = start + args.check_interval
        count = 0
        period = 0.2
        while not stopped():
            now = time.monotonic()
            if now >= end:
                break
            # 最后不足一个周期时，按剩余时长分配计算和休息。
            finish = min(end, now + period)
            active_until = now + (finish - now) * args.target_util / 100
            while time.monotonic() < active_until:
                torch.mm(a, b, out=c)
                torch.cuda.synchronize(device)
                count += 1
            delay = finish - time.monotonic()
            if delay > 0 and not stopped():
                time.sleep(delay)
            now = time.monotonic()
            if now >= report:
                alloc = torch.cuda.memory_allocated(device) / 2**20
                reserved = torch.cuda.memory_reserved(device) / 2**20
                remaining = (
                    f" | 剩余 {clock_text(math.ceil(end - now))}" if args.duration else ""
                )
                print(
                    f"{tag} 运行 {clock_text(now - start)}{remaining} | "
                    f"迭代 {count:,} | 张量/预留 {alloc:.0f}/{reserved:.0f} MiB",
                    flush=True,
                )
                report = now + args.check_interval
        print(f"{tag} 已停止 | {time.monotonic() - start:.2f} 秒 | 迭代 {count:,}", flush=True)


@contextmanager
def interrupts():
    # 信号处理器只记录信号，主循环负责通知子进程，避免重复获取进程锁。
    received = []

    def halt(signum, _frame):
        received.append(signum)

    old = {s: signal.signal(s, halt) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield received
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def run_device(index, args, stopped):
    import torch

    torch.cuda.set_device(index)
    label = torch.cuda.get_device_name(index)
    duration = f"{args.duration} 小时" if args.duration else "运行至手动停止"
    print(
        f"[cuda:{index}] {label} | 计算占空比 {args.target_util}% | "
        f"矩阵边长 {util_to_matrix_size(args.target_util)} | {duration}",
        flush=True,
    )
    try:
        load_gpu(index, args, stopped)
    finally:
        torch.cuda.empty_cache()


def worker(index, args, event):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = mp.parent_process()
    try:
        run_device(index, args, lambda: event.is_set() or not parent.is_alive())
    except Exception as exc:
        print(f"[cuda:{index}] {exc}", file=sys.stderr, flush=True)
        event.set()
        raise SystemExit(1) from exc


def run_many(devices, args, signals):
    ctx = mp.get_context("spawn")
    event = ctx.Event()
    jobs = []
    try:
        for index in devices:
            if signals or event.is_set():
                break
            process = ctx.Process(target=worker, args=(index, args, event))
            process.start()
            jobs.append(process)
        while not signals and not event.is_set():
            if any(job.exitcode not in (None, 0) for job in jobs):
                return 1
            if all(job.exitcode == 0 for job in jobs):
                return 0
            # Windows 上 Ctrl+C 可中断进程 Event.wait，轮询时只暂停主线程。
            time.sleep(0.1)
        return 128 + signals[0] if signals else 1
    finally:
        event.set()
        limit = time.monotonic() + 5
        for job in jobs:
            job.join(max(0, limit - time.monotonic()))
            if job.is_alive():
                job.kill()
                job.join()


def main(argv=None):
    args = parse_args(argv)
    try:
        import torch

        count = torch.cuda.device_count()
        devices = selected_devices(args, count)
        if args.list:
            for index in range(count):
                print(f"cuda:{index}  {torch.cuda.get_device_name(index)}")
            return 0
        print(f"设备 {devices} | 按 Ctrl+C 停止全部进程", flush=True)
        with interrupts() as signals:
            if len(devices) > 1:
                return run_many(devices, args, signals)
            run_device(devices[0], args, lambda: bool(signals))
            return 128 + signals[0] if signals else 0
    except ImportError as exc:
        print(f"请安装支持 CUDA 的 PyTorch。{exc}", file=sys.stderr)
    except (ValueError, RuntimeError, OSError, AssertionError) as exc:
        print(f"运行失败。{exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

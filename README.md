# GPU Idle Run - GPU 空跑程序

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> 不占用内存和硬盘，让 GPU 空跑的程序，避免服务器因低于 20% GPU 利用率自动关机

## 用 AI 下载并运行

把下面整段复制给**能在目标电脑或服务器上执行命令的 AI 编程助手**。默认只用可见的 **0 号卡**，后台运行 **1 小时**，计算占空比 **60%**。想换卡或改时间，直接改最后一条命令中的参数。

```text
请在当前机器上自动下载并运行 GPU Idle Run，完成后告诉我结果。

1. 用 nvidia-smi 检查显卡，优先复用支持 CUDA 的 PyTorch 环境。
   缺少 PyTorch 时，在独立虚拟环境中按 PyTorch 官网指引安装兼容版本。
   不修改系统驱动或已有训练环境。
2. 在用户目录下新建独立目录，下载以下固定版本的脚本，保存为 gpu_idle_run.py。
   https://raw.githubusercontent.com/YShenc233/gpu-idle-run/ca1a1ee761650df8fd6017144f7e58fe93568c20/gpu_idle_run.py
   核对 SHA-256，若不一致则停止。
   74aa3d8b995bfe3e12122457e513f7612e42d4076b11f2fda279c15e2dad0cea
3. 执行 python gpu_idle_run.py --list，按 PyTorch 可见编号核对所选设备。
   只使用我获准使用的空闲卡。若设备忙、已在空跑或无法确认，停下并说明原因。
   不结束其他进程，不自行换卡。
4. 用同一 Python 环境在后台启动下列命令，将输出写入本次目录的 run.log。
   python -u gpu_idle_run.py --device 0 --duration 1 --target-util 60
5. 检查进程仍在运行，并从日志确认每张所选卡的迭代次数在增加。
   回报设备、进程号、日志路径、预计结束时间和只停止本次任务的命令。
   若启动失败，给出具体错误。
```

多卡时，把 `--device 0` 换成 `--device 0 --device 2` 可指定两张卡，换成 `--all` 可使用全部可见卡。程序运行中不会自动给训练让卡，请在训练前停止空跑。

## 📋 项目简介

这是一个轻量级的 GPU 空跑程序，专为云服务器和远程 GPU 环境设计。通过持续执行 GPU 矩阵运算，保持 GPU 利用率在目标范围内，防止服务器因 GPU 利用率过低而自动关机或释放资源。

### 核心特性

- ✅ **零存储占用** - 不写入硬盘，纯内存运算
- ✅ **低内存占用** - 预分配固定大小矩阵，内存使用稳定
- ✅ **可配置利用率** - 支持 10%~95% 的目标利用率调节
- ✅ **定时自动停止** - 支持设定运行时长，到期自动退出
- ✅ **多 GPU 支持** - 可选择特定 GPU 设备运行
- ✅ **优雅退出** - 支持 Ctrl+C 中断，自动清理显存

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch (支持 CUDA)
- NVIDIA GPU 驱动

### 安装依赖

```bash
pip install torch
```

### 基础用法

```bash
# 默认运行（60% 目标利用率，永久运行）
python gpu_idle_run.py

# 运行 2 小时后自动停止
python gpu_idle_run.py --duration 2

# 设置 75% 目标利用率，运行 30 分钟
python gpu_idle_run.py --duration 0.5 --target-util 75

# 在 GPU 1 上运行，目标利用率 50%，运行 8 小时
python gpu_idle_run.py --duration 8 --target-util 50 --device 1
```

## 📖 详细参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--duration` | float | `None` | 运行时长（小时），不填则永久运行。例：`2` 表示 2 小时，`0.5` 表示 30 分钟 |
| `--target-util` | int | `60` | 目标 GPU 利用率百分比（范围：10~95） |
| `--device` | int | `0` | 使用的 GPU 编号 |
| `--check-interval` | float | `2.0` | 状态打印间隔秒数 |

### 使用示例

```bash
# 示例 1：保持 60% 利用率，永久运行
python gpu_idle_run.py

# 示例 2：保持 80% 利用率，运行 4 小时
python gpu_idle_run.py --duration 4 --target-util 80

# 示例 3：在第二块 GPU 上保持 45% 利用率，运行 12 小时
python gpu_idle_run.py --duration 12 --target-util 45 --device 1

# 示例 4：每 5 秒打印一次状态
python gpu_idle_run.py --duration 6 --check-interval 5
```

## 🖥️ 运行效果

```
========================================================
              GPU 空跑程序 启动
========================================================
  GPU          : NVIDIA GeForce RTX 4090 (cuda:0)
  目标利用率   : 60%
  运行时长     : 2.0 小时
  调整间隔     : 2 秒
========================================================
  按 Ctrl+C 可随时手动停止
========================================================

 [运行 00:00:05 | 剩余 01:59:55] 矩阵: 5120x5120 迭代: 1,234 次 显存: 512/1024 MB
 [运行 00:00:07 | 剩余 01:59:53] 矩阵: 5120x5120 迭代: 1,876 次 显存: 512/1024 MB
 ...

========================================================
 程序已停止，共运行 02:00:00，迭代 3,456,789 次
========================================================
```

## ⚙️ 工作原理

程序通过动态调整矩阵乘法运算的规模来控制 GPU 利用率：

1. **矩阵尺寸计算** - 根据目标利用率自动计算最优矩阵大小
   - 10% 利用率 → 512×512 矩阵
   - 95% 利用率 → 8192×8192 矩阵

2. **预分配内存** - 启动时一次性分配所需显存，运行期间不增长

3. **持续运算** - 循环执行矩阵乘法，保持 GPU 核心持续工作

4. **优雅退出** - 捕获 SIGINT/SIGTERM 信号，确保显存正确释放

## 📝 注意事项

1. **显存需求** - 高利用率设置需要更多显存：
   - 60% 利用率约需 500MB 显存
   - 95% 利用率约需 2GB 显存

2. **多卡环境** - 使用 `--device` 参数指定 GPU，默认为 0 号卡

3. **定时停止** - 建议长时间运行时设置 `--duration`，避免忘记停止

4. **权限要求** - 需要 CUDA 环境，确保 `torch.cuda.is_available()` 返回 True

## 🔧 故障排查

### 问题："未找到 PyTorch"
```
[错误] 未找到 PyTorch，请先安装: pip install torch
```
**解决：** 运行 `pip install torch` 安装 PyTorch

### 问题："当前环境不支持 CUDA"
```
[错误] 当前环境不支持 CUDA，无法运行 GPU 空跑程序
```
**解决：** 检查 NVIDIA 驱动和 CUDA 是否正确安装

### 问题："不存在 GPU:X"
```
[错误] 不存在 GPU:1，当前共有 1 块 GPU
```
**解决：** 使用 `--device 0` 或检查系统 GPU 数量

## 📄 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系

如有问题或建议，请在 GitHub Issues 中提出。

---

**提示：** 使用完毕后建议删除 Personal Access Token，确保账户安全。

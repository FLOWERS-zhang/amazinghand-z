# AmazingHand Windows 兼容性报告

> 检查日期：2026-07-21

---

## 总览

| 组件 | 兼容性 | 说明 |
|------|--------|------|
| **SimDemo 脚本** | ✅ 完全兼容 | 纯 Python，跨平台 |
| **MuJoCo 仿真** | ✅ 完全兼容 | pip install mujoco 支持 Windows |
| **MediaPipe 追踪** | ✅ 完全兼容 | pip install mediapipe 有 Windows wheel |
| **Mink IK** | ✅ 完全兼容 | 纯 Python |
| **MJCF 模型文件** | ✅ 完全兼容 | 使用相对路径 |
| **dora-rs** | ⚠️ 部分支持 | C++ 节点有问题，建议跳过 |
| **双手同时模式** | ⚠️ 可能有问题 | OpenGL 多线程，见下文 |
| **真机控制** | ❌ 不兼容 | 需要串口 + rustypot |

> **结论：仿真部分（SimDemo 所有脚本）可以在 Windows 上运行，只需注意双手模式的潜在问题。**

---

## 一、已验证兼容的部分

### 1.1 SimDemo 脚本（核心教学代码）

| 脚本 | Windows | 备注 |
|------|---------|------|
| `sim_tracking.py` | ✅ | 摄像头追踪 + 单手仿真 |
| `finger_dance.py` | ✅ | 手指舞单手模式 |
| `finger_dance_answer.py` | ✅ | 手指舞单手模式 |
| `coord_transform_compare.py` | ✅ | 坐标变换对比 |
| `rock_paper_scissors.py` | ⚠️ | 双手模式见下文 |

**为什么兼容？**

- 所有路径使用 Python `Path` 对象（`PROJECT_ROOT / "Demo" / "..."`），自动适配 `/` 和 `\`
- MuJoCo MJCF 文件使用**相对路径**（`<include file="robot.xml"/>`、`meshdir="assets"`），不依赖绝对路径
- 没有使用 Linux 特有的系统调用（`/dev/`、`fork` 等）

### 1.2 Python 依赖包

| 包 | Windows pip | 版本要求 |
|----|------------|----------|
| mujoco | `pip install mujoco` | ≥3.4.0 |
| mediapipe | `pip install mediapipe` | ≥0.10.21 |
| mink | `pip install mink` | ≥0.0.13 |
| opencv-python | `pip install opencv-python` | ≥4.11 |
| scipy | `pip install scipy` | ≥1.16 |
| numpy | `pip install numpy` | 任意 |
| loop-rate-limiters | `pip install loop-rate-limiters` | 纯 Python |

**全部有 Windows wheel，pip 直接安装即可。**

---

## 二、需要注意的问题

### 2.1 ⚠️ 双手同时仿真（`--hand both`）

**问题**：三个脚本的双手模式都使用 `threading.Thread` 创建两个 MuJoCo 窗口：

```python
# finger_dance.py / sim_tracking.py / rock_paper_scissors.py
t_right = threading.Thread(target=run_right)
t_left = threading.Thread(target=run_left)
```

**Windows 上的风险**：OpenGL 渲染上下文与线程绑定。两个 MuJoCo 窗口在各自的线程中创建 GL 上下文，在某些 Windows 显卡驱动上可能导致崩溃或渲染异常。

**解决方案（3 选 1）**：

1. **推荐：用单手模式**
   ```bash
   python finger_dance.py --hand right   # 只看右手
   python finger_dance.py --hand left    # 只看左手
   ```

2. **如果必须双手：用 multiprocessing 替代 threading**
   已在下方提供修复版，见第三节。

3. **终极方案：WSL2**
   Windows Subsystem for Linux 提供完整 Linux 环境，GUI 通过 WSLg 自动转发。性能接近原生。

### 2.2 ⚠️ dora-rs（原始 Demo）

**问题**：dora-rs 在 Windows 上的 C++ 节点支持不完善（[GitHub Issue #1105](https://github.com/dora-rs/dora/issues/1105)）。

**影响**：`dataflow_tracking_simu.yml` 等 dora 数据流在 Windows 上可能无法运行。

**不影响**：SimDemo 的所有脚本**不依赖 dora-rs**，直接用 Python 运行。

### 2.3 ❌ 真机控制

以下文件需要真实硬件 + Linux 串口，Windows 下无法使用：

| 文件 | 原因 |
|------|------|
| `PythonExample/AmazingHand_Demo.py` | 使用 `/dev/ttyACM0` 串口 |
| `PythonExample/AmazingHand_Demo_Both.py` | 使用 `COM5`/串口 |
| `Demo/AHhand/backend.py` | 使用串口 + rustypot |
| `Demo/AHControl/src/main.rs` | Rust 串口控制 |

**对于教学不影响**：只做仿真不需要这些。

### 2.4 原始 AHSimulation 代码的路径写法

`mj_mink_right.py` 第 30 行：

```python
f"{ROOT_PATH}/AHSimulation/AH_Right/mjcf/scene.xml"  # 用 / 拼接字符串
```

Python 在 Windows 上能处理 `/`，但**不是最佳实践**。SimDemo 脚本已修复为 `Path` 对象写法。

---

## 三、Windows 安装步骤

### 3.1 安装 Python 环境

```powershell
# PowerShell (管理员)
# 方式1: 安装 Miniconda
winget install Anaconda.Miniconda3

# 方式2: 直接 pip（如果已有 Python 3.12）
python -m venv ah_env
ah_env\Scripts\activate
```

### 3.2 安装依赖

```bash
# 在 conda 或 venv 环境中
pip install mujoco mediapipe mink opencv-python scipy numpy loop-rate-limiters
```

所有包都有 Windows wheel，**不需要编译**，一分钟装完。

### 3.3 克隆项目

```bash
git clone https://github.com/pollen-robotics/AmazingHand.git
cd AmazingHand\SimDemo
```

### 3.4 运行

```bash
# 手指舞
python finger_dance.py

# 摄像头追踪
python sim_tracking.py

# （可选）如果需要双手模式，用下面的修复版
```

---

## 四、双手模式 Windows 修复

如果需要在 Windows 上同时运行两个 MuJoCo 窗口，将 `threading` 替换为 `multiprocessing`。

以 `finger_dance.py` 为例，修改 `BothHandsDancer.run()`：

```python
# === Windows 兼容版双手模式 ===
# 替换 finger_dance.py 中的 BothHandsDancer 类

import multiprocessing

def _run_single_hand(hand):
    """独立进程中运行单手仿真"""
    dancer = FingerDancer(hand)
    dancer.run()

class BothHandsDancer:
    def run(self):
        p_right = multiprocessing.Process(target=_run_single_hand, args=("right",))
        p_left = multiprocessing.Process(target=_run_single_hand, args=("left",))
        p_right.start()
        p_left.start()
        print("\n双手手指舞已启动 👐 (multiprocessing 模式)\n")
        p_right.join()
        p_left.join()
```

**注意**：`multiprocessing` 模式下两个窗口完全独立，无法共享变量（比分等）。对于 `rock_paper_scissors.py`，建议分别开两个终端运行单手模式。

---

## 五、快速决策表

| 你的需求 | 推荐方案 |
|----------|----------|
| 只看单手仿真 | ✅ Windows 原生，直接用 |
| 需要双手仿真 | 开两个终端各跑单手 / 用 WSL2 |
| 需要摄像头追踪 | ✅ Windows 原生，OpenCV 支持 |
| 需要真机控制 | ❌ 必须 Linux |
| 需要 dora 数据流 | ⚠️ 建议 Linux 或 WSL2 |
| 给师弟上课用 | ✅ Windows 原生 + 单手模式，完全够用 |

---

## 六、已知的坑

1. **摄像头 ID**：多摄像头时 `cv2.VideoCapture(0)` 可能需要改为 `1` 或 `2`
2. **Windows Defender**：首次运行 MuJoCo 可能弹窗，点"允许"
3. **MuJoCo 渲染黑屏**：更新显卡驱动，或设置 `MUJOCO_GL=osmesa`（但会变慢）
4. **中文路径**：不要把项目放在中文路径下（MuJoCo 可能不识别）
5. **Python 版本**：建议 Python 3.10 ~ 3.12，MediaPipe 对 3.13 支持不完善

---

> 💡 **总结**：SimDemo 所有教学脚本在 Windows 上可以正常使用。
> 让师弟们用 `--hand right` 单手模式，遇到双手需求再考虑 WSL2。

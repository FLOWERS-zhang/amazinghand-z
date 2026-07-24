#!/usr/bin/env python3
"""
AmazingHand 手指舞仿真 - 单文件版
==================================
不需要摄像头、不需要 dora、不需要真机。
MuJoCo 虚拟手自动执行预编程的手势舞。

用法:
    conda activate ah
    cd SimDemo
    python finger_dance.py                 # 默认右手
    python finger_dance.py --hand left     # 左手
    python finger_dance.py --hand both     # 双手

手势序列（循环播放）:
    🤚 张开 → ✊ 握拳 → ☝️ 食指指 → ✌️ 胜利 →
    👌 OK → 🤏 捏合 → 🤘 摇滚 → 🖐 伸展 → 循环

依赖:
    mujoco, mink, numpy, scipy
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import mujoco.viewer
import mink
from scipy.spatial.transform import Rotation, Slerp

# ============================================================
# ===== 参数 =================================================
# ============================================================

IK_FREQUENCY = 200.0      # IK 子步频率 (Hz)
POSTURE_COST = 1e-4        # 姿态保持权重
DAMPING = 0.1              # IK 阻尼
TRANSITION_TIME = 0.4      # 手势切换过渡时间 (秒)
HOLD_TIME = 0.8            # 每个手势保持时间 (秒)

# ============================================================
# ===== 项目路径 =============================================
# ============================================================

PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
MJCF_R = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Right/mjcf/scene.xml")
MJCF_L = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Left/mjcf/scene.xml")

# ============================================================
# ===== 手势定义 =============================================
# 每个手势 = 4 个指尖的欧拉角 [roll, pitch, yaw] (度)
# finger1=食指, finger2=中指, finger3=无名指, finger4=拇指
# roll=外展/内收, pitch=屈伸(0=弯/140=直), yaw=扭转
# 拇指用 'xyz' 内旋约定
# ============================================================

# 手指基准偏移 (来自 MuJoCo 模型设计)
# finger1(食指): roll_offset=0°,  pitch 0°=弯曲 10°=伸直
# finger2(中指): roll_offset=10°, pitch 0°=弯曲 140°=伸直
# finger3(无名): roll_offset=20°, pitch 0°=弯曲 140°=伸直
# finger4(拇指): 使用 'xyz' 内旋欧拉, pitch 范围 -53°到90°

def _q(roll, pitch, yaw, is_thumb=False):
    """欧拉角→四元数 (scalar_first=True)"""
    if is_thumb:
        return Rotation.from_euler('xyz', np.radians([roll, pitch, yaw])).as_quat(scalar_first=True)
    else:
        return Rotation.from_euler('XYZ', np.radians([roll, pitch, yaw])).as_quat(scalar_first=True)

# --- 手势库 ---
GESTURES = {
    "张开 🤚": [
        _q(0, 10, 0),           # 食指: 伸直
        _q(10, 140, 0),          # 中指: 伸直
        _q(20, 140, 0),          # 无名指: 伸直
        _q(0, 90, 20, True),    # 拇指: 伸直
    ],
    "握拳 ✊": [
        _q(0, 0, 0),            # 食指: 弯曲
        _q(10, 0, 0),           # 中指: 弯曲
        _q(20, 0, 0),           # 无名指: 弯曲
        _q(0, -50, 20, True),   # 拇指: 弯曲
    ],
    "食指指 ☝️": [
        _q(0, 10, 0),           # 食指: 伸直
        _q(10, 0, 0),           # 中指: 弯曲
        _q(20, 0, 0),           # 无名指: 弯曲
        _q(0, -50, 20, True),   # 拇指: 弯曲
    ],
    "胜利 ✌️": [
        _q(-15, 10, 0),         # 食指: 伸直+外展
        _q(-20, 140, 0),        # 中指: 伸直+外展
        _q(20, 0, 0),           # 无名指: 弯曲
        _q(0, -50, 20, True),   # 拇指: 弯曲
    ],
    "OK 👌": [
        _q(0, 0, 0),            # 食指: 弯曲(触碰拇指)
        _q(10, 140, 0),         # 中指: 伸直
        _q(20, 140, 0),         # 无名指: 伸直
        _q(0, 10, 20, True),    # 拇指: 伸直(触碰食指)
    ],
    "捏合 🤏": [
        _q(0, 5, 0),            # 食指: 微弯
        _q(10, 140, 0),         # 中指: 伸直
        _q(20, 140, 0),         # 无名指: 伸直
        _q(0, 30, 20, True),    # 拇指: 与食指捏合
    ],
    "摇滚 🤘": [
        _q(0, 10, 0),           # 食指: 伸直
        _q(10, 0, 0),           # 中指: 弯曲
        _q(20, 0, 0),           # 无名指: 弯曲
        _q(0, 90, 20, True),    # 拇指: 伸直
    ],
    "伸展 🖐": [
        _q(5, 10, 0),           # 食指: 伸直+外展
        _q(-5, 140, 0),         # 中指: 伸直+内收
        _q(25, 140, 0),         # 无名指: 伸直+外展
        _q(10, 90, 20, True),   # 拇指: 伸直+外展
    ],
    "OK反手 👌": [
        _q(0, 8, 0),            # 食指
        _q(10, 140, 0),         # 中指
        _q(20, 140, 0),         # 无名指
        _q(0, 10, 20, True),    # 拇指: OK手势
    ],
}

# 手势播放顺序
SEQUENCE = ["张开 🤚", "握拳 ✊", "伸展 🖐", "握拳 ✊",
            "食指指 ☝️", "胜利 ✌️", "摇滚 🤘", "OK 👌",
            "捏合 🤏", "张开 🤚", "OK反手 👌", "胜利 ✌️",
            "摇滚 🤘", "握拳 ✊", "张开 🤚"]


# ============================================================
# ===== 手指舞仿真器 =========================================
# ============================================================

class FingerDancer:
    """单手手指舞仿真器"""

    def __init__(self, hand="right"):
        self.hand = hand
        self.is_right = (hand == "right")

        # --- 加载 MuJoCo 模型 ---
        mjcf = MJCF_R if self.is_right else MJCF_L
        print(f"[{hand}] 加载模型: {mjcf}")
        self.model = mujoco.MjModel.from_xml_path(mjcf)
        self.configuration = mink.Configuration(self.model)
        self.data = self.configuration.data

        # --- Mink IK（quat 模式：用指尖姿态控制） ---
        self.posture_task = mink.PostureTask(self.model, cost=POSTURE_COST)
        eq_task = mink.EqualityConstraintTask(self.model, cost=1000.0)

        self.tip_tasks = []
        for i in range(1, 5):
            task = mink.FrameTask(
                frame_name=f"tip{i}",
                frame_type="site",
                position_cost=0.0,       # 不管位置，只看姿态
                orientation_cost=1.0,     # 姿态匹配
                lm_damping=DAMPING,
            )
            self.tip_tasks.append(task)

        self.tasks = [eq_task, self.posture_task] + self.tip_tasks
        self.solver = "quadprog"

        # --- 关节名称 ---
        self.joint_names = [
            (f"finger1_motor1", f"finger1_motor2"),
            (f"finger2_motor1", f"finger2_motor2"),
            (f"finger3_motor1", f"finger3_motor2"),
            (f"finger4_motor1", f"finger4_motor2"),
        ]

        # --- 手指舞状态 ---
        self.gesture_idx = 0
        self.phase_start = time.time()
        self.in_transition = True
        self.prev_quats = None
        self.target_quats = None
        self.current_quats = None

    # ----------------------------------------------------------
    # 四元数球面线性插值
    # ----------------------------------------------------------
    def slerp_quats(self, from_quats, to_quats, t):
        """对 4 个指尖分别做 slerp 插值，t ∈ [0, 1]"""
        result = []
        for i in range(4):
            r_from = Rotation.from_quat(from_quats[i][[1, 2, 3, 0]])  # scalar-last
            r_to = Rotation.from_quat(to_quats[i][[1, 2, 3, 0]])
            slerp = Slerp([0, 1], Rotation.concatenate([r_from, r_to]))
            interp = slerp([t])[0]
            result.append(interp.as_quat(scalar_first=True))
        return result

    # ----------------------------------------------------------
    # 获取当前目标四元数
    # ----------------------------------------------------------
    def update_gesture(self):
        """根据时间推进手势序列，返回当前目标四元数"""
        now = time.time()
        elapsed = now - self.phase_start

        # 是否需要切到下一个手势？
        if self.in_transition and elapsed >= TRANSITION_TIME:
            # 过渡结束，进入保持阶段
            self.in_transition = False
            self.phase_start = now
            elapsed = 0.0
        elif not self.in_transition and elapsed >= HOLD_TIME:
            # 保持结束，进入下一个手势的过渡阶段
            self.gesture_idx = (self.gesture_idx + 1) % len(SEQUENCE)
            self.in_transition = True
            self.phase_start = now
            elapsed = 0.0
            # 下一个手势
            next_name = SEQUENCE[self.gesture_idx]
            self.prev_quats = self.current_quats
            self.target_quats = GESTURES[next_name]

        # 计算插值
        if self.in_transition:
            t = min(elapsed / TRANSITION_TIME, 1.0)
            # ease-in-out 平滑
            t = t * t * (3.0 - 2.0 * t)
            if self.prev_quats is not None:
                self.current_quats = self.slerp_quats(self.prev_quats, self.target_quats, t)
            else:
                self.current_quats = self.target_quats
        else:
            self.current_quats = self.target_quats

        return self.current_quats

    # ----------------------------------------------------------
    # 逆运动学求解
    # ----------------------------------------------------------
    def solve_ik(self, quats, dt):
        """将指尖姿态四元数写入 mocap，求解 IK"""
        for i in range(4):
            self.data.mocap_quat[i] = quats[i]
            target = mink.SE3.from_mocap_name(
                self.model, self.data, f"finger{i+1}_target"
            )
            self.tip_tasks[i].set_target(target)

        vel = mink.solve_ik(
            self.configuration, self.tasks, dt, self.solver, 1e-5
        )
        self.configuration.integrate_inplace(vel, dt)

    # ----------------------------------------------------------
    # 读取关节角度
    # ----------------------------------------------------------
    def get_joint_angles(self):
        angles = np.zeros(8)
        for f in range(4):
            m1_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_names[f][0]
            )
            m2_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_names[f][1]
            )
            angles[f * 2] = self.data.joint(m1_id).qpos[0]
            angles[f * 2 + 1] = self.data.joint(m2_id).qpos[0]
        return angles

    # ----------------------------------------------------------
    # 主循环
    # ----------------------------------------------------------
    def run(self):
        """启动手指舞仿真"""
        ik_dt = 1.0 / IK_FREQUENCY
        max_substeps = int(0.1 / ik_dt)

        # 初始化第一个手势
        first_name = SEQUENCE[0]
        self.target_quats = GESTURES[first_name]
        self.current_quats = self.target_quats

        print(f"[{self.hand}] 手势序列: {' → '.join(SEQUENCE)}")
        print(f"[{self.hand}] 启动 MuJoCo 仿真窗口...")

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            # 初始化
            self.configuration.update_from_keyframe("zero")
            self.posture_task.set_target_from_configuration(self.configuration)

            for i in range(4):
                mink.move_mocap_to_frame(
                    self.model, self.data,
                    f"finger{i+1}_target", f"tip{i+1}", "site",
                )

            last_ik_time = time.time()
            name = first_name

            print("\033[2K", end="")

            while viewer.is_running():
                # --- 更新手势目标 ---
                quats = self.update_gesture()

                # --- 显示当前手势名 ---
                current_name = SEQUENCE[self.gesture_idx]
                phase = "过渡中" if self.in_transition else "保持"
                if current_name != name or self.in_transition:
                    status_line = f"[{self.hand}] 🎵 {current_name} ({phase})"
                    print(f"\r\033[K{status_line}", end="", flush=True)
                    name = current_name

                # --- IK 子步 ---
                now = time.time()
                elapsed = now - last_ik_time
                last_ik_time = now
                num_steps = max(1, min(int(elapsed / ik_dt), max_substeps))

                for _ in range(num_steps):
                    self.solve_ik(quats, ik_dt)

                # --- 渲染 ---
                viewer.sync()

        print(f"\n[{self.hand}] 手指舞结束 👋")


# ============================================================
# ===== 双手版 ===============================================
# ============================================================

class BothHandsDancer:
    """双手同时跳舞"""

    def __init__(self):
        self.right = FingerDancer("right")
        self.left = FingerDancer("left")

    def run(self):
        import threading

        t_r = threading.Thread(target=self.right.run, name="right_dance")
        t_l = threading.Thread(target=self.left.run, name="left_dance")
        t_r.start()
        t_l.start()
        print("\n双手手指舞已启动 👐\n")
        t_r.join()
        t_l.join()


# ============================================================
# ===== 入口 =================================================
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="AmazingHand 手指舞仿真 - 无需摄像头/真机"
    )
    parser.add_argument(
        "--hand", type=str, default="right",
        choices=["left", "right", "both"],
        help="手: left/right/both"
    )
    parser.add_argument(
        "--list-gestures", action="store_true",
        help="列出所有手势"
    )
    args = parser.parse_args()

    if args.list_gestures:
        print("===== 可用手势 =====")
        for i, name in enumerate(GESTURES):
            print(f"  {i+1}. {name}")
        print(f"\n播放顺序: {' → '.join(SEQUENCE)}")
        return

    print("=" * 50)
    print("  AmazingHand 手指舞仿真 🎵")
    print(f"  手: {args.hand}")
    print("  关闭 MuJoCo 窗口退出")
    print("=" * 50)

    if args.hand == "both":
        dancer = BothHandsDancer()
    else:
        dancer = FingerDancer(args.hand)

    try:
        dancer.run()
    except KeyboardInterrupt:
        print("\n\n手指舞结束 👋")


if __name__ == "__main__":
    main()

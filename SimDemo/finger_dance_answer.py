#!/usr/bin/env python3
"""
AmazingHand 手指舞仿真 - 任务二答案版
======================================
在原始 finger_dance.py 基础上新增了 3 个手势。

新增手势:
  点赞 👍   — 拇指竖起，其余握拳（任务要求）
  数字三 ③  — 食指+中指+无名指伸直，拇指弯（任务要求）
  蜘蛛侠 🕷 — 食指+小指…哦这个手只有4根手指，那就食指+无名指伸直（自由创作）

手势构建方法:
  每根手指用 Euler 角 [roll, pitch, yaw] 表示，然后转四元数。

  finger1 (食指): roll∈[-20,20], pitch∈[0,20], yaw=0
  finger2 (中指): roll∈[-10,30], pitch∈[0,140], yaw=0
  finger3 (无名): roll∈[0,40], pitch∈[0,140], yaw=0
  finger4 (拇指): 用 _q(r,p,y,True), pitch∈[-53,90]

用法:
    python finger_dance_answer.py
    python finger_dance_answer.py --hand both
"""

import argparse
import os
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

IK_FREQUENCY = 200.0
POSTURE_COST = 1e-4
DAMPING = 0.1
TRANSITION_TIME = 0.4
HOLD_TIME = 0.8

# ============================================================
# ===== 项目路径 =============================================
# ============================================================

PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
MJCF_R = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Right/mjcf/scene.xml")
MJCF_L = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Left/mjcf/scene.xml")


# ============================================================
# ===== 工具函数 =============================================
# ============================================================

def _q(roll, pitch, yaw, is_thumb=False):
    """
    欧拉角 → 四元数 (scalar_first=True, 适配 MuJoCo mocap)

    参数:
        roll  : 外展/内收 (deg), 正=外展
        pitch : 屈伸 (deg), 大=伸直, 小=弯曲
        yaw   : 扭转 (deg), 通常为 0
        is_thumb: 拇指用 'xyz' 内旋约定
    """
    if is_thumb:
        return Rotation.from_euler(
            'xyz', np.radians([roll, pitch, yaw])
        ).as_quat(scalar_first=True)
    else:
        return Rotation.from_euler(
            'XYZ', np.radians([roll, pitch, yaw])
        ).as_quat(scalar_first=True)


# ============================================================
# ===== 手势库 ===============================================
# ============================================================
# 每个手势 = 4 个指尖四元数 [食指, 中指, 无名指, 拇指]
#
# 手指角度范围参考:
#   食指 finger1: roll∈[-20,20]°,  pitch∈[0,20]°,   yaw=0
#   中指 finger2: roll∈[-10,30]°,  pitch∈[0,140]°,  yaw=0
#   无名 finger3: roll∈[0,40]°,    pitch∈[0,140]°,  yaw=0
#   拇指 finger4: roll∈[-30,30]°,  pitch∈[-53,90]°, yaw∈[-30,30]°
#                (使用 is_thumb=True, 'xyz' 内旋约定)
# ============================================================

GESTURES = {
    # ---- 基础手势 ----
    "张开 🤚": [
        _q(0, 10, 0),           # 食指: 伸直 (pitch=10)
        _q(10, 140, 0),          # 中指: 伸直 (pitch=140, roll=10 是结构偏移)
        _q(20, 140, 0),          # 无名指: 伸直 (roll=20 是结构偏移)
        _q(0, 90, 20, True),    # 拇指: 伸直+外展
    ],
    "握拳 ✊": [
        _q(0, 0, 0),            # 食指: 完全弯曲 (pitch=0)
        _q(10, 0, 0),           # 中指: 完全弯曲
        _q(20, 0, 0),           # 无名指: 完全弯曲
        _q(0, -50, 20, True),   # 拇指: 弯进掌心
    ],

    # ---- 任务二新增手势 ----

    # 点赞 👍: 拇指竖起，其余手指握拳
    "点赞 👍": [
        _q(0, 0, 0),            # 食指: 握拳
        _q(10, 0, 0),           # 中指: 握拳
        _q(20, 0, 0),           # 无名指: 握拳
        _q(0, 90, 20, True),    # 拇指: 竖起！pitch=90=完全伸展
    ],

    # 数字三 ③: 食指+中指+无名指伸直，拇指弯
    "数字三 ③": [
        _q(0, 10, 0),           # 食指: 伸直
        _q(10, 140, 0),         # 中指: 伸直
        _q(20, 140, 0),         # 无名指: 伸直
        _q(0, -50, 20, True),   # 拇指: 弯曲
    ],

    # 蜘蛛侠 🕷: 食指+无名指伸直，中指+拇指弯
    # (蜘蛛侠经典手势是食指+小指，这里用食指+无名指替代)
    "蜘蛛侠 🕷": [
        _q(0, 12, 0),           # 食指: 伸直
        _q(10, 0, 0),           # 中指: 弯曲！这是关键
        _q(20, 140, 0),         # 无名指: 伸直
        _q(0, -50, 20, True),   # 拇指: 弯曲
    ],

    # ---- 原有的其他手势 ----
    "食指指 ☝️": [
        _q(0, 10, 0),
        _q(10, 0, 0),
        _q(20, 0, 0),
        _q(0, -50, 20, True),
    ],
    "胜利 ✌️": [
        _q(-15, 10, 0),
        _q(-20, 140, 0),
        _q(20, 0, 0),
        _q(0, -50, 20, True),
    ],
    "OK 👌": [
        _q(0, 0, 0),
        _q(10, 140, 0),
        _q(20, 140, 0),
        _q(0, 10, 20, True),
    ],
    "捏合 🤏": [
        _q(0, 5, 0),
        _q(10, 140, 0),
        _q(20, 140, 0),
        _q(0, 30, 20, True),
    ],
    "摇滚 🤘": [
        _q(0, 10, 0),
        _q(10, 0, 0),
        _q(20, 0, 0),
        _q(0, 90, 20, True),
    ],
    "伸展 🖐": [
        _q(5, 10, 0),
        _q(-5, 140, 0),
        _q(25, 140, 0),
        _q(10, 90, 20, True),
    ],
}

# 播放顺序（穿插新增手势）
SEQUENCE = [
    "张开 🤚", "点赞 👍", "数字三 ③", "蜘蛛侠 🕷",
    "握拳 ✊", "点赞 👍", "张开 🤚",
    "食指指 ☝️", "胜利 ✌️", "蜘蛛侠 🕷", "摇滚 🤘",
    "OK 👌", "捏合 🤏", "数字三 ③", "伸展 🖐",
    "点赞 👍", "握拳 ✊", "张开 🤚",
]


# ============================================================
# ===== 手指舞仿真器 =========================================
# ============================================================

class FingerDancer:
    """单手手指舞仿真器"""

    def __init__(self, hand="right"):
        self.hand = hand
        self.is_right = (hand == "right")

        mjcf = MJCF_R if self.is_right else MJCF_L
        print(f"[{hand}] 加载模型: {mjcf}")
        self.model = mujoco.MjModel.from_xml_path(mjcf)
        self.configuration = mink.Configuration(self.model)
        self.data = self.configuration.data

        # Mink IK（quat 模式）
        self.posture_task = mink.PostureTask(self.model, cost=POSTURE_COST)
        eq_task = mink.EqualityConstraintTask(self.model, cost=1000.0)

        self.tip_tasks = []
        for i in range(1, 5):
            task = mink.FrameTask(
                frame_name=f"tip{i}",
                frame_type="site",
                position_cost=0.0,
                orientation_cost=1.0,
                lm_damping=DAMPING,
            )
            self.tip_tasks.append(task)

        self.tasks = [eq_task, self.posture_task] + self.tip_tasks
        self.solver = "quadprog"

        # 关节名称
        self.joint_names = [
            ("finger1_motor1", "finger1_motor2"),
            ("finger2_motor1", "finger2_motor2"),
            ("finger3_motor1", "finger3_motor2"),
            ("finger4_motor1", "finger4_motor2"),
        ]

        # 手势状态
        self.gesture_idx = 0
        self.phase_start = time.time()
        self.in_transition = True
        self.prev_quats = None
        self.target_quats = None
        self.current_quats = None

    def slerp_quats(self, from_quats, to_quats, t):
        """4个指尖分别 slerp 插值"""
        result = []
        for i in range(4):
            r_from = Rotation.from_quat(from_quats[i][[1, 2, 3, 0]])
            r_to = Rotation.from_quat(to_quats[i][[1, 2, 3, 0]])
            slerp = Slerp([0, 1], Rotation.concatenate([r_from, r_to]))
            interp = slerp([t])[0]
            result.append(interp.as_quat(scalar_first=True))
        return result

    def update_gesture(self):
        """根据时间推进手势序列"""
        now = time.time()
        elapsed = now - self.phase_start

        if self.in_transition and elapsed >= TRANSITION_TIME:
            self.in_transition = False
            self.phase_start = now
        elif not self.in_transition and elapsed >= HOLD_TIME:
            self.gesture_idx = (self.gesture_idx + 1) % len(SEQUENCE)
            self.in_transition = True
            self.phase_start = now
            next_name = SEQUENCE[self.gesture_idx]
            self.prev_quats = self.current_quats
            self.target_quats = GESTURES[next_name]

        if self.in_transition:
            t = min(elapsed / TRANSITION_TIME, 1.0)
            t = t * t * (3.0 - 2.0 * t)  # ease-in-out
            if self.prev_quats is not None:
                self.current_quats = self.slerp_quats(
                    self.prev_quats, self.target_quats, t
                )
            else:
                self.current_quats = self.target_quats
        else:
            self.current_quats = self.target_quats

        return self.current_quats

    def solve_ik(self, quats, dt):
        """IK 求解"""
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

    def run(self):
        """主循环"""
        ik_dt = 1.0 / IK_FREQUENCY
        max_substeps = int(0.1 / ik_dt)

        first_name = SEQUENCE[0]
        self.target_quats = GESTURES[first_name]
        self.current_quats = self.target_quats

        print(f"[{self.hand}] 手势序列: {' → '.join(SEQUENCE)}")

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            self.configuration.update_from_keyframe("zero")
            self.posture_task.set_target_from_configuration(self.configuration)

            for i in range(4):
                mink.move_mocap_to_frame(
                    self.model, self.data,
                    f"finger{i+1}_target", f"tip{i+1}", "site",
                )

            last_ik_time = time.time()

            while viewer.is_running():
                quats = self.update_gesture()

                current_name = SEQUENCE[self.gesture_idx]
                phase = "→" if self.in_transition else "●"
                print(
                    f"\r\033[K[{self.hand}] {phase} {current_name}",
                    end="", flush=True
                )

                now = time.time()
                elapsed = now - last_ik_time
                last_ik_time = now
                num_steps = max(1, min(int(elapsed / ik_dt), max_substeps))

                for _ in range(num_steps):
                    self.solve_ik(quats, ik_dt)

                viewer.sync()

        print(f"\n[{self.hand}] 手指舞结束 👋")


class BothHandsDancer:
    def __init__(self):
        self.right = FingerDancer("right")
        self.left = FingerDancer("left")

    def run(self):
        import threading
        t_r = threading.Thread(target=self.right.run)
        t_l = threading.Thread(target=self.left.run)
        t_r.start()
        t_l.start()
        print("\n双手手指舞已启动 👐\n")
        t_r.join()
        t_l.join()


def main():
    parser = argparse.ArgumentParser(
        description="AmazingHand 手指舞 - 任务二答案版"
    )
    parser.add_argument("--hand", default="right",
                        choices=["left", "right", "both"])
    parser.add_argument("--list-gestures", action="store_true")
    args = parser.parse_args()

    if args.list_gestures:
        print("===== 手势库 =====")
        for i, name in enumerate(GESTURES):
            print(f"  {i+1}. {name}")
        print(f"\n播放顺序: {' → '.join(SEQUENCE)}")
        return

    print("=" * 50)
    print("  AmazingHand 手指舞 🎵 (含任务二新增手势)")
    print(f"  手: {args.hand}")
    print("=" * 50)

    dancer = BothHandsDancer() if args.hand == "both" else FingerDancer(args.hand)
    try:
        dancer.run()
    except KeyboardInterrupt:
        print("\n\n手指舞结束 👋")


if __name__ == "__main__":
    main()

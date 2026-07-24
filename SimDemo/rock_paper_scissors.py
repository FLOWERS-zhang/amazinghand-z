#!/usr/bin/env python3
"""
石头剪刀布 — 虚拟手对战 — 任务七答案
======================================
两个 MuJoCo 虚拟手（左手 vs 右手）自动对战。

游戏流程:
  1. 倒计时阶段: "石头~剪刀~布!" 双手同步开合
  2. 出手阶段: 双手同时随机出拳
  3. 判定阶段: 判断胜负,更新比分
  4. 循环直到关闭窗口

手势对应:
  石头 ✊ = 握拳
  剪刀 ✌️ = 胜利手势 (食指+中指伸直)
  布   🤚 = 五指张开

用法:
    python rock_paper_scissors.py

输出:
    MuJoCo 双窗口 + 终端实时比分
"""

import os
import time
import random
import threading

import numpy as np

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import mujoco.viewer
import mink
from scipy.spatial.transform import Rotation, Slerp
from pathlib import Path

# ============================================================
# ===== 参数 =================================================
# ============================================================

IK_FREQUENCY = 200.0
POSTURE_COST = 1e-4
DAMPING = 0.1
ROUND_PAUSE = 1.5       # 每轮结束后停顿时间 (秒)
HOLD_TIME = 1.8          # 出手后保持时间 (秒)

# ============================================================
# ===== 路径 =================================================
# ============================================================

PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
MJCF_R = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Right/mjcf/scene.xml")
MJCF_L = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Left/mjcf/scene.xml")

# ============================================================
# ===== 手势四元数 ===========================================
# ============================================================

def _q(roll, pitch, yaw, is_thumb=False):
    if is_thumb:
        return Rotation.from_euler(
            'xyz', np.radians([roll, pitch, yaw])
        ).as_quat(scalar_first=True)
    else:
        return Rotation.from_euler(
            'XYZ', np.radians([roll, pitch, yaw])
        ).as_quat(scalar_first=True)

# 三种游戏手势
ROCK = [      # ✊ 握拳
    _q(0, 0, 0), _q(10, 0, 0), _q(20, 0, 0),
    _q(0, -50, 20, True),
]
SCISSORS = [  # ✌️ 剪刀 (胜利手势)
    _q(-15, 10, 0), _q(-20, 140, 0), _q(20, 0, 0),
    _q(0, -50, 20, True),
]
PAPER = [     # 🤚 布 (张开)
    _q(0, 10, 0), _q(10, 140, 0), _q(20, 140, 0),
    _q(0, 90, 20, True),
]

OPEN = PAPER   # 倒计时用"张开"
CLOSE = ROCK   # 倒计时用"握拳"

GESTURE_MAP = {
    "rock":     ("石头 ✊", ROCK),
    "scissors": ("剪刀 ✌️", SCISSORS),
    "paper":    ("布 🤚",   PAPER),
}

# ============================================================
# ===== 判定逻辑 =============================================
# ============================================================

RULES = {
    ("rock", "scissors"): "right_wins",
    ("rock", "paper"):    "left_wins",
    ("scissors", "paper"): "right_wins",
    ("scissors", "rock"):  "left_wins",
    ("paper", "rock"):     "right_wins",
    ("paper", "scissors"): "left_wins",
}


def judge(left_gesture, right_gesture):
    """判定胜负, 返回 'left_wins' / 'right_wins' / 'draw'"""
    if left_gesture == right_gesture:
        return "draw"
    return RULES.get((left_gesture, right_gesture), "draw")


# ============================================================
# ===== 单手游戏控制器 =======================================
# ============================================================

class GameHand:
    """一个参与石头剪刀布的手"""

    def __init__(self, hand, name):
        self.hand = hand
        self.name = name
        self.is_right = (hand == "right")

        mjcf = MJCF_R if self.is_right else MJCF_L
        self.model = mujoco.MjModel.from_xml_path(mjcf)
        self.configuration = mink.Configuration(self.model)
        self.data = self.configuration.data

        self.posture_task = mink.PostureTask(self.model, cost=POSTURE_COST)
        eq_task = mink.EqualityConstraintTask(self.model, cost=1000.0)
        self.tip_tasks = []
        for i in range(1, 5):
            task = mink.FrameTask(
                frame_name=f"tip{i}", frame_type="site",
                position_cost=0.0, orientation_cost=1.0,
                lm_damping=DAMPING,
            )
            self.tip_tasks.append(task)
        self.tasks = [eq_task, self.posture_task] + self.tip_tasks
        self.solver = "quadprog"

        # 当前目标四元数
        self.target_quats = OPEN
        self.prev_quats = OPEN
        self.current_quats = OPEN

        # 游戏状态
        self.gesture_key = "paper"
        self.gesture_name = "布 🤚"

    def set_gesture(self, gesture_key):
        """设置出拳手势"""
        self.gesture_key = gesture_key
        self.gesture_name, self.target_quats = GESTURE_MAP[gesture_key]
        self.prev_quats = self.current_quats.copy() if self.current_quats else self.target_quats

    def set_open(self):
        self.gesture_key = "paper"
        _, self.target_quats = GESTURE_MAP["paper"]
        self.prev_quats = self.current_quats.copy() if self.current_quats else self.target_quats

    def set_close(self):
        self.gesture_key = "rock"
        _, self.target_quats = GESTURE_MAP["rock"]
        self.prev_quats = self.current_quats.copy() if self.current_quats else self.target_quats

    def slerp_to_target(self, t):
        """插值到目标, t∈[0,1] (ease-in-out)"""
        t = t * t * (3.0 - 2.0 * t)
        result = []
        for i in range(4):
            r_from = Rotation.from_quat(
                self.prev_quats[i][[1, 2, 3, 0]]
            )
            r_to = Rotation.from_quat(
                self.target_quats[i][[1, 2, 3, 0]]
            )
            slerp = Slerp([0, 1], Rotation.concatenate([r_from, r_to]))
            interp = slerp([t])[0]
            result.append(interp.as_quat(scalar_first=True))
        self.current_quats = result
        return result

    def set_direct(self, quats):
        """直接设置当前姿态（无过渡）"""
        self.current_quats = quats
        self.prev_quats = quats
        self.target_quats = quats

    def solve_ik(self, quats, dt):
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


# ============================================================
# ===== 游戏主循环 ===========================================
# ============================================================

class RockPaperScissorsGame:
    """双手石头剪刀布对战"""

    def __init__(self):
        self.left = GameHand("left", "左手")
        self.right = GameHand("right", "右手")
        self.left_wins = 0
        self.right_wins = 0
        self.draws = 0
        self.round = 0
        self.running = True

    def print_score(self):
        total = self.left_wins + self.right_wins + self.draws
        print(
            f"\n🏆 比分 (共{total}局): "
            f"左手 {self.left_wins} 胜 | "
            f"右手 {self.right_wins} 胜 | "
            f"平局 {self.draws} | "
            f"{'='*20}"
        )

    def run_hand(self, hand):
        """在独立线程中运行单手 MuJoCo 仿真"""

        ik_dt = 1.0 / IK_FREQUENCY
        max_substeps = int(0.1 / ik_dt)

        with mujoco.viewer.launch_passive(hand.model, hand.data) as viewer:
            hand.configuration.update_from_keyframe("zero")
            hand.posture_task.set_target_from_configuration(hand.configuration)

            for i in range(4):
                mink.move_mocap_to_frame(
                    hand.model, hand.data,
                    f"finger{i+1}_target", f"tip{i+1}", "site",
                )

            # 初始姿态：张开
            hand.set_direct(OPEN)

            last_ik_time = time.time()

            while self.running and viewer.is_running():
                now = time.time()
                elapsed = now - last_ik_time
                last_ik_time = now
                num_steps = max(1, min(int(elapsed / ik_dt), max_substeps))

                for _ in range(num_steps):
                    hand.solve_ik(hand.current_quats, ik_dt)

                viewer.sync()

    def run_game_loop(self):
        """游戏逻辑循环（主线程）"""

        # 游戏状态机
        STATE_COUNTDOWN_1 = 0  # 第一次开合
        STATE_COUNTDOWN_2 = 1  # 第二次开合
        STATE_COUNTDOWN_3 = 2  # 第三次开合
        STATE_THROW = 3        # 出手
        STATE_JUDGE = 4        # 判定+展示

        print("=" * 60)
        print("  🎮 石头剪刀布 — 虚拟手对战")
        print("  左手 (左窗口)  vs  右手 (右窗口)")
        print("  关闭 MuJoCo 窗口退出")
        print("=" * 60)
        self.print_score()

        # 启动两个手的仿真线程
        t_left = threading.Thread(
            target=self.run_hand, args=(self.left,), daemon=True
        )
        t_right = threading.Thread(
            target=self.run_hand, args=(self.right,), daemon=True
        )
        t_left.start()
        t_right.start()

        time.sleep(1.0)  # 等窗口初始化

        while self.running and t_left.is_alive() and t_right.is_alive():
            self.round += 1

            # --- 随机出拳 ---
            choices = ["rock", "scissors", "paper"]
            left_choice = random.choice(choices)
            right_choice = random.choice(choices)
            left_name, _ = GESTURE_MAP[left_choice]
            right_name, _ = GESTURE_MAP[right_choice]

            # --- 倒计时动画 (石头~剪刀~布!) ---
            countdown_steps = [
                ("石头~", "石头~"),    # show text only
                ("剪刀~", "剪刀~"),    # show text only
                ("布!", "布!"),         # show text, then throw
            ]

            for step_text_l, step_text_r in countdown_steps:
                if not self.running:
                    break

                # 开 → 合 → 开 (模拟喊口号的动作)
                self.left.set_open()
                self.right.set_open()
                self._animate_transition(self.left, self.right, 0.35)
                self._animate_transition(self.left, self.right, 0.15)

                self.left.set_close()
                self.right.set_close()
                self._animate_transition(self.left, self.right, 0.35)
                self._animate_transition(self.left, self.right, 0.15)

                print(f"\r\033[K  🎵 {step_text_l}", end="", flush=True)

            if not self.running:
                break

            # --- 出手！---
            print(f"\r\033[K  ⚡ 出手!")
            self.left.set_gesture(left_choice)
            self.right.set_gesture(right_choice)
            self._animate_transition(self.left, self.right, 0.3)
            self._hold(self.left, self.right, HOLD_TIME)

            # --- 判定 ---
            result = judge(left_choice, right_choice)
            if result == "left_wins":
                self.left_wins += 1
                verdict = "🏆 左手 胜!"
            elif result == "right_wins":
                self.right_wins += 1
                verdict = "🏆 右手 胜!"
            else:
                self.draws += 1
                verdict = "🤝 平局!"

            print(
                f"\r\033[K  第{self.round}局: "
                f"左手出 {left_name}  vs  右手出 {right_name}  →  {verdict}"
            )
            self.print_score()

            # --- 回到张开，准备下一轮 ---
            self.left.set_open()
            self.right.set_open()
            self._animate_transition(self.left, self.right, 0.3)
            time.sleep(ROUND_PAUSE)

        self.running = False
        print("\n游戏结束! 👋")
        self.print_score()

    def _animate_transition(self, left_hand, right_hand, duration):
        """在 duration 秒内平滑过渡到目标手势"""
        steps = max(1, int(duration / 0.01))
        for s in range(steps):
            t = (s + 1) / steps
            left_hand.slerp_to_target(t)
            right_hand.slerp_to_target(t)
            time.sleep(duration / steps)

    def _hold(self, left_hand, right_hand, duration):
        """保持当前姿态 duration 秒"""
        time.sleep(duration)


# ============================================================
# ===== 入口 =================================================
# ============================================================

def main():
    game = RockPaperScissorsGame()
    try:
        game.run_game_loop()
    except KeyboardInterrupt:
        game.running = False
        print("\n\n游戏中断, 最终比分:")
        game.print_score()


if __name__ == "__main__":
    main()

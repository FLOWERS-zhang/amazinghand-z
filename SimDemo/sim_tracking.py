#!/usr/bin/env python3
"""
AmazingHand 手部追踪仿真 - 单文件版
======================================
不需要 dora-rs，直接用 conda 环境运行。
MediaPipe 摄像头追踪 + MuJoCo/Mink 逆运动学仿真。

用法:
    conda activate ah
    cd SimDemo
    python sim_tracking.py                # 默认右手
    python sim_tracking.py --hand left    # 左手
    python sim_tracking.py --hand both    # 双手

映射参数:
    修改本文件顶部 ===== 映射参数 ===== 区域的数值来调整跟踪效果。
    - SCALE: 整体缩放
    - Z_OFFSET: z 方向基准偏移（越大手指越伸展）
    - Z_SCALE: z 方向额外缩放（越大伸展范围越大）

依赖:
    mujoco, mink, mediapipe, opencv-python, numpy, loop-rate-limiters, scipy
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 抑制 MuJoCo 渲染中的某些 OpenGL 警告
os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco
import mujoco.viewer
import mediapipe as mp
import mink

# RateLimiter no longer needed - we use elapsed-time based IK stepping

# ============================================================
# ===== 映射参数（修改这里来调整跟踪效果）=======================
# ============================================================

# 整体坐标缩放（MediaPipe 世界坐标 → MuJoCo 模型坐标）
SCALE = 2.0

# z 方向基准偏移 - 控制指尖离手掌的"前伸"距离
# 值越大虚拟手指越伸展，值越小越弯曲
# [食指tip1, 中指tip2, 无名指tip3, 拇指tip4]
Z_OFFSET = [0.080, 0.073, 0.065, 0.016]

# z 方向额外缩放 - 放大手指弯曲→伸直的动力范围
Z_SCALE = 2.5

# xy 偏移 - 指尖在手掌平面内的位置微调
XY_R = [  # 右手
    [-0.025,  0.022],   # 食指
    [-0.025, -0.009],   # 中指
    [-0.025, -0.040],   # 无名指
    [ 0.024,  0.019],   # 拇指
]
XY_L = [  # 左手（镜像）
    [ 0.025, -0.022],   # 食指
    [ 0.025,  0.009],   # 中指
    [ 0.025,  0.040],   # 无名指
    [ 0.024, -0.019],   # 拇指
]

# IK 求解器参数
IK_FREQUENCY = 200.0     # IK 子步频率 (Hz)，越高越平滑但越耗CPU
POSTURE_COST = 1e-4      # 姿态保持权重（越小跟踪越快）
DAMPING = 0.1            # LM 阻尼（越小响应越快，越大越平滑）

# 摄像头设置
CAMERA_ID = 0            # 摄像头设备 ID
FLIP_IMAGE = True        # 是否水平翻转图像（镜像）

# ============================================================
# ===== 项目路径 =============================================
# ============================================================

PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
MJCF_R = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Right/mjcf/scene.xml")
MJCF_L = str(PROJECT_ROOT / "Demo/AHSimulation/AHSimulation/AH_Left/mjcf/scene.xml")

# MediaPipe 简写
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# ============================================================
# ===== 单手仿真器 ============================================
# ============================================================

class HandSimulator:
    """单个手的仿真器：MediaPipe追踪 → MuJoCo/Mink IK → 虚拟手渲染"""

    def __init__(self, hand="right"):
        self.hand = hand
        self.is_right = (hand == "right")

        # --- 加载 MuJoCo 模型 ---
        mjcf = MJCF_R if self.is_right else MJCF_L
        print(f"[{hand}] 加载模型: {mjcf}")
        self.model = mujoco.MjModel.from_xml_path(mjcf)
        self.configuration = mink.Configuration(self.model)
        self.data = self.configuration.data

        # --- 设置 Mink IK 任务 ---
        self.posture_task = mink.PostureTask(self.model, cost=POSTURE_COST)
        eq_task = mink.EqualityConstraintTask(self.model, cost=1000.0)

        self.tip_tasks = []
        for i in range(1, 5):
            task = mink.FrameTask(
                frame_name=f"tip{i}",
                frame_type="site",
                position_cost=1.0,
                orientation_cost=0.0,
                lm_damping=DAMPING,
            )
            self.tip_tasks.append(task)

        self.tasks = [eq_task, self.posture_task] + self.tip_tasks
        self.solver = "quadprog"

        # --- 选择映射参数 ---
        self.xy_offsets = XY_R if self.is_right else XY_L

        # --- MediaPipe ---
        self.hands = mp_hands.Hands(
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # --- 手指关节名称 ---
        self.joint_names = [
            (f"finger1_motor1", f"finger1_motor2"),
            (f"finger2_motor1", f"finger2_motor2"),
            (f"finger3_motor1", f"finger3_motor2"),
            (f"finger4_motor1", f"finger4_motor2"),
        ]

        # --- 统计 ---
        self.frame_count = 0
        self.fps_timer = time.time()

    # ----------------------------------------------------------
    # MediaPipe 手部追踪
    # ----------------------------------------------------------
    def track_hand(self, image):
        """
        从摄像头图像中检测手部，返回指尖在手掌局部坐标系中的位置。

        坐标系：原点=手腕, Z轴=手腕→中指MCP方向, X轴=手掌法向量
        返回: np.ndarray shape (4,3) 或 None
        """
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.hands.process(image_rgb)
        image_rgb.flags.writeable = True

        if not results.multi_hand_landmarks:
            return None, image

        target_label = "Right" if self.is_right else "Left"

        for idx, handedness in enumerate(results.multi_handedness):
            if handedness.classification[0].score < 0.8:
                continue
            if handedness.classification[0].label != target_label:
                continue

            # 世界坐标指尖向量 (tip - mcp)
            wlm = results.multi_hand_world_landmarks[idx].landmark
            tips_world = np.array([
                [wlm[mp_hands.HandLandmark.INDEX_FINGER_TIP].x -
                 wlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].x,
                 wlm[mp_hands.HandLandmark.INDEX_FINGER_TIP].y -
                 wlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].y,
                 wlm[mp_hands.HandLandmark.INDEX_FINGER_TIP].z -
                 wlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].z],
                [wlm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].x -
                 wlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].x,
                 wlm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y -
                 wlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y,
                 wlm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].z -
                 wlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].z],
                [wlm[mp_hands.HandLandmark.RING_FINGER_TIP].x -
                 wlm[mp_hands.HandLandmark.RING_FINGER_MCP].x,
                 wlm[mp_hands.HandLandmark.RING_FINGER_TIP].y -
                 wlm[mp_hands.HandLandmark.RING_FINGER_MCP].y,
                 wlm[mp_hands.HandLandmark.RING_FINGER_TIP].z -
                 wlm[mp_hands.HandLandmark.RING_FINGER_MCP].z],
                [wlm[mp_hands.HandLandmark.THUMB_TIP].x -
                 wlm[mp_hands.HandLandmark.THUMB_MCP].x,
                 wlm[mp_hands.HandLandmark.THUMB_TIP].y -
                 wlm[mp_hands.HandLandmark.THUMB_MCP].y,
                 wlm[mp_hands.HandLandmark.THUMB_TIP].z -
                 wlm[mp_hands.HandLandmark.THUMB_MCP].z],
            ], dtype=np.float64)

            # 归一化坐标构建旋转矩阵（比世界坐标的方向更可靠）
            nlm = results.multi_hand_landmarks[idx].landmark
            origin = np.array([nlm[mp_hands.HandLandmark.WRIST].x,
                               nlm[mp_hands.HandLandmark.WRIST].y,
                               nlm[mp_hands.HandLandmark.WRIST].z])
            mid_mcp = np.array([nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].x,
                                nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y,
                                nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].z])

            unit_z = mid_mcp - origin
            z_norm = np.linalg.norm(unit_z)
            if z_norm < 1e-6:
                return None, image
            unit_z = unit_z / z_norm

            if self.is_right:
                pinky_mcp = np.array([nlm[mp_hands.HandLandmark.PINKY_MCP].x,
                                      nlm[mp_hands.HandLandmark.PINKY_MCP].y,
                                      nlm[mp_hands.HandLandmark.PINKY_MCP].z])
                vec_y = pinky_mcp - origin
            else:
                index_mcp = np.array([nlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].x,
                                      nlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].y,
                                      nlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].z])
                vec_y = index_mcp - origin

            unit_x = np.cross(vec_y, unit_z)
            x_norm = np.linalg.norm(unit_x)
            if x_norm < 1e-6:
                return None, image
            unit_x = unit_x / x_norm
            unit_y = np.cross(unit_z, unit_x)

            # 旋转矩阵 (世界 → 手部局部坐标系)
            R = np.array([unit_x, -unit_y, unit_z]).reshape((3, 3))

            # 旋转指尖向量
            tips = np.array([R @ t for t in tips_world], dtype=np.float64)

            # 绘制手部关键点
            mp_drawing.draw_landmarks(
                image,
                results.multi_hand_landmarks[idx],
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

            return tips, image

        return None, image

    # ----------------------------------------------------------
    # 指尖位置 → mocap 目标映射
    # ----------------------------------------------------------
    def apply_mapping(self, tips):
        """
        tips: (4, 3) 手部局部坐标系中的指尖位置
        返回: (4, 3) MuJoCo mocap 目标位置
        """
        mocap = np.zeros((4, 3), dtype=np.float64)
        for i in range(4):
            mocap[i, 0] = tips[i, 0] * SCALE + self.xy_offsets[i][0]
            mocap[i, 1] = tips[i, 1] * SCALE + self.xy_offsets[i][1]
            mocap[i, 2] = tips[i, 2] * Z_SCALE + Z_OFFSET[i]
        return mocap

    # ----------------------------------------------------------
    # 逆运动学求解
    # ----------------------------------------------------------
    def solve_ik(self, mocap, dt):
        """将 mocap 目标写入 MuJoCo，求解 IK。dt 为积分时间步长(秒)。"""
        for i in range(4):
            self.data.mocap_pos[i] = mocap[i]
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
        """返回 8 个舵机角度 (rad)，顺序: f1m1, f1m2, f2m1, f2m2, ..."""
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
        """启动仿真主循环

        架构说明:
        - 摄像头 + MediaPipe 追踪在各自的帧率运行（~30fps）
        - IK 求解在独立的高频子步中运行，不被摄像头帧率拖慢
        - 每收到一帧追踪结果就更新目标，IK 在每个子步向目标推进
        """
        cap = cv2.VideoCapture(CAMERA_ID)
        if not cap.isOpened():
            print(f"❌ 无法打开摄像头 (ID={CAMERA_ID})")
            return

        # IK 子步时间 (固定小步长，保证平滑)
        ik_dt = 1.0 / IK_FREQUENCY  # e.g. 0.005s at 200Hz
        max_substeps = int(0.1 / ik_dt)  # 每帧最多推进 100ms

        # 当前 mocap 目标（会被追踪结果更新）
        current_mocap = None

        print(f"[{self.hand}] 启动 MuJoCo 仿真窗口...")

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            # 初始化：摆到 zero 姿态
            self.configuration.update_from_keyframe("zero")
            self.posture_task.set_target_from_configuration(self.configuration)

            # 初始化 mocap 到指尖位置
            for i in range(4):
                mink.move_mocap_to_frame(
                    self.model, self.data,
                    f"finger{i+1}_target", f"tip{i+1}", "site",
                )

            print("\033[2K", end="")
            last_ik_time = time.time()

            while viewer.is_running():

                # ============================================
                # 1. 摄像头 + 追踪 (30fps，有帧才更新)
                # ============================================
                ret, frame = cap.read()
                if ret:
                    if FLIP_IMAGE:
                        frame = cv2.flip(frame, 1)

                    tips, frame = self.track_hand(frame)
                    if tips is not None:
                        current_mocap = self.apply_mapping(tips)

                    # 显示追踪画面
                    cv2.imshow(f"Hand Tracking [{self.hand}]", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        return

                # ============================================
                # 2. IK 高频子步（不受摄像头帧率限制）
                # ============================================
                if current_mocap is not None:
                    now = time.time()
                    elapsed = now - last_ik_time
                    last_ik_time = now

                    # 计算需要的子步数
                    num_steps = int(elapsed / ik_dt)
                    num_steps = max(1, min(num_steps, max_substeps))

                    for _ in range(num_steps):
                        self.solve_ik(current_mocap, ik_dt)

                # ============================================
                # 3. 渲染
                # ============================================
                viewer.sync()

                # ============================================
                # 4. FPS 统计 & 终端输出
                # ============================================
                self.frame_count += 1
                if self.frame_count % 30 == 0:
                    elapsed = time.time() - self.fps_timer
                    fps = 30.0 / elapsed
                    joints = self.get_joint_angles()
                    deg = np.rad2deg(joints)
                    status = (
                        f"[{self.hand}] FPS:{fps:.0f} | "
                        f"食指:{deg[0]:+.0f}°/{deg[1]:+.0f}° "
                        f"中指:{deg[2]:+.0f}°/{deg[3]:+.0f}° "
                        f"无名:{deg[4]:+.0f}°/{deg[5]:+.0f}° "
                        f"拇指:{deg[6]:+.0f}°/{deg[7]:+.0f}°"
                    )
                    if current_mocap is not None:
                        status += (
                            f" | 子步:{num_steps}"
                        )
                    print(f"\r{status}", end="", flush=True)
                    self.fps_timer = time.time()

        cap.release()
        cv2.destroyAllWindows()


# ============================================================
# ===== 双手仿真器 ============================================
# ============================================================

class BothHandsSimulator:
    """双手同时仿真（两个独立 MuJoCo 窗口）"""

    def __init__(self):
        self.right_sim = HandSimulator("right")
        self.left_sim = HandSimulator("left")

    def run(self):
        """使用双线程运行两个仿真器"""
        import threading

        def run_right():
            self.right_sim.run()

        def run_left():
            self.left_sim.run()

        t_right = threading.Thread(target=run_right, name="right_hand")
        t_left = threading.Thread(target=run_left, name="left_hand")

        t_right.start()
        t_left.start()

        print("\n双手仿真已启动，关闭 MuJoCo 窗口或按 Q 退出\n")

        t_right.join()
        t_left.join()


# ============================================================
# ===== 入口 ==================================================
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="AmazingHand 手部追踪仿真"
    )
    parser.add_argument(
        "--hand", type=str, default="right",
        choices=["left", "right", "both"],
        help="追踪的手: left(左手) / right(右手) / both(双手)"
    )
    parser.add_argument(
        "--list-params", action="store_true",
        help="显示当前映射参数"
    )
    args = parser.parse_args()

    if args.list_params:
        print("===== 当前映射参数 =====")
        print(f"  SCALE     = {SCALE}")
        print(f"  Z_SCALE   = {Z_SCALE}")
        print(f"  Z_OFFSET  = {Z_OFFSET}")
        print(f"  XY_R      = {XY_R}")
        print(f"  XY_L      = {XY_L}")
        print(f"  IK_FREQ   = {IK_FREQUENCY} Hz")
        print(f"  POSTURE   = {POSTURE_COST}")
        print(f"  DAMPING   = {DAMPING}")
        print()
        print("修改 sim_tracking.py 顶部 ===== 映射参数 ===== 区域来调整")
        return

    print("=" * 60)
    print("  AmazingHand 手部追踪仿真")
    print(f"  模式: {args.hand}手")
    print("  按 Q 键或关闭 MuJoCo 窗口退出")
    print("=" * 60)

    if args.hand == "both":
        sim = BothHandsSimulator()
    else:
        sim = HandSimulator(args.hand)

    try:
        sim.run()
    except KeyboardInterrupt:
        print("\n\n用户中断，退出...")


if __name__ == "__main__":
    main()

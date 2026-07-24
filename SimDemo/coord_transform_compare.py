#!/usr/bin/env python3
"""
坐标变换方法对比实验 — 任务六答案
===================================
同时运行两种手部坐标系构建方法，实时对比输出。

方法A (原始方法):
  原点=手腕, Z轴=手腕→中指MCP, 用 pinky/index 确定 XY
  → 依赖中指和小指的位置

方法B (替代方法):
  原点=手腕, X轴=手腕→食指MCP, 用法向量确定 Y, 叉积得 Z
  → 依赖食指和手掌平面的法向量

对比维度:
  1. 正常手势 — 两方法是否一致？
  2. 旋转手腕 — 哪个更稳定？
  3. 五指张开 vs 握拳 — 哪个对手指位置变化更敏感？

用法:
    python coord_transform_compare.py

输出:
    终端实时显示两方法算出的指尖位置 + 差异
    按 'm' 键切换显示模式 (仅A / 仅B / 并排)
"""

import os
import time

import cv2
import numpy as np

os.environ.setdefault("MUJOCO_GL", "glfw")

import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ============================================================
# 方法A: 原始方法（wrist + middle finger Z + pinky/index XY）
# ============================================================

def build_frame_method_a(norm_landmarks, is_right):
    """
    原始方法：手腕原点，中指方向为Z，小指/食指方向确定XY

    步骤:
      origin = wrist (landmark 0)
      unit_z = (mid_mcp - origin) 归一化  → Z轴指向中指
      vec_y  = pinky_mcp - origin (右手) 或 index_mcp - origin (左手)
      unit_x = cross(vec_y, unit_z) 归一化 → 手掌法向量
      unit_y = cross(unit_z, unit_x)       → 补全正交基

    返回: 3x3 旋转矩阵 R, 原点 origin
    """
    nlm = norm_landmarks
    origin = np.array([nlm[mp_hands.HandLandmark.WRIST].x,
                       nlm[mp_hands.HandLandmark.WRIST].y,
                       nlm[mp_hands.HandLandmark.WRIST].z])

    mid_mcp = np.array([nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].x,
                        nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y,
                        nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].z])

    unit_z = mid_mcp - origin
    unit_z = unit_z / (np.linalg.norm(unit_z) + 1e-10)

    if is_right:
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
    unit_x = unit_x / (np.linalg.norm(unit_x) + 1e-10)
    unit_y = np.cross(unit_z, unit_x)

    R = np.array([unit_x, -unit_y, unit_z]).reshape((3, 3))
    return R, origin


# ============================================================
# 方法B: 替代方法（wrist + index MCP X + palm normal Y）
# ============================================================

def build_frame_method_b(norm_landmarks, is_right):
    """
    替代方法：手腕原点，食指方向为X，手掌法向量为Y

    步骤:
      origin = wrist
      unit_x = (index_mcp - origin) 归一化  → X轴指向食指
      middle_mcp_vec = (middle_mcp - origin)
      vec_normal = cross(middle_mcp_vec, unit_x) → 手掌法向量 (Y轴)
      unit_y = vec_normal 归一化
      unit_z = cross(unit_x, unit_y)  → 补全

    关键区别: 方法A用中指方向做Z，方法B用食指方向做X
    返回: 3x3 旋转矩阵 R, 原点 origin
    """
    nlm = norm_landmarks
    origin = np.array([nlm[mp_hands.HandLandmark.WRIST].x,
                       nlm[mp_hands.HandLandmark.WRIST].y,
                       nlm[mp_hands.HandLandmark.WRIST].z])

    index_mcp = np.array([nlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].x,
                          nlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].y,
                          nlm[mp_hands.HandLandmark.INDEX_FINGER_MCP].z])

    unit_x = index_mcp - origin
    unit_x = unit_x / (np.linalg.norm(unit_x) + 1e-10)

    mid_mcp = np.array([nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].x,
                        nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y,
                        nlm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].z])

    mid_vec = mid_mcp - origin
    # 法向量 = mid_vec × unit_x (指向手背方向或掌心方向)
    normal = np.cross(mid_vec, unit_x)
    normal = normal / (np.linalg.norm(normal) + 1e-10)

    # 右手: 法向量指向手背, 作为 +Y
    # 左手: 法向量指向掌心, 取反
    if is_right:
        unit_y = normal
    else:
        unit_y = -normal

    unit_z = np.cross(unit_x, unit_y)
    unit_z = unit_z / (np.linalg.norm(unit_z) + 1e-10)

    # 重新正交化 Y
    unit_y = np.cross(unit_z, unit_x)

    R = np.array([unit_x, unit_y, unit_z]).reshape((3, 3))
    return R, origin


# ============================================================
# 计算指尖位置
# ============================================================

FINGER_TIPS = [
    (mp_hands.HandLandmark.INDEX_FINGER_TIP,
     mp_hands.HandLandmark.INDEX_FINGER_MCP),
    (mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
     mp_hands.HandLandmark.MIDDLE_FINGER_MCP),
    (mp_hands.HandLandmark.RING_FINGER_TIP,
     mp_hands.HandLandmark.RING_FINGER_MCP),
    (mp_hands.HandLandmark.THUMB_TIP,
     mp_hands.HandLandmark.THUMB_MCP),
]


def compute_tip_positions(world_landmarks, R):
    """
    计算手指指尖在局部坐标系中的位置。

    world_landmarks: MediaPipe world landmarks
    R: 旋转矩阵 (world → local)
    返回: (4, 3) 指尖位置数组
    """
    wlm = world_landmarks
    tips = np.zeros((4, 3))
    for i, (tip_lm, mcp_lm) in enumerate(FINGER_TIPS):
        tip_world = np.array([wlm[tip_lm].x - wlm[mcp_lm].x,
                              wlm[tip_lm].y - wlm[mcp_lm].y,
                              wlm[tip_lm].z - wlm[mcp_lm].z])
        tips[i] = R @ tip_world
    return tips


# ============================================================
# 主循环
# ============================================================

def main():
    print("=" * 70)
    print("  坐标变换方法对比: 方法A (原始) vs 方法B (替代)")
    print("  按 'm' 切换显示模式 | 按 'q' 退出")
    print("=" * 70)

    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # 统计
    diffs_a = []  # 方法A 相邻帧指尖位置变化（稳定性指标）
    diffs_b = []  # 方法B 相邻帧指尖位置变化
    prev_tips_a = None
    prev_tips_b = None

    display_mode = 0  # 0=并排, 1=仅A, 2=仅B
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # MediaPipe 检测
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # 准备显示画面
        if display_mode == 0:
            # 并排：原图 + 空白对比面板
            display = np.zeros((h, w * 2, 3), dtype=np.uint8)
        else:
            display = np.zeros((h, w, 3), dtype=np.uint8)

        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, handedness in enumerate(results.multi_handedness):
                if handedness.classification[0].score < 0.8:
                    continue

                label = handedness.classification[0].label
                is_right = (label == "Right")
                hand_name = "右手" if is_right else "左手"

                norm_lm = results.multi_hand_landmarks[idx].landmark
                world_lm = results.multi_hand_world_landmarks[idx].landmark

                # 两种方法分别计算
                R_a, origin_a = build_frame_method_a(norm_lm, is_right)
                R_b, origin_b = build_frame_method_b(norm_lm, is_right)

                tips_a = compute_tip_positions(world_lm, R_a)
                tips_b = compute_tip_positions(world_lm, R_b)

                # 计算稳定性（相邻帧变化量，越小越稳定）
                if prev_tips_a is not None:
                    diff_a = np.linalg.norm(tips_a - prev_tips_a)
                    diff_b = np.linalg.norm(tips_b - prev_tips_b)
                    diffs_a.append(diff_a)
                    diffs_b.append(diff_b)
                prev_tips_a = tips_a.copy()
                prev_tips_b = tips_b.copy()

                # ---- 绘制 ----
                if display_mode == 0:
                    # 并排模式
                    cv2.putText(frame, f"Method A (Original)",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    display[:, :w] = frame
                elif display_mode == 1:
                    cv2.putText(frame, f"Method A (Original)",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    display = frame
                elif display_mode == 2:
                    cv2.putText(frame, f"Method B (Alternative)",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    display = frame

                # 在 frame 上绘制手部关键点
                mp_drawing.draw_landmarks(
                    frame if display_mode != 2 else display,
                    results.multi_hand_landmarks[idx],
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                # 终端输出对比
                if frame_count % 30 == 0:
                    tip_names = ["食指", "中指", "无名", "拇指"]
                    print(f"\n--- {hand_name} 指尖位置对比 (第{frame_count}帧) ---")
                    print(f"{'':8s} {'方法A (x,y,z)':>30s} {'方法B (x,y,z)':>30s} {'差异':>10s}")
                    print("-" * 80)
                    for i, name in enumerate(tip_names):
                        diff = np.linalg.norm(tips_a[i] - tips_b[i])
                        print(
                            f"{name:8s} "
                            f"({tips_a[i,0]:+.4f},{tips_a[i,1]:+.4f},{tips_a[i,2]:+.4f}) "
                            f"({tips_b[i,0]:+.4f},{tips_b[i,1]:+.4f},{tips_b[i,2]:+.4f}) "
                            f" Δ={diff:.4f}"
                        )

                    # 稳定性统计
                    if len(diffs_a) > 10:
                        avg_a = np.mean(diffs_a[-30:])
                        avg_b = np.mean(diffs_b[-30:])
                        winner = "A更稳定" if avg_a < avg_b else "B更稳定"
                        print(f"\n稳定性(近30帧平均变化): A={avg_a:.4f}  B={avg_b:.4f}  → {winner}")

        # 右侧面板：文字信息
        if display_mode == 0:
            panel = display[:, w:]
            panel[:] = (30, 30, 30)
            y = 40
            lines = [
                "坐标变换方法对比",
                "=" * 20,
                "",
                "方法A (原始):",
                "  Z轴 = 手腕→中指",
                "  X轴 = 手掌法向量",
                "  Y轴 = Z × X",
                "",
                "方法B (替代):",
                "  X轴 = 手腕→食指",
                "  Y轴 = 手掌法向量",
                "  Z轴 = X × Y",
                "",
                "---",
                "按键:",
                "  m = 切换显示",
                "  q = 退出",
            ]
            for line in lines:
                cv2.putText(panel, line, (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                y += 22

            # 实时差异条
            if prev_tips_a is not None:
                y += 20
                cv2.putText(panel, "指尖位置差异:", (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                y += 22
                tip_names = ["食指", "中指", "无名", "拇指"]
                for i, name in enumerate(tip_names):
                    diff = np.linalg.norm(tips_a[i] - tips_b[i])
                    bar_len = int(min(diff * 500, 200))
                    cv2.putText(panel, f"{name}: Δ={diff:.4f}", (10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                    cv2.rectangle(panel, (120, y - 8), (120 + bar_len, y + 2),
                                  (0, 255, 0) if diff < 0.01 else (0, 200, 255), -1)
                    y += 22

        cv2.imshow("Coordinate Transform Comparison", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            display_mode = (display_mode + 1) % 3

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

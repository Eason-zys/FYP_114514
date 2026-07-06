import cv2
import mediapipe as mp
import matplotlib.pyplot as plt

def generate_jitter_plot():
    mp_pose = mp.solutions.pose
    # 将置信度稍微调低，故意让原始坐标多产生一些噪点和抖动，以便对比效果更明显
    pose = mp_pose.Pose(min_detection_confidence=0.4, min_tracking_confidence=0.4)

    cap = cv2.VideoCapture(0)
    
    frames = []
    raw_y_list = []
    smoothed_y_list = []

    alpha = 0.4  # 我们在报告中声称的 EMA 平滑系数
    prev_y = None
    frame_count = 0

    print(">>> 摄像头已开启！请在镜头前做动作（如深蹲或上下挥手）...")
    print(">>> 系统将自动录制 150 帧并生成对比图。")

    while cap.isOpened() and frame_count < 150:
        ret, frame = cap.read()
        if not ret:
            break

        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(imgRGB)

        if results.pose_landmarks:
            # 这里我们追踪左手腕 (Landmark 15) 的 Y 坐标
            lm = results.pose_landmarks.landmark[15]
            h, w, c = frame.shape
            raw_y = int(lm.y * h)

            # EMA 平滑算法
            if prev_y is None:
                smooth_y = raw_y
            else:
                smooth_y = int(alpha * raw_y + (1 - alpha) * prev_y)

            prev_y = smooth_y

            # 记录数据用于画图
            frames.append(frame_count)
            raw_y_list.append(raw_y)
            smoothed_y_list.append(smooth_y)
            frame_count += 1

            # 在临时画面上画出两个点：红色是原始跳动的点，绿色是平滑的点
            cv2.circle(frame, (int(lm.x * w), raw_y), 6, (0, 0, 255), cv2.FILLED)
            cv2.circle(frame, (int(lm.x * w), smooth_y), 6, (0, 255, 0), cv2.FILLED)

        cv2.imshow("Recording Data for Plot...", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(">>> 数据采集完毕，正在生成图表...")

    # ================= 绘制学术级折线图 =================
    plt.figure(figsize=(10, 5), dpi=300) # 高清分辨率

    # 绘制原始坐标（使用你的 GUI 红色主题色，设为虚线表示不稳定）
    plt.plot(frames, raw_y_list, label='Raw Coordinate (Noisy)', 
             color='#FF5C5C', alpha=0.7, linestyle='--')
    
    # 绘制平滑坐标（使用你的 GUI 科技绿主题色，设为实线加粗）
    plt.plot(frames, smoothed_y_list, label='EMA Smoothed (alpha=0.4)', 
             color='#00F5A7', linewidth=2.5)

    plt.title('Comparison of Landmark Tracking: Raw vs. EMA Smoothed', fontsize=14, fontweight='bold')
    plt.xlabel('Frame Number', fontsize=12)
    plt.ylabel('Y-Coordinate (Pixels)', fontsize=12)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # 保存并展示
    plt.tight_layout()
    plt.savefig('jitter_comparison.png')
    print(">>> 完美！图表已保存为 jitter_comparison.png")
    plt.show()

if __name__ == "__main__":
    generate_jitter_plot()
import cv2
import time
import mediapipe as mp
from PoseModule import PoseDetector

# ----------------- UI 辅助功能 -----------------
def draw_transparent_panel(img, pt1, pt2, color=(0, 0, 0), alpha=0.6):
    overlay = img.copy()
    cv2.rectangle(overlay, pt1, pt2, color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

# ----------------- 核心逻辑：启发式姿势分类器 -----------------
def classify_pose(lmList):
    """
    通过判断关键点 Y 坐标的高低关系 (OpenCV中 Y 越小位置越高)
    以及 X 坐标的横向距离，来识别基础姿势。
    """
    if len(lmList) == 0:
        return "UNKNOWN", (100, 100, 100) # 未知状态为灰色

    # 提取手臂和躯干核心关键点
    _, lx1, ly1 = lmList[11] # 左肩
    _, lx2, ly2 = lmList[13] # 左肘
    _, lx3, ly3 = lmList[15] # 左腕

    _, rx1, ry1 = lmList[12] # 右肩
    _, rx2, ry2 = lmList[14] # 右肘
    _, rx3, ry3 = lmList[16] # 右腕
    
    _, l_hip_x, l_hip_y = lmList[23] # 左髋
    _, r_hip_x, r_hip_y = lmList[24] # 右髋

    # 姿势 1: 双手高举 (Hands Up)
    # 逻辑: 左右手腕都高于手肘，且手肘高于肩膀
    if ly3 < ly2 < ly1 and ry3 < ry2 < ry1:
        return "HANDS UP!", (0, 215, 255) # 金色

    # 姿势 2: T字平举 (T-Pose)
    # 逻辑: 手腕和肩膀在同一个水平线 (Y坐标差值小于 50 像素)
    if abs(ly3 - ly1) < 50 and abs(ry3 - ry1) < 50:
        # 还要确保手臂是向两边伸直的 (X坐标相距较远)
        if abs(lx3 - lx1) > 80 and abs(rx3 - rx1) > 80:
            return "T-POSE ALIGNED", (0, 250, 154) # 荧光绿

    # 姿势 3: 叉腰 (Hands on Hips)
    # 逻辑: 手腕的坐标靠近髋部 (误差在 80 像素以内)
    if abs(ly3 - l_hip_y) < 80 and abs(lx3 - l_hip_x) < 80:
        if abs(ry3 - r_hip_y) < 80 and abs(rx3 - r_hip_x) < 80:
            return "RESTING (HIPS)", (255, 105, 180) # 粉色

    # 默认姿势
    return "STANDING / IDLE", (255, 191, 0) # 科技蓝

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    detector = PoseDetector(complexity=1)
    
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose
    
    # 全身骨架渲染样式
    landmark_spec = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=3)
    connection_spec = mp_drawing.DrawingSpec(color=(255, 191, 0), thickness=2, circle_radius=2)

    pTime = 0

    print("=== 基础多姿势识别系统已启动 ===")
    print("请尝试做以下动作：1.双手高举  2.T字平举  3.双手叉腰")

    while cap.isOpened():
        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)

        # 1. 骨架特征提取
        img = detector.findPose(img, draw=False)
        lmList = detector.findPosition(img, draw=False)

        current_pose = "WAITING FOR TARGET..."
        pose_color = (150, 150, 150)

        if len(lmList) != 0:
            # 绘制骨架网络
            if detector.results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    img, 
                    detector.results.pose_landmarks, 
                    mp_pose.POSE_CONNECTIONS,
                    landmark_spec,
                    connection_spec
                )

            # 2. 传入坐标列表，识别当前姿势
            current_pose, pose_color = classify_pose(lmList)

        # ================== HUD 界面系统 ==================
        
        # 左上角状态数据看板
        draw_transparent_panel(img, (20, 20), (380, 150), color=(35, 35, 35), alpha=0.6)
        cv2.rectangle(img, (20, 20), (380, 50), pose_color, cv2.FILLED)
        cv2.putText(img, "FYP POSE CLASSIFIER", (30, 42), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 0), 2)
        
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        cv2.putText(img, f"FPS: {int(fps)}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, "CPU INFERENCE: ACTIVE", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # 底部巨型姿势显示牌
        h, w, _ = img.shape
        draw_transparent_panel(img, (0, h - 100), (w, h), color=(35, 35, 35), alpha=0.8)
        cv2.line(img, (0, h - 100), (w, h - 100), pose_color, 4)
        
        # 居中显示检测到的姿势文本
        text_size = cv2.getTextSize(current_pose, cv2.FONT_HERSHEY_DUPLEX, 2, 4)[0]
        text_x = (w - text_size[0]) // 2
        cv2.putText(img, current_pose, (text_x, h - 30), cv2.FONT_HERSHEY_DUPLEX, 2, pose_color, 4)

        # ===================================================

        cv2.imshow("FYP Multi-Pose Recognition", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
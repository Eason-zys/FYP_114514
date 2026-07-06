import cv2
import math
import mediapipe as mp
from collections import deque
import numpy as np

class PoseDetector:
    def __init__(self, mode=False, complexity=0, smooth=True, 
                 detectionCon=0.7, trackCon=0.7,
                 smooth_window=5, visibility_threshold=0.5):
        """
        防抖优化版姿态检测器
        :param smooth_window: 坐标平滑滑动窗口大小，越大越稳但延迟越高，推荐3~8
        :param visibility_threshold: 关键点可见度阈值，低于此值直接沿用历史坐标
        """
        self.mode = mode
        self.complexity = complexity
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.visibility_threshold = visibility_threshold

        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose

        # MediaPipe 原生防抖优化配置
        self.pose = self.mpPose.Pose(
            static_image_mode=self.mode,
            model_complexity=self.complexity,
            smooth_landmarks=self.smooth,  # 开启MediaPipe自带时域平滑
            enable_segmentation=False,      # 关闭分割，减少计算量和波动
            smooth_segmentation=False,
            min_detection_confidence=self.detectionCon,  # 调高检测置信度，过滤误检
            min_tracking_confidence=self.trackCon        # 调高跟踪置信度，减少跳变
        )

        # 绘制样式
        self.landmark_spec = self.mpDraw.DrawingSpec(color=(0, 250, 154), thickness=2, circle_radius=3)
        self.connection_spec = self.mpDraw.DrawingSpec(color=(255, 191, 0), thickness=2, circle_radius=2)
        
        # 滑动窗口缓存：每个关键点单独存最近N帧的坐标
        self.coord_history = {}  # key: 关键点ID, value: deque([(x,y), ...])
        self.smooth_window = smooth_window

        # 角度平滑缓存，用于深蹲计数的角度防抖
        self.angle_history = deque(maxlen=smooth_window)
        
        self.lmList = []
        self.results = None

    def findPose(self, img, draw=True):
        # 缩小推理尺寸，既提升速度，又减少图像噪声带来的抖动
        small_img = cv2.resize(img, (0, 0), fx=0.6, fy=0.6)
        imgRGB = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)

        if self.results.pose_landmarks and draw:
            self.mpDraw.draw_landmarks(
                img,
                self.results.pose_landmarks,
                self.mpPose.POSE_CONNECTIONS,
                self.landmark_spec,
                self.connection_spec
            )
        return img

    def findPosition(self, img, draw=True, base_alpha=0.4):
        self.lmList = []
        # 检测不到人体时清空缓存，避免残留旧坐标
        if not self.results.pose_landmarks:
            self.coord_history.clear()
            return self.lmList

        h, w, c = img.shape
        for id, lm in enumerate(self.results.pose_landmarks.landmark):
            raw_cx, raw_cy = int(lm.x * w), int(lm.y * h)
            visibility = lm.visibility

            # 初始化当前关键点的历史队列
            if id not in self.coord_history:
                self.coord_history[id] = deque(maxlen=self.smooth_window)
                # 第一帧直接填充初始值
                for _ in range(self.smooth_window):
                    self.coord_history[id].append((raw_cx, raw_cy))
                smooth_cx, smooth_cy = raw_cx, raw_cy
            else:
                # ========== 核心防抖逻辑 ==========
                # 1. 低置信度直接冻结：完全沿用历史坐标，放弃当前帧跳变
                if visibility < self.visibility_threshold:
                    xs = [p[0] for p in self.coord_history[id]]
                    ys = [p[1] for p in self.coord_history[id]]
                    smooth_cx = int(sum(xs) / len(xs))
                    smooth_cy = int(sum(ys) / len(ys))
                else:
                    # 2. 自适应平滑强度：置信度越高，当前帧权重越大
                    adaptive_alpha = base_alpha * (0.5 + visibility * 0.5)
                    prev_x, prev_y = self.coord_history[id][-1]
                    
                    # 先做一次指数平滑
                    filtered_x = int(adaptive_alpha * raw_cx + (1 - adaptive_alpha) * prev_x)
                    filtered_y = int(adaptive_alpha * raw_cy + (1 - adaptive_alpha) * prev_y)
                    
                    # 加入滑动窗口，再做一次均值滤波
                    self.coord_history[id].append((filtered_x, filtered_y))
                    xs = [p[0] for p in self.coord_history[id]]
                    ys = [p[1] for p in self.coord_history[id]]
                    smooth_cx = int(sum(xs) / len(xs))
                    smooth_cy = int(sum(ys) / len(ys))

            self.lmList.append([id, smooth_cx, smooth_cy])
            
            # 只绘制高置信度关键点，画面上不会出现乱跳的噪点
            if draw and visibility >= self.visibility_threshold:
                cv2.circle(img, (smooth_cx, smooth_cy), 4, (0, 250, 154), cv2.FILLED)
        
        return self.lmList

    def findAngle(self, img, p1, p2, p3, draw=True, smooth=True):
        """
        三点夹角计算，支持角度平滑防抖
        """
        if len(self.lmList) == 0:
            self.angle_history.clear()
            return 0
        try:
            point1 = next(item for item in self.lmList if item[0] == p1)
            point2 = next(item for item in self.lmList if item[0] == p2)
            point3 = next(item for item in self.lmList if item[0] == p3)
        except StopIteration:
            self.angle_history.clear()
            return 0

        x1, y1 = point1[1], point1[2]
        x2, y2 = point2[1], point2[2]
        x3, y3 = point3[1], point3[2]

        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))
        if angle < 0:
            angle += 360

        # 角度二次平滑：坐标平滑基础上再做一次均值滤波
        if smooth:
            self.angle_history.append(angle)
            angle = sum(self.angle_history) / len(self.angle_history)

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 191, 0), 3)
            cv2.line(img, (x3, y3), (x2, y2), (255, 191, 0), 3)
            cv2.circle(img, (x2, y2), 12, (0, 250, 154), 3)
        
        return angle

    def get_normalized_features(self):
        """
        获取和训练时完全一致的99维归一化坐标特征
        对应 build_pose_dataset.py 里的提取逻辑：直接取MediaPipe原始的x/y/z
        """
        if not self.results.pose_landmarks:
            return None
    
        features = []
        for lm in self.results.pose_landmarks.landmark:
            # 和训练时完全一致：依次添加x、y、z
            features.extend([lm.x, lm.y, lm.z])
    
        return np.array(features, dtype=np.float32)
    
    
    
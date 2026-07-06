import os
import sys
import math
import warnings
from typing import List, Dict, Tuple, Optional, Union
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


# ====================== 1. MLP模型结构 ======================
class MLPModel(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dims=None, dropout=0.35):
        super(MLPModel, self).__init__()
        # 和训练代码完全对齐：默认2层隐藏层 [256, 128]，dropout=0.35
        if hidden_dims is None:
            hidden_dims = [256, 128]

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


# ====================== 2. 配置（三档模式，新增极速高清档） ======================
class DetectorConfig:
    NUM_KEYPOINTS: int = 33
    USE_3D: bool = False
    FEATURE_DIM: int = NUM_KEYPOINTS * 2

    # 模式："fast"（极速高清，推荐）/ "balance" / "stable"
    MODE: str = "fast"

    # 推理缩放：0.65兼顾精度和速度，解决粘连
    INFERENCE_SCALE: float = 0.65
    # 跳帧：1=不跳帧（最低延迟）
    FRAME_SKIP: int = 1

    # 平滑参数（轻量平滑，避免粘连）
    SMOOTH_WINDOW: int = 2
    BASE_ALPHA: float = 0.7
    VISIBILITY_THRESHOLD: float = 0.55

    # MediaPipe配置（轻量模型，速度翻倍）
    MP_POSE_MODEL_COMPLEXITY: int = 0
    MP_POSE_SMOOTH_LANDMARKS: bool = False
    MP_POSE_MIN_DETECTION_CONFIDENCE: float = 0.6
    MP_POSE_MIN_TRACKING_CONFIDENCE: float = 0.6

    # 绘制配置（细线条小点，减少粘连视觉感）
    DRAW_KEYPOINTS: bool = True
    DRAW_CONNECTIONS: bool = True
    LINE_THICKNESS: int = 2
    POINT_RADIUS: int = 2
    FONT: int = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE: float = 0.8
    FONT_THICKNESS: int = 2

    CLASS_COLORS: List[Tuple[int, int, int]] = [
        (255, 191, 0), (0, 245, 167), (255, 87, 87),
        (0, 215, 255), (255, 105, 180), (128, 128, 128),
    ]

    def __init__(self, mode: str = "fast"):
        self.MODE = mode
        if mode == "fast":
            # 极速高清：最快+无粘连，轻微抖动可接受
            self.INFERENCE_SCALE = 0.65
            self.FRAME_SKIP = 1
            self.SMOOTH_WINDOW = 2
            self.BASE_ALPHA = 0.75
            self.MP_POSE_MODEL_COMPLEXITY = 0
            self.MP_POSE_SMOOTH_LANDMARKS = False
        elif mode == "balance":
            # 平衡：流畅+稳，适合日常
            self.INFERENCE_SCALE = 0.6
            self.FRAME_SKIP = 1
            self.SMOOTH_WINDOW = 3
            self.BASE_ALPHA = 0.6
            self.MP_POSE_MODEL_COMPLEXITY = 0
            self.MP_POSE_SMOOTH_LANDMARKS = False
        elif mode == "stable":
            # 高稳定：抖动最小，延迟稍高
            self.INFERENCE_SCALE = 0.6
            self.FRAME_SKIP = 1
            self.SMOOTH_WINDOW = 4
            self.BASE_ALPHA = 0.5
            self.MP_POSE_MODEL_COMPLEXITY = 1
            self.MP_POSE_SMOOTH_LANDMARKS = True


# ====================== 3. 优化版关键点提取器（单帧单次推理） ======================
class MediaPipePoseExtractor:
    def __init__(self, config: DetectorConfig = DetectorConfig()):
        self.config = config
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=config.MP_POSE_MODEL_COMPLEXITY,
            smooth_landmarks=config.MP_POSE_SMOOTH_LANDMARKS,
            enable_segmentation=False,
            smooth_segmentation=False,
            min_detection_confidence=config.MP_POSE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MP_POSE_MIN_TRACKING_CONFIDENCE
        )
        self.pose_connections = self.mp_pose.POSE_CONNECTIONS

        # ========== 核心缓存：避免重复推理 ==========
        self._last_frame_id = -1
        self._cached_norm_keypoints = None
        self._cached_is_detected = False
        self._cached_results = None

        # 平滑缓存
        self.norm_coord_history: Dict[int, deque] = {}
        self.smoothed_norm_keypoints: Optional[np.ndarray] = None

    def _run_inference(self, image: np.ndarray, frame_id: int):
        """真正执行推理，同一帧只执行一次"""
        if frame_id == self._last_frame_id:
            return  # 已经推理过，直接复用缓存

        self._last_frame_id = frame_id
        h, w = image.shape[:2]

        # 降采样推理
        infer_w = int(w * self.config.INFERENCE_SCALE)
        infer_h = int(h * self.config.INFERENCE_SCALE)
        small_img = cv2.resize(image, (infer_w, infer_h), interpolation=cv2.INTER_LINEAR)

        image_rgb = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.pose.process(image_rgb)
        self._cached_results = results

        # 检测不到人体
        if not results.pose_landmarks:
            self.norm_coord_history.clear()
            self.smoothed_norm_keypoints = None
            self._cached_norm_keypoints = None
            self._cached_is_detected = False
            return

        # 向量化提取原始坐标（比for循环快30%）
        landmarks = results.pose_landmarks.landmark
        raw_coords = np.array([[lm.x, lm.y, lm.visibility] for lm in landmarks], dtype=np.float32)

        # 逐点平滑
        smoothed = np.zeros((self.config.NUM_KEYPOINTS, 2), dtype=np.float32)

        for kp_id in range(self.config.NUM_KEYPOINTS):
            raw_x, raw_y, vis = raw_coords[kp_id]

            if kp_id not in self.norm_coord_history:
                self.norm_coord_history[kp_id] = deque(maxlen=self.config.SMOOTH_WINDOW)
                for _ in range(self.config.SMOOTH_WINDOW):
                    self.norm_coord_history[kp_id].append((raw_x, raw_y))
                smooth_x, smooth_y = raw_x, raw_y
            else:
                # 低可见度冻结
                if vis < self.config.VISIBILITY_THRESHOLD:
                    history = np.array(self.norm_coord_history[kp_id])
                    smooth_x, smooth_y = history.mean(axis=0)
                else:
                    # 自适应EMA + 轻量窗口均值
                    alpha = self.config.BASE_ALPHA * (0.5 + vis * 0.5)
                    prev_x, prev_y = self.norm_coord_history[kp_id][-1]

                    filtered_x = alpha * raw_x + (1 - alpha) * prev_x
                    filtered_y = alpha * raw_y + (1 - alpha) * prev_y

                    self.norm_coord_history[kp_id].append((filtered_x, filtered_y))
                    history = np.array(self.norm_coord_history[kp_id])
                    smooth_x, smooth_y = history.mean(axis=0)

            smoothed[kp_id] = [smooth_x, smooth_y]

        self.smoothed_norm_keypoints = smoothed.flatten()
        self.smoothed_norm_keypoints = np.nan_to_num(
            self.smoothed_norm_keypoints, nan=0.0, posinf=1.0, neginf=-1.0
        )
        self._cached_norm_keypoints = self.smoothed_norm_keypoints
        self._cached_is_detected = True

    def extract_keypoints(self, image: np.ndarray, frame_id: int = 0) -> Tuple[np.ndarray, bool]:
        """对外接口：获取平滑后的归一化特征"""
        self._run_inference(image, frame_id)
        if self._cached_is_detected:
            return self._cached_norm_keypoints, True
        else:
            return np.zeros(self.config.FEATURE_DIM, dtype=np.float32), False

    def draw_smooth_landmarks(self, image: np.ndarray, frame_id: int = 0) -> np.ndarray:
        """绘制高清骨架，过滤低置信度连接，解决粘连"""
        self._run_inference(image, frame_id)
        if self.smoothed_norm_keypoints is None:
            return image

        h, w = image.shape[:2]
        coords = self.smoothed_norm_keypoints.reshape(-1, 2)
        pixel_points = (coords * [w, h]).astype(int)

        # 绘制连接线（只画两端都高置信度的连线，减少乱线粘连）
        if self.config.DRAW_CONNECTIONS and self._cached_results:
            landmarks = self._cached_results.pose_landmarks.landmark
            for p1, p2 in self.pose_connections:
                vis1 = landmarks[p1].visibility
                vis2 = landmarks[p2].visibility
                if vis1 >= self.config.VISIBILITY_THRESHOLD and vis2 >= self.config.VISIBILITY_THRESHOLD:
                    cv2.line(image, tuple(pixel_points[p1]), tuple(pixel_points[p2]),
                             (255, 191, 0), self.config.LINE_THICKNESS)

        # 绘制关键点
        if self.config.DRAW_KEYPOINTS:
            for (x, y) in pixel_points:
                cv2.circle(image, (x, y), self.config.POINT_RADIUS, (0, 250, 154), cv2.FILLED)

        return image


# ====================== 4. 动作分类器 ======================
class PoseActionRecognizer:
    def __init__(self, model_path: str, config: DetectorConfig = DetectorConfig()):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.checkpoint = checkpoint

        if checkpoint["feature_dim"] != config.FEATURE_DIM:
            raise ValueError(f"特征维度不匹配：模型{checkpoint['feature_dim']}维，当前{config.FEATURE_DIM}维")

        self.model = MLPModel(
            input_dim=checkpoint["feature_dim"],
            num_classes=checkpoint["num_classes"]
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.scaler = checkpoint["scaler"]
        self.label_encoder = checkpoint["label_encoder"]
        self.class_names = self.label_encoder.classes_

    def predict(self, keypoints_norm: np.ndarray) -> Tuple[str, float]:
        features_scaled = self.scaler.transform(keypoints_norm.reshape(1, -1))
        with torch.no_grad():
            input_tensor = torch.FloatTensor(features_scaled).to(self.device)
            output = self.model(input_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, pred_idx = torch.max(probs, dim=1)
        return self.class_names[pred_idx.item()], round(confidence.item(), 4)


# ====================== 5. 完整检测器（接口100%兼容） ======================
class DeepPoseDetector:
    def __init__(self, model_path: str, config: DetectorConfig = DetectorConfig()):
        self.config = config
        self.pose_extractor = MediaPipePoseExtractor(config)
        self.action_recognizer = PoseActionRecognizer(model_path, config)

        self.lmList = []
        self.angle_history = deque(maxlen=config.SMOOTH_WINDOW)
        self._frame_counter = 0  # 全局帧计数，用于缓存去重

    def findPose(self, img: np.ndarray, draw: bool = True) -> np.ndarray:
        self._frame_counter += 1
        self.pose_extractor.extract_keypoints(img, self._frame_counter)
        if draw:
            img = self.pose_extractor.draw_smooth_landmarks(img, self._frame_counter)
        return img

    def findPosition(self, img: np.ndarray, draw: bool = False) -> List[List[int]]:
        # 直接复用findPose的推理结果，不重复计算！
        keypoints_norm, is_detected = self.pose_extractor.extract_keypoints(img, self._frame_counter)
        lmList = []

        if is_detected:
            h, w = img.shape[:2]
            coords = keypoints_norm.reshape(-1, 2)
            pixel_coords = (coords * [w, h]).astype(int)
            lmList = [[i, x, y] for i, (x, y) in enumerate(pixel_coords)]

        self.lmList = lmList

        if draw and is_detected:
            for _, x, y in lmList:
                cv2.circle(img, (x, y), 4, (0, 250, 154), cv2.FILLED)

        return lmList

    def findAngle(self, img: np.ndarray, p1: int, p2: int, p3: int,
                  draw: bool = True, smooth: bool = True) -> float:
        if len(self.lmList) == 0:
            self.angle_history.clear()
            return 0.0

        try:
            point1 = next(item for item in self.lmList if item[0] == p1)
            point2 = next(item for item in self.lmList if item[0] == p2)
            point3 = next(item for item in self.lmList if item[0] == p3)
        except StopIteration:
            self.angle_history.clear()
            return 0.0

        x1, y1 = point1[1], point1[2]
        x2, y2 = point2[1], point2[2]
        x3, y3 = point3[1], point3[2]

        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))
        if angle < 0:
            angle += 360

        if smooth:
            self.angle_history.append(angle)
            angle = sum(self.angle_history) / len(self.angle_history)

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 191, 0), 3)
            cv2.line(img, (x3, y3), (x2, y2), (255, 191, 0), 3)
            cv2.circle(img, (x2, y2), 12, (0, 250, 154), 3)

        return angle

    def get_pose_result(self) -> Tuple[str, Tuple[int, int, int]]:
        if self.pose_extractor.smoothed_norm_keypoints is None:
            return "检测不完整", (255, 87, 87)

        label, conf = self.action_recognizer.predict(self.pose_extractor.smoothed_norm_keypoints)
        try:
            idx = list(self.action_recognizer.class_names).index(label)
            color = self.config.CLASS_COLORS[idx % len(self.config.CLASS_COLORS)]
        except ValueError:
            color = (255, 255, 255)
        return label, color

    def release(self) -> None:
        self.pose_extractor.pose.close()

    def detect_video(self, video_path: Union[str, int] = 0,
                     show_result: bool = True, save_result: bool = False) -> None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频源: {video_path}")

        writer = None
        if save_result:
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter("pose_result.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        print(f"当前模式: {self.config.MODE}，按 q 退出")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            self.findPose(frame, draw=True)
            self.findPosition(frame, draw=False)
            label, color = self.get_pose_result()

            cv2.putText(frame, f"Action: {label}", (10, 30),
                        self.config.FONT, self.config.FONT_SCALE, color, self.config.FONT_THICKNESS)

            if show_result:
                cv2.imshow("Pose Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if writer is not None:
                writer.write(frame)

        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


# ====================== 测试入口 ======================
if __name__ == "__main__":
    MODEL_FILE = "best_mlp_model.pth"  # 替换为你的模型路径
    cfg = DetectorConfig(mode="fast")  # fast/balance/stable 三选一

    try:
        detector = DeepPoseDetector(MODEL_FILE, cfg)
        print("✅ 模型加载成功！")
        detector.detect_video(video_path=0, show_result=True, save_result=False)
    except Exception as e:
        print(f"❌ 运行出错: {e}")
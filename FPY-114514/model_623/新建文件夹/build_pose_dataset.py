import os
import re
import random
from tqdm import tqdm
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv

def build_local_pose_dataset(dataset_root, output_csv="pose_dataset.csv", max_other_samples=1000):
    """
    构建人体姿态数据集
    
    Args:
        dataset_root: 图片文件夹路径
        output_csv: 输出CSV文件路径
        max_other_samples: other类别最大样本数，超过则随机采样
    """
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="pose_landmarker_full.task"),
        running_mode=VisionRunningMode.IMAGE,
        output_segmentation_masks=False)
    
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    
    image_files = [
        f for f in os.listdir(dataset_root)
        if f.lower().endswith(image_extensions)
    ]
    
    if not image_files:
        print("错误：文件夹中没有图片文件！")
        return
    
    # 正则匹配 ds 前缀 (ds1 ~ ds13)
    ds_pattern = re.compile(r'^ds(\d+)_', re.IGNORECASE)
    
    csv_rows = []
    class_counts = {}  # 统计每类样本数量
    other_candidates = []  # other类候选样本，用于随机采样
    
    print(f"\n正在处理文件夹：[{dataset_root}] | 图片总数量：{len(image_files)}")
    print(f"other类别最大样本数：{max_other_samples}")

    with PoseLandmarker.create_from_options(options) as landmarker:
        for img_name in tqdm(image_files, desc="处理图片"):
            img_path = os.path.join(dataset_root, img_name)
            
            try:
                img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    print(f"无法读取图片：{img_name}")
                    continue
                
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                results = landmarker.detect(mp_image)

                if results.pose_landmarks:
                    # 计算关键点平均可见度
                    visibility_sum = 0.0
                    joint_list = []
                    for landmark in results.pose_landmarks[0]:
                        joint_list.extend([landmark.x, landmark.y])
                        visibility_sum += landmark.visibility
                    
                    avg_visibility = visibility_sum / len(results.pose_landmarks[0])
                    
                    # 过滤可见度低于0.5的样本
                    if avg_visibility < 0.5:
                        print(f"关键点可见度不足({avg_visibility:.2f})，跳过：{img_name}")
                        continue
                    
                    # 使用正则匹配 ds 前缀
                    match = ds_pattern.match(img_name)
                    if match:
                        ds_num = int(match.group(1))
                        # 只保留 ds1 ~ ds13
                        if 1 <= ds_num <= 13:
                            action_label = f"ds{ds_num}"
                        else:
                            # ds编号超出范围，归为other
                            action_label = "other"
                    else:
                        action_label = "other"
                    
                    # other类先收集，后面再随机采样
                    if action_label == "other":
                        other_candidates.append((img_path, action_label, joint_list))
                    else:
                        row = [img_path, action_label] + joint_list
                        csv_rows.append(row)
                        class_counts[action_label] = class_counts.get(action_label, 0) + 1
                else:
                    print(f"未检测到人体姿态：{img_name}")
            except Exception as e:
                print(f"处理失败 {img_name}: {str(e)}")
    
    # 处理 other 类别的随机采样
    print(f"\nother类别候选样本数：{len(other_candidates)}")
    if len(other_candidates) > max_other_samples:
        print(f"随机采样 {max_other_samples} 个 other 样本...")
        random.seed(42)  # 设置随机种子保证可复现
        selected_other = random.sample(other_candidates, max_other_samples)
    else:
        selected_other = other_candidates
    
    for item in selected_other:
        row = [item[0], item[1]] + item[2]
        csv_rows.append(row)
        class_counts["other"] = class_counts.get("other", 0) + 1
    
    # 【合并小类别】将ds3、ds10、ds11、ds12、ds13合并到other，减少分类数量
    small_classes = ['ds3', 'ds10', 'ds11', 'ds12', 'ds13']
    merged_count = 0
    for i, row in enumerate(csv_rows):
        if row[1] in small_classes:
            csv_rows[i][1] = 'other'
            merged_count += 1
    
    if merged_count > 0:
        print(f"\n【合并小类别】已将 {merged_count} 个小类别样本合并到 other")
    
    # 重新统计合并后的类别数量
    class_counts = {}
    for row in csv_rows:
        action = row[1]
        class_counts[action] = class_counts.get(action, 0) + 1
    
    # 写入CSV文件
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["image_path", "action"]
        for i in range(33):
            header += [f"x{i}", f"y{i}"]
        writer.writerow(header)
        writer.writerows(csv_rows)
    
    # 输出每类样本统计数量
    print(f"\n数据集构建完成！标注文件保存至：{output_csv}")
    print(f"成功处理 {len(csv_rows)} 张图片")
    print("\n=== 每类样本统计 ===")
    for cls in sorted(class_counts.keys()):
        print(f"{cls}: {class_counts[cls]} 张")
    
    # 计算比例
    total = sum(class_counts.values())
    print("\n=== 类别比例 ===")
    for cls in sorted(class_counts.keys()):
        ratio = class_counts[cls] / total * 100
        print(f"{cls}: {ratio:.2f}%")

if __name__ == "__main__":
    import numpy as np
    ROOT_FOLDER = r"C:\Users\Asus\Desktop\human pose\pose image"
    build_local_pose_dataset(dataset_root=ROOT_FOLDER, max_other_samples=1000)
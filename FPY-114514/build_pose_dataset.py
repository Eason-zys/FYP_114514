import os
import cv2
import mediapipe as mp
import pandas as pd
from tqdm import tqdm
#使用 pip install opencv-python mediapipe pandas tqdm 下载支持包
def build_local_pose_dataset(dataset_root, output_csv="pose_dataset.csv"):
    """
    本地提取姿态数据集关键点，生成CSV训练文件
    :param dataset_root: 本地数据集根目录（内部包含按动作命名的子文件夹）
    :param output_csv: 输出的CSV文件名
    """
    # 初始化MediaPipe姿态模型（和项目完全一致的33点标准）
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5
    )

    data_list = []
    print(f"=== 开始处理【本地】图片数据集: {dataset_root} ===")

    # 获取所有动作分类文件夹（文件夹名=标签）
    action_labels = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))]

    if not action_labels:
        print("❌ 错误：数据集根目录下没有找到分类文件夹！")
        return

    # 遍历每个动作分类
    for action_label in action_labels:
        action_path = os.path.join(dataset_root, action_label)
        # 支持的图片格式
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        image_files = [f for f in os.listdir(action_path) if f.lower().endswith(image_extensions)]

        print(f"\n正在提取动作: [{action_label}] | 图片数量: {len(image_files)}")

        # 遍历图片，显示进度条
        for img_name in tqdm(image_files, desc=f"处理 {action_label}"):
            img_path = os.path.join(action_path, img_name)

            # 读取图片
            img = cv2.imread(img_path)
            if img is None:
                continue

            # 转换为RGB（MediaPipe要求）
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = pose.process(img_rgb)

            # 提取33个关键点坐标 (x,y,z)
            if results.pose_landmarks:
                row_data = []
                for lm in results.pose_landmarks.landmark:
                    row_data.extend([lm.x, lm.y, lm.z])

                # 最后添加标签（文件夹名）
                row_data.append(action_label)
                data_list.append(row_data)

    # 关闭模型释放资源
    pose.close()

    # 构建CSV列名
    columns = []
    for i in range(33):
        columns.extend([f'x{i}', f'y{i}', f'z{i}'])
    columns.append('label')

    # 保存为CSV文件
    df = pd.DataFrame(data_list, columns=columns)
    df.to_csv(output_csv, index=False, encoding='utf-8')

    # 打印结果
    print(f"\n=== ✅ 数据集提取完成 ===")
    print(f"有效数据条数: {len(df)}")
    print(f"文件已保存至: {os.path.abspath(output_csv)}")
    print(f"\n数据分类统计：")
    print(df['label'].value_counts())

# ====================== 【用户仅需修改这里】 ======================
# 1. 把这里改成你的【本地数据集根目录】
# 文件夹结构要求：
# 你的数据集根目录/
# ├─ 深蹲/
# │   ├─ 1.jpg
# │   ├─ 2.png
# ├─ 站立/
# ├─ 举手/
# └─ 其他动作/
# ================================================================
LOCAL_DATASET_PATH = r"D:\FYP\fitness_dataset"  # 👈 改成你自己的本地路径

# 运行提取
if __name__ == "__main__":
    if os.path.exists(LOCAL_DATASET_PATH):
        build_local_pose_dataset(LOCAL_DATASET_PATH)
    else:
        print(f"❌ 错误：找不到路径 {LOCAL_DATASET_PATH}，请检查路径是否正确！")
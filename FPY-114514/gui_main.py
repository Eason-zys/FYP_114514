import customtkinter as ctk
import cv2
from PIL import Image, ImageFont, ImageDraw
import time
import numpy as np
from PoseModule import PoseDetector
from deep_pose_detector import DeepPoseDetector

# ====================== 全局配色 ======================
COLOR_ROOT_DEEP = "#07070c"
COLOR_WRAPPER_BG = "#0b0b13"
COLOR_CARD_MAIN = "#16161f"
COLOR_CARD_INNER = "#1e1e26"
COLOR_INPUT_BG = "#252530"

COLOR_BORDER_OUT = "#2d2d3b"
COLOR_BORDER_IN = "#1f1f29"
COLOR_DIVIDER = "#23232f"

COLOR_PRIMARY = "#00f5a7"
COLOR_PRIMARY_HOVER = "#00d992"
COLOR_PRIMARY_DIM = "#006e4e"
COLOR_ACCENT_GOLD = "#ffcb47"
COLOR_DANGER = "#ff5c5c"
COLOR_DANGER_HOVER = "#e04848"

COLOR_TEXT_TITLE = "#ffffff"
COLOR_TEXT_NORMAL = "#d0d0dc"
COLOR_TEXT_SECOND = "#888898"
COLOR_TEXT_TIP = "#5a5a6a"
COLOR_TEXT_DISABLE = "#3c3c4a"

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# ====================== 工具函数 ======================
def cv2_put_chinese(img, text, position, font_size=48, color=(255, 203, 71)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("msyh.ttc", font_size)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def classify_pose(lmList):
    if len(lmList) < 10:
        return "检测不完整", (255, 87, 87)
    left_shoulder, right_shoulder = lmList[11], lmList[12]
    left_elbow, right_elbow = lmList[13], lmList[14]
    left_wrist, right_wrist = lmList[15], lmList[16]
    left_hip, right_hip = lmList[23], lmList[24]

    ls_x, ls_y = left_shoulder[1], left_shoulder[2]
    rs_x, rs_y = right_shoulder[1], right_shoulder[2]
    shoulder_width = abs(rs_x - ls_x)
    if shoulder_width < 15:
        return "检测不完整", (255, 87, 87)

    if left_wrist[2] < ls_y - shoulder_width * 0.2 and right_wrist[2] < rs_y - shoulder_width * 0.2:
        return "双手高举", (0, 245, 167)
    if (abs(left_wrist[2]-ls_y) + abs(right_wrist[2]-rs_y)) < shoulder_width * 0.4 \
            and abs(right_wrist[1]-left_wrist[1]) > shoulder_width * 1.6:
        return "T字站姿", (0, 245, 167)
    elbow_out = (left_elbow[1] > ls_x + shoulder_width*0.1) and (right_elbow[1] < rs_x - shoulder_width*0.1)
    wrist_at_waist = (left_wrist[2] > ls_y + shoulder_width*0.3) and (left_wrist[2] < left_hip[2]) \
                      and (right_wrist[2] > rs_y + shoulder_width*0.3) and (right_wrist[2] < right_hip[2])
    wrist_near_hip = abs(left_wrist[1]-left_hip[1]) < shoulder_width*0.5 \
                      and abs(right_wrist[1]-right_hip[1]) < shoulder_width*0.5
    if elbow_out and wrist_at_waist and wrist_near_hip:
        return "双手叉腰", (255, 102, 178)
    return "站立状态", (255, 203, 71)

# ====================== 主应用类 ======================
class FYPFitnessApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("FYP 智能姿态监测系统")
        self.geometry("1560x900")
        self.resizable(False, False)
        self.configure(fg_color=COLOR_ROOT_DEEP)

        # 运行状态变量
        self.detector = None
        self.cap = None
        self.is_running = False
        self.pTime = 0
        self.count = 0
        self.direction = 0
        self.breath_state = True

        self.setup_ui()
        self.status_breath_animation()

    def setup_ui(self):
        # 全局画布背景
        self.root_canvas = ctk.CTkFrame(self, fg_color=COLOR_WRAPPER_BG, corner_radius=0)
        self.root_canvas.pack(fill="both", expand=True, padx=0, pady=0)

        # ========== 左侧控制悬浮岛 ==========
        self.left_pad = ctk.CTkFrame(self.root_canvas, fg_color=COLOR_WRAPPER_BG)
        self.left_pad.pack(side="left", fill="y", padx=(40, 16), pady=40)
        self.left_pad.pack_propagate(False)
        self.left_pad.configure(width=380)

        # 主卡片（外边框+悬浮感）
        self.sidebar_card = ctk.CTkFrame(
            self.left_pad, fg_color=COLOR_CARD_MAIN, corner_radius=28,
            border_width=1, border_color=COLOR_BORDER_OUT
        )
        self.sidebar_card.pack(fill="both", expand=True, padx=2, pady=2)

        # 内容容器（统一内边距）
        self.sidebar_content = ctk.CTkFrame(self.sidebar_card, fg_color="transparent")
        self.sidebar_content.pack(fill="both", expand=True, padx=28, pady=32)

        # --- 1. 品牌标题区 ---
        self.title_area = ctk.CTkFrame(self.sidebar_content, fg_color="transparent")
        self.title_area.pack(fill="x", pady=(0, 28))

        self.title_row = ctk.CTkFrame(self.title_area, fg_color="transparent")
        self.title_row.pack(fill="x")

        # 图标衬底
        self.icon_bg = ctk.CTkFrame(
            self.title_row, fg_color="#1e1e2a", width=52, height=52, corner_radius=14,
            border_width=1, border_color=COLOR_BORDER_IN
        )
        self.icon_bg.pack(side="left", padx=(0, 14))
        self.icon_bg.pack_propagate(False)
        self.title_icon = ctk.CTkLabel(
            self.icon_bg, text="🧍", font=("Microsoft YaHei", 28), text_color=COLOR_PRIMARY
        )
        self.title_icon.pack(expand=True)

        self.title_text = ctk.CTkLabel(
            self.title_row, text="姿态监测系统",
            font=("Microsoft YaHei", 26, "bold"), text_color=COLOR_TEXT_TITLE
        )
        self.title_text.pack(side="left", pady=(3, 0))

        self.subtitle = ctk.CTkLabel(
            self.title_area, text="MediaPipe · 实时轻量引擎",
            font=("Microsoft YaHei", 12), text_color=COLOR_PRIMARY
        )
        self.subtitle.pack(anchor="w", padx=2, pady=(10, 0))

        self.divider_line = ctk.CTkFrame(
            self.title_area, height=2, corner_radius=2, fg_color=COLOR_PRIMARY_DIM
        )
        self.divider_line.pack(fill="x", pady=(20, 0))

        # --- 2. 功能模式选择 ---
        self.mode_panel = ctk.CTkFrame(
            self.sidebar_content, fg_color=COLOR_CARD_INNER, corner_radius=18,
            border_width=1, border_color=COLOR_BORDER_IN
        )
        self.mode_panel.pack(fill="x", pady=(0, 16))

        self.mode_header = ctk.CTkLabel(
            self.mode_panel, text="⚙️  功能模式",
            font=("Microsoft YaHei", 14, "bold"), text_color=COLOR_TEXT_NORMAL
        )
        self.mode_header.pack(anchor="w", padx=20, pady=(18, 12))

        self.mode_selector = ctk.CTkOptionMenu(
            self.mode_panel, values=["深蹲计数", "姿态分类"], height=48, corner_radius=12,
            fg_color=COLOR_INPUT_BG, button_color=COLOR_INPUT_BG, button_hover_color=COLOR_BORDER_OUT,
            dropdown_fg_color=COLOR_CARD_INNER, dropdown_hover_color=COLOR_INPUT_BG,
            dropdown_text_color=COLOR_TEXT_NORMAL, font=("Microsoft YaHei", 13), text_color=COLOR_TEXT_NORMAL
        )
        self.mode_selector.pack(fill="x", padx=20, pady=(0, 18))

        # --- 3. 检测模型选择 ---
        self.model_panel = ctk.CTkFrame(
            self.sidebar_content, fg_color=COLOR_CARD_INNER, corner_radius=18,
            border_width=1, border_color=COLOR_BORDER_IN
        )
        self.model_panel.pack(fill="x", pady=(0, 24))

        self.model_header = ctk.CTkLabel(
            self.model_panel, text="🧠  检测模型",
            font=("Microsoft YaHei", 14, "bold"), text_color=COLOR_TEXT_NORMAL
        )
        self.model_header.pack(anchor="w", padx=20, pady=(18, 12))

        self.model_selector = ctk.CTkOptionMenu(
            self.model_panel, values=["MediaPipe轻量模型", "深度学习姿态模型"], height=48, corner_radius=12,
            fg_color=COLOR_INPUT_BG, button_color=COLOR_INPUT_BG, button_hover_color=COLOR_BORDER_OUT,
            dropdown_fg_color=COLOR_CARD_INNER, dropdown_hover_color=COLOR_INPUT_BG,
            dropdown_text_color=COLOR_TEXT_NORMAL, font=("Microsoft YaHei", 13), text_color=COLOR_TEXT_NORMAL
        )
        self.model_selector.pack(fill="x", padx=20, pady=(0, 18))

        # --- 4. 操作按钮组（左右并排布局） ---
        self.btn_group = ctk.CTkFrame(self.sidebar_content, fg_color="transparent")
        self.btn_group.pack(fill="x", pady=(0, 24))
        # 两列等宽分配
        self.btn_group.grid_columnconfigure(0, weight=1)
        self.btn_group.grid_columnconfigure(1, weight=1)

        self.btn_start = ctk.CTkButton(
            self.btn_group, text="▶  启动", height=52, corner_radius=14,
            fg_color=COLOR_PRIMARY, hover_color=COLOR_PRIMARY_HOVER, text_color="#000000",
            font=("Microsoft YaHei", 14, "bold"), command=self.start_camera
        )
        self.btn_start.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.btn_stop = ctk.CTkButton(
            self.btn_group, text="⏹  停止", height=52, corner_radius=14,
            fg_color="transparent", hover_color="#2a1616", border_width=2, border_color=COLOR_DANGER,
            text_color=COLOR_DANGER, font=("Microsoft YaHei", 14, "bold"),
            command=self.stop_camera, state="disabled", text_color_disabled=COLOR_TEXT_DISABLE
        )
        self.btn_stop.grid(row=0, column=1, sticky="ew", padx=(8, 0))

        # 分割线
        self.split_line = ctk.CTkFrame(self.sidebar_content, height=1, fg_color=COLOR_DIVIDER)
        self.split_line.pack(fill="x", pady=(0, 24))

        # --- 5. 数据仪表盘 ---
        # FPS 卡片
        self.fps_card = ctk.CTkFrame(
            self.sidebar_content, fg_color=COLOR_CARD_INNER, corner_radius=18,
            border_width=1, border_color=COLOR_BORDER_IN
        )
        self.fps_card.pack(fill="x", pady=(0, 16))

        self.fps_label = ctk.CTkLabel(
            self.fps_card, text="📊  实时帧率",
            font=("Microsoft YaHei", 12), text_color=COLOR_TEXT_SECOND
        )
        self.fps_label.pack(anchor="w", padx=20, pady=(16, 6))

        self.fps_value = ctk.CTkLabel(
            self.fps_card, text="0 FPS",
            font=("Microsoft YaHei", 24, "bold"), text_color=COLOR_PRIMARY
        )
        self.fps_value.pack(anchor="w", padx=20, pady=(0, 16))

        # 结果卡片
        self.result_card = ctk.CTkFrame(
            self.sidebar_content, fg_color=COLOR_CARD_INNER, corner_radius=18,
            border_width=1, border_color=COLOR_BORDER_IN
        )
        self.result_card.pack(fill="x")

        self.result_label = ctk.CTkLabel(
            self.result_card, text="🏃  运动计数",
            font=("Microsoft YaHei", 12), text_color=COLOR_TEXT_SECOND
        )
        self.result_label.pack(anchor="w", padx=20, pady=(16, 6))

        self.result_value = ctk.CTkLabel(
            self.result_card, text="0 次",
            font=("Microsoft YaHei", 24, "bold"), text_color=COLOR_ACCENT_GOLD
        )
        self.result_value.pack(anchor="w", padx=20, pady=(0, 16))

        # ========== 右侧视频监测岛 ==========
        self.right_pad = ctk.CTkFrame(self.root_canvas, fg_color=COLOR_WRAPPER_BG)
        self.right_pad.pack(side="right", fill="both", expand=True, padx=(16, 40), pady=40)

        self.view_card = ctk.CTkFrame(
            self.right_pad, fg_color=COLOR_CARD_MAIN, corner_radius=28,
            border_width=1, border_color=COLOR_BORDER_OUT
        )
        self.view_card.pack(fill="both", expand=True, padx=2, pady=2)

        # 顶部标题栏
        self.view_header = ctk.CTkFrame(self.view_card, fg_color="transparent", height=64)
        self.view_header.pack(fill="x", padx=28, pady=(24, 0))
        self.view_header.pack_propagate(False)

        self.view_title = ctk.CTkLabel(
            self.view_header, text="🎥  实时检测画面",
            font=("Microsoft YaHei", 16, "bold"), text_color=COLOR_TEXT_NORMAL
        )
        self.view_title.pack(side="left", pady=(2, 0))

        # 右上角状态
        self.status_wrap = ctk.CTkFrame(self.view_header, fg_color="transparent")
        self.status_wrap.pack(side="right")
        self.status_dot = ctk.CTkLabel(
            self.status_wrap, text="●", font=("Microsoft YaHei", 18), text_color=COLOR_TEXT_TIP
        )
        self.status_dot.pack(side="left", padx=(0, 8))
        self.status_text = ctk.CTkLabel(
            self.status_wrap, text="待机中", font=("Microsoft YaHei", 14), text_color=COLOR_TEXT_SECOND
        )
        self.status_text.pack(side="left", pady=(1, 0))

        self.view_divider = ctk.CTkFrame(self.view_card, height=1, fg_color=COLOR_DIVIDER)
        self.view_divider.pack(fill="x", padx=28, pady=(20, 0))

        # 视频外框
        self.video_outer = ctk.CTkFrame(
            self.view_card, fg_color="#000000", corner_radius=20,
            border_width=2, border_color=COLOR_BORDER_IN
        )
        self.video_outer.pack(fill="both", expand=True, padx=28, pady=(0, 24))

        # 视频画面
        self.video_label = ctk.CTkLabel(
            self.video_outer, text="\n\n📷  系统待机\n\n点击左侧「启动摄像头」开始检测\n\n",
            font=("Microsoft YaHei", 14), text_color=COLOR_TEXT_TIP
        )
        self.video_label.pack(fill="both", expand=True)

        # 科技感四角装饰
        corner_size = 22
        border_w = 3
        # 左上
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=corner_size, height=border_w).place(x=18, y=18)
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=border_w, height=corner_size).place(x=18, y=18)
        # 右上
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=corner_size, height=border_w).place(relx=1.0, x=-18, y=18, anchor="ne")
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=border_w, height=corner_size).place(relx=1.0, x=-18, y=18, anchor="ne")
        # 左下
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=corner_size, height=border_w).place(x=18, rely=1.0, y=-18, anchor="sw")
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=border_w, height=corner_size).place(x=18, rely=1.0, y=-18, anchor="sw")
        # 右下
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=corner_size, height=border_w).place(relx=1.0, x=-18, rely=1.0, y=-18, anchor="se")
        ctk.CTkFrame(self.video_outer, fg_color=COLOR_PRIMARY_DIM, width=border_w, height=corner_size).place(relx=1.0, x=-18, rely=1.0, y=-18, anchor="se")

    # ====================== 呼吸动画 ======================
    def status_breath_animation(self):
        if self.is_running:
            if self.breath_state:
                self.status_dot.configure(text_color=COLOR_PRIMARY)
                self.video_outer.configure(border_color=COLOR_PRIMARY)
                # 四角装饰同步高亮
                for child in self.video_outer.winfo_children():
                    if "ctkframe" in str(type(child)).lower() and child.cget("fg_color") == COLOR_PRIMARY_DIM:
                        child.configure(fg_color=COLOR_PRIMARY)
            else:
                self.status_dot.configure(text_color=COLOR_PRIMARY_DIM)
                self.video_outer.configure(border_color=COLOR_PRIMARY_DIM)
                for child in self.video_outer.winfo_children():
                    if "ctkframe" in str(type(child)).lower() and child.cget("fg_color") == COLOR_PRIMARY:
                        child.configure(fg_color=COLOR_PRIMARY_DIM)
            self.breath_state = not self.breath_state
        else:
            self.status_dot.configure(text_color=COLOR_TEXT_TIP)
            self.video_outer.configure(border_color=COLOR_BORDER_IN)
        self.after(1000, self.status_breath_animation)

    # ====================== 模型初始化接口 ======================
    def init_detector(self, model_name):
        if model_name == "MediaPipe轻量模型":
            detector = PoseDetector(
                complexity=0, smooth_window=5, visibility_threshold=0.5,
                detectionCon=0.7, trackCon=0.7
            )
            # 给MediaPipe也绑定统一接口，保持调用一致
            def media_pipe_pose_result():
                if len(detector.lmList) < 10:
                    return "检测不完整", (255, 87, 87)
                return classify_pose(detector.lmList)
            detector.get_pose_result = media_pipe_pose_result
            detector.release = lambda: detector.pose.close()
            print("✅ MediaPipe轻量模型初始化成功")
            return detector
        
        elif model_name == "深度学习姿态模型":
            try:
                # 调用我们刚写的深度学习模型
                detector = DeepPoseDetector(
                    model_path="./best_mlp_model.pth"  # 确保模型文件和代码在同一目录
                )
                print("✅ 深度学习姿态模型初始化成功")
                return detector
            except Exception as e:
                print(f"❌ 深度学习模型加载失败：{e}")
                print("⚠️  自动回退到MediaPipe轻量模型")
                return self.init_detector("MediaPipe轻量模型")

        else:
            return self.init_detector("MediaPipe轻量模型")

    # ====================== 启动摄像头 ======================
    def start_camera(self):
        if not self.is_running:
            current_model = self.model_selector.get()
            try:
                self.detector = self.init_detector(current_model)
            except Exception as e:
                print(f"❌ 检测器初始化失败: {e}")
                return

            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.is_running = True
            self.count = 0
            self.direction = 0
            self.result_value.configure(text="0 次")
            self.result_label.configure(text="🏃  运动计数")

            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal")
            self.status_text.configure(text="运行中", text_color=COLOR_PRIMARY)

            time.sleep(0.4)
            self.update_frame()

    # ====================== 停止检测 ======================
    def stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()

        self.video_label.configure(
            image="", text="\n\n📷  系统待机\n\n点击左侧「启动摄像头」开始检测\n\n",
            text_color=COLOR_TEXT_TIP
        )
        self.fps_value.configure(text="0 FPS")

        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.status_text.configure(text="待机中", text_color=COLOR_TEXT_SECOND)

    # ====================== 画面更新 ======================
    def update_frame(self):
        if not self.is_running:
            return
        ret, img = self.cap.read()
        if ret:
            img = cv2.flip(img, 1)
            img = self.detector.findPose(img, draw=True)
            lmList = self.detector.findPosition(img, draw=False)
            current_mode = self.mode_selector.get()

            if current_mode == "深蹲计数" and len(lmList) > 10:
                knee_angle = self.detector.findAngle(img, 23, 25, 27, draw=True)
                percent = np.interp(knee_angle, (90, 170), (100, 0))
                h, w, _ = img.shape
                bar_x = w - 100
                bar_top = 140
                bar_bottom = h - 140

                cv2.rectangle(img, (bar_x, bar_top), (bar_x + 32, bar_bottom), (255, 203, 71), 2)
                bar_h = np.interp(knee_angle, (90, 170), (bar_bottom, bar_top))
                cv2.rectangle(img, (bar_x, int(bar_h)), (bar_x + 32, bar_bottom), (255, 203, 71), cv2.FILLED)

                if percent >= 95 and self.direction == 0:
                    self.count += 0.5
                    self.direction = 1
                if percent <= 5 and self.direction == 1:
                    self.count += 0.5
                    self.direction = 0
                self.result_value.configure(text=f"{int(self.count)} 次")

            elif current_mode == "姿态分类":
                # 统一调用模型的分类接口，自动适配MediaPipe/深度学习
                pose_name, pose_color = self.detector.get_pose_result()
                self.result_label.configure(text="🧍  当前姿态")
                self.result_value.configure(text=pose_name)
            else:
                self.result_label.configure(text="🏃  运动计数")

            # 计算帧率
            now_time = time.time()
            fps = 1 / (now_time - self.pTime) if (now_time - self.pTime) > 0 else 0
            self.pTime = now_time
            self.fps_value.configure(text=f"{int(fps)} FPS")

            # 渲染画面
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            pil_img = pil_img.resize((1040, 620), Image.Resampling.LANCZOS)
            self.current_frame = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(1040, 620))
            self.video_label.configure(image=self.current_frame, text="")

        self.after(15, self.update_frame)

    # ====================== 窗口关闭释放资源 ======================
    def on_closing(self):
        print("正在关闭程序，释放资源...")
        self.is_running = False
        self.update()
        time.sleep(0.15)
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.destroy()
        print("程序已安全退出")

if __name__ == "__main__":
    app = FYPFitnessApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
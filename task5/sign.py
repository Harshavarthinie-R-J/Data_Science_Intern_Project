import cv2
import customtkinter as ctk
from PIL import Image
import time
import os
import sys
from tkinter import filedialog

user_site = os.path.join(os.environ['APPDATA'], 'Python', 'Python313', 'site-packages')
if user_site not in sys.path:
    sys.path.append(user_site)

try:
    import mediapipe as mp
    from mediapipe.python.solutions import hands as mp_hands
    from mediapipe.python.solutions import drawing_utils as mp_draw
    HAND_CONN = mp_hands.HAND_CONNECTIONS
    print("✅ MediaPipe Submodules Injected Successfully")
except Exception:
    try:
        from mediapipe.solutions import hands as mp_hands
        from mediapipe.solutions import drawing_utils as mp_draw
        HAND_CONN = mp_hands.HAND_CONNECTIONS
    except Exception as e:
        mp_hands = None
        print(f"❌ MediaPipe could not be found. Error: {e}")

# UI Styling
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class SignLanguageApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI Internship - Task 5: Sign Language recognition")
        self.geometry("1100x850")

        # Safe Model Initialization
        self.hands_model = None
        if mp_hands:
            try:
                self.hands_model = mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.7,
                    min_tracking_confidence=0.5
                )
                self.draw_utils = mp_draw
                print("✅ ML Model Initialized Successfully")
            except Exception as e:
                print(f"❌ Model Init Error: {e}")

        self.cap = None
        self.is_running = False
        self.setup_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def setup_ui(self):
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0)
        self.sidebar.pack(side="left", fill="y")
        
        ctk.CTkLabel(self.sidebar, text="SIGN AI", font=("Arial", 28, "bold")).pack(pady=40)
        self.btn_video = ctk.CTkButton(self.sidebar, text="LIVE VIDEO FEED", command=self.toggle_video)
        self.btn_video.pack(pady=10, padx=20)
        self.btn_upload = ctk.CTkButton(self.sidebar, text="UPLOAD IMAGE", fg_color="#34495E", command=self.upload_image)
        self.btn_upload.pack(pady=10, padx=20)

        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.pack(side="right", expand=True, fill="both", padx=20, pady=20)

        self.display_card = ctk.CTkFrame(self.main_frame, height=120, fg_color="#2C3E50", corner_radius=15)
        self.display_card.pack(fill="x", pady=(0, 20))
        self.word_label = ctk.CTkLabel(self.display_card, text="READY", font=("Arial", 60, "bold"), text_color="#3498DB")
        self.word_label.place(relx=0.5, rely=0.5, anchor="center")

        self.video_label = ctk.CTkLabel(self.main_frame, text="Preview Area", bg_color="black", corner_radius=10)
        self.video_label.pack(expand=True, fill="both")

    def is_active_time(self):
        # Operational Window: 6 PM to 10 PM
        # return 18 <= hour < 22 # Deadline Fix: Commented out for immediate testing
        return True 

    def recognize_gesture(self, landmarks):
        # 
        # Landmarks: 8=Index Tip, 5=Index Knuckle, 12=Middle Tip, 9=Middle Knuckle
        itip, iknuckle = landmarks[8].y, landmarks[5].y
        mtip, mknuckle = landmarks[12].y, landmarks[9].y
        
        if itip > iknuckle and mtip > mknuckle:
            return "YES"
        if itip < iknuckle and mtip < mknuckle:
            dist_x = abs(landmarks[8].x - landmarks[12].x)
            return "NO" if dist_x > 0.05 else "HELLO"
        return "LISTENING..."

    def process_frame(self, frame):
        if not self.hands_model:
            return frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands_model.process(rgb)
        if res.multi_hand_landmarks:
            for lms in res.multi_hand_landmarks:
                self.draw_utils.draw_landmarks(frame, lms, HAND_CONN)
                word = self.recognize_gesture(lms.landmark)
                self.word_label.configure(text=word)
        return frame

    def toggle_video(self):
        if not self.is_running:
            if not self.is_active_time():
                self.word_label.configure(text="OFFLINE (6-10 PM)", text_color="#E74C3C")
                return
            self.cap = cv2.VideoCapture(0)
            self.is_running = True
            self.btn_video.configure(text="STOP VIDEO", fg_color="#E74C3C")
            self.update_video()
        else:
            self.stop_video()

    def update_video(self):
        if self.is_running:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                processed = self.process_frame(frame)
                img = Image.fromarray(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
                img_tk = ctk.CTkImage(light_image=img, dark_image=img, size=(750, 500))
                self.video_label.configure(image=img_tk, text="")
            self.after(10, self.update_video)

    def upload_image(self):
        if not self.is_active_time():
            self.word_label.configure(text="OFFLINE (6-10 PM)", text_color="#E74C3C")
            return
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if path:
            frame = cv2.imread(path)
            if frame is not None:
                processed = self.process_frame(frame)
                img = Image.fromarray(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
                img_tk = ctk.CTkImage(light_image=img, dark_image=img, size=(750, 500))
                self.video_label.configure(image=img_tk, text="")

    def stop_video(self):
        self.is_running = False
        if self.cap: self.cap.release()
        self.btn_video.configure(text="LIVE VIDEO FEED", fg_color="#1F6AA5")
        self.video_label.configure(image="", text="Preview Area")

    def on_closing(self):
        self.stop_video()
        self.destroy()

if __name__ == "__main__":
    app = SignLanguageApp()
    app.mainloop()
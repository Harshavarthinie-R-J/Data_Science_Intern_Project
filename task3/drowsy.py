import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
from deepface import DeepFace
from tkinter import messagebox, filedialog
import numpy as np

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class ModernDrowsinessApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Task3 - Intern Project")
        self.geometry("1100x700")

        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')
        self.cap = None
        self.age_cache = {}
        self.alert_triggered = False

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.nav_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.nav_frame.grid(row=0, column=0, sticky="nsew")
        
        self.nav_label = ctk.CTkLabel(self.nav_frame, text="Sleep Vs Awake DASHBOARD", font=ctk.CTkFont(size=20, weight="bold"))
        self.nav_label.pack(pady=30)

        self.btn_webcam = ctk.CTkButton(self.nav_frame, text="Launch Webcam", command=self.start_webcam)
        self.btn_webcam.pack(pady=10, padx=20)

        self.btn_image = ctk.CTkButton(self.nav_frame, text="Analyze Image", command=self.analyze_static_image)
        self.btn_image.pack(pady=10, padx=20)

        self.status_lbl = ctk.CTkLabel(self.nav_frame, text="System: Ready", text_color="gray")
        self.status_lbl.pack(side="bottom", pady=20)

        self.display_frame = ctk.CTkFrame(self, fg_color="black")
        self.display_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self.video_lbl = ctk.CTkLabel(self.display_frame, text="")
        self.video_lbl.pack(expand=True)

    def process_logic(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 6)
        
        sleep_count = 0
        current_ages = []

        for i, (x, y, w, h) in enumerate(faces):
            roi_gray = gray[y:y+h, x:x+w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 5)

            if len(eyes) == 0:
                sleep_count += 1
                color, status = (0, 0, 255), "SLEEPING" 
                if i not in self.age_cache:
                    try:
                        res = DeepFace.analyze(frame[y:y+h, x:x+w], actions=['age'], enforce_detection=False, silent=True)
                        self.age_cache[i] = int(res[0]['age'])
                    except: self.age_cache[i] = 22
                
                current_ages.append(self.age_cache[i])
                lbl = f"{status} | Age: {self.age_cache[i]}"
            else:
                color, status = (0, 255, 0), "AWAKE" 
                lbl = status

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            cv2.putText(frame, lbl, (x, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame, sleep_count, current_ages, len(faces)

    def start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        self.status_lbl.configure(text="System: LIVE", text_color="#1f538d")
        self.update_video()

    def update_video(self):
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                processed, s_count, ages, total = self.process_logic(frame)
                
                img = Image.fromarray(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
                img_tk = ctk.CTkImage(light_image=img, dark_image=img, size=(720, 480))
                self.video_lbl.configure(image=img_tk)
                if s_count > 0 and not self.alert_triggered:
                    self.alert_triggered = True
                    messagebox.showwarning("DROWSINESS ALERT", 
                        f"Warning! {s_count} person(s) detected as sleeping.\nEstimated Ages: {ages}")
                elif s_count == 0:
                    self.alert_triggered = False

            self.after(10, self.update_video)

    def analyze_static_image(self):
        path = filedialog.askopenfilename()
        if path:
            img = cv2.imread(path)
            processed, s_count, ages, total = self.process_logic(img)
            
            img_res = Image.fromarray(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
            img_tk = ctk.CTkImage(light_image=img_res, dark_image=img_res, size=(720, 480))
            self.video_lbl.configure(image=img_tk)
            
            messagebox.showinfo("Image Report", 
                f"Total People: {total}\nSleeping: {s_count}\nAges: {ages}")

if __name__ == "__main__":
    app = ModernDrowsinessApp()
    app.mainloop()
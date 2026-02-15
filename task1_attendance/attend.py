import cv2
import pandas as pd
import os
import customtkinter as ctk
from PIL import Image, ImageTk
from datetime import datetime
from deepface import DeepFace


ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class AttendanceSystemPro(ctk.CTk):
    def __init__(self, db_path):
        super().__init__()
        self.db_path = db_path
        self.title("AI Attendance & Emotion Dashboard")
        self.geometry("1100x750")
        
        self.all_students = [f.split('.')[0] for f in os.listdir(db_path) if f.endswith(('.jpg', '.png'))]
        self.records = {} 
        self.is_running = False
        
        
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.setup_ui()

    def setup_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        ctk.CTkLabel(self.sidebar, text="SMARTOPS AI", font=("Arial", 20, "bold")).pady=20
        self.btn_start = ctk.CTkButton(self.sidebar, text="START SESSION", command=self.start_camera)
        self.btn_start.pack(pady=10, padx=20)
        
        self.btn_stop = ctk.CTkButton(self.sidebar, text="STOP & SAVE", fg_color="#E74C3C", command=self.stop_session)
        self.btn_stop.pack(pady=10, padx=20)

        # Main View
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        # Stats
        self.stats_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.stats_frame.pack(fill="x", pady=10)
        self.lbl_present = self.create_stat(self.stats_frame, "Present", "0", "#2ECC71")
        self.lbl_total = self.create_stat(self.stats_frame, "Total", str(len(self.all_students)), "#3498DB")

        # Video
        self.video_label = ctk.CTkLabel(self.main_frame, text="", bg_color="black")
        self.video_label.pack(expand=True, fill="both", padx=10, pady=10)

        # Log
        self.log_box = ctk.CTkTextbox(self.main_frame, height=120)
        self.log_box.pack(fill="x", pady=10)

    def create_stat(self, master, txt, val, clr):
        f = ctk.CTkFrame(master, width=150, height=80, border_width=2, border_color=clr)
        f.pack(side="left", padx=10)
        ctk.CTkLabel(f, text=txt).pack()
        v = ctk.CTkLabel(f, text=val, font=("Arial", 22, "bold"), text_color=clr)
        v.pack()
        return v

    def start_camera(self):
        now = datetime.now().time()
        start, end = datetime.strptime("09:30", "%H:%M").time(), datetime.strptime("10:00", "%H:%M").time()
        if not (start <= now <= end):
            self.log_box.insert("end", f" Window is 9:30-10:00. Current: {now.strftime('%H:%M')}\n")
            

        self.cap = cv2.VideoCapture(0)
        self.is_running = True
        self.update_loop()

    def update_loop(self):
        if self.is_running:
            ret, frame = self.cap.read()
            if ret:
                try:
                    # 1. Group Detection (Detect ALL faces first)
                    # Using RetinaFace for high accuracy in groups
                    faces = DeepFace.extract_faces(frame, detector_backend='retinaface', enforce_detection=False)
                    
                    for face in faces:
                        if face['confidence'] > 0.6:
                            x, y, w, h = face['facial_area']['x'], face['facial_area']['y'], face['facial_area']['w'], face['facial_area']['h']
                            
                            # 2. Recognition for this specific face
                            roi = frame[y:y+h, x:x+w]
                            results = DeepFace.find(roi, db_path=self.db_path, model_name='VGG-Face', enforce_detection=False, silent=True)
                            
                            if len(results) > 0 and not results[0].empty:
                                name = os.path.basename(results[0]['identity'][0]).split('.')[0]
                                
                                # 3. Emotion Analysis for this specific face
                                analysis = DeepFace.analyze(roi, actions=['emotion'], enforce_detection=False, silent=True)
                                current_emotion = analysis[0]['dominant_emotion']
                                
                                if name not in self.records:
                                    self.records[name] = {"emotions": [current_emotion], "time": datetime.now().strftime("%H:%M:%S")}
                                    self.log_box.insert("end", f"✅ {name} marked Present\n")
                                    self.lbl_present.configure(text=str(len(self.records)))
                                else:
                                    # Buffer emotions to improve accuracy over time
                                    self.records[name]["emotions"].append(current_emotion)

                                # UI Feedback
                                cv2.rectangle(frame, (x, y), (x+w, y+h), (46, 204, 113), 2)
                                cv2.putText(frame, f"{name}: {current_emotion}", (x, y-10), 0, 0.6, (46, 204, 113), 2)

                except Exception as e:
                    pass

                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img_tk = ctk.CTkImage(img, size=(700, 450))
                self.video_label.configure(image=img_tk)
                
            self.after(10, self.update_loop)

    def save_data(self):
        final_data = []
        for student in self.all_students:
            if student in self.records:
                emotions = self.records[student]["emotions"]
                final_emotion = max(set(emotions), key=emotions.count)
                final_data.append([student, "Present", final_emotion, self.records[student]["time"]])
            else:
                final_data.append([student, "Absent", "N/A", "N/A"])
        
        df = pd.DataFrame(final_data, columns=['Name', 'Status', 'Final Emotion', 'Time'])
        df.to_csv("attendance_results.csv", index=False)
        print("CSV Saved Successfully.")

    def stop_session(self):
        self.is_running = False
        if hasattr(self, 'cap'): self.cap.release()
        self.save_data()
        self.video_label.configure(image=None, text="Session Saved to CSV")

    def on_closing(self):
        self.stop_session()
        self.destroy()

if __name__ == "__main__":
    if not os.path.exists("students"): os.makedirs("students")
    app = AttendanceSystemPro("students")
    app.mainloop()
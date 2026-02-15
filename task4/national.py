import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
from deepface import DeepFace
from tkinter import filedialog, messagebox
import numpy as np

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class NationalityAI(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Task 4: Nationality & Emotion Detection System")
        self.geometry("1100x700")

        # --- Layout Grid ---
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- Sidebar ---
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        self.logo_label = ctk.CTkLabel(self.sidebar, text="NEURAL VISION", font=ctk.CTkFont(size=22, weight="bold"))
        self.logo_label.pack(pady=40)

        self.upload_btn = ctk.CTkButton(self.sidebar, text="Upload Image", height=40, command=self.process_image)
        self.upload_btn.pack(pady=20, padx=20)

        self.info_label = ctk.CTkLabel(self.sidebar, text="Supported Categories:\n• Indian\n• United States\n• African\n• Other Nationalities", 
                                       justify="left", font=ctk.CTkFont(size=12))
        self.info_label.pack(side="bottom", pady=20, padx=20)

        # --- Main Preview Area ---
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, padx=30, pady=30, sticky="nsew")

        self.preview_label = ctk.CTkLabel(self.main_frame, text="Please upload a portrait image to analyze", 
                                          fg_color="#2b2b2b", width=600, height=400, corner_radius=15)
        self.preview_label.pack(pady=(0, 20), fill="both", expand=True)

        # --- Result Section ---
        self.result_frame = ctk.CTkFrame(self.main_frame, height=200)
        self.result_frame.pack(fill="x", side="bottom")
        
        self.result_title = ctk.CTkLabel(self.result_frame, text="DETECTION SUMMARY", font=ctk.CTkFont(size=16, weight="bold"))
        self.result_title.pack(pady=(10, 5))

        self.result_text = ctk.CTkTextbox(self.result_frame, font=ctk.CTkFont(size=15), height=120, fg_color="transparent")
        self.result_text.pack(fill="both", padx=20, pady=(0, 10))

    def get_dress_color(self, frame):
        h, w, _ = frame.shape
        roi = frame[int(h*0.6):int(h*0.85), int(w*0.3):int(w*0.7)]
        avg_color = np.average(np.average(roi, axis=0), axis=0)
        b, g, r = avg_color
        
        if r > 160 and g < 120 and b < 120: return "Red"
        if b > 160 and r < 120 and g < 120: return "Blue"
        if g > 160 and r < 120 and b < 120: return "Green"
        if r > 200 and g > 200 and b > 200: return "White"
        if r < 50 and g < 50 and b < 50: return "Black"
        return "Multi-color/Neutral"

    def process_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
        if not file_path:
            return

        # Display Image Preview
        img = Image.open(file_path)
        img.thumbnail((800, 500))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
        self.preview_label.configure(image=ctk_img, text="")

        self.result_text.delete("1.0", "end")
        self.result_text.insert("end", "Analyzing... please wait...")
        self.update()

        try:
            # DeepFace Analysis
            objs = DeepFace.analyze(img_path=file_path, actions=['age', 'race', 'emotion'], enforce_detection=False)
            res = objs[0]
            
            race = res['dominant_race'].lower()
            emotion = res['dominant_emotion']
            age = res['age']
            
            frame = cv2.imread(file_path)
            dress_color = self.get_dress_color(frame)

            summary = ""
            
            # 1. Indian
            if "indian" in race:
                summary = f"• Nationality: Indian\n• Emotion: {emotion}\n• Age: {age}\n• Dress Colour: {dress_color}"
            
            # 2. United States (Mapped from White)
            elif "white" in race:
                summary = f"• Nationality: United States\n• Emotion: {emotion}\n• Age: {age}"
            
            # 3. African (Mapped from Black)
            elif "black" in race:
                summary = f"• Nationality: African\n• Emotion: {emotion}\n• Dress Colour: {dress_color}"
            
            # 4. Other Nationalities (Asian, Latino, Middle Eastern, etc.)
            else:
                summary = f"• Nationality: {race.capitalize()}\n• Emotion: {emotion}"

            self.result_text.delete("1.0", "end")
            self.result_text.insert("end", summary)

        except Exception as e:
            messagebox.showerror("Error", f"Could not analyze image: {str(e)}")
            self.result_text.delete("1.0", "end")

if __name__ == "__main__":
    app = NationalityAI()
    app.mainloop()
import cv2
import customtkinter as ctk
from PIL import Image
from ultralytics import YOLO
from tkinter import filedialog
import numpy as np


ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class TrafficAnalyticsSystem(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Neural Traffic Analyzer - Task 6")
        self.geometry("1300x900")

        self.model = YOLO('yolov8n.pt') 

        # --- Dashboard Layout ---
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        ctk.CTkLabel(self.sidebar, text="TRAFFIC DASHBOARD", font=("Roboto", 24, "bold")).pack(pady=30)
        
        self.btn_upload = ctk.CTkButton(self.sidebar, text="UPLOAD IMAGE", height=45, command=self.analyze_traffic)
        self.btn_upload.pack(pady=20, padx=20)

        # Metric Cards
        self.card_total = self.create_metric_card("TOTAL VEHICLES", "0", "#1f538d")
        self.card_blue = self.create_metric_card("BLUE VEHICLES", "0", "#d32f2f") # Required Red Theme
        self.card_other = self.create_metric_card("OTHER VEHICLES", "0", "#1976d2") # Required Blue Theme
        self.card_people = self.create_metric_card("PEOPLE COUNT", "0", "#388e3c")

        # Main View
        self.main_view = ctk.CTkFrame(self, fg_color="#101010", corner_radius=15)
        self.main_view.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        self.display_label = ctk.CTkLabel(self.main_view, text="Awaiting Input Data...")
        self.display_label.pack(expand=True, fill="both")

    def create_metric_card(self, title, value, accent):
        card = ctk.CTkFrame(self.sidebar, height=100, border_width=2, border_color=accent)
        card.pack(fill="x", padx=20, pady=10)
        ctk.CTkLabel(card, text=title, font=("Roboto", 11, "bold"), text_color="gray").pack(pady=(10,0))
        lbl = ctk.CTkLabel(card, text=value, font=("Roboto", 32, "bold"))
        lbl.pack(pady=(0,10))
        return lbl

    def detect_is_blue(self, roi):
        """Corrected Logic: Broad HSV spectrum to catch all shades of Blue."""
        if roi.size == 0: return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        lower_blue = np.array([90, 60, 50])
        upper_blue = np.array([135, 255, 255])
        
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        blue_ratio = cv2.countNonZero(mask) / (roi.shape[0] * roi.shape[1])
        return blue_ratio > 0.12 
    def analyze_traffic(self):
        path = filedialog.askopenfilename()
        if not path: return
        
        img = cv2.imread(path)
        results = self.model(img)
        
        counts = {'total': 0, 'blue': 0, 'other': 0, 'people': 0}

        for r in results:
            for box in r.boxes:
                cls, (x1, y1, x2, y2) = int(box.cls[0]), map(int, box.xyxy[0])
                name = self.model.names[cls]

                if name == 'car' or name == 'truck' or name == 'bus':
                    counts['total'] += 1
                    crop = img[y1:y2, x1:x2]
                    
                    if self.detect_is_blue(crop):
                        counts['blue'] += 1
                        # TASK REQUIREMENT: Blue Car -> Red Rectangle
                        color, text = (0, 0, 255), "BLUE COLOR" 
                    else:
                        counts['other'] += 1
                        # TASK REQUIREMENT: Other Car -> Blue Rectangle
                        color, text = (255, 0, 0), "OTHER COLOR"

                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                    # Text hovering above the box
                    cv2.putText(img, text, (x1, y1 - 12), cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 2)

                elif name == 'person':
                    counts['people'] += 1
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        self.card_total.configure(text=str(counts['total']))
        self.card_blue.configure(text=str(counts['blue']))
        self.card_other.configure(text=str(counts['other']))
        self.card_people.configure(text=str(counts['people']))

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ctk_img = ctk.CTkImage(Image.fromarray(img_rgb), size=(850, 550))
        self.display_label.configure(image=ctk_img, text="")

if __name__ == "__main__":
    app = TrafficAnalyticsSystem()
    app.mainloop()
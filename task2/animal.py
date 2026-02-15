import cv2
import customtkinter as ctk
from PIL import Image
from inference_sdk import InferenceHTTPClient
from tkinter import filedialog, messagebox
import numpy as np

class AnimalAIApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Task 2: AI Animal Detection")
        self.geometry("1100x750")

       
        self.api_key = "QyUDg9i0r07uCSwTLS4J" 
        
        self.workspace = "datascience-htwx1" 
        
        self.workflow_id = "detect-and-classify"
        
        self.client = InferenceHTTPClient(
            api_url="https://detect.roboflow.com", 
            api_key=self.api_key
        )

        self.view_lbl = ctk.CTkLabel(self, text="Upload Image to Start")
        self.view_lbl.pack(expand=True)
        self.btn = ctk.CTkButton(self, text="Analyze Image", command=self.process_image)
        self.btn.pack(pady=20)

    def process_image(self):
        path = filedialog.askopenfilename()
        if not path: return

        try:
            # Running the workflow through the Roboflow Cloud
            result = self.client.run_workflow(
                workspace_name=self.workspace,
                workflow_id=self.workflow_id,
                images={"image": path}
            )

            # --- ROBUST ERROR CHECKING ---
            # result[0] should be a dictionary containing 'output_image'
            if isinstance(result, list) and len(result) > 0 and 'output_image' in result[0]:
                img_data = result[0]['output_image']
                
                # Verify we received a valid image array before using OpenCV
                if isinstance(img_data, np.ndarray):
                    rgb = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    ctk_img = ctk.CTkImage(light_image=pil_img, size=(800, 500))
                    self.view_lbl.configure(image=ctk_img, text="")
                    
                    # Optional: Extract species name for a success message
                    preds = result[0].get('predictions', [])
                    if preds:
                        messagebox.showinfo("Success", f"Detected {len(preds)} animals!")
                else:
                    messagebox.showerror("Format Error", "Received data, but it is not a valid image format.")
            else:
                # If the API returned a string error instead of image data
                messagebox.showerror("Roboflow Error", f"Server Response: {result}")

        except Exception as e:
            messagebox.showerror("Connection Failed", f"Check your Workspace ID and API Key!\n\nError: {e}")

if __name__ == "__main__":
    app = AnimalAIApp()
    app.mainloop()
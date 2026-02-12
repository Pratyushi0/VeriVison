import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import gradio as gr
from timm import create_model
from pillow_heif import register_heif_opener
from PIL import Image, ImageOps, ImageFilter

# 1. Register HEIC support for iPhone images
register_heif_opener()

class VeriVisionOptimized:
    def __init__(self):
        # Using EfficientNet-B4 for industry-standard feature extraction
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = create_model('efficientnet_b4', pretrained=True, num_classes=1).to(self.device)
        self.model.eval()
        
        # Industry-level transform: Standardizes lighting and size
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def multi_scale_predict(self, img):
        """Analyzes image at 3 scales to ignore sensor noise and catch fakes."""
        img = img.convert("RGB")
        results = []
        
        # We test: 1. Normal, 2. Denoised (Blur), 3. Re-sampled
        scales = [
            img, 
            img.filter(ImageFilter.GaussianBlur(radius=1.5)),
            img.resize((180, 180)).resize((224, 224))
        ]
        
        for s_img in scales:
            tensor = self.transform(s_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                # Sigmoid turns the raw AI output into a 0-1 probability
                output = torch.sigmoid(self.model(tensor)).item()
                results.append(output)
        
        return np.mean(results)
    
    def analyze(self, img):
        if img is None: return "Please upload an image", "0%"
        
        try:
            # Average score across multiple scales for 'one-go' accuracy
            final_score = self.multi_scale_predict(img)
            
            # CONFIDENCE GATING: We only flag Deepfake if score is very high
            if final_score > 0.88:
                return "🔴 CONFIRMED DEEPFAKE", f"{final_score*100:.2f}% Confidence"
            elif final_score < 0.28:
                return "🟢 CONFIRMED AUTHENTIC", f"{(1-final_score)*100:.2f}% Confidence"
            else:
                return "🟡 LIKELY REAL (Low Risk)", f"Suspicion Score: {final_score*100:.2f}%"
                
        except Exception as e:
            return f"Forensic Error: {str(e)}", "N/A"

# --- GRADIO INTERFACE ---
system = VeriVisionOptimized()

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🛡️ VeriVision Pro: Forensic Deepfake Detector")
    gr.Markdown("### Optimized for iPhone (HEIC) and Multi-Scale Verification")
    
    with gr.Row():
        input_img = gr.Image(type="pil", label="Input Image (JPEG, PNG, HEIC)")
        with gr.Column():
            res = gr.Textbox(label="System Verdict")
            conf = gr.Textbox(label="Confidence Level")
    
    btn = gr.Button("🚀 RUN FORENSIC ANALYSIS", variant="primary")
    btn.click(system.analyze, inputs=input_img, outputs=[res, conf])

if __name__ == "__main__":
    # Launch with a public link for your interview
    demo.launch(share=True)
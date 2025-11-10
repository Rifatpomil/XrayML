import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
import os
from datetime import datetime

st.set_page_config(
    page_title="Medical X-ray Analysis System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        padding: 0rem 0rem;
    }
    
    .stApp {
        background-color: #f8f9fa;
    }
    
    h1 {
        color: #2c3e50;
        font-family: 'Arial', sans-serif;
        font-weight: 300;
        letter-spacing: -0.5px;
    }
    
    h2, h3 {
        color: #34495e;
        font-weight: 400;
    }
    
    [data-testid="metric-container"] {
        background-color: white;
        border: 1px solid #e0e0e0;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
    }
    
    .stButton > button {
        background-color: #3498db;
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: background-color 0.3s;
    }
    
    .stButton > button:hover {
        background-color: #2980b9;
    }
    
    [data-testid="stFileUploader"] {
        background-color: white;
        border: 2px dashed #cbd5e0;
        border-radius: 10px;
        padding: 20px;
    }
    
    .stAlert {
        border-radius: 8px;
        border-left: 4px solid;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, 2)
    
    if os.path.exists('model_checkpoint.pth'):
        try:
            checkpoint = torch.load('model_checkpoint.pth', map_location='cpu')
            model.load_state_dict(checkpoint)
            model.eval()
            return model, True
        except Exception as e:
            print(f"Error loading model: {e}")
            return model, False
    return model, False

def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)

def make_prediction(model, image_tensor):
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)
    
    class_names = ['Normal', 'Pneumonia']
    
    return {
        'prediction': class_names[predicted_class.item()],
        'confidence': confidence.item() * 100,
        'probabilities': {
            'Normal': probabilities[0][0].item() * 100,
            'Pneumonia': probabilities[0][1].item() * 100
        }
    }

def main():
    st.markdown("""
        <h1 style='text-align: center; margin-bottom: 0;'>
            Medical X-ray Analysis System
        </h1>
        <p style='text-align: center; color: #7f8c8d; margin-top: 0;'>
            Deep Learning-based Pneumonia Detection from Chest Radiographs
        </p>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    with st.sidebar:
        st.header("System Information")
        
        model, model_loaded = load_model()
        
        if model_loaded:
            st.success("Model Status: Operational")
        else:
            st.error("Model Status: Not Loaded")
        
        if os.path.exists('training_info.json'):
            with open('training_info.json', 'r') as f:
                training_info = json.load(f)
            
            st.subheader("Model Performance")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Accuracy", f"{training_info.get('best_accuracy', 0):.1f}%")
            with col2:
                st.metric("Epochs", training_info.get('epochs', 0))
            
            st.metric("Training Device", training_info.get('device', 'CPU').upper())
            st.metric("Training Samples", training_info.get('train_samples', 0))
        
        st.markdown("---")
        
        st.subheader("About")
        st.write("""
        This system uses a convolutional neural network (ResNet-18 architecture) 
        trained on chest X-ray images to detect pneumonia.
        
        **Important:** This is a demonstration system for educational purposes 
        and should not be used for actual medical diagnosis.
        """)
        
        st.caption(f"System accessed at: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.subheader("Input: Chest X-ray Image")
        
        uploaded_file = st.file_uploader(
            "Select a chest X-ray image file",
            type=['jpg', 'jpeg', 'png'],
            help="Supported formats: JPG, JPEG, PNG"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Chest X-ray", use_container_width=True)
            
            with st.expander("Image Information"):
                st.write(f"Filename: {uploaded_file.name}")
                st.write(f"Image Size: {image.size[0]} x {image.size[1]} pixels")
                st.write(f"File Size: {uploaded_file.size / 1024:.2f} KB")
    
    with col2:
        st.subheader("Analysis Results")
        
        if uploaded_file is not None:
            if st.button("Perform Analysis", type="primary", use_container_width=True):
                
                with st.spinner("Processing image..."):
                    image_tensor = preprocess_image(image)
                    results = make_prediction(model, image_tensor)
                
                st.markdown("### Diagnosis")
                
                if results['prediction'] == 'Pneumonia':
                    st.error(f"Finding: **{results['prediction']}**")
                    st.warning("""
                    Potential pneumonia detected. Please consult with a qualified 
                    healthcare professional for proper diagnosis and treatment.
                    """)
                else:
                    st.success(f"Finding: **{results['prediction']}**")
                    st.info("""
                    No signs of pneumonia detected in this X-ray. Regular monitoring 
                    and consultation with healthcare providers is still recommended.
                    """)
                
                st.markdown("### Confidence Score")
                st.progress(results['confidence'] / 100)
                st.write(f"Model Confidence: **{results['confidence']:.1f}%**")
                
                st.markdown("### Probability Distribution")
                
                prob_col1, prob_col2 = st.columns(2)
                
                with prob_col1:
                    normal_prob = results['probabilities']['Normal']
                    st.metric("Normal", f"{normal_prob:.1f}%")
                    st.progress(normal_prob / 100)
                
                with prob_col2:
                    pneumonia_prob = results['probabilities']['Pneumonia']
                    st.metric("Pneumonia", f"{pneumonia_prob:.1f}%")
                    st.progress(pneumonia_prob / 100)
                
                with st.expander("Technical Details"):
                    st.write("**Model Architecture:** ResNet-18")
                    st.write("**Input Size:** 224x224 pixels")
                    st.write("**Classes:** Binary (Normal/Pneumonia)")
                    st.write(f"**Processing Time:** < 1 second")
                    st.write(f"**Prediction Timestamp:** {datetime.now().strftime('%H:%M:%S')}")
        else:
            st.info("""
            Please upload a chest X-ray image to begin analysis.
            
            The system will:
            1. Preprocess the image
            2. Apply the trained neural network
            3. Generate prediction with confidence scores
            4. Display detailed results
            """)
    
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #95a5a6; padding: 20px;'>
            <small>
                Medical X-ray Analysis System | Research Prototype | 
                Not for Clinical Use<br>
                Developed for Machine Learning Research and Education
            </small>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
import os
import sys

# Ensure PyTorch backend is used (disable TensorFlow) - MUST be before any transformers import
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

# Block tensorflow import entirely to avoid broken installation issues
sys.modules['tensorflow'] = None

from flask import Flask, render_template, request, jsonify
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load BLIP model and processor
print("Loading BLIP model... This may take a moment on first run.")
try:
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base",
        torch_dtype=torch.float32
    )
    model.eval()  # Set model to evaluation mode
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    raise

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def generate_description(image_path):
    """Generate description for an image using BLIP model"""
    try:
        # Load and process image
        image = Image.open(image_path).convert('RGB')
        
        # Process image with BLIP processor (explicitly use PyTorch)
        inputs = processor(image, return_tensors="pt")
        
        # Move inputs to same device as model (CPU or GPU)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate caption
        with torch.no_grad():  # Disable gradient computation for inference
            out = model.generate(
                **inputs,
                max_length=50,
                num_beams=3,
                do_sample=False  # Deterministic generation
            )
        
        # Decode the generated caption
        description = processor.decode(out[0], skip_special_tokens=True)
        
        if not description or len(description.strip()) == 0:
            raise Exception("Generated description is empty")
        
        return description
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in generate_description: {error_details}")
        raise Exception(f"Error generating description: {str(e)}")

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/describe', methods=['POST'])
def describe_image():
    """Handle image upload and generate description"""
    try:
        # Check if file is present in request
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload PNG, JPG, JPEG, GIF, or WEBP'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Generate description
            description = generate_description(filepath)
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return jsonify({'description': description}), 200
        
        except Exception as e:
            # Clean up file even if processing fails
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)


# AI Image Description Generator

**CSC 472 - Artificial Intelligence Project**

A web application that uses deep learning to automatically generate natural language descriptions for uploaded images. Built with Flask and Hugging Face's BLIP (Bootstrapping Language-Image Pre-training) model.

## Project Overview

This project demonstrates the application of **Vision-Language Models** in AI. The system takes an image as input and produces a human-readable description of its contents using the BLIP model from Salesforce Research.

### Key AI Concepts Demonstrated

- **Deep Learning**: Uses transformer-based neural networks for image understanding
- **Computer Vision**: Processes and analyzes image content
- **Natural Language Generation**: Produces coherent text descriptions from visual input
- **Transfer Learning**: Leverages pre-trained models (BLIP) for image captioning

## Features

- Drag-and-drop or click-to-upload image interface
- AI-powered image description generation using BLIP model
- Real-time image preview before processing
- Modern, responsive web UI
- Support for multiple image formats (PNG, JPG, JPEG, GIF, WEBP)
- Error handling and user feedback

## Technology Stack

| Component | Technology |
|-----------|------------|
| Backend | Python, Flask |
| AI Model | BLIP (Salesforce/blip-image-captioning-base) |
| ML Framework | PyTorch, Hugging Face Transformers |
| Frontend | HTML5, CSS3, JavaScript |
| Image Processing | Pillow (PIL) |

## System Requirements

- Python 3.8 or higher
- 4GB+ RAM (for model inference)
- ~1GB disk space (for model download)
- Internet connection (first run only, to download model)

## Installation & Setup

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd AIProject
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** The first run will download the BLIP model (~990MB). This may take several minutes depending on your internet speed.

### Step 4: Run the Application

```bash
python app.py
```

### Step 5: Access the Web Interface

Open your browser and navigate to:
```
http://localhost:5000
```

## Usage Instructions

1. **Upload an Image**: Drag and drop an image onto the upload area, or click to browse files
2. **Preview**: The uploaded image will be displayed for confirmation
3. **Generate**: Click "Generate Description" to process the image
4. **View Result**: The AI-generated description appears below the image

## Project Structure

```
AIProject/
├── app.py                 # Flask backend with BLIP model integration
├── templates/
│   └── index.html         # Frontend HTML with JavaScript
├── static/
│   └── style.css          # CSS styling
├── uploads/               # Temporary image storage (auto-cleaned)
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## How It Works

### Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Browser   │────▶│ Flask Server│────▶│  BLIP Model │
│  (Frontend) │◀────│  (Backend)  │◀────│  (PyTorch)  │
└─────────────┘     └─────────────┘     └─────────────┘
      │                    │                    │
   Upload            Process &            Generate
   Image             Validate             Caption
```

### Process Flow

1. User uploads image via web interface
2. Flask server receives and validates the image
3. Image is preprocessed using BLIP processor
4. BLIP model generates caption using beam search
5. Caption is decoded and returned to user
6. Temporary image file is deleted

### Model Details

- **Model**: `Salesforce/blip-image-captioning-base`
- **Type**: Vision-Language Transformer
- **Parameters**: ~385 million
- **Inference**: Beam search with 3 beams, max 50 tokens

## Dependencies

```
Flask==3.0.0
transformers==4.35.0
torch==2.1.0
Pillow==10.1.0
werkzeug==3.0.1
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Model download slow | Wait patiently; it's ~990MB |
| Out of memory | Close other applications; need 4GB+ RAM |
| Port 5000 in use | Change port in `app.py` or kill existing process |
| TensorFlow errors | The app blocks TensorFlow; restart the server |

## Future Improvements

- Add support for batch image processing
- Implement image-to-text with custom prompts
- Add visual question answering (VQA) capability
- Deploy to cloud platform (AWS/GCP/Heroku)

## References

- [BLIP: Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2201.12086)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Salesforce BLIP Model](https://huggingface.co/Salesforce/blip-image-captioning-base)

## Author

CSC 472 - Artificial Intelligence Course Project

## License

This project is for educational purposes only.

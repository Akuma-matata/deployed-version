# Gut Microbiome Disease Classification System

A comprehensive full-stack application for classifying diseases from gut microbiome data and GI medical images using deep learning.

## 🌟 Features

### Text Model (Microbiome Analysis)
- **Two-stage hierarchical classification**
  - Stage 1: Binary classification (Healthy vs Diseased)
  - Stage 2: Multi-class classification (10 diseases)
- **Diseases Detected:**
  - COVID-19
  - Colorectal Neoplasms
  - Crohn's Disease
  - Diabetes
  - IBS (Irritable Bowel Syndrome)
  - Kidney Failure
  - Parkinson's Disease
  - Ulcerative Colitis
  - Cystic Fibrosis
  - NAFLD (Non-Alcoholic Fatty Liver Disease)

### Image Model (GI Disease Image Analysis)
- **Binary classification:** Normal vs Diseased tissue
- **Multi-class disease classification:**
  - Esophagitis
  - Polyps
  - Ulcerative Colitis
- **Multi-preprocessing ensemble** for improved accuracy

## 📁 Project Structure

```
Deployment/
├── deployment_artifacts/           # Model weights and configurations
│   ├── model_stage1_binary.pth    # Text model - Stage 1
│   ├── model_stage2_multiclass.pth# Text model - Stage 2
│   ├── image_identification.pth   # Image binary classifier
│   ├── image_classfication.pth    # Image disease classifier
│   ├── scaler.pkl                 # Feature scaler
│   ├── feature_selector.pkl       # Feature selector
│   ├── label_encoder.pkl          # Label encoder
│   ├── class_metadata.json        # Class information
│   ├── model_config.json          # Model architecture config
│   ├── feature_info.json          # Feature information
│   ├── thresholds.json            # Prediction thresholds
│   └── deployment_manifest.json   # Deployment metadata
├── models.py                       # Model architectures
├── preprocessing.py                # Image preprocessing methods
├── backend.py                      # FastAPI backend server
├── frontend.html                   # Web interface
├── requirements.txt                # Python dependencies
├── README.md                       # This file
└── DEPLOYMENT_GUIDE.md            # Detailed deployment guide
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- 4GB+ RAM (8GB+ recommended)
- CUDA-compatible GPU (optional, for faster inference)

### 2. Installation

#### Clone or navigate to the project directory
```bash
cd Deployment
```

#### Create a virtual environment (recommended)
```bash
python -m venv venv
```

#### Activate the virtual environment
**Windows:**
```bash
venv\Scripts\activate
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

#### Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Backend

```bash
python backend.py
```

The API server will start at `http://localhost:8000`

You should see output like:
```
Loading text models...
Text models loaded successfully!
Loading image models...
Image models loaded successfully!
Models loaded successfully on device: cpu
INFO:     Started server process [xxxxx]
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 4. Open the Frontend

Simply open `frontend.html` in your web browser:
- **Windows:** Double-click the file
- **Mac/Linux:** Open with your preferred browser
- **Or:** Navigate to the file in browser: `file:///path/to/Deployment/frontend.html`

## 📖 Usage

### Microbiome Analysis

1. **Prepare your data:**
   - CSV file with 2378 taxon features
   - Each row represents a sample
   - Feature names should match the expected taxon IDs

2. **Upload and analyze:**
   - Click the "Microbiome Analysis" upload area
   - Select your CSV file
   - Click "Analyze Microbiome"

3. **View results:**
   - Stage 1: Health status (Healthy/Diseased)
   - Stage 2: Specific disease classification (if diseased)
   - Confidence scores and probabilities

### GI Image Analysis

1. **Prepare your image:**
   - Medical image of GI tract
   - Supported formats: JPG, PNG
   - Image will be automatically resized to 224x224

2. **Upload and analyze:**
   - Click the "GI Disease Image Analysis" upload area
   - Select your image file
   - Click "Analyze Image"

3. **View results:**
   - Binary classification (Normal/Diseased)
   - Disease classification (if diseased)
   - Multi-preprocessing ensemble results

## 🔌 API Endpoints

### Health Check
```bash
GET http://localhost:8000/health
```

### System Information
```bash
GET http://localhost:8000/info
```

### Microbiome Prediction (CSV Upload)
```bash
POST http://localhost:8000/predict/microbiome
Content-Type: multipart/form-data
Body: file=<CSV_FILE>
```

### Microbiome Prediction (JSON)
```bash
POST http://localhost:8000/predict/microbiome-json
Content-Type: application/json
Body: {
  "features": [0.1, 0.2, ..., 0.5]  # 2378 features
}
```

### GI Image Prediction
```bash
POST http://localhost:8000/predict/gi-image
Content-Type: multipart/form-data
Body: file=<IMAGE_FILE>
```

## 🧪 Testing with Sample Data

### Using cURL

**Test microbiome prediction:**
```bash
curl -X POST "http://localhost:8000/predict/microbiome" \
  -F "file=@sample_microbiome.csv"
```

**Test image prediction:**
```bash
curl -X POST "http://localhost:8000/predict/gi-image" \
  -F "file=@sample_image.jpg"
```

### Using Python

```python
import requests

# Microbiome prediction
with open('sample_microbiome.csv', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/predict/microbiome',
        files={'file': f}
    )
    print(response.json())

# Image prediction
with open('sample_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/predict/gi-image',
        files={'file': f}
    )
    print(response.json())
```

## 🎯 Model Performance

### Text Model
- **Architecture:** Feed-forward neural network with batch normalization
- **Hidden layers:** [1024, 512, 256]
- **Input:** 2378 taxon features → 500 selected features
- **Preprocessing:** StandardScaler + SelectKBest

### Image Model
- **Architecture:** ResNet18-based
- **Input:** 224x224 RGB images
- **Preprocessing:** Multi-method ensemble (3 methods)
- **Training strategy:** All-preprocessing (3x training data)

## 🔧 Configuration

### Change Backend Port

Edit `backend.py`:
```python
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=YOUR_PORT)
```

Update `frontend.html`:
```javascript
const API_URL = 'http://localhost:YOUR_PORT';
```

### GPU Acceleration

The system automatically uses CUDA if available. To force CPU:
```python
# In backend.py
DEVICE = torch.device('cpu')
```

## 🐛 Troubleshooting

### Models not loading
- Ensure all files in `deployment_artifacts/` are present
- Check file permissions
- Verify PyTorch is installed correctly

### CORS errors in browser
- Make sure backend is running
- Check that API_URL in frontend.html matches backend address
- Try opening frontend from a local web server instead of file://

### Out of memory errors
- Reduce batch size (if processing multiple samples)
- Use CPU instead of GPU for smaller memory footprint
- Close other applications

### Import errors
- Ensure all requirements are installed: `pip install -r requirements.txt`
- Check Python version (3.8+)
- Activate virtual environment

## 📊 Response Format

### Microbiome Prediction Response
```json
{
  "stage1": {
    "prediction": "Diseased",
    "healthy_prob": 0.23,
    "diseased_prob": 0.77,
    "confidence": 0.77
  },
  "stage2": {
    "disease": "Crohn's",
    "probabilities": {
      "COVID19": 0.05,
      "Colorectal_Neoplasms": 0.08,
      "Crohn's": 0.65,
      ...
    },
    "confidence": 0.65
  }
}
```

### Image Prediction Response
```json
{
  "binary": {
    "prediction": "Diseased",
    "normal_prob": 0.15,
    "diseased_prob": 0.85,
    "confidence": 0.85
  },
  "disease": {
    "predicted_disease": "ulcerative_colitis",
    "confidence": 0.78,
    "probabilities": {
      "esophagitis": 0.12,
      "polyps": 0.10,
      "ulcerative_colitis": 0.78
    }
  }
}
```

## 🤝 Contributing

This is a deployment package for trained models. For model training and development, refer to the original Jupyter notebooks:
- `check__1__FIXED (1).ipynb` - Text model training
- `Gut_Microbiome_Paper.ipynb` - Image model training

## 📝 License

Research and educational use. Please cite appropriately if used in publications.

## 🆘 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review `DEPLOYMENT_GUIDE.md` for detailed setup instructions
3. Verify all model artifacts are present in `deployment_artifacts/`

## 🔮 Future Enhancements

- [ ] Batch prediction support
- [ ] Model versioning
- [ ] Results export (PDF reports)
- [ ] Docker containerization
- [ ] Authentication and user management
- [ ] Database integration for results storage
- [ ] Real-time monitoring dashboard

---

**Built with:** PyTorch, FastAPI, scikit-learn, OpenCV

**Models trained using:** Google Colab notebooks (see DEPLOYMENT_GUIDE.md for details)

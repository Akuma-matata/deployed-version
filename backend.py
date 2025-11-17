"""
FastAPI Backend for Gut Microbiome Disease Classification
Serves both text-based (microbiome) and image-based (GI disease) models
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import torch
import numpy as np
import pandas as pd
import pickle
import json
import io
from pathlib import Path
from PIL import Image

# Import our custom modules
from models import DiseaseClassifier, BinaryClassifier, ImageDiseaseClassifier
from preprocessing import UpdatedPreprocessor, val_transform

# ============================================================================
# Initialize FastAPI App
# ============================================================================

app = FastAPI(
    title="Gut Microbiome Disease Classification API",
    description="API for classifying diseases from microbiome data and GI medical images",
    version="1.0.0"
)

# Add CORS middleware to allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Global Variables and Model Loading
# ============================================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ARTIFACTS_DIR = Path('deployment_artifacts')

# Text model artifacts
text_model_stage1 = None
text_model_stage2 = None
scaler = None
feature_selector = None
label_encoder = None
class_metadata = None
feature_info = None
text_thresholds = None

# Image model artifacts
image_binary_model = None
image_disease_model = None
image_class_info = None
image_thresholds = None


def load_text_models():
    """Load all text model artifacts"""
    global text_model_stage1, text_model_stage2, scaler, feature_selector
    global label_encoder, class_metadata, feature_info, text_thresholds

    print("Loading text models...")

    # Load model config
    with open(ARTIFACTS_DIR / 'model_config.json') as f:
        model_config = json.load(f)

    # Create and load models
    text_model_stage1 = DiseaseClassifier(**model_config['stage1'])
    text_model_stage1.load_state_dict(
        torch.load(ARTIFACTS_DIR / 'model_stage1_binary.pth', map_location=DEVICE)
    )
    text_model_stage1.to(DEVICE)
    text_model_stage1.eval()

    text_model_stage2 = DiseaseClassifier(**model_config['stage2'])
    text_model_stage2.load_state_dict(
        torch.load(ARTIFACTS_DIR / 'model_stage2_multiclass.pth', map_location=DEVICE)
    )
    text_model_stage2.to(DEVICE)
    text_model_stage2.eval()

    # Load preprocessors
    with open(ARTIFACTS_DIR / 'scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)

    with open(ARTIFACTS_DIR / 'feature_selector.pkl', 'rb') as f:
        feature_selector = pickle.load(f)

    with open(ARTIFACTS_DIR / 'label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)

    # Load metadata
    with open(ARTIFACTS_DIR / 'class_metadata.json') as f:
        class_metadata = json.load(f)

    with open(ARTIFACTS_DIR / 'feature_info.json') as f:
        feature_info = json.load(f)

    with open(ARTIFACTS_DIR / 'thresholds.json') as f:
        text_thresholds = json.load(f)

    print("Text models loaded successfully!")


def load_image_models():
    """Load all image model artifacts"""
    global image_binary_model, image_disease_model, image_class_info, image_thresholds

    print("Loading image models...")

    # Create and load models
    image_binary_model = BinaryClassifier()
    image_binary_model.load_state_dict(
        torch.load(ARTIFACTS_DIR / 'image_identification.pth', map_location=DEVICE)
    )
    image_binary_model.to(DEVICE)
    image_binary_model.eval()

    image_disease_model = ImageDiseaseClassifier(num_classes=3)
    image_disease_model.load_state_dict(
        torch.load(ARTIFACTS_DIR / 'image_classfication.pth', map_location=DEVICE)
    )
    image_disease_model.to(DEVICE)
    image_disease_model.eval()

    print("Image models loaded successfully!")


# ============================================================================
# Pydantic Models
# ============================================================================

class MicrobiomeInput(BaseModel):
    """Input model for microbiome prediction"""
    features: List[float]

    class Config:
        schema_extra = {
            "example": {
                "features": [0.1] * 2378  # Example with 2378 features
            }
        }


# ============================================================================
# Helper Functions
# ============================================================================

def convert_long_to_wide_format(df: pd.DataFrame) -> np.ndarray:
    """
    Convert long-format CSV (taxon_id, abundance) to wide-format array

    Applies log transformation as done in training: log(x + 1e-6)

    Args:
        df: DataFrame with columns containing taxon_id and relative_abundance

    Returns:
        numpy array with 2378 features in the correct order, log-transformed
    """
    # Normalize column names (remove spaces, lowercase for matching)
    df_normalized = df.copy()
    df_normalized.columns = df_normalized.columns.str.strip().str.lower().str.replace(' ', '_')

    # Find the taxon ID and abundance columns (flexible matching)
    taxon_col = None
    abundance_col = None

    for col in df_normalized.columns:
        if 'taxon' in col and 'id' in col:
            taxon_col = col
        elif 'abundance' in col or 'relative' in col:
            abundance_col = col

    if taxon_col is None or abundance_col is None:
        raise ValueError(f"Could not find taxon ID or abundance columns. Found columns: {list(df.columns)}")

    # Create a mapping of taxon_id to abundance (with log transformation)
    taxon_abundance = {}
    for _, row in df_normalized.iterrows():
        taxon_id = row[taxon_col]
        abundance = row[abundance_col]

        # Apply log transformation as done in training: log(x + 1e-6)
        # This matches the preprocessing in the notebook
        log_abundance = np.log(abundance + 1e-6)
        taxon_abundance[f'taxon_{taxon_id}'] = log_abundance

    # Get expected feature names from feature_info
    expected_features = feature_info['feature_names']

    # Create array with all features in correct order, filling missing with log(0 + 1e-6)
    features = np.zeros(len(expected_features))
    missing_value = np.log(1e-6)  # log-transformed zero

    for idx, feature_name in enumerate(expected_features):
        features[idx] = taxon_abundance.get(feature_name, missing_value)

    return features


def predict_microbiome(features: np.ndarray) -> Dict[str, Any]:
    """
    Predict disease from microbiome features with two-stage soft thresholding

    Implements advanced prediction logic from the notebook:
    - Low threshold: 0.3 (below = Healthy with high confidence)
    - High threshold: 0.7 (above = Diseased with high confidence)
    - Middle range: Uncertain/Borderline classification

    Args:
        features: numpy array of shape (n_features,)

    Returns:
        dict with detailed prediction results including risk scores and uncertainty
    """
    # Thresholds from notebook (configurable via thresholds.json)
    LOW_THRESHOLD = text_thresholds.get('disease_low_threshold', 0.3)
    HIGH_THRESHOLD = text_thresholds.get('disease_high_threshold', 0.7)

    # Ensure correct shape
    if len(features.shape) == 1:
        features = features.reshape(1, -1)

    # Preprocess (feature selection first, then scaling)
    features_selected = feature_selector.transform(features)
    features_scaled = scaler.transform(features_selected)

    # Stage 1: Binary prediction
    with torch.no_grad():
        stage1_input = torch.FloatTensor(features_scaled).to(DEVICE)
        stage1_output = text_model_stage1(stage1_input)
        stage1_probs = torch.nn.functional.softmax(stage1_output, dim=1)[0]

        healthy_prob = float(stage1_probs[0])
        diseased_prob = float(stage1_probs[1])

    # Determine confidence level based on soft thresholding
    if diseased_prob < LOW_THRESHOLD:
        confidence_level = 'High'
        prediction = 'Healthy'
        uncertainty_flag = False
    elif diseased_prob > HIGH_THRESHOLD:
        confidence_level = 'High'
        prediction = 'Diseased'
        uncertainty_flag = False
    else:
        confidence_level = 'Low'
        prediction = 'Uncertain'
        uncertainty_flag = True

    result = {
        'stage1': {
            'prediction': prediction,
            'healthy_prob': healthy_prob,
            'diseased_prob': diseased_prob,
            'confidence': max(healthy_prob, diseased_prob),
            'confidence_level': confidence_level,
            'uncertainty_flag': uncertainty_flag,
            'thresholds': {
                'low': LOW_THRESHOLD,
                'high': HIGH_THRESHOLD
            }
        },
        'risk_scores': {
            'Healthy': healthy_prob
        }
    }

    # Stage 2: Disease classification - always compute for risk scores
    with torch.no_grad():
        stage2_output = text_model_stage2(stage1_input)
        stage2_probs = torch.nn.functional.softmax(stage2_output, dim=1)[0]

    # Map to disease names and add to risk scores
    disease_probs = {}
    for idx, disease_name in enumerate(class_metadata['multiclass_names_stage2']):
        disease_prob = float(stage2_probs[idx])
        disease_probs[disease_name] = disease_prob
        result['risk_scores'][disease_name] = disease_prob

    # Add Stage 2 details if diseased
    if diseased_prob > 0.5:
        top_disease = max(disease_probs, key=disease_probs.get)

        result['stage2'] = {
            'disease': top_disease,
            'probabilities': disease_probs,
            'confidence': disease_probs[top_disease],
            'all_disease_scores': disease_probs
        }
    else:
        # Even if predicted healthy, show what disease it would be if diseased
        top_disease = max(disease_probs, key=disease_probs.get)
        result['stage2'] = {
            'potential_disease': top_disease,
            'note': 'Sample predicted as Healthy, but showing potential disease classification',
            'probabilities': disease_probs
        }

    # Add summary information
    if uncertainty_flag:
        result['recommendation'] = 'Borderline case - consider retesting or manual review'
    elif prediction == 'Diseased':
        result['recommendation'] = f'High confidence disease prediction: {top_disease}'
    else:
        result['recommendation'] = 'High confidence healthy sample'

    return result


def predict_image(image: Image.Image) -> Dict[str, Any]:
    """
    Predict disease from GI medical image

    Args:
        image: PIL Image

    Returns:
        dict with prediction results
    """
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Binary prediction
    with torch.no_grad():
        img_tensor = val_transform(image).unsqueeze(0).to(DEVICE)
        binary_output = image_binary_model(img_tensor)
        binary_prob = float(binary_output[0])

    result = {
        'binary': {
            'prediction': 'Diseased' if binary_prob > 0.5 else 'Normal',
            'normal_prob': 1 - binary_prob,
            'diseased_prob': binary_prob,
            'confidence': max(binary_prob, 1 - binary_prob)
        }
    }

    # Disease classification if diseased
    if binary_prob > 0.5:
        # Apply all 3 preprocessing methods
        preprocessed = [
            UpdatedPreprocessor.esophagitis_enhancement(image),
            UpdatedPreprocessor.polyp_detection(image),
            UpdatedPreprocessor.ulcerative_colitis_enhancement(image)
        ]

        disease_classes = ['esophagitis', 'polyps', 'ulcerative_colitis']
        matched_probs = []

        with torch.no_grad():
            for method_idx, processed_img in enumerate(preprocessed):
                # Transform
                img_tensor = val_transform(processed_img).unsqueeze(0).to(DEVICE)

                # Predict
                output = image_disease_model(img_tensor)
                probs = torch.nn.functional.softmax(output, dim=1)[0]

                # Get matched probability (preprocessing method matches disease index)
                matched_probs.append(float(probs[method_idx]))

        # Best match
        best_idx = np.argmax(matched_probs)
        disease_name = disease_classes[best_idx]

        all_probs = {disease_classes[i]: matched_probs[i] for i in range(3)}

        result['disease'] = {
            'predicted_disease': disease_name,
            'confidence': matched_probs[best_idx],
            'probabilities': all_probs
        }

    return result


# ============================================================================
# API Endpoints
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    text_models_ok = False
    image_models_ok = False

    try:
        load_text_models()
        text_models_ok = True
        print(f"[OK] Text models loaded successfully on device: {DEVICE}")
    except Exception as e:
        print(f"[ERROR] Failed to load text models: {e}")
        import traceback
        traceback.print_exc()

    try:
        load_image_models()
        image_models_ok = True
        print(f"[OK] Image models loaded successfully on device: {DEVICE}")
    except Exception as e:
        print(f"[ERROR] Failed to load image models: {e}")
        import traceback
        traceback.print_exc()

    if text_models_ok and image_models_ok:
        print(f"\n{'='*50}")
        print(f"[SUCCESS] ALL MODELS LOADED SUCCESSFULLY")
        print(f"{'='*50}\n")
    else:
        print(f"\n{'='*50}")
        print(f"[WARNING] Some models failed to load!")
        print(f"  Text models: {'OK' if text_models_ok else 'FAILED'}")
        print(f"  Image models: {'OK' if image_models_ok else 'FAILED'}")
        print(f"{'='*50}\n")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Gut Microbiome Disease Classification API",
        "endpoints": {
            "text_prediction": "/predict/microbiome",
            "image_prediction": "/predict/gi-image",
            "health": "/health",
            "info": "/info"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "text_models_loaded": text_model_stage1 is not None,
        "image_models_loaded": image_binary_model is not None
    }


@app.get("/info")
async def get_info():
    """Get model information"""
    return {
        "text_model": {
            "stage1": "Binary (Healthy vs Diseased)",
            "stage2": "Multi-class (10 diseases)",
            "diseases": class_metadata['multiclass_names_stage2'] if class_metadata else [],
            "num_features_expected": feature_info['num_features_original'] if feature_info else None,
            "num_features_selected": feature_info['num_features_selected'] if feature_info else None
        },
        "image_model": {
            "binary": "Normal vs Diseased",
            "disease": "Esophagitis, Polyps, Ulcerative Colitis",
            "preprocessing_methods": 3,
            "input_size": "224x224"
        },
        "device": str(DEVICE)
    }


@app.post("/predict/microbiome")
async def predict_microbiome_endpoint(file: UploadFile = File(...)):
    """
    Predict disease from microbiome CSV file

    Accepts two formats:
    1. Long format: columns [run id, ncbi_taxon_id, relative_abundance, taxon_rank_level, scientific_name]
    2. Wide format: 2378 columns with taxon abundances
    """
    # Check if models are loaded
    if text_model_stage1 is None or feature_info is None:
        raise HTTPException(
            status_code=503,
            detail="Text models not loaded. Please check server logs and ensure all model files are present."
        )

    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        # Normalize column names for detection
        normalized_cols = [col.strip().lower().replace(' ', '_') for col in df.columns]

        # Detect format and convert if needed
        has_taxon_col = any('taxon' in col and 'id' in col for col in normalized_cols)
        has_abundance_col = any('abundance' in col or 'relative' in col for col in normalized_cols)

        if has_taxon_col and has_abundance_col:
            # Long format - convert to wide
            print(f"Detected long format CSV with {len(df)} rows (taxa)")
            print(f"Columns: {list(df.columns)}")
            features = convert_long_to_wide_format(df)
        elif df.shape[1] == feature_info['num_features_original']:
            # Wide format - use directly (apply log transform)
            print(f"Detected wide format CSV with {df.shape[1]} features")
            features = df.values[0]
            # Apply log transformation to wide format data too
            features = np.log(features + 1e-6)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid CSV format. Expected either:\n"
                       f"- Long format: columns with 'taxon' & 'id' and 'abundance' or 'relative'\n"
                       f"- Wide format: exactly {feature_info['num_features_original']} columns\n"
                       f"Got {df.shape[1]} columns: {list(df.columns)[:5]}..."
            )

        # Predict
        result = predict_microbiome(features)

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/microbiome-json")
async def predict_microbiome_json(input_data: MicrobiomeInput):
    """
    Predict disease from microbiome features (JSON input)

    Expected format: JSON with 'features' array
    """
    # Check if models are loaded
    if text_model_stage1 is None or feature_info is None:
        raise HTTPException(
            status_code=503,
            detail="Text models not loaded. Please check server logs and ensure all model files are present."
        )

    try:
        features = np.array(input_data.features)

        # Check dimensions
        if len(features) != feature_info['num_features_original']:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {feature_info['num_features_original']} features, got {len(features)}"
            )

        # Predict
        result = predict_microbiome(features)

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/gi-image")
async def predict_gi_image(file: UploadFile = File(...)):
    """
    Predict GI disease from medical image

    Expected format: Image file (JPG, PNG)
    """
    # Check if models are loaded
    if image_binary_model is None or image_disease_model is None:
        raise HTTPException(
            status_code=503,
            detail="Image models not loaded. Please check server logs and ensure all model files are present."
        )

    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        # Predict
        result = predict_image(image)

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Run the app
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

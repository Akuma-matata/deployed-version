"""
Model architectures for both text and image classification tasks
"""

import torch
import torch.nn as nn
import torchvision.models as models


# ============================================================================
# TEXT MODEL: Gut Microbiome Disease Classification
# ============================================================================

class DiseaseClassifier(nn.Module):
    """
    Feed-forward neural network for microbiome disease classification
    Used for both Stage 1 (binary) and Stage 2 (multiclass)
    """

    def __init__(self, input_dim, num_classes, hidden_dims=[1024, 512, 256],
                 dropout=0.3, use_batch_norm=True):
        """
        Args:
            input_dim: Number of input features (after feature selection)
            num_classes: Number of output classes (2 for binary, 10 for multiclass)
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
            use_batch_norm: Whether to use batch normalization
        """
        super(DiseaseClassifier, self).__init__()

        layers = []
        prev_dim = input_dim

        # Hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ============================================================================
# IMAGE MODEL: GI Disease Image Classification
# ============================================================================

class BinaryClassifier(nn.Module):
    """
    Binary classifier for images: Normal vs Diseased
    Based on ResNet18
    """

    def __init__(self):
        super(BinaryClassifier, self).__init__()
        self.model = models.resnet18(pretrained=False)  # Set to False for deployment
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)


class ImageDiseaseClassifier(nn.Module):
    """
    Multi-class disease classifier for images
    Classifies: Esophagitis vs Polyps vs Ulcerative Colitis
    Based on ResNet18
    """

    def __init__(self, num_classes=3):
        super(ImageDiseaseClassifier, self).__init__()
        self.model = models.resnet18(pretrained=False)  # Set to False for deployment
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)


# ============================================================================
# Model Loading Utilities
# ============================================================================

def load_text_models(artifacts_dir, device='cpu'):
    """
    Load both text model stages (binary and multiclass)

    Args:
        artifacts_dir: Path to deployment_artifacts directory
        device: Device to load models on ('cpu' or 'cuda')

    Returns:
        tuple: (model_stage1, model_stage2)
    """
    import json
    from pathlib import Path

    artifacts_dir = Path(artifacts_dir)

    # Load model config
    with open(artifacts_dir / 'model_config.json') as f:
        model_config = json.load(f)

    # Create models
    model_stage1 = DiseaseClassifier(**model_config['stage1'])
    model_stage2 = DiseaseClassifier(**model_config['stage2'])

    # Load weights
    model_stage1.load_state_dict(
        torch.load(artifacts_dir / 'model_stage1_binary.pth', map_location=device)
    )
    model_stage2.load_state_dict(
        torch.load(artifacts_dir / 'model_stage2_multiclass.pth', map_location=device)
    )

    # Set to eval mode
    model_stage1.eval()
    model_stage2.eval()

    return model_stage1, model_stage2


def load_image_models(artifacts_dir, device='cpu'):
    """
    Load both image model types (binary and disease classifier)

    Args:
        artifacts_dir: Path to deployment_artifacts directory (image models)
        device: Device to load models on ('cpu' or 'cuda')

    Returns:
        tuple: (binary_model, disease_model)
    """
    from pathlib import Path

    artifacts_dir = Path(artifacts_dir)

    # Create models
    binary_model = BinaryClassifier()
    disease_model = ImageDiseaseClassifier(num_classes=3)

    # Load weights
    binary_model.load_state_dict(
        torch.load(artifacts_dir / 'image_identification.pth', map_location=device)
    )
    disease_model.load_state_dict(
        torch.load(artifacts_dir / 'image_classfication.pth', map_location=device)
    )

    # Set to eval mode
    binary_model.eval()
    disease_model.eval()

    return binary_model, disease_model

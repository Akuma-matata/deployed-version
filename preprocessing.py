"""
Preprocessing module for GI disease image classification
Derived from gut_microbiome_paper.ipynb

Contains methods for enhancing different types of GI diseases in medical images.
"""

import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms


class UpdatedPreprocessor:
    """Preprocessing methods for disease enhancement"""

    @staticmethod
    def polyp_detection(image):
        """
        Polyp detection preprocessing
        Currently returns original image without modification

        Args:
            image: PIL Image

        Returns:
            PIL Image
        """
        return image

    @staticmethod
    def ulcerative_colitis_enhancement(image):
        """
        UC enhancement focusing on texture and severe inflammation

        Detects and enhances:
        - Very red regions (high saturation)
        - Texture patterns
        - Edge features
        - LAB color space features

        Args:
            image: PIL Image (RGB)

        Returns:
            PIL Image with enhanced inflammation regions
        """
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)

        # Detect VERY RED regions (high saturation, specific hue)
        lower_red1 = np.array([0, 120, 100])
        upper_red1 = np.array([8, 255, 255])
        lower_red2 = np.array([172, 120, 100])
        upper_red2 = np.array([180, 255, 255])

        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        intense_red_mask = cv2.bitwise_or(mask_red1, mask_red2)

        # Texture detection
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        mean_filtered = cv2.blur(gray, (5, 5))
        variance = cv2.absdiff(gray, mean_filtered)
        _, texture_mask = cv2.threshold(variance, 15, 255, cv2.THRESH_BINARY)

        # Edge detection
        edges = cv2.Canny(gray, 40, 120)
        kernel_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges_dilated = cv2.dilate(edges, kernel_edge, iterations=1)

        # LAB color space
        a_channel = lab[:, :, 1]
        _, red_lab_mask = cv2.threshold(a_channel, 140, 255, cv2.THRESH_BINARY)

        # Combine
        color_mask = cv2.bitwise_or(intense_red_mask, red_lab_mask)
        texture_combined = cv2.bitwise_or(texture_mask, edges_dilated)
        final_mask = cv2.bitwise_and(color_mask, texture_combined)

        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Remove small regions
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(final_mask, connectivity=8)
        min_size = 100
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < min_size:
                final_mask[labels == i] = 0

        # Enhance detected regions
        result_bgr = img_cv.copy().astype(np.float32)
        mask_regions = final_mask > 0

        if np.any(mask_regions):
            result_bgr[mask_regions, 2] = np.clip(result_bgr[mask_regions, 2] * 1.5 + 40, 0, 255)
            result_bgr[mask_regions, 1] = np.clip(result_bgr[mask_regions, 1] * 0.7, 0, 255)
            result_bgr[mask_regions, 0] = np.clip(result_bgr[mask_regions, 0] * 0.65, 0, 255)

        result_rgb = cv2.cvtColor(result_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB)
        return Image.fromarray(result_rgb)

    @staticmethod
    def esophagitis_enhancement(image):
        """
        Esophagitis enhancement

        Detects and enhances inflammation patterns specific to esophagitis
        using multiple HSV range masks.

        Args:
            image: PIL Image (RGB)

        Returns:
            PIL Image with enhanced esophagitis patterns
        """
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)

        # Multiple HSV ranges for esophagitis detection
        lower_eso1 = np.array([175, 45, 150])
        upper_eso1 = np.array([180, 75, 240])
        lower_eso2 = np.array([173, 40, 140])
        upper_eso2 = np.array([180, 80, 250])
        lower_eso3 = np.array([170, 35, 130])
        upper_eso3 = np.array([180, 85, 255])
        lower_eso4 = np.array([0, 40, 140])
        upper_eso4 = np.array([5, 80, 250])

        mask1 = cv2.inRange(hsv, lower_eso1, upper_eso1)
        mask2 = cv2.inRange(hsv, lower_eso2, upper_eso2)
        mask3 = cv2.inRange(hsv, lower_eso3, upper_eso3)
        mask4 = cv2.inRange(hsv, lower_eso4, upper_eso4)

        inflammation_mask = cv2.bitwise_or(mask1, mask2)
        inflammation_mask = cv2.bitwise_or(inflammation_mask, mask3)
        inflammation_mask = cv2.bitwise_or(inflammation_mask, mask4)

        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        inflammation_mask = cv2.morphologyEx(inflammation_mask, cv2.MORPH_CLOSE, kernel)
        inflammation_mask = cv2.morphologyEx(inflammation_mask, cv2.MORPH_OPEN, kernel)

        # Enhance detected regions
        result_bgr = img_cv.copy().astype(np.float32)
        mask_regions = inflammation_mask > 0
        if np.any(mask_regions):
            result_bgr[mask_regions, 2] = np.clip(result_bgr[mask_regions, 2] * 1.4 + 30, 0, 255)
            result_bgr[mask_regions, 1] = np.clip(result_bgr[mask_regions, 1] * 0.8, 0, 255)
            result_bgr[mask_regions, 0] = np.clip(result_bgr[mask_regions, 0] * 0.9, 0, 255)

        result_rgb = cv2.cvtColor(result_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB)
        return Image.fromarray(result_rgb)


# Transform for inference
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def preprocess_all_methods(image):
    """
    Apply all three preprocessing methods to an image

    Args:
        image: PIL Image (RGB)

    Returns:
        list of 3 PIL Images (preprocessed with each method)
    """
    return [
        UpdatedPreprocessor.esophagitis_enhancement(image),
        UpdatedPreprocessor.polyp_detection(image),
        UpdatedPreprocessor.ulcerative_colitis_enhancement(image)
    ]

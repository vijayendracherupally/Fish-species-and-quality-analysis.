import cv2
import numpy as np
from typing import Dict, List, Tuple
from .models import create_multi_task_model, FRESHNESS_SCALE
from .detection import detect_fish
from .processing import preprocess_image, estimate_weight

# Constants
SPECIES_NAMES = [f"Species_{i}" for i in range(10)]  # Placeholder species names

def analyze_fish(image_path: str) -> Dict[str, List[Dict]]:
    """Analyze image: detect fish, classify species/freshness, estimate weight and count."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Invalid image path")

    # Step 1: Detect fish
    fish_detections = detect_fish(image)
    catch_count = len(fish_detections)

    # Step 2: Load multi-task model
    multi_task_model = create_multi_task_model()

    analysis_results = []
    for det in fish_detections:
        x1, y1, x2, y2, conf = det
        crop = image[y1:y2, x1:x2]
        preprocessed = preprocess_image(crop)

        # Step 3: Classify species and estimate freshness
        species_prob, freshness_score = multi_task_model.predict(preprocessed)
        species_id = np.argmax(species_prob[0])
        species = SPECIES_NAMES[species_id]
        freshness = min(max(freshness_score[0][0], 0.0), FRESHNESS_SCALE)  # Clamp to 0-10

        # Step 4: Estimate weight
        bbox = (x1, y1, x2 - x1, y2 - y1)
        weight = estimate_weight(species, bbox)

        analysis_results.append({
            'species': species,
            'freshness': freshness,
            'weight': weight,
            'confidence': conf,
            'bbox': bbox
        })

    return {'results': analysis_results, 'catch_count': catch_count}

def generate_report(analysis: Dict[str, List[Dict]]) -> str:
    """Generate a simple report."""
    report = f"Catch Count: {analysis['catch_count']}\n"
    for i, res in enumerate(analysis['results'], 1):
        report += f"Fish {i}:\n"
        report += f"  Species: {res['species']}\n"
        report += f"  Freshness: {res['freshness']:.2f}/10\n"
        report += f"  Estimated Weight: {res['weight']:.2f} g\n"
        report += f"  Detection Confidence: {res['confidence']:.2f}\n\n"
    return report
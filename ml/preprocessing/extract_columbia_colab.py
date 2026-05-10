import os
import argparse
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm
from pathlib import Path

"""
Columbia Gaze Feature Extraction (MediaPipe Version)
Extremely fast extraction (~20ms per image).
"""

def extract_columbia_gaze(dataset_path: str, output_path: str, log_interval: int = 100):
    print("Initializing MediaPipe Face Mesh...")
    mp_face_mesh = mp.solutions.face_mesh
    
    # Initialize MediaPipe
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True, # Required for Iris tracking
        min_detection_confidence=0.5
    )
    
    image_paths = sorted(list(Path(dataset_path).rglob("*.jpg")) + list(Path(dataset_path).rglob("*.png")))
    # Filter out Mac metadata files
    image_paths = [p for p in image_paths if "__MACOSX" not in str(p) and not p.name.startswith("._")]
    
    total_images = len(image_paths)
    print(f"Found {total_images} valid images in {dataset_path}")
    
    if total_images == 0:
        print("Error: No images found.")
        return

    scores = []
    failed_detections = 0
    
    print("Starting fast extraction...")
    for idx, img_path in enumerate(image_paths):
        if (idx + 1) % log_interval == 0:
            print(f"Status: Processed {idx + 1}/{total_images} images ({((idx + 1)/total_images)*100:.1f}%)")

        img = cv2.imread(str(img_path))
        if img is None:
            failed_detections += 1
            scores.append(0.15)
            continue
            
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # MediaPipe Iris landmarks for right eye are around 468-472
            # We use the horizontal position of the iris (468) relative to eye corners (33, 133)
            # Normalizing to 0-1
            p_iris = landmarks[468] # Right iris center
            p_inner = landmarks[133] # Right inner corner
            p_outer = landmarks[33] # Right outer corner
            
            # Calculate horizontal ratio
            # (iris_x - inner_x) / (outer_x - inner_x)
            width = abs(p_outer.x - p_inner.x)
            dist = abs(p_iris.x - p_inner.x)
            
            ratio = dist / (width + 1e-6)
            # Map 0.5 (center) to 0.0, and deviations to 1.0
            gaze_score = min(1.0, abs(ratio - 0.5) * 4.0)
            scores.append(gaze_score)
        else:
            failed_detections += 1
            scores.append(0.15)
            
    scores_array = np.array(scores, dtype=np.float32)
    
    # Save output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, scores_array)
    
    print(f"\nExtraction complete.")
    print(f"Successfully processed: {len(scores) - failed_detections}")
    print(f"Failed detections: {failed_detections}")
    print(f"Saved results to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract gaze scores (MediaPipe Version)")
    parser.add_argument("--input", type=str, required=True, help="Path to raw Columbia Gaze dataset folder")
    parser.add_argument("--output", type=str, required=True, help="Path to save the output .npy file")
    parser.add_argument("--log-interval", type=int, default=100, help="Print status every N images")
    
    args = parser.parse_args()
    extract_columbia_gaze(args.input, args.output, args.log_interval)

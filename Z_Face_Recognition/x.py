import face_recognition
import pickle
import os
import numpy as np
from sklearn.metrics import accuracy_score
from collections import defaultdict
from tabulate import tabulate

class FaceRecognitionSystem:
    def __init__(self, model_path="D:\\Main_PRO_IOT\\Z_Face_Recognition\\face_encodings.pkl"):
        """Initialize with enhanced validation and optimized thresholds"""
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
            
            self.known_face_encodings = data['encodings']
            self.known_face_names = data['names']
            
            # Calculate statistics for each person
            self.person_stats = self._calculate_person_stats()
            
            # Set optimized thresholds
            self._set_optimized_thresholds()
            
            print(f"Loaded model with {len(self.known_face_names)} encodings")
            print("Person statistics and optimized thresholds:")
            for name, stats in self.person_stats.items():
                print(f"- {name}: avg_dist={stats['avg_distance']:.3f}, "
                      f"max_dist={stats['max_distance']:.3f}, "
                      f"threshold={stats['threshold']:.3f}, "
                      f"secondary_threshold={stats.get('secondary_threshold', 0):.3f}")
                
        except Exception as e:
            print(f"Error loading model: {e}")
            self.known_face_encodings = []
            self.known_face_names = []
            self.person_stats = {}

    def _calculate_person_stats(self):
        """Calculate comprehensive distance statistics for each person"""
        stats = defaultdict(lambda: {'distances': [], 'avg_distance': 0, 'max_distance': 0})
        
        # Calculate all pairwise distances for each person
        for i, (enc1, name1) in enumerate(zip(self.known_face_encodings, self.known_face_names)):
            for j, (enc2, name2) in enumerate(zip(self.known_face_encodings, self.known_face_names)):
                if i != j and name1 == name2:
                    dist = np.linalg.norm(enc1 - enc2)
                    stats[name1]['distances'].append(dist)
        
        # Calculate statistics
        for name in stats:
            distances = stats[name]['distances']
            if distances:
                stats[name]['avg_distance'] = np.mean(distances)
                stats[name]['max_distance'] = np.max(distances)
                stats[name]['std_distance'] = np.std(distances)
                stats[name]['min_distance'] = np.min(distances)
            else:
                stats[name].update({
                    'avg_distance': 0.3,
                    'max_distance': 0.4,
                    'std_distance': 0.05,
                    'min_distance': 0.2
                })
        
        return stats

    def _set_optimized_thresholds(self):
        """Set optimized thresholds based on statistical analysis"""
        for name in self.person_stats:
            stats = self.person_stats[name]
            
            # Base threshold using statistical analysis
            if name == "Hutch":
                # For Hutch, use more sophisticated threshold calculation
                stats['threshold'] = min(
                    stats['avg_distance'] * 0.8,  # 80% of average distance
                    0.35  # Absolute maximum threshold
                )
                # Secondary threshold for additional verification
                stats['secondary_threshold'] = stats['avg_distance'] * 0.9
            else:
                # For other persons
                stats['threshold'] = min(
                    stats['avg_distance'] - stats['std_distance'],
                    0.4
                )

    def recognize_faces(self, image_path, strict_mode=True):
        """Enhanced recognition with optimized thresholds and multi-layer validation"""
        if not os.path.exists(image_path):
            return {"error": f"File not found: {image_path}"}

        try:
            image = face_recognition.load_image_file(image_path)
            face_locations = face_recognition.face_locations(image)
            
            if not face_locations:
                return {"no_face": "No faces detected"}

            face_encodings = face_recognition.face_encodings(image, face_locations)
            results = []
            
            for face_encoding in face_encodings:
                distances = face_recognition.face_distance(
                    self.known_face_encodings, 
                    face_encoding
                )
                
                best_match_index = np.argmin(distances)
                best_distance = distances[best_match_index]
                confidence = 1 - best_distance
                matched_name = self.known_face_names[best_match_index]
                stats = self.person_stats.get(matched_name, {})
                
                # Multi-stage validation
                validation_result = self._validate_face(
                    matched_name,
                    best_distance,
                    confidence,
                    stats,
                    strict_mode
                )
                
                results.append(validation_result)
            
            return {"faces": results}
            
        except Exception as e:
            return {"error": str(e)}

    def _validate_face(self, name, distance, confidence, stats, strict_mode):
        """Perform comprehensive face validation"""
        threshold = stats.get('threshold', 0.35)
        rejection_reasons = []
        
        # Stage 1: Distance threshold check
        if distance > threshold:
            rejection_reasons.append(
                f"Distance {distance:.3f} > threshold {threshold:.3f}"
            )
        
        # Stage 2: Confidence check (for known persons)
        if name != "unknown" and confidence < 0.65:  # Lowered from 0.7
            rejection_reasons.append(
                f"Confidence {confidence:.2f} < 0.65 for {name}"
            )
        
        # Stage 3: Secondary verification for Hutch
        if name == "Hutch" and strict_mode:
            secondary_threshold = stats.get('secondary_threshold', 0.4)
            if distance > secondary_threshold:
                rejection_reasons.append(
                    f"Distance {distance:.3f} > secondary threshold {secondary_threshold:.3f}"
                )
        
        if not rejection_reasons:
            return {
                "name": name,
                "confidence": float(confidence),
                "status": "known",
                "distance": float(distance)
            }
        else:
            return {
                "name": "unknown",
                "confidence": 0.0,
                "status": "rejected",
                "distance": float(distance),
                "reason": ", ".join(rejection_reasons)
            }

    def evaluate_on_dataset(self, dataset_dir, strict_mode=True):
        """Comprehensive evaluation with detailed metrics"""
        if not os.path.exists(dataset_dir):
            return {
                "error": f"Directory not found: {dataset_dir}",
                "accuracy": 0,
                "far": 0,
                "frr": 0
            }

        y_true = []
        y_pred = []
        false_positives = []
        false_negatives = []
        image_results = []
        
        # Process known people
        known_dir = os.path.join(dataset_dir, "TEST")
        if os.path.exists(known_dir):
            for person_name in os.listdir(known_dir):
                person_dir = os.path.join(known_dir, person_name)
                if os.path.isdir(person_dir):
                    for image_file in os.listdir(person_dir):
                        if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                            image_path = os.path.join(person_dir, image_file)
                            result = self.recognize_faces(image_path, strict_mode)
                            
                            if "faces" in result:
                                for face in result["faces"]:
                                    y_true.append(person_name)
                                    y_pred.append(face["name"])
                                    if person_name != face["name"]:
                                        false_negatives.append({
                                            "image": image_path,
                                            "expected": person_name,
                                            "got": face["name"],
                                            "distance": face.get("distance", 0),
                                            "reason": face.get("reason", "")
                                        })
                                    image_results.append({
                                        "image": image_path,
                                        "true": person_name,
                                        "predicted": face["name"],
                                        "distance": face.get("distance", 0),
                                        "status": "FN" if person_name != face["name"] else "TP"
                                    })

        # Process unknown people
        unknown_dir = os.path.join(dataset_dir, "unknow")
        if os.path.exists(unknown_dir):
            for image_file in os.listdir(unknown_dir):
                if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_path = os.path.join(unknown_dir, image_file)
                    result = self.recognize_faces(image_path, strict_mode)
                    
                    if "faces" in result:
                        for face in result["faces"]:
                            y_true.append("unknown")
                            y_pred.append(face["name"])
                            if face["name"] != "unknown":
                                false_positives.append({
                                    "image": image_path,
                                    "got": face["name"],
                                    "distance": face.get("distance", 0),
                                    "reason": face.get("reason", "")
                                })
                            image_results.append({
                                "image": image_path,
                                "true": "unknown",
                                "predicted": face["name"],
                                "distance": face.get("distance", 0),
                                "status": "FP" if face["name"] != "unknown" else "TN"
                            })

        # Calculate metrics
        if not y_true:
            return {
                "error": "No valid test cases found",
                "accuracy": 0,
                "far": 0,
                "frr": 0
            }

        accuracy = accuracy_score(y_true, y_pred)
        
        cm = {
            "true_positives": sum(1 for true, pred in zip(y_true, y_pred) 
                            if true != "unknown" and pred == true),
            "false_positives": len(false_positives),
            "true_negatives": sum(1 for true, pred in zip(y_true, y_pred) 
                            if true == "unknown" and pred == "unknown"),
            "false_negatives": len(false_negatives)
        }

        far = cm["false_positives"] / (cm["false_positives"] + cm["true_negatives"]) if (cm["false_positives"] + cm["true_negatives"]) > 0 else 0
        frr = cm["false_negatives"] / (cm["false_negatives"] + cm["true_positives"]) if (cm["false_negatives"] + cm["true_positives"]) > 0 else 0

        return {
            "accuracy": float(accuracy),
            "far": float(far),
            "frr": float(frr),
            "confusion_matrix": cm,
            "false_positives": false_positives[:5],
            "false_negatives": false_negatives[:5],
            "strict_mode": strict_mode,
            "total_test_cases": len(y_true),
            "image_results": image_results
        }

    def test_threshold_settings(self, dataset_dir):
        """Test different threshold settings to find optimal values"""
        original_threshold = self.person_stats["Hutch"]["threshold"]
        original_secondary = self.person_stats["Hutch"].get("secondary_threshold", 0)
        
        print("\nTesting threshold configurations:")
        print("Format: (threshold, secondary_threshold) -> (FAR, FRR)")
        
        # Test various threshold combinations
        for thresh in [0.30, 0.32, 0.35, 0.38]:
            for sec_thresh in [0.35, 0.38, 0.40]:
                self.person_stats["Hutch"]["threshold"] = thresh
                self.person_stats["Hutch"]["secondary_threshold"] = sec_thresh
                
                result = self.evaluate_on_dataset(dataset_dir)
                if "error" not in result:
                    print(f"({thresh:.2f}, {sec_thresh:.2f}) -> "
                          f"(FAR: {result['far']:.1%}, FRR: {result['frr']:.1%})")
        
        # Restore original values
        self.person_stats["Hutch"]["threshold"] = original_threshold
        self.person_stats["Hutch"]["secondary_threshold"] = original_secondary

def display_results_table(results):
    """Display results in a formatted table"""
    if "error" in results:
        print(f"Error: {results['error']}")
        return
    
    # Prepare data for table
    table_data = []
    for res in results["image_results"]:
        table_data.append([
            os.path.basename(res["image"]),
            res["true"],
            res["predicted"],
            f"{res['distance']:.4f}",
            res["status"]
        ])
    
    # Print individual results table
    print("\nDetailed Results per Image:")
    print(tabulate(table_data, 
                  headers=["Image", "True Label", "Predicted", "Distance", "Status"],
                  tablefmt="grid"))
    
    # Print summary statistics
    cm = results["confusion_matrix"]
    print("\nSummary Statistics:")
    summary_data = [
        ["True Positives (TP)", cm["true_positives"]],
        ["False Positives (FP)", cm["false_positives"]],
        ["True Negatives (TN)", cm["true_negatives"]],
        ["False Negatives (FN)", cm["false_negatives"]],
        ["Accuracy", f"{results['accuracy']:.1%}"],
        ["False Acceptance Rate (FAR)", f"{results['far']:.1%}"],
        ["False Rejection Rate (FRR)", f"{results['frr']:.1%}"],
        ["Total Test Cases", results["total_test_cases"]]
    ]
    print(tabulate(summary_data, headers=["Metric", "Value"], tablefmt="grid"))

def run_multiple_tests(recognizer, dataset_path, num_runs=5):
    """Run multiple test rounds and display aggregated results"""
    all_results = []
    
    print(f"\nRunning {num_runs} test rounds...")
    for i in range(1, num_runs+1):
        print(f"\nRound {i}:")
        results = recognizer.evaluate_on_dataset(dataset_path, strict_mode=True)
        display_results_table(results)
        all_results.append(results)
    
    # Calculate averages
    avg_accuracy = np.mean([r['accuracy'] for r in all_results])
    avg_far = np.mean([r['far'] for r in all_results])
    avg_frr = np.mean([r['frr'] for r in all_results])
    
    # Print final summary
    print("\nAggregated Results Across All Rounds:")
    final_summary = [
        ["Average Accuracy", f"{avg_accuracy:.1%}"],
        ["Average FAR", f"{avg_far:.1%}"],
        ["Average FRR", f"{avg_frr:.1%}"],
        ["Total Rounds", num_runs]
    ]
    print(tabulate(final_summary, headers=["Metric", "Value"], tablefmt="grid"))

if __name__ == "__main__":
    # Initialize system
    recognizer = FaceRecognitionSystem()
    
    # Test single image
    test_image = "D:\\Main_PRO_IOT\\Z_Face_Recognition\\a\\unknow\\image1 - Copy - Copy - Copy.jpg"
    if os.path.exists(test_image):
        result = recognizer.recognize_faces(test_image, strict_mode=True)
        
        print("\nSingle image recognition results:")
        if "error" in result:
            print(f"Error: {result['error']}")
        elif "no_face" in result:
            print("No faces detected in the image")
        elif "faces" in result:
            for face in result["faces"]:
                if "reason" in face:
                    print(f"- {face['name']} (rejected: {face['reason']})")
                else:
                    print(f"- {face['name']} (confidence: {face['confidence']:.2f}, "
                          f"distance: {face['distance']:.4f})")
    else:
        print(f"Test image not found: {test_image}")
    
    # Evaluate on dataset
    dataset_path = "D:\\Main_PRO_IOT\\Z_Face_Recognition\\a"
    
    # First test different threshold settings
    recognizer.test_threshold_settings(dataset_path)
    
    # Run multiple test rounds
    run_multiple_tests(recognizer, dataset_path, num_runs=5)
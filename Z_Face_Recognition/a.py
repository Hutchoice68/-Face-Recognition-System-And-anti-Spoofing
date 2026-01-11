import face_recognition
import pickle
import os
import numpy as np
from sklearn.metrics import accuracy_score
from collections import defaultdict

class FaceRecognitionSystem:
    def __init__(self, model_path="D:\\Main_PRO_IOT\\Z_Face_Recognition\\face_encodings.pkl"):
        """Initialize with enhanced validation and adaptive thresholds"""
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
            
            self.known_face_encodings = data['encodings']
            self.known_face_names = data['names']
            
            # Calculate statistics for each person
            self.person_stats = self._calculate_person_stats()
            
            # Set adaptive thresholds
            self._set_adaptive_thresholds()
            
            print(f"Loaded model with {len(self.known_face_names)} encodings")
            print("Person statistics and thresholds:")
            for name, stats in self.person_stats.items():
                print(f"- {name}: avg_dist={stats['avg_distance']:.3f}, "
                      f"max_dist={stats['max_distance']:.3f}, "
                      f"threshold={stats['threshold']:.3f}")
                
        except Exception as e:
            print(f"Error loading model: {e}")
            self.known_face_encodings = []
            self.known_face_names = []
            self.person_stats = {}

    def _calculate_person_stats(self):
        """Calculate distance statistics for each person"""
        stats = defaultdict(lambda: {'distances': [], 'avg_distance': 0, 'max_distance': 0})
        
        # Calculate distances between all samples of each person
        for i, (enc1, name1) in enumerate(zip(self.known_face_encodings, self.known_face_names)):
            for j, (enc2, name2) in enumerate(zip(self.known_face_encodings, self.known_face_names)):
                if i != j and name1 == name2:
                    dist = np.linalg.norm(enc1 - enc2)
                    stats[name1]['distances'].append(dist)
        
        # Calculate average and max distances
        for name in stats:
            distances = stats[name]['distances']
            stats[name]['avg_distance'] = np.mean(distances) if distances else 0.3
            stats[name]['max_distance'] = np.max(distances) if distances else 0.4
        
        return stats

    def _set_adaptive_thresholds(self):
        """Set adaptive thresholds based on person statistics"""
        for name in self.person_stats:
            # ใช้ค่าเฉลี่ยระยะทาง + ส่วนเบี่ยงเบนมาตรฐาน (แต่ไม่เกิน 0.35)
            avg = self.person_stats[name]['avg_distance']
            std = np.std(self.person_stats[name]['distances']) if self.person_stats[name]['distances'] else 0.05
            self.person_stats[name]['threshold'] = min(avg - std, 0.35)
            
            # สำหรับ Hutch ใช้ค่า threshold ที่เข้มงวดเป็นพิเศษ
            if name == "Hutch":
                self.person_stats[name]['threshold'] = min(avg * 0.7, 0.3)  # 70% ของค่าเฉลี่ย แต่ไม่เกิน 0.3

    def recognize_faces(self, image_path, strict_mode=True):
        """Enhanced recognition with multiple validation layers"""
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
                
                # Get person-specific threshold
                threshold = self.person_stats.get(matched_name, {}).get('threshold', 0.35)
                
                # Multi-layer validation
                validation_passed = True
                rejection_reasons = []
                
                # Layer 1: Distance threshold
                if best_distance > threshold:
                    validation_passed = False
                    rejection_reasons.append(
                        f"Distance {best_distance:.3f} > threshold {threshold:.3f}"
                    )
                
                # Layer 2: Confidence check (เฉพาะ Hutch)
                if matched_name == "Hutch" and confidence < 0.7:
                    validation_passed = False
                    rejection_reasons.append(
                        f"Confidence {confidence:.2f} < 0.7 for Hutch"
                    )
                
                # Layer 3: Secondary distance check (เฉพาะ Hutch)
                if matched_name == "Hutch" and strict_mode:
                    secondary_threshold = self.person_stats["Hutch"]["avg_distance"] * 0.8
                    if best_distance > secondary_threshold:
                        validation_passed = False
                        rejection_reasons.append(
                            f"Distance {best_distance:.3f} > secondary threshold {secondary_threshold:.3f}"
                        )
                
                if validation_passed:
                    result = {
                        "name": matched_name,
                        "confidence": float(confidence),
                        "status": "known",
                        "distance": float(best_distance)
                    }
                else:
                    result = {
                        "name": "unknown",
                        "confidence": 0.0,
                        "status": "rejected",
                        "distance": float(best_distance),
                        "reason": ", ".join(rejection_reasons)
                    }
                
                results.append(result)
            
            return {"faces": results}
            
        except Exception as e:
            return {"error": str(e)}

    def evaluate_on_dataset(self, dataset_dir, strict_mode=True):
        """Comprehensive evaluation with detailed reporting"""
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
            "false_positives": false_positives[:5],  # Show first 5 examples
            "false_negatives": false_negatives[:5],
            "strict_mode": strict_mode,
            "total_test_cases": len(y_true)
        }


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
                    print(f"- {face['name']} (confidence: {face['confidence']:.2f}, distance: {face['distance']:.4f})")
    else:
        print(f"Test image not found: {test_image}")
    
    # Evaluate on dataset
    dataset_path = "D:\\Main_PRO_IOT\\Z_Face_Recognition\\a"
    print("\nRunning strict evaluation...")
    strict_eval = recognizer.evaluate_on_dataset(dataset_path, strict_mode=True)
    
    print("\nEvaluation results (Strict Mode):")
    if "error" in strict_eval:
        print(f"Error: {strict_eval['error']}")
    else:
        print(f"Accuracy: {strict_eval['accuracy']:.1%}")
        print(f"False Acceptance Rate (FAR): {strict_eval['far']:.1%}")
        print(f"False Rejection Rate (FRR): {strict_eval['frr']:.1%}")
        
        print("\nConfusion Matrix:")
        cm = strict_eval['confusion_matrix']
        print(f"True Positives (TP): {cm['true_positives']}")
        print(f"False Positives (FP): {cm['false_positives']}")
        print(f"True Negatives (TN): {cm['true_negatives']}")
        print(f"False Negatives (FN): {cm['false_negatives']}")
        
        if strict_eval['false_positives']:
            print("\nExamples of False Positives:")
            for i, fp in enumerate(strict_eval['false_positives'], 1):
                print(f"{i}. {fp['image']} recognized as {fp['got']} (distance: {fp['distance']:.3f}, reason: {fp.get('reason', 'N/A')})")
        
        if strict_eval['false_negatives']:
            print("\nExamples of False Negatives:")
            for i, fn in enumerate(strict_eval['false_negatives'], 1):
                print(f"{i}. {fn['image']} (expected {fn['expected']}, got {fn['got']}, distance: {fn['distance']:.3f})")

    # Compare with normal mode
    print("\nRunning normal evaluation for comparison...")
    normal_eval = recognizer.evaluate_on_dataset(dataset_path, strict_mode=False)
    
    if "error" not in normal_eval:
        print(f"\nFAR in Normal Mode: {normal_eval['far']:.1%} vs Strict Mode: {strict_eval['far']:.1%}")
        print(f"FRR in Normal Mode: {normal_eval['frr']:.1%} vs Strict Mode: {strict_eval['frr']:.1%}")
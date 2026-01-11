import face_recognition
import pickle
import os
import numpy as np
from sklearn.metrics import accuracy_score, roc_curve, auc
from collections import defaultdict
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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
            "false_positives": false_positives[:5],
            "false_negatives": false_negatives[:5],
            "strict_mode": strict_mode,
            "total_test_cases": len(y_true)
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
    def visualize_performance(self, dataset_dir):
        
        visualizer = FaceRecognitionVisualizer(self)
        
        print("\nGenerating performance visualizations...")
        print("1. Creating 3D Threshold Analysis...")
        visualizer.plot_3d_threshold_analysis(dataset_dir)
        
        print("\n2. Creating Confusion Matrix...")
        visualizer.plot_confusion_matrix(dataset_dir)
        
        print("\n3. Creating ROC Curve...")
        visualizer.plot_roc_curve(dataset_dir)

class FaceRecognitionVisualizer:
    def __init__(self, recognizer):
        self.recognizer = recognizer
    
    def plot_3d_threshold_analysis(self, dataset_dir):
        """สร้างกราฟ 3 มิติแสดง FAR, FRR และ Accuracy ที่เปลี่ยนไปตาม Threshold"""
        # เก็บค่าต่างๆ สำหรับพล็อตกราฟ
        thresholds = np.linspace(0.25, 0.45, 20)
        secondary_thresholds = np.linspace(0.3, 0.5, 20)
        
        # สร้างกริดสำหรับค่า thresholds
        T, S = np.meshgrid(thresholds, secondary_thresholds)
        
        # เก็บผลลัพธ์
        FAR = np.zeros_like(T)
        FRR = np.zeros_like(T)
        Accuracy = np.zeros_like(T)
        
        # คำนวณค่า FAR, FRR และ Accuracy สำหรับแต่ละคู่ threshold
        for i in range(len(thresholds)):
            for j in range(len(secondary_thresholds)):
                self.recognizer.person_stats["Hutch"]["threshold"] = T[i,j]
                self.recognizer.person_stats["Hutch"]["secondary_threshold"] = S[i,j]
                
                result = self.recognizer.evaluate_on_dataset(dataset_dir)
                
                if "error" not in result:
                    FAR[i,j] = result["far"]
                    FRR[i,j] = result["frr"]
                    Accuracy[i,j] = result["accuracy"]
        
        # สร้าง figure 3D
        fig = plt.figure(figsize=(18, 5))
        
        # กราฟ FAR
        ax1 = fig.add_subplot(131, projection='3d')
        surf1 = ax1.plot_surface(T, S, FAR, cmap='viridis')
        ax1.set_title('FAR vs Thresholds')
        ax1.set_xlabel('Primary Threshold')
        ax1.set_ylabel('Secondary Threshold')
        ax1.set_zlabel('FAR')
        fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)
        
        # กราฟ FRR
        ax2 = fig.add_subplot(132, projection='3d')
        surf2 = ax2.plot_surface(T, S, FRR, cmap='plasma')
        ax2.set_title('FRR vs Thresholds')
        ax2.set_xlabel('Primary Threshold')
        ax2.set_ylabel('Secondary Threshold')
        ax2.set_zlabel('FRR')
        fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)
        
        # กราฟ Accuracy
        ax3 = fig.add_subplot(133, projection='3d')
        surf3 = ax3.plot_surface(T, S, Accuracy, cmap='magma')
        ax3.set_title('Accuracy vs Thresholds')
        ax3.set_xlabel('Primary Threshold')
        ax3.set_ylabel('Secondary Threshold')
        ax3.set_zlabel('Accuracy')
        fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=5)
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, dataset_dir):
        """สร้างกราฟ Confusion Matrix"""
        result = self.recognizer.evaluate_on_dataset(dataset_dir)
        
        if "error" in result:
            print(f"Error: {result['error']}")
            return
        
        cm = result["confusion_matrix"]
        categories = ['True Positives', 'False Positives', 'False Negatives', 'True Negatives']
        values = [cm["true_positives"], cm["false_positives"], 
                 cm["false_negatives"], cm["true_negatives"]]
        
        plt.figure(figsize=(8, 6))
        bars = plt.bar(categories, values, color=['green', 'red', 'orange', 'blue'])
        
        # เพิ่มค่าตัวเลขบนแต่ละแท่ง
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom')
        
        plt.title('Confusion Matrix')
        plt.ylabel('Count')
        plt.xticks(rotation=15)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # เพิ่ม annotation สำหรับ FAR และ FRR
        plt.annotate(f'FAR: {result["far"]:.1%}\nFRR: {result["frr"]:.1%}',
                    xy=(0.7, 0.9), xycoords='axes fraction',
                    bbox=dict(boxstyle="round", fc="w"))
        
        plt.show()
    
    def plot_roc_curve(self, dataset_dir):
        """สร้างกราฟ ROC Curve"""
        # เก็บค่าจริงและค่าคาดการณ์
        y_true = []
        y_scores = []
        
        # Process known people
        known_dir = os.path.join(dataset_dir, "TEST")
        if os.path.exists(known_dir):
            for person_name in os.listdir(known_dir):
                person_dir = os.path.join(known_dir, person_name)
                if os.path.isdir(person_dir):
                    for image_file in os.listdir(person_dir):
                        if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                            image_path = os.path.join(person_dir, image_file)
                            result = self.recognizer.recognize_faces(image_path, strict_mode=True)
                            
                            if "faces" in result:
                                for face in result["faces"]:
                                    y_true.append(1 if person_name == face["name"] else 0)
                                    y_scores.append(1 - face["distance"])
        
        # Process unknown people
        unknown_dir = os.path.join(dataset_dir, "unknow")
        if os.path.exists(unknown_dir):
            for image_file in os.listdir(unknown_dir):
                if image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_path = os.path.join(unknown_dir, image_file)
                    result = self.recognizer.recognize_faces(image_path, strict_mode=True)
                    
                    if "faces" in result:
                        for face in result["faces"]:
                            y_true.append(1 if face["name"] == "unknown" else 0)
                            y_scores.append(1 - face["distance"])
        
        if not y_true:
            print("No data for ROC curve")
            return
        
        # คำนวณ ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        # สร้างกราฟ
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (FAR)')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        
        # แสดงจุดที่ optimal (ใกล้มุมซ้ายบนสุด)
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        plt.scatter(fpr[optimal_idx], tpr[optimal_idx], marker='o', color='red')
        plt.annotate(f'Optimal Threshold: {optimal_threshold:.2f}\n(FPR={fpr[optimal_idx]:.2f}, TPR={tpr[optimal_idx]:.2f})',
                    xy=(fpr[optimal_idx], tpr[optimal_idx]), xytext=(20, -20),
                    textcoords='offset points', ha='right', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        plt.grid(True)
        plt.show()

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
    
    # Then run full evaluation with optimal settings
    print("\nRunning optimized evaluation...")
    optimal_eval = recognizer.evaluate_on_dataset(dataset_path, strict_mode=True)
    
    print("\nOptimized evaluation results:")
    if "error" in optimal_eval:
        print(f"Error: {optimal_eval['error']}")
    else:
        print(f"Accuracy: {optimal_eval['accuracy']:.1%}")
        print(f"False Acceptance Rate (FAR): {optimal_eval['far']:.1%}")
        print(f"False Rejection Rate (FRR): {optimal_eval['frr']:.1%}")
        
        print("\nConfusion Matrix:")
        cm = optimal_eval['confusion_matrix']
        print(f"True Positives (TP): {cm['true_positives']}")
        print(f"False Positives (FP): {cm['false_positives']}")
        print(f"True Negatives (TN): {cm['true_negatives']}")
        print(f"False Negatives (FN): {cm['false_negatives']}")
        
        if optimal_eval['false_positives']:
            print("\nExamples of False Positives:")
            for i, fp in enumerate(optimal_eval['false_positives'], 1):
                print(f"{i}. {fp['image']} recognized as {fp['got']} "
                      f"(distance: {fp['distance']:.3f}, reason: {fp.get('reason', 'N/A')})")
        
        if optimal_eval['false_negatives']:
            print("\nExamples of False Negatives:")
            for i, fn in enumerate(optimal_eval['false_negatives'], 1):
                print(f"{i}. {fn['image']} (expected {fn['expected']}, got {fn['got']}, "
                      f"distance: {fn['distance']:.3f})")
    recognizer.visualize_performance(dataset_path)
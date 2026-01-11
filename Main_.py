import math
import time
import cv2
import cvzone
import face_recognition
import pickle
import numpy as np
import threading
from ultralytics import YOLO
import os
import requests
from datetime import datetime
from typing import Optional, Dict, Tuple, List
from dotenv import load_dotenv
load_dotenv() 
# Configuration
CONFIG = {
    'server_url': os.getenv('Server_url'),
    'api_key': os.getenv('Api_key'),
    'device_id': "lab_camera_01",
    'gps_location': "13.7563,100.5018",
    'face_model_path': os.getenv('Face_model_path'),
    'yolo_model_path': os.getenv('Yolo_model_path'),
    'confidence_threshold': 0.3,
    'face_match_tolerance': 0.4,
    'image_save_dir': 'captured_images',
    'log_dir': 'logs',
    'report_interval': 3,  
    'intrusion_cooldown': 9,  # cooldown สำหรับการรายงาน intrusion เดิม
    'discord_webhook_url': os.getenv('Discord_webhook_url')
}

class FaceRecognitionSystem:
    def __init__(self):
        # Load models
        self.known_encodings, self.known_labels = self._load_face_model()
        self.yolo_model = YOLO(CONFIG['yolo_model_path'])
        self.class_names = ["fake", "real"]
        
        # Initialize video stream
        self.video_stream = self._init_video_stream(0)
        self.running = True
        
        # Create directories if not exist
        os.makedirs(CONFIG['image_save_dir'], exist_ok=True)
        os.makedirs(CONFIG['log_dir'], exist_ok=True)
        
        # Data for periodic reporting
        self.detection_data = []
        self.last_report_time = time.time()
        self.data_lock = threading.Lock()
        self.last_intrusion_reports = {}  # เก็บเวลารายงาน intrusion ล่าสุด

    def _load_face_model(self) -> Tuple[list, list]:
        """Load face encodings and labels from pickle file"""
        with open(CONFIG['face_model_path'], 'rb') as f:
            model_data = pickle.load(f)
        return model_data['encodings'], model_data['labels']

    def _init_video_stream(self, video_source):
        """Initialize video stream with threading"""
        cap = cv2.VideoCapture(video_source)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return cap

    def _compare_faces(self, face_encoding: np.ndarray) -> Tuple[str, float]:
        """Compare face with known encodings"""
        face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
        best_match_idx = np.argmin(face_distances)
        match_score = 100 - (face_distances[best_match_idx] * 100)

        if face_distances[best_match_idx] < CONFIG['face_match_tolerance']:
            person_name = self.known_labels[best_match_idx].split('.')[0]
            person_name = ''.join([i for i in person_name if not i.isdigit()])
            return person_name, match_score
        return "Unknown", 0.0

    def _save_image(self, frame: np.ndarray, status: str, person_name: str) -> str:
        """Save image to disk and return path"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{CONFIG['image_save_dir']}/{person_name}_{status}_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        return filename

    def _log_event(self, message: str):
        """Log event to file"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(f"{CONFIG['log_dir']}/event_log.txt", 'a') as f:
            f.write(f"{timestamp} - {message}\n")

    def _alert_discord(self, message: str, title: str = "Face Recognition Alert"):
        """Send alert to Discord webhook"""
        embed = {
            "embeds": [
                {
                    "title": title,
                    "description": message,
                    "color": 0xff0000,  # สีแดง
                    "footer": {
                        "text": "ระบบ Face Recognition"
                    },
                    "timestamp": datetime.now().isoformat()
                }
            ]
        }
        try:
            response = requests.post(
                CONFIG['discord_webhook_url'],
                json=embed,
                timeout=5
            )
            if response.status_code != 200:
                self._log_event(f"Failed to send Discord notification. Status code: {response.status_code}")
            else:
                self._log_event("Notification sent to Discord successfully.")
        except Exception as e:
            self._log_event(f"Error sending Discord notification: {e}")

    def _should_report_intrusion(self, user_id: str) -> bool:
        """ตรวจสอบว่าควรรายงาน intrusion หรือไม่"""
        current_time = time.time()
        last_reported = self.last_intrusion_reports.get(user_id, 0)
        
        # ถ้ายังไม่เคยรายงาน หรือผ่าน cooldown period แล้ว
        if current_time - last_reported >= CONFIG['intrusion_cooldown']:
            self.last_intrusion_reports[user_id] = current_time
            return True
        return False

    def _send_to_server(self, data_list: List[Dict]) -> bool:
        """Send data to PHP server"""
        try:
            # กรองเฉพาะข้อมูลที่ต้องการรายงาน (Unknown หรือ Fake) และผ่าน cooldown
            report_data = [
                data for data in data_list 
                if data['status'] in ['unknown', 'fake'] and 
                self._should_report_intrusion(data['user_id'])
            ]
            
            if not report_data:
                return True
                
            # สร้าง payload สำหรับส่งข้อมูล
            payloads = []
            for data in report_data:
                payload = {
                    'api_key': CONFIG['api_key'],
                    'user_id': "Unknown" if data['status'] in ['unknown', 'fake'] else data['user_id'],
                    'device_id': CONFIG['device_id'],
                    'status': 'intrusion' if data['status'] in ['unknown', 'fake'] else 'normal',
                    'image_path': data.get('image_path', ''),
                    'timestamp': data['timestamp'],
                    'gps_location': CONFIG['gps_location']
                }
                payloads.append(payload)
            
            # ส่งข้อมูลแบบ batch
            success_count = 0
            for payload in payloads:
                try:
                    response = requests.post(
                        CONFIG['server_url'],
                        data=payload,
                        timeout=5
                    )
                    
                    if response.status_code == 200:
                        success_count += 1
                        # Send Discord alert for intrusions
                        if payload['status'] == 'intrusion':
                            alert_message = (
                                f"🚨 **Intrusion Detected** 🚨\n"
                                f"**Device ID:** {payload['device_id']}\n"
                                f"**Location:** {payload['gps_location']}\n"
                                f"**Time:** {payload['timestamp']}\n"
                                f"**Status:** {'Unknown Person' if payload['user_id'] == 'Unknown' else 'Fake Face'}"
                            )
                            self._alert_discord(alert_message)
                    else:
                        self._log_event(f"Server error for {payload['user_id']}: HTTP {response.status_code}")
                except Exception as e:
                    self._log_event(f"Error sending data for {payload['user_id']}: {str(e)}")
            
            self._log_event(f"Sent {success_count}/{len(payloads)} reports to server")
            return success_count == len(payloads)
                
        except Exception as e:
            self._log_event(f"Connection error: {str(e)}")
            return False

    def _process_frame(self, frame: np.ndarray):
        """Process each frame for face recognition"""
        # Convert frame to RGB and resize
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.5, fy=0.5)
        
        # Face detection
        face_locations = face_recognition.face_locations(small_frame, model='hog')
        face_encodings = face_recognition.face_encodings(small_frame, face_locations)
        
        # YOLO detection
        results = self.yolo_model(frame, stream=True, verbose=False)
        
        current_time = time.time()
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Process face detections
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Scale back face locations
            top, right, bottom, left = top*2, right*2, bottom*2, left*2
            
            # Recognize face
            person_name, confidence = self._compare_faces(face_encoding)
            status = "recognized" if person_name != "Unknown" else "unknown"
            color = (0, 255, 0) if status == "recognized" else (0, 0, 255)
            
            # Draw face bounding box
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom-35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, f"{person_name} ({confidence:.1f}%)", 
                       (left+6, bottom-6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            
            # เตรียมข้อมูลสำหรับรายงาน
            report_data = {
                'user_id': person_name,
                'status': status,
                'timestamp': timestamp_str
            }
            
            # ถ้าเป็น unknown หรือ fake ให้บันทึกรูป
            if status in ['unknown', 'fake']:
                image_path = self._save_image(frame, status, person_name)
                report_data['image_path'] = image_path
            
            with self.data_lock:
                self.detection_data.append(report_data)
        
        # Process YOLO detections
        for r in results:
            for box in r.boxes:
                conf = math.ceil((box.conf[0] * 100)) / 100
                if conf > CONFIG['confidence_threshold']:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    status = self.class_names[cls]
                    color = (0, 255, 0) if status == 'real' else (0, 0, 255)
                    
                    # Draw detection box
                    cvzone.cornerRect(frame, (x1, y1, x2-x1, y2-y1), colorC=color, colorR=color)
                    cvzone.putTextRect(frame, f"{status.upper()} {int(conf*100)}%",
                                     (max(0, x1), max(35, y1)), scale=2, thickness=4, 
                                     colorR=color, colorB=color)
                    
                    # Handle fake detection
                    if status == 'fake':
                        image_path = self._save_image(frame, "fake", "fake_face")
                        
                        with self.data_lock:
                            self.detection_data.append({
                                'user_id': "Unknown",
                                'status': 'fake',
                                'image_path': image_path,
                                'timestamp': timestamp_str
                            })

    def _periodic_report(self):
        """Send periodic report to server every configured interval"""
        while self.running:
            current_time = time.time()
            if current_time - self.last_report_time >= CONFIG['report_interval']:
                with self.data_lock:
                    if self.detection_data:
                        # สรุปข้อมูลก่อนส่ง (ลดข้อมูลซ้ำซ้อน)
                        unique_data = {}
                        for data in self.detection_data:
                            key = (data['user_id'], data['status'])
                            if key not in unique_data or 'image_path' in data:
                                unique_data[key] = data
                        
                        self._send_to_server(list(unique_data.values()))
                        self.detection_data = []  # ล้างข้อมูลหลังจากส่ง
                    self.last_report_time = current_time
            time.sleep(1)

    def run(self):
        """Main execution loop"""
        prev_time = time.time()
        
        # Start periodic report thread
        report_thread = threading.Thread(target=self._periodic_report, daemon=True)
        report_thread.start()
        
        while self.running:
            ret, frame = self.video_stream.read()
            if not ret:
                continue
            
            # Process frame
            self._process_frame(frame)
            
            # Calculate FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            
            # Display FPS
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            # Show remaining time until next report
            time_remaining = max(0, CONFIG['report_interval'] - (time.time() - self.last_report_time))
            cv2.putText(frame, f"Next report in: {int(time_remaining)}s", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Show frame
            cv2.imshow("Face Recognition System", frame)
            
            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
        
        # Cleanup
        self.video_stream.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    system = FaceRecognitionSystem()
    system.run()
import cv2
import face_recognition
import pickle
import numpy as np
import time
import threading

# โหลดข้อมูล encodings
def load_face_model(model_path='D:\\Main_PRO_IOT\\Z_Face_Recognition\\face_encodings.pkl'):
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data['encodings'], model_data['labels']

# เปรียบเทียบใบหน้า
def compare_faces(known_encodings, known_labels, face_encoding, tolerance=0.4):
    face_distances = face_recognition.face_distance(known_encodings, face_encoding)
    best_match_index = np.argmin(face_distances)
    match_score = 100 - (face_distances[best_match_index] * 100)

    if face_distances[best_match_index] < tolerance:
        person_name = known_labels[best_match_index].split('.')[0]
        person_name = ''.join([i for i in person_name if not i.isdigit()])
        return person_name, match_score
    return "Unknown", 0.0

# ดึงข้อมูลจากกล้องแบบ multi-threading
class VideoStream:
    def __init__(self, video_source):
        self.cap = cv2.VideoCapture(video_source)
        self.cap.set(cv2.CAP_PROP_FPS, 30)  # ตั้งค่าให้กล้องดึง 30 FPS (ถ้ากล้องรองรับ)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # ลดขนาดภาพ
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # ลดขนาดภาพ
        self.running = True
        self.frame = None
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()

# เริ่มต้นระบบ
def start_face_recognition_system(video_path):
    known_encodings, known_labels = load_face_model('D:\\Main_PRO_IOT\\Z_Face_Recognition\\face_encodings.pkl')
    video_stream = VideoStream(video_path)
    
    prev_time = time.time()
    frame_skip = 1  # ปรับเป็น 1 เพื่อเพิ่ม FPS

    while True:
        frame = video_stream.read()
        if frame is None:
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.5, fy=0.5)

        # ใช้ 'hog' ที่เร็วขึ้นถ้า 'cnn' ช้าเกินไป
        face_locations = face_recognition.face_locations(small_frame, model='hog')
        face_encodings = face_recognition.face_encodings(small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2

            person_name, match_score = compare_faces(known_encodings, known_labels, face_encoding, tolerance=0.4)
            color = (0, 255, 0) if person_name != "Unknown" else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            
            label = f"{person_name} ({match_score:.2f}%)" if person_name != "Unknown" else "Unknown"
            cv2.putText(frame, label, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_stream.stop()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    video_path = 0  # เปลี่ยนเป็น 0 ถ้าต้องการใช้กล้อง
    start_face_recognition_system(video_path)

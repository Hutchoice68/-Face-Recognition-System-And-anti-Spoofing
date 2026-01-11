import os
import cv2
import time
from datetime import datetime
import tkinter as tk
from tkinter import simpledialog
import cvzone
from cvzone.FaceDetectionModule import FaceDetector

class AutoFaceRecognitionCollector:
    def __init__(self):
        # ตั้งค่าโฟลเดอร์เก็บข้อมูล
        self.output_dir = "D:\\Main_PRO_IOT\\Z_Face_Recognition\\Data_Person"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # ตั้งค่าการตรวจสอบใบหน้า
        self.confidence = 0.8
        self.blur_threshold = 35  # ค่าความเบลอ (ยิ่งมากยิ่งคมชัด)
        self.save_interval = 2.0  # บันทึกทุก 2 วินาที
        self.last_save_time = time.time()
        
        # ตั้งค่าการเพิ่มขอบเขตใบหน้า
        self.offset_percentage_w = 10
        self.offset_percentage_h = 20
        
        # ตั้งค่ากล้อง
        self.cam_width, self.cam_height = 640, 480
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, self.cam_width)
        self.cap.set(4, self.cam_height)
        
        # ตัวตรวจจับใบหน้า (ใช้จาก cvzone)
        self.detector = FaceDetector()
        
        # GUI ป้อนชื่อบุคคล
        self.person_name = self.get_person_name()
        if not self.person_name:
            print("ไม่ได้ป้อนชื่อบุคคล โปรแกรมจะปิดตัวเอง")
            exit()
            
        # โฟลเดอร์เฉพาะบุคคล
        self.person_dir = f"{self.output_dir}/{self.person_name}"
        os.makedirs(self.person_dir, exist_ok=True)
        
        # นับจำนวนภาพที่บันทึก
        self.saved_count = 0

    def get_person_name(self):
        """เปิด GUI ป้อนชื่อบุคคล"""
        root = tk.Tk()
        root.withdraw()
        return simpledialog.askstring("ระบบบันทึกใบหน้า", "ป้อนชื่อบุคคล:")

    def is_face_valid(self, face_img):
        """ตรวจสอบคุณภาพใบหน้า"""
        if face_img is None or face_img.size == 0:
            return False
            
        # ตรวจสอบความคมชัด
        blur_value = int(cv2.Laplacian(face_img, cv2.CV_64F).var())
        return blur_value > self.blur_threshold

    def auto_save_face(self, img, bboxs):
        """บันทึกภาพใบหน้าอัตโนมัติตามช่วงเวลา"""
        current_time = time.time()
        if current_time - self.last_save_time >= self.save_interval and bboxs:
            list_blur = []
            
            for bbox in bboxs:
                x, y, w, h = bbox["bbox"]
                score = bbox["score"][0]
                
                if score > self.confidence:
                    # เพิ่มขอบเขตใบหน้า
                    offset_w = (self.offset_percentage_w / 100) * w
                    x = int(x - offset_w)
                    w = int(w + offset_w * 2)
                    offset_h = (self.offset_percentage_h / 100) * h
                    y = int(y - offset_h * 3)
                    h = int(h + offset_h * 3.5)
                    
                    # ตรวจสอบค่าต่ำกว่า 0
                    x, y, w, h = max(x, 0), max(y, 0), max(w, 0), max(h, 0)
                    
                    # ตัดส่วนใบหน้า
                    face_img = img[y:y+h, x:x+w]
                    
                    # ตรวจสอบความคมชัด
                    if self.is_face_valid(face_img):
                        list_blur.append(True)
            
            # บันทึกเมื่อใบหน้าทุกอันคมชัด
            if all(list_blur) and list_blur:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                img_path = f"{self.person_dir}/{timestamp}_{self.saved_count}.jpg"
                
                # บันทึกภาพเท่านั้น
                cv2.imwrite(img_path, img)
                
                self.saved_count += 1
                print(f"บันทึกภาพอัตโนมัติ: {img_path}")
                self.last_save_time = current_time

    def run(self):
        print(f"\nเริ่มบันทึกข้อมูลอัตโนมัติสำหรับ: {self.person_name}")
        print("คำแนะนำ:")
        print("- เคลื่อนไหวศีรษะช้าๆ เพื่อบันทึกหลายมุม")
        print("- ระบบจะบันทึกภาพอัตโนมัติทุก 2 วินาทีเมื่อพบใบหน้าที่ชัดเจน")
        print("- กด 'q' เพื่อออกจากโปรแกรม\n")
        
        while True:
            success, img = self.cap.read()
            if not success:
                print("ไม่สามารถอ่านภาพจากกล้องได้")
                break
                
            img_out = img.copy()
            img, bboxs = self.detector.findFaces(img, draw=False)
            
            # บันทึกภาพอัตโนมัติ
            self.auto_save_face(img_out, bboxs)
            
            # วาดกรอบและข้อมูล
            if bboxs:
                for bbox in bboxs:
                    x, y, w, h = bbox["bbox"]
                    score = bbox["score"][0]
                    
                    if score > self.confidence:
                        # เพิ่มขอบเขตใบหน้า
                        offset_w = (self.offset_percentage_w / 100) * w
                        x = int(x - offset_w)
                        w = int(w + offset_w * 2)
                        offset_h = (self.offset_percentage_h / 100) * h
                        y = int(y - offset_h * 3)
                        h = int(h + offset_h * 3.5)
                        
                        # ตรวจสอบค่าต่ำกว่า 0
                        x, y, w, h = max(x, 0), max(y, 0), max(w, 0), max(h, 0)
                        
                        # ตรวจสอบความคมชัด
                        face_img = img[y:y+h, x:x+w]
                        blur_value = int(cv2.Laplacian(face_img, cv2.CV_64F).var())
                        
                        if blur_value > self.blur_threshold:
                            color = (0, 255, 0)  # สีเขียว = ใบหน้าที่ใช้ได้
                            status = f"VALID (Blur: {blur_value})"
                        else:
                            color = (0, 0, 255)  # สีแดง = ใบหน้าไม่ผ่านเกณฑ์
                            status = f"INVALID (Blur: {blur_value})"
                        
                        cv2.rectangle(img_out, (x, y), (x+w, y+h), color, 2)
                        cvzone.putTextRect(img_out, status, (x, y-30), scale=1, thickness=2, colorR=color)
            
            # แสดงข้อมูล
            cvzone.putTextRect(img_out, f"Saved: {self.saved_count}", (10, 30), scale=1, thickness=2)
            cvzone.putTextRect(img_out, f"Person: {self.person_name}", (10, 60), scale=1, thickness=2)
            cvzone.putTextRect(img_out, "Auto-saving...", (10, 90), scale=1, thickness=2)
            
            cv2.imshow("Auto Face Recognition Collection", img_out)
            
            # ปิดโปรแกรมเมื่อกด q
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()
        print(f"\nบันทึกข้อมูลเสร็จสิ้น! รวม {self.saved_count} ภาพ")
        print(f"ข้อมูลถูกบันทึกที่: {os.path.abspath(self.person_dir)}")

if __name__ == "__main__":
    collector = AutoFaceRecognitionCollector()
    collector.run()
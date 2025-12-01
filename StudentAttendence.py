"""
Student Attendance System with GUI
Features:
- Modern tkinter-based interface
- Register student with face capture
- Train face recognition model
- Real-time attendance marking
- Manual attendance entry
- View and export reports
- SQLite storage

Dependencies:
- Python 3.8+
- OpenCV (pip install opencv-python)
- numpy (pip install numpy)
- Pillow (pip install pillow)
"""

import os
import cv2
import numpy as np
import sqlite3
import csv
from datetime import datetime, date
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import threading

# --------------------------- Config ---------------------------
DATASET_DIR = 'dataset'
TRAINER_FILE = 'trainer.yml'
HAAR_CASCADE = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
DB_FILE = 'attendance.db'
CAPTURE_COUNT = 30
CAMERA_ID = 0

# --------------------------- Database ---------------------------

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_code TEXT UNIQUE,
        name TEXT,
        created_at TEXT
    )
    ''')
    c.execute('''
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER,
        student_code TEXT,
        name TEXT,
        date TEXT,
        time TEXT,
        method TEXT,
        UNIQUE(student_id, date)
    )
    ''')
    conn.commit()
    conn.close()

def ensure_dirs():
    os.makedirs(DATASET_DIR, exist_ok=True)

def get_connection():
    return sqlite3.connect(DB_FILE)

# --------------------------- Core Functions ---------------------------

def get_images_and_labels(dataset_path=DATASET_DIR):
    image_paths = []
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.lower().endswith(('.jpg', '.png')):
                image_paths.append(os.path.join(root, f))

    face_samples = []
    ids = []
    for image_path in image_paths:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        filename = os.path.basename(image_path)
        student_code = filename.split('_')[0]
        conn = get_connection()
        c = conn.cursor()
        c.execute('SELECT id FROM students WHERE student_code = ?', (student_code,))
        row = c.fetchone()
        conn.close()
        if row:
            face_samples.append(img)
            ids.append(row[0])
    return face_samples, ids

def mark_attendance(student_id, student_code, name, method='recognition'):
    today = date.today().isoformat()
    now = datetime.now().time().strftime('%H:%M:%S')
    conn = get_connection()
    c = conn.cursor()
    try:
        c.execute('INSERT INTO attendance (student_id, student_code, name, date, time, method) VALUES (?, ?, ?, ?, ?, ?)',
                  (student_id, student_code, name, today, now, method))
        conn.commit()
        conn.close()
        return True, f'Attendance recorded for {name}'
    except sqlite3.IntegrityError:
        conn.close()
        return False, f'Attendance already recorded for {name} today'

# --------------------------- GUI Application ---------------------------

class AttendanceSystemGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Student Attendance System")
        self.root.geometry("900x600")
        self.root.configure(bg='#f0f0f0')
        
        ensure_dirs()
        init_db()
        
        self.camera_active = False
        self.video_thread = None
        
        self.create_widgets()
        
    def create_widgets(self):
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        tk.Label(title_frame, text="Student Attendance System", 
                font=('Arial', 20, 'bold'), bg='#2c3e50', fg='white').pack(pady=15)
        
        # Main container
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Left panel - Buttons
        left_frame = tk.Frame(main_frame, bg='#f0f0f0')
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        button_style = {
            'font': ('Arial', 11),
            'width': 25,
            'height': 2,
            'bg': '#3498db',
            'fg': 'white',
            'relief': tk.FLAT,
            'cursor': 'hand2'
        }
        
        tk.Button(left_frame, text="Register New Student", command=self.register_student_window,
                 **button_style).pack(pady=5)
        
        train_style = button_style.copy()
        train_style['bg'] = '#2ecc71'
        tk.Button(left_frame, text="Train Model", command=self.train_model,
                 **train_style).pack(pady=5)
        
        recog_style = button_style.copy()
        recog_style['bg'] = '#e74c3c'
        tk.Button(left_frame, text="Start Attendance (Camera)", command=self.start_recognition,
                 **recog_style).pack(pady=5)
        
        manual_style = button_style.copy()
        manual_style['bg'] = '#f39c12'
        tk.Button(left_frame, text="Manual Attendance", command=self.manual_attendance_window,
                 **manual_style).pack(pady=5)
        
        view_style = button_style.copy()
        view_style['bg'] = '#9b59b6'
        tk.Button(left_frame, text="View Students", command=self.view_students,
                 **view_style).pack(pady=5)
        
        attendance_style = button_style.copy()
        attendance_style['bg'] = '#1abc9c'
        tk.Button(left_frame, text="View Attendance", command=self.view_attendance,
                 **attendance_style).pack(pady=5)
        
        export_style = button_style.copy()
        export_style['bg'] = '#34495e'
        tk.Button(left_frame, text="Export to CSV", command=self.export_csv,
                 **export_style).pack(pady=5)
        
        # Right panel - Display area
        right_frame = tk.Frame(main_frame, bg='white', relief=tk.RIDGE, bd=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.display_label = tk.Label(right_frame, text="Welcome to Attendance System\n\nSelect an option to begin",
                                     font=('Arial', 14), bg='white', fg='#7f8c8d')
        self.display_label.pack(expand=True)
        
    def register_student_window(self):
        window = tk.Toplevel(self.root)
        window.title("Register Student")
        window.geometry("400x250")
        window.configure(bg='#ecf0f1')
        
        tk.Label(window, text="Register New Student", font=('Arial', 16, 'bold'),
                bg='#ecf0f1').pack(pady=20)
        
        frame = tk.Frame(window, bg='#ecf0f1')
        frame.pack(pady=10)
        
        tk.Label(frame, text="Student Code:", font=('Arial', 11), bg='#ecf0f1').grid(row=0, column=0, sticky='e', padx=5, pady=10)
        code_entry = tk.Entry(frame, font=('Arial', 11), width=20)
        code_entry.grid(row=0, column=1, padx=5, pady=10)
        
        tk.Label(frame, text="Student Name:", font=('Arial', 11), bg='#ecf0f1').grid(row=1, column=0, sticky='e', padx=5, pady=10)
        name_entry = tk.Entry(frame, font=('Arial', 11), width=20)
        name_entry.grid(row=1, column=1, padx=5, pady=10)
        
        def start_capture():
            code = code_entry.get().strip()
            name = name_entry.get().strip()
            if not code or not name:
                messagebox.showerror("Error", "Please fill in all fields")
                return
            window.destroy()
            self.capture_faces(code, name)
        
        tk.Button(window, text="Start Face Capture", command=start_capture,
                 font=('Arial', 12), bg='#3498db', fg='white', width=20, height=2).pack(pady=20)
    
    def capture_faces(self, student_code, name):
        conn = get_connection()
        c = conn.cursor()
        now = datetime.now().isoformat()
        try:
            c.execute('INSERT INTO students (student_code, name, created_at) VALUES (?, ?, ?)',
                     (student_code, name, now))
            conn.commit()
        except sqlite3.IntegrityError:
            messagebox.showerror("Error", f"Student code '{student_code}' already exists")
            conn.close()
            return
        conn.close()
        
        student_dir = os.path.join(DATASET_DIR, student_code)
        os.makedirs(student_dir, exist_ok=True)
        
        cam = cv2.VideoCapture(CAMERA_ID)
        detector = cv2.CascadeClassifier(HAAR_CASCADE)
        
        count = 0
        while True:
            ret, img = cam.read()
            if not ret:
                messagebox.showerror("Error", "Failed to access camera")
                break
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
            
            for (x, y, w, h) in faces:
                count += 1
                face_img = gray[y:y+h, x:x+w]
                file_path = os.path.join(student_dir, f"{student_code}_{count}.jpg")
                cv2.imwrite(file_path, face_img)
                cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(img, f"Captured: {count}/{CAPTURE_COUNT}", (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.putText(img, f"Capturing for {name} - Press ESC to abort", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow('Face Capture', img)
            
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                messagebox.showwarning("Aborted", "Capture aborted by user")
                break
            if count >= CAPTURE_COUNT:
                messagebox.showinfo("Success", f"Successfully captured {count} images for {name}")
                break
        
        cam.release()
        cv2.destroyAllWindows()
    
    def train_model(self):
        def train():
            try:
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                faces, ids = get_images_and_labels()
                if len(faces) == 0:
                    messagebox.showerror("Error", "No training data found. Register students first.")
                    return
                recognizer.train(faces, np.array(ids))
                recognizer.write(TRAINER_FILE)
                messagebox.showinfo("Success", f"Model trained successfully with {len(faces)} samples")
            except Exception as e:
                messagebox.showerror("Error", f"Training failed: {str(e)}")
        
        threading.Thread(target=train, daemon=True).start()
    
    def start_recognition(self):
        if not os.path.exists(TRAINER_FILE):
            messagebox.showerror("Error", "No trained model found. Train the model first.")
            return
        
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINER_FILE)
        cascade = cv2.CascadeClassifier(HAAR_CASCADE)
        
        conn = get_connection()
        c = conn.cursor()
        c.execute('SELECT id, student_code, name FROM students')
        students = {row[0]: {'code': row[1], 'name': row[2]} for row in c.fetchall()}
        conn.close()
        
        cam = cv2.VideoCapture(CAMERA_ID)
        
        while True:
            ret, img = cam.read()
            if not ret:
                break
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
            
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                student_id, confidence = recognizer.predict(face_img)
                
                if confidence < 100:
                    info = students.get(student_id)
                    if info:
                        success, msg = mark_attendance(student_id, info['code'], info['name'], 'recognition')
                        color = (0, 255, 0) if success else (0, 165, 255)
                        cv2.putText(img, f"{info['name']} ({int(confidence)})", (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    else:
                        cv2.putText(img, 'Unknown', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    cv2.putText(img, 'Unknown', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            cv2.putText(img, "Press ESC to stop", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow('Attendance Recognition', img)
            
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
        
        cam.release()
        cv2.destroyAllWindows()
    
    def manual_attendance_window(self):
        window = tk.Toplevel(self.root)
        window.title("Manual Attendance")
        window.geometry("400x200")
        window.configure(bg='#ecf0f1')
        
        tk.Label(window, text="Manual Attendance Entry", font=('Arial', 16, 'bold'),
                bg='#ecf0f1').pack(pady=20)
        
        frame = tk.Frame(window, bg='#ecf0f1')
        frame.pack(pady=10)
        
        tk.Label(frame, text="Student Code:", font=('Arial', 11), bg='#ecf0f1').grid(row=0, column=0, sticky='e', padx=5, pady=10)
        code_entry = tk.Entry(frame, font=('Arial', 11), width=20)
        code_entry.grid(row=0, column=1, padx=5, pady=10)
        
        def submit():
            code = code_entry.get().strip()
            if not code:
                messagebox.showerror("Error", "Please enter student code")
                return
            
            conn = get_connection()
            c = conn.cursor()
            c.execute('SELECT id, name FROM students WHERE student_code = ?', (code,))
            row = c.fetchone()
            conn.close()
            
            if not row:
                messagebox.showerror("Error", "Student code not found")
                return
            
            student_id, name = row
            success, msg = mark_attendance(student_id, code, name, 'manual')
            if success:
                messagebox.showinfo("Success", msg)
                window.destroy()
            else:
                messagebox.showwarning("Warning", msg)
        
        tk.Button(window, text="Mark Attendance", command=submit,
                 font=('Arial', 12), bg='#f39c12', fg='white', width=20, height=2).pack(pady=20)
    
    def view_students(self):
        window = tk.Toplevel(self.root)
        window.title("View Students")
        window.geometry("600x400")
        
        frame = tk.Frame(window)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        tree = ttk.Treeview(frame, columns=('Code', 'Name', 'Registered'), show='headings')
        tree.heading('Code', text='Student Code')
        tree.heading('Name', text='Name')
        tree.heading('Registered', text='Registered Date')
        
        scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscroll=scrollbar.set)
        
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        conn = get_connection()
        c = conn.cursor()
        c.execute('SELECT student_code, name, created_at FROM students')
        for row in c.fetchall():
            tree.insert('', tk.END, values=row)
        conn.close()
    
    def view_attendance(self):
        window = tk.Toplevel(self.root)
        window.title("View Attendance")
        window.geometry("700x400")
        
        frame = tk.Frame(window)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        tree = ttk.Treeview(frame, columns=('Code', 'Name', 'Date', 'Time', 'Method'), show='headings')
        tree.heading('Code', text='Student Code')
        tree.heading('Name', text='Name')
        tree.heading('Date', text='Date')
        tree.heading('Time', text='Time')
        tree.heading('Method', text='Method')
        
        scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscroll=scrollbar.set)
        
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        conn = get_connection()
        c = conn.cursor()
        c.execute('SELECT student_code, name, date, time, method FROM attendance ORDER BY date DESC, time DESC')
        for row in c.fetchall():
            tree.insert('', tk.END, values=row)
        conn.close()
    
    def export_csv(self):
        filename = filedialog.asksaveasfilename(defaultextension=".csv",
                                                filetypes=[("CSV files", "*.csv")])
        if not filename:
            return
        
        conn = get_connection()
        c = conn.cursor()
        c.execute('SELECT student_code, name, date, time, method FROM attendance')
        rows = c.fetchall()
        conn.close()
        
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Student Code', 'Name', 'Date', 'Time', 'Method'])
            writer.writerows(rows)
        
        messagebox.showinfo("Success", f"Exported {len(rows)} records to {filename}")

def main():
    root = tk.Tk()
    app = AttendanceSystemGUI(root)
    root.mainloop()

if __name__ == '__main__':
    main()
# Smart Security Camera using Computer Vision

---

## Project Overview

This project implements a Smart Security Camera system using Computer Vision to automatically detect persons, identify faces, and alert users in real time through Telegram.

The system uses Machine Learning models for object detection and face recognition to monitor environments such as homes, offices, or public areas — without requiring manual monitoring.

---

## Problem Statement

Traditional CCTV systems only record footage and require manual monitoring.
This project builds an intelligent surveillance system that can:

- Detect humans automatically using deep learning
- Recognize known and unknown faces
- Track multiple persons simultaneously with independent timers
- Alert users instantly via Telegram with captured images
- Log every detection event with entry time, exit time and duration
- Reduce the need for manual camera monitoring completely

---

## Features

- Real-time person detection using YOLOv8
- Multi-object tracking with unique ID per person (ByteTrack)
- Face recognition — known vs unknown identification (DeepFace)
- Independent parallel timer per person in frame
- Every person captured — clarity face image with entry/exit/duration info
- 30 second alert — sound + 2 Telegram images (full frame + clarity face)
- SQLite database logging for all detections and alerts
- Live Streamlit dashboard with charts, stats and image gallery
- Docker support for containerized deployment

---

## Tech Stack

**Programming Language:**
- Python 3.11

**Machine Learning & Computer Vision:**
- YOLOv8n (Ultralytics) — real-time person detection
- DeepFace + Facenet — face recognition
- OpenCV — video processing, face detection, image enhancement
- ByteTrack — multi-object tracking

**Backend & Database:**
- SQLite — detection and event logging
- Loguru — structured logging with daily rotation

**Dashboard & Visualization:**
- Streamlit — live monitoring dashboard
- Plotly — interactive charts

**Alert System:**
- Telegram Bot API — instant photo alerts

**DevOps:**
- Docker — containerized deployment
- python-dotenv — secure secrets management

**Tools:**
- VS Code
- GitHub
- Docker Desktop

---

## Project Structure

```
Smart-Security-Camera/
│
├── src/
│   ├── detector.py           # YOLOv8 detection + ByteTrack tracking
│   ├── timer_manager.py      # Parallel independent timers per person
│   ├── capture.py            # Best face scoring + image enhancement
│   ├── face_recognizer.py    # DeepFace Facenet recognition
│   ├── alert.py              # Telegram alert dispatcher
│   ├── database.py           # SQLite event logging
│   └── logger_config.py      # Loguru setup
│
├── known_faces/              # Register known persons here
│
├── main.py                   # Entry point
├── dashboard.py              # Streamlit live dashboard
├── config.py                 # All settings and constants
│
├── Dockerfile                # Docker image definition
├── docker-compose.yml        # Multi-service orchestration
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
└── README.md
```

---

## Machine Learning Models

### Person Detection — YOLOv8n
- COCO-pretrained model detecting persons in real time
- Achieves 20+ FPS on CPU
- Confidence threshold configurable in `config.py`

### Multi-Object Tracking — ByteTrack
- Assigns unique persistent ID to each person
- Handles occlusion and re-entry with grace period
- Each track ID gets independent timer

### Face Recognition — DeepFace + Facenet
- Facenet model for fast and accurate recognition
- Haar Cascade + eye detection for best face quality scoring
- Laplacian sharpness × face area × eye bonus scoring system
- Runs every 15 frames in background thread for performance

### Image Enhancement
- CLAHE contrast enhancement (LAB colorspace)
- Unsharp mask sharpening
- FastNlMeans denoising
- Applied to all alert images before sending

---


## How It Works

```
Webcam Feed
    ↓
YOLOv8n detects persons
    ↓
ByteTrack assigns unique ID per person
    ↓
Best face scored every frame (sharpness × area × eye bonus)
    ↓
DeepFace identifies known vs unknown (every 15 frames)
    ↓
Independent timer runs per person
    ↓
Person leaves < 30s  →  1 Telegram image (face + info overlay)
Person stays ≥ 30s   →  Sound alert + 2 Telegram images
    ↓
All events logged to SQLite
    ↓
Streamlit dashboard shows live stats
```

---

## Results

The system successfully:

- Detects and tracks multiple persons simultaneously with independent timers
- Recognizes registered faces with name and confidence score displayed live
- Captures clearest face (open eyes priority) throughout the entire visit
- Sends Telegram alerts within 1 second of trigger
- Logs every visit with accurate entry time, exit time and duration

**Telegram alert example:**
```
🔴 30s SECURITY ALERT
──────────────────────────
🚨 UNKNOWN PERSON
──────────────────────────
🕐 In time    : 14:32:10
🚪 Out time   : 14:33:05
⏱ Duration   : 55.2 seconds
🆔 Track ID   : 3
No match in database
```

---

## Future Improvements

- Multi-camera support with multiprocessing
- Cloud storage for captured images (AWS S3)
- Mobile app dashboard
- Night vision / low-light enhancement
- Raspberry Pi edge deployment with ONNX export
- Email alerts as fallback when Telegram fails

---

## Author

**SHAIK MAHAMMAD IRFAN**

Machine Learning Engineer | Computer Vision | Data Science

---

## License

MIT License — free to use and modify.

import os
from dotenv import load_dotenv
load_dotenv()

# Detection
CONFIDENCE_THRESHOLD = 0.5
PERSON_CLASS_ID = 0
DETECTION_FRAME_SKIP = 2

# Timer
ALERT_THRESHOLD_SECONDS = 30

# Capture
CAPTURES_DIR = "captures"
os.makedirs(CAPTURES_DIR, exist_ok=True)

# Logging
LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)

# Alert
ALERT_METHOD = "telegram"

# Email (leave empty, we use telegram)
EMAIL_SENDER = os.getenv("EMAIL_SENDER", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_RECEIVER = os.getenv("EMAIL_RECEIVER", "")

# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Camera
CAMERA_INDEX = 0

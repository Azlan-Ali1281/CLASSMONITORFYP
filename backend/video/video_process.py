import cv2
import time
import os

# 🔥 FORCES TCP: Most Android RTSP streams/MediaMTX setups fail in OpenCV 
# because it defaults to UDP, which often gets blocked or times out.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

RECONNECT_DELAY = 2.0

def video_process(rtsp_url, frame_queue):
    print(f"[VIDEO] Thread started. Target: {rtsp_url}")
    
    cap = None

    while True:
        # 1. INITIALIZE CONNECTION
        if cap is None or not cap.isOpened():
            print("[VIDEO] Connecting to RTSP...")
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            
            # Lower buffer to reduce latency
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                print("[VIDEO] Failed to open RTSP. Retrying in 2s...")
                time.sleep(RECONNECT_DELAY)
                continue
            else:
                print("[VIDEO] Connection established successfully!")

        # 2. READ FRAME
        ret, frame = cap.read()

        # 3. HANDLE FAILURE / STALL
        if not ret or frame is None:
            print("[VIDEO] Stream stalled or connection lost. Re-initializing...")
            if cap:
                cap.release()
            cap = None # Reset to trigger reconnection in next loop
            time.sleep(1.0)
            continue

        # 4. PUSH TO QUEUE
        # We use a non-blocking put to keep the stream "real-time"
        if not frame_queue.full():
            try:
                frame_queue.put_nowait(frame)
            except:
                pass
        else:
            # If queue is full, remove old frame and add new one (keeps feed fresh)
            try:
                frame_queue.get_nowait()
                frame_queue.put_nowait(frame)
            except:
                pass
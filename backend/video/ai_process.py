import time

from backend.video.state_writer import write_state
from backend.app.class_control import is_class_active
from backend.app.services.attention_v8 import compute_attention, BASE_EVENTS
from backend.app.services.body_tracker import detect_and_track_bodies
from backend.app.services.face_recognition import (
    register_all_faces,
    recognize_face,
    detect_faces,
)

DISAPPEAR_TIMEOUT = 2.0
FRAME_SLEEP = 0.002

def ai_process(frame_queue):
    print("[AI] Started")

    register_all_faces("backend/app/static/known_faces")

    track_id_to_name = {}
    last_seen = {}
    
    # CRITICAL: This must stay outside the while loop to never reset
    persistent_stats = {}

    frame_count = 0

    while True:
        if frame_queue.empty():
            time.sleep(0.01)
            continue

        if not is_class_active():
            # If class stops, we keep stats but wait
            time.sleep(0.2)
            continue

        frame = frame_queue.get()
        frame_count += 1
        now = time.time()

        bodies = detect_and_track_bodies(frame, frame_count)
        faces = detect_faces(frame)

        # -------- FACE → BODY MATCH --------
        for (fx1, fy1, fx2, fy2) in faces:
            cx, cy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
            crop = frame[fy1:fy2, fx1:fx2]
            if crop.size == 0: continue

            name, _ = recognize_face(crop)
            if name == "Unknown": continue

            for b in bodies:
                bx1, by1, bx2, by2 = b["bbox"]
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    track_id_to_name[b["id"]] = name

        state = {}

        # -------- PROCESS CURRENT DETECTIONS --------
        for b in bodies:
            tid = b["id"]
            if tid not in track_id_to_name: continue

            name = track_id_to_name[tid]

            mem = compute_attention(name, frame, b["bbox"])
            if mem is None: continue

            # Initialize stats ONLY if they've NEVER been seen before
            if name not in persistent_stats:
                persistent_stats[name] = {
                    "talking": 0,
                    "head_turn": 0,
                    "hand_raised": 0,
                    "phone_usage": 0,
                }

            events = mem.get("events", {})

            # -------- COUNTER INCREMENTS (Trigger-based) --------
            if events.get("hand_raised_start"):
                persistent_stats[name]["hand_raised"] += 1
            
            if events.get("talking_start"):
                persistent_stats[name]["talking"] += 1

            if events.get("head_turn_start"):
                persistent_stats[name]["head_turn"] += 1

            if events.get("phone_usage_start"):
                persistent_stats[name]["phone_usage"] += 1
                print(f"[AI] {name} PHONE DETECTED! Total: {persistent_stats[name]['phone_usage']}")

            # -------- PREPARE STATUS FOR FRONTEND --------
            active_now = [k for k in BASE_EVENTS if events.get(k) is True]
            
            # Manual override if phone_usage is active but not in BASE_EVENTS
            if events.get("phone_usage") is True and "phone_usage" not in active_now:
                active_now.append("phone_usage")

            state[name] = {
                "current_status": active_now or ["idle"],
                "counts": persistent_stats[name].copy(), # Send current cumulative counts
                "last_seen": now,
                "is_present": True,
            }
            last_seen[tid] = now

        # -------- SYNC ABSENT STUDENTS (Don't lose their counts!) --------
        for name, stats in persistent_stats.items():
            if name not in state:
                state[name] = {
                    "current_status": ["absent"],
                    "counts": stats.copy(), # Keep the last known counts visible
                    "last_seen": None,
                    "is_present": False,
                }

        # -------- CLEANUP OLD TRACKS --------
        for tid in list(last_seen):
            if now - last_seen[tid] > DISAPPEAR_TIMEOUT:
                last_seen.pop(tid, None)
                track_id_to_name.pop(tid, None)

        # FINAL WRITE
        write_state(state)
        time.sleep(FRAME_SLEEP)
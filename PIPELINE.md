# Pipeline Overview

## What it does

Takes a sign language video and produces:
- **Segmentation** — start/end timestamps for each sign and sentence
- **Hand crops** — cropped images of left and right hands per sign

---

## Steps

### 1. Video → Pose file
```bash
python generate_pose_from_video.py --video input.mp4 --output input.pose
```
Extracts body skeleton (face, hands, body) from every frame using **MediaPipe Holistic** and saves it as a `.pose` file.

---

### 2. Pose → Segments
```bash
pose_to_segments --pose input.pose --elan output.eaf --video input.mp4
```
A **CNN + Transformer** model reads the `.pose` file and detects the boundaries of each sign and sentence. Outputs:
- `output.eaf` — ELAN annotation file with SIGN and SENTENCE tiers
- Timestamps in seconds (also available as JSON via the Flask server)

Or in Python:
```python
from pose_format import Pose
from sign_language_segmentation.bin import segment_pose

with open("input.pose", "rb") as f:
    pose = Pose.read(f)

eaf, tiers = segment_pose(pose)
# tiers["SIGN"]     → [{"start": frame, "end": frame}, ...]
# tiers["SENTENCE"] → [{"start": frame, "end": frame}, ...]
```

---

### 3. Segments → Sign frames
```bash
python extract_sign_frames.py --video input.mp4 --segments segments.json --output-dir sign_frames/
```
For each detected SIGN interval, extracts the **middle frame** from the video and saves it as a JPEG. Produces `sign_frames/metadata.json`.

---

### 4. Sign frames → Hand crops
```bash
python crop_hands_from_frames.py --frames-dir sign_frames/ --metadata sign_frames/metadata.json --output-dir hand_crops/
```
Runs **MediaPipe Hands** on each sign frame and crops the left and right hand regions. Saves to:
- `hand_crops/left/`
- `hand_crops/right/`
- `hand_crops/metadata.json`

---

## Full pipeline diagram

```
input.mp4
    │
    ▼
generate_pose_from_video.py
    │  (MediaPipe Holistic)
    ▼
input.pose
    │
    ▼
segment_pose()
    │  (CNN + Transformer model)
    ▼
SIGN / SENTENCE timestamps
    │
    ▼
extract_sign_frames.py
    │  (middle frame per sign)
    ▼
sign_frames/
    │
    ▼
crop_hands_from_frames.py
    │  (MediaPipe Hands)
    ▼
hand_crops/left/   hand_crops/right/
```

## Install

```bash
pip install git+https://github.com/sign-language-processing/segmentation
pip install opencv-python mediapipe simple-video-utils
```

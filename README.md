# Face Recognition Attendance (LBPH)

Lightweight face-recognition attendance demo built with OpenCV LBPH. Capture faces, train, then run live recognition to log attendance.

## Prerequisites
- Python 3.x
- Packages: `opencv-contrib-python`, `numpy`, `Pillow` (for dataset capture/training)

Install:
```bash
pip install opencv-contrib-python numpy Pillow
```

## Folder Structure
- `dataset/` face samples captured per user (`User.<id>.<count>.jpg`)
- `trainer/trainer.yml` trained LBPH model
- `Attendance.csv` attendance log (created on first run)
- Scripts: `dataset.py`, `training.py`, `recognition.py`

## Workflow
1) **Capture samples**
   - Run `python dataset.py`
   - Enter a positive integer `user id` (1, 2, 3...).
   - Script saves ~30 cropped face images to `dataset/` and shows capture progress.

2) **Train model**
   - Run `python training.py`
   - Uses Haar cascade to detect faces in `dataset/` images and trains LBPH.
   - Saves model to `trainer/trainer.yml`.

3) **Run recognition + attendance**
   - Update `names` in `recognition.py` to match your user IDs (index 0 is unused placeholder; IDs start at 1).
   - Run `python recognition.py`
   - Press `Esc` to exit. Attendance is appended to `Attendance.csv` for recognized names only.

## Tuning
- Confidence threshold is set to 60 (lower is stricter). Adjust `CONF_THRESHOLD` in `recognition.py` if needed.
- Capture more samples or varied lighting/angles to improve accuracy.

## Troubleshooting
- If `trainer/trainer.yml` is missing, run `dataset.py` then `training.py` first.
- If false positives occur, lower `CONF_THRESHOLD`; if too many unknowns, raise it slightly.
- Ensure webcam access is allowed by the OS.

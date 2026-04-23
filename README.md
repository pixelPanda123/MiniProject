# Tomato Disease Detector

This project now includes a lightweight web app on top of the trained plant disease model.

## What it does

- Serves a browser UI for tomato leaf upload
- Loads the local `best_model.pth` checkpoint once at startup
- Runs classification on an uploaded image
- Returns the predicted class, confidence, and top-3 predictions

## Run locally

Use the Python environment that already has `torch`, `torchvision`, `fastapi`, and `uvicorn` installed, then start the app:

```bash
python3 -m uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in the browser.

## API endpoints

- `GET /api/health`
- `GET /api/classes`
- `POST /api/predict`

`/api/predict` expects a multipart form upload with the field name `file`.

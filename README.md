# Facial-Emotion-Detection-System

1. Create a virtual environment 
   ```bash
   conda create -n facial python=3.10 -y
   ```

2. Activate the virtual environment
   ```bash  
    conda activate facial
   ```

3. Install the required libraries
   ```bash
    pip install -r requirements.txt
   ```

## Run the application

From the repository root, start the FastAPI server.

```bash
python -m uvicorn app:app
```

Open http://127.0.0.1:8000. Upload an image or use the webcam tab to send an image to the local server. The YOLO11 model returns face boxes, expression labels, and confidence scores. The labels describe visible expressions and cannot establish how a person feels.

## Training and deployment

- `best.pt` contains the supplied YOLO11 checkpoint.
- `Facial_Emotion_Detection_using_Yolo11.ipynb` contains the training workflow. Set `ROBOFLOW_API_KEY` in the notebook environment to download the dataset.
- `diagram.excalidraw` contains the editable architecture diagram.
- `Dockerfile` defines a container that serves the app on port 8000.

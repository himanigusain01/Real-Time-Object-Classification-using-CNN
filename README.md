# Real-Time Object Classification using CNN

A CNN-based handwritten digit classifier trained on the MNIST dataset with real-time webcam prediction using OpenCV.

---

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- Webcam (for real-time inference)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/real-time-digit-classifier.git
cd real-time-digit-classifier
```

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train the Model (Optional)
A pre-trained model is already included in `saved_model/`. To retrain from scratch:
```bash
jupyter notebook training.ipynb
```
Run all cells in order. The model will be saved to `saved_model/mnist_cnn.keras`.

### Step 5: Run Webcam Inference
```bash
python main.py
```
- Hold a handwritten digit (on paper) inside the green box
- The prediction and confidence will be displayed on screen
- Press `q` to quit

---

## Screenshots of Results

### Training vs Validation Accuracy & Loss
![Training Plot](screenshots/training_plot.png)

The model reaches ~99% accuracy within 10 epochs. Training and validation curves are closely aligned, showing no overfitting.

### Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)

The confusion matrix shows strong diagonal values, meaning the model correctly classifies most digits with very few errors.

### Sample Predictions
![Sample Predictions](screenshots/sample_predictions.png)

Green = correct prediction, Red = wrong prediction. The model correctly identifies most handwritten digits with high confidence.

---

## Project Structure
```
real-time-digit-classifier/
├── training.ipynb          # Training notebook (full pipeline)
├── main.py                 # Real-time webcam inference
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── saved_model/
│   └── mnist_cnn.keras     # Trained CNN model
├── dataset/
│   ├── mnist_dataset.npz   # MNIST dataset
│   └── sample_images/      # Sample images (5 per digit)
└── screenshots/
    ├── training_plot.png
    ├── confusion_matrix.png
    └── sample_predictions.png
```

## Model Architecture
```
Conv2D(32, 3x3, relu) → MaxPooling2D(2x2)
Conv2D(64, 3x3, relu) → MaxPooling2D(2x2)
Flatten → Dense(128, relu) → Dropout(0.5) → Dense(10, softmax)
```

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | ~99% |
| Test Loss | ~0.03 |
| Optimizer | Adam |
| Epochs | 10 |
| Batch Size | 128 |

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib, Seaborn

## Demo Video
> 🎥 [Link to demo video](https://your-demo-video-link-here) *(optional)*

---

## Dataset
MNIST — 70,000 grayscale images (28x28) of handwritten digits (0–9).
- 60,000 training images
- 10,000 test images

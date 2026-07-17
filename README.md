# Skin Cancer Classifier

A deep learning model for classifying skin lesions into 7 diagnostic categories using the ISIC (International Skin Imaging Collaboration) dataset.

## Categories

| Abbreviation | Diagnosis |
|---|---|
| MEL | Melanoma |
| NV | Melanocytic Nevi |
| BCC | Basal Cell Carcinoma |
| AKIEC | Actinic Keratoses / Intraepithelial Carcinoma (Bowen's Disease) |
| BKL | Benign Keratosis-like Lesions |
| DF | Dermatofibroma |
| VASC | Vascular Lesions |

## Project Structure

```
├── classifier.py       # Train the model
├── predictor.py        # Predict on a single image
├── GroundTruth.csv     # Labels dataset
├── images/             # Training images (ISIC dataset)
├── test images/        # Sample test images
└── saved_model/        # Saved Keras model weights
```

## Requirements

- Python 3.x
- TensorFlow / Keras
- NumPy
- Pandas
- Pillow (PIL)
- Matplotlib

```bash
pip install tensorflow keras numpy pandas pillow matplotlib
```

## Usage

### Training

```bash
python classifier.py
```

This script:
1. Loads images from `images/` and labels from `GroundTruth.csv`
2. Resizes images to 128×128 and normalizes pixel values
3. Splits data into training and validation sets (last 50 images reserved for validation)
4. Trains a CNN classifier for 10 epochs
5. Saves the trained model to `saved_model/predictor_2`

### Prediction

```bash
python predictor.py
```

This script:
1. Loads the saved model from `saved_model/predictor_2`
2. Loads a test image and resizes it to 128×128
3. Outputs predicted probabilities for all 7 categories
4. Displays the processed image

Update `image_path` in `predictor.py` to point to your image.

## Model Architecture

- **Encoder**: 8 convolutional layers (200 → 50 filters) with 2 max-pooling layers, followed by flattening
- **Decoder**: Dense layers (256 → 128 → 128) with dropout (0.25), outputting 7-class softmax probabilities
- **Loss**: Binary cross-entropy
- **Optimizer**: Adam

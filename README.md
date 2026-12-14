## SmartWaste AI – Deep Learning Based Waste Classification with Smart Recycling Advisor

SmartWaste AI is a deep learning-based application that identifies different types of waste from uploaded images and provides suitable recycling and disposal recommendations.

The application uses **MobileNetV2 Transfer Learning with Class Weighting** for waste image classification and **Streamlit** for its interactive web interface.

## Key Features

- Upload waste images in JPG, JPEG, and PNG formats.
- Classify waste into six categories:
  - Cardboard
  - Glass
  - Metal
  - Paper
  - Plastic
  - Trash
- Display the predicted category and model confidence.
- Show probability distribution for all six categories.
- Provide category-specific recycling instructions.
- Display disposal recommendations.
- Explain environmental benefits.
- Provide practical waste-handling tips.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Transfer Learning Model | MobileNetV2 |
| Image Processing | Pillow, NumPy |
| Data Visualization | Matplotlib |
| Web Framework | Streamlit |
| Development Environment | VS Code |
| Version Control | Git and GitHub |

## Dataset Description

The project uses a waste image dataset containing six categories:

Cardboard, Glass, Metal, Paper, Plastic, and Trash.

Dataset preprocessing includes image verification, duplicate removal, resizing, normalization, and dataset splitting.

### Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Training | 1,766 |
| Validation | 379 |
| Testing | 379 |
| **Total** | **2,524** |

The dataset is divided into 70% training, 15% validation, and 15% testing.

## Model Architecture

The project uses MobileNetV2 with ImageNet pretrained weights for transfer learning.

The classification architecture includes:

1. MobileNetV2 feature extraction
2. Global Average Pooling
3. Dropout layer
4. Dense output layer with six classes
5. Softmax activation for classification

Class weighting is used during training to give additional importance to underrepresented waste categories.

## Model Performance

The improved MobileNetV2 model achieved **81.00% test accuracy** on the unseen test dataset containing 379 images.

### Class-wise Performance

| Waste Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Cardboard | 91% | 87% | 89% |
| Glass | 80% | 85% | 83% |
| Metal | 74% | 85% | 79% |
| Paper | 89% | 87% | 88% |
| Plastic | 78% | 71% | 74% |
| Trash | 53% | 48% | 50% |

### Overall Metrics

- Test Accuracy: 81.00%
- Weighted Precision: 81.10%
- Weighted Recall: 81.00%
- Weighted F1-Score: 80.92%
- Macro F1-Score: 77.17%

**Note:** These results are based on the available held-out test dataset. Performance may vary with real-world images. Trash classification still has scope for improvement.

## Smart Recycling Advisor

After identifying the waste category, the application provides:

- Recycling instructions
- Disposal recommendations
- Environmental benefits
- Practical handling tips

The recycling advisor helps users understand how to segregate and dispose of different types of waste.

**Limitation:** A separate Clean Plastic versus Dirty Plastic classification model has not yet been trained. This feature is not currently available as a reliable prediction.

## Project Structure

```text
SmartWaste-AI/
│
├── backup/
├── dataset/
│   ├── raw/
│   └── processed/
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/
│   ├── waste_classifier.keras
│   ├── waste_classifier_mobilenetv2.keras
│   ├── waste_classifier_mobilenetv2_improved.keras
│   ├── class_labels.json
│   ├── mobilenetv2_test_metrics.json
│   ├── mobilenetv2_training_history.json
│   ├── mobilenetv2_improved_test_metrics.json
│   └── mobilenetv2_improved_training_history.json
│
├── notebooks/
├── project_report/
│   └── figures/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── train_mobilenet.py
│   ├── evaluate_model.py
│   ├── evaluate_mobilenet.py
│   ├── prediction.py
│   ├── plastic_classifier.py
│   └── recycling_advisor.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/sivarathriadinarayana468-commits/SmartWaste-AI.git
cd SmartWaste-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python -m streamlit run app.py
```

Open the following URL in your browser:

http://localhost:8501

## Application Screenshots

Add screenshots of the working application to demonstrate its features.

Suggested screenshots:

- Home page
- Waste image upload page
- Classification result
- Category probability distribution
- Smart Recycling Advisor

## Future Enhancements

- Train a separate Clean Plastic and Dirty Plastic classification model.
- Improve model performance for underrepresented waste categories.
- Expand the dataset with more real-world images.
- Add additional waste categories.
- Improve recycling recommendations.
- Deploy the application online.

## Project Information

- **Project Name:** SmartWaste AI
- **Project Domain:** Artificial Intelligence and Deep Learning
- **Main Model:** MobileNetV2 with Class Weighting
- **Programming Language:** Python
- **Application Framework:** Streamlit
- **Model Test Accuracy:** 81.00%

---

**SmartWaste AI – Making Waste Segregation Smarter Through Artificial Intelligence.**

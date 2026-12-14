SmartWaste AI

Deep Learning Based Waste Classification with Smart Recycling Advisor

SmartWaste AI is a deep learning-based application that identifies different types of waste from uploaded images and provides suitable recycling and disposal recommendations.

The application uses MobileNetV2 Transfer Learning for waste image classification and Streamlit for its interactive web interface.

1. Key Features

- Upload waste images in JPG, JPEG, and PNG formats.
- Classify waste into six categories:
  - Cardboard
  - Glass
  - Metal
  - Paper
  - Plastic
  - Trash
- Display predicted category and model confidence.
- Show probability distribution for all six categories.
- Provide category-specific recycling instructions.
- Display disposal recommendations.
- Explain environmental benefits.
- Provide practical waste-handling tips.

2. Technologies Used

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

3. Dataset Description

The project uses a waste image dataset containing six categories:

1. Cardboard
2. Glass
3. Metal
4. Paper
5. Plastic
6. Trash

Dataset preprocessing includes image verification, duplicate removal, resizing, normalization, and dataset splitting.

Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Training | 1,766 |
| Validation | 379 |
| Testing | 379 |
| Total | 2,524 |

The dataset is divided into 70% training, 15% validation, and 15% testing.

4. Model Architecture

The project uses MobileNetV2 with ImageNet pretrained weights for transfer learning.

The classification architecture includes:

- MobileNetV2 feature extraction
- Global Average Pooling
- Dropout layer
- Dense output layer with six classes
- Softmax activation for classification

5. Model Performance

The trained MobileNetV2 model achieved the following performance on the unseen test dataset.

**Test Accuracy: 81.00%**
### Class-wise Performance

| Waste Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Cardboard | 91% | 87% | 89% |
| Glass | 80% | 85% | 83% |
| Metal | 74% | 85% | 79% |
| Paper | 89% | 87% | 88% |
| Plastic | 78% | 71% | 74% |
| Trash | 53% | 48% | 50% |

Note: These results are based on the available test dataset. Performance may vary with real-world images.

6. Smart Recycling Advisor

After identifying the waste category, the application provides:

- Recycling instructions
- Disposal recommendations
- Environmental benefits
- Practical handling tips

The recycling advisor helps users understand how to segregate and dispose of different types of waste.

Note: A separate Clean Plastic versus Dirty Plastic classification model has not yet been trained. This feature is currently treated as unavailable or uncertain.

7. Project Structure

```text
SmartWaste-AI/
|
|-- dataset/
|   |-- raw/
|   |   |-- dataset-resized/
|   |-- processed/
|       |-- train/
|       |-- val/
|       |-- test/
|
|-- models/
|   |-- class_labels.json
|   |-- evaluation_metrics.json
|   |-- mobilenetv2_improved_test_metrics.json
|   |-- mobilenetv2_improved_training_history.json
|   |-- mobilenetv2_test_metrics.json
|   |-- mobilenetv2_training_history.json
|   |-- waste_classifier_mobilenetv2_improved.keras
|   |-- waste_classifier_mobilenetv2.keras
|   |-- waste_classifier.keras
|   |-- waste_training_history.json
|
|-- notebooks/
|   |-- plastic_condition.ipynb
|   |-- waste_classification.ipynb
|
|-- project_report/
|   |-- figures/
|       |-- confusion_matrix.png
|       |-- training_metrics.png
|
|-- screenshots/
|   |-- home.png
|   |-- classifier.png
|   |-- about.png
|
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- preprocessing.py
|   |-- train_model.py
|   |-- train_mobilenet.py
|   |-- evaluate_model.py
|   |-- evaluate_mobilenet.py
|   |-- prediction.py
|   |-- plastic_classifier.py
|   |-- recycling_advisor.py
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

8. Installation and Setup

Step 1: Clone the Repository

```bash
git clone https://github.com/sivarathriadinarayana468-commits/SmartWaste-AI.git
cd SmartWaste-AI
```

Step 2: Create a Virtual Environment

```powershell
python -m venv .venv
```

Step 3: Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

Step 4: Install Required Libraries

```powershell
pip install -r requirements.txt
```

Step 5: Run the Application

```powershell
python -m streamlit run app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

## 9. Application Screenshots

### Home Page
![Home Page](screenshots/home.png)

### Waste Classification
![Classification](screenshots/classifier.png)

### About
![About](screenshots/about.png)

10. Future Enhancements

- Train a separate Clean Plastic and Dirty Plastic classification model.
- Improve model performance for underrepresented waste categories.
- Expand the dataset with more real-world images.
- Add additional waste categories.
- Improve recycling recommendations.
- Deploy the application online.

## 11. Project Information

**Project Name:** SmartWaste AI

**Project Domain:** Artificial Intelligence and Deep Learning

**Main Model:** MobileNetV2

**Programming Language:** Python

**Application Framework:** Streamlit

**Model Test Accuracy:** 81.00%

---

**SmartWaste AI - Making Waste Segregation Smarter Through Artificial Intelligence.**
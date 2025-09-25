
# 🧾 Defect Detection Using Deep Learning

Detecting defects in images using a Convolutional Neural Network (CNN) with Keras and Streamlit for real-time predictions.

---

## 📌 Table of Contents

* <a href="#overview">Overview</a>
* <a href="#business-problem">Business Problem</a>
* <a href="#dataset">Dataset</a>
* <a href="#tools--technologies">Tools & Technologies</a>
* <a href="#project-structure">Project Structure</a>
* <a href="#data-preparation">Data Preparation</a>
* <a href="#model-training">Model Training</a>
* <a href="#streamlit-app">Streamlit App</a>
* <a href="#how-to-run-this-project">How to Run This Project</a>
* <a href="#final-recommendations">Final Recommendations</a>
* <a href="#author--contact">Author & Contact</a>

---

<h2><a class="anchor" id="overview"></a>Overview</h2>

This project automates defect detection in images using a CNN. Users can upload images via a Streamlit web app and get real-time predictions: whether an image contains a defect or not.

The project covers **dataset preparation, model building, training, and deployment** in a user-friendly interface.

---

<h2><a class="anchor" id="business-problem"></a>Business Problem</h2>

* Manual defect detection is **time-consuming and error-prone**
* Industries like manufacturing need **fast, reliable defect identification**
* Automating defect detection improves **quality control**, reduces costs, and ensures **consistent product standards**

---

<h2><a class="anchor" id="dataset"></a>Dataset</h2>

* Dummy dataset generated with **defect** and **no_defect** folders
* Images are processed into `X.npy` (data) and `y.npy` (labels) for training
* Dataset folder structure:

```
data/
 └── raw/
      ├── defect/
      └── no_defect/
```

---

<h2><a class="anchor" id="tools--technologies"></a>Tools & Technologies</h2>

* Python (NumPy, Pandas, OpenCV, Keras, TensorFlow)
* Streamlit (Web App)
* VS Code
* Git & GitHub

---

<h2><a class="anchor" id="project-structure"></a>Project Structure</h2>

```
Defect-Detection-Project/
│
├── README.md
├── .gitignore
├── requirements.txt
│
├── data/
│   └── raw/
│       ├── defect/
│       └── no_defect/
│
├── src/
│   ├── dataset_prep.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
│
├── app/
│   └── streamlit_app.py
│
└── models/
    └── defect_detector.h5
```

---

<h2><a class="anchor" id="data-preparation"></a>Data Preparation</h2>

* Images resized to **128x128**
* Normalized to range [0,1]
* Converted into numpy arrays: `X.npy` and `y.npy`
* Labels: 0 → defect, 1 → no_defect

---

<h2><a class="anchor" id="model-training"></a>Model Training</h2>

* **CNN model** built with Keras:

  * 3 Convolutional layers
  * MaxPooling, Flatten, Dense layers
  * Dropout for regularization
* **Loss Function:** sparse_categorical_crossentropy
* **Optimizer:** Adam
* Model trained for **5 epochs** on the dataset
* Trained model saved as: `models/defect_detector.h5`

---

<h2><a class="anchor" id="streamlit-app"></a>Streamlit App</h2>

* Upload images via browser
* Real-time predictions displayed: **Defect** or **No Defect**
* Preprocessing done in the app: resize, normalize, reshape

---

<h2><a class="anchor" id="how-to-run-this-project"></a>How to Run This Project</h2>

1. Clone the repository:

```bash
git clone https://github.com/yourusername/Defect-Detection-Project.git
```

2. Activate virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. Prepare the dataset:

```bash
python src/dataset_prep.py
```

4. Train the model:

```bash
python -m src.train
```

5. Run Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

---

<h2><a class="anchor" id="final-recommendations"></a>Final Recommendations</h2>

* Deploy the Streamlit app in production for **real-time defect detection**
* Expand dataset for **higher accuracy**
* Experiment with **more complex CNN architectures** for better performance
* Automate data collection from real production images

---

<h2><a class="anchor" id="author--contact"></a>Author & Contact</h2>

*Prince Rajak*
Aspiring Data Scientist
📧 Email: [rajakprince30112002@gmail.com](mailto:rajakprince30112002@gmail.com)


---



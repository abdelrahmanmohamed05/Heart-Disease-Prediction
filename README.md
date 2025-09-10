# Comprehensive Machine Learning Pipeline for Heart Disease Prediction

This project builds a complete machine-learning pipeline to analyze, predict, and visualize heart disease risk using the UCI Heart Disease dataset.
 The workflow covers the entire process from initial data cleaning and exploration to training multiple machine learning models and deploying a final model in an interactive user interface.

---

## Workflow: A Step-by-Step Explanation

This project is broken down into a series of logical steps, each with a specific objective and deliverable.

### Stage 1: Data Preprocessing & Cleaning

The initial stage focuses on making the raw data suitable for machine learning.

* **Objective**: To handle missing values, encode categorical variables, and scale numerical features to a standard range.
* **Process**:
  1. The Heart Disease UCI dataset is loaded into a Pandas DataFrame. 
  2. Missing values are handled through imputation (e.g., filling with the median) or removal. 
  3. Categorical variables are converted into a numerical format using one-hot encoding. 
  4. Numerical features are standardized using `StandardScaler` to ensure they have a mean of 0 and a standard deviation of 1, preventing features with large scales from dominating the model. 

---

### Stage 2: Exploratory Data Analysis (EDA)

Before building models, we must understand the data's underlying patterns and characteristics.

* **Objective**: To visualize data distributions and relationships between features.
* **Process**: A thorough EDA is conducted using various plotting techniques, including:
  * **Histograms**: To understand the distribution of each numerical feature. 
  * **Correlation Heatmaps**: To visualize the relationships between different variables. 
  * **Boxplots**: To identify the spread, central tendency, and outliers for key features. 

---

### Stage 3: Dimensionality Reduction & Feature Selection

This stage focuses on reducing the number of input features to improve model performance and efficiency.

* **Objective**: To retain only the most essential features for prediction. 
* **Process**:
  1. **Principal Component Analysis (PCA)**: Applied to reduce dimensionality while retaining as much of the original data's variance as possible.
      The optimal number of components is determined by analyzing the explained variance ratio. 
  2. **Statistical & ML-Based Selection**: Multiple techniques are used to rank and select the best predictors:
     * **Random Forest Feature Importance**: Ranks variables based on their contribution to the model's predictive power. 
     * **Recursive Feature Elimination (RFE)**: Iteratively removes the least important features to find the optimal feature set. 
     * **Chi-Square Test**: Used to check the significance and independence of categorical features. 

---

### Stage 4: Supervised Learning (Classification)

This is the core modeling stage where predictive models are trained and evaluated.

* **Objective**: To train multiple classification models and identify the best performer.
* **Process**:
  1. The dataset is split into an 80% training set and a 20% testing set. 
  2. Four different supervised models are trained: Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
  3. Each model's performance is evaluated using standard metrics: **Accuracy, Precision, Recall, and F1-score**. 
     The **ROC Curve and AUC Score** are also analyzed to assess the model's ability to distinguish between classes. 

---

### Stage 5: Unsupervised Learning (Clustering)

This stage aims to discover natural groupings and hidden patterns within the data without using predefined labels.

* **Objective**: To apply clustering algorithms for pattern discovery.
* **Process**:
  1. **K-Means Clustering**: Applied to partition the data into a set number of clusters.
     The optimal number of clusters (K) is determined using the elbow method.
  2. **Hierarchical Clustering**: Used to build a tree of nested clusters, which is visualized using a dendrogram.
  3. The resulting clusters are compared with the actual disease labels to see if the algorithms identified meaningful patient groups. 

---

### Stage 6: Hyperparameter Tuning

To maximize performance, the best-performing models are fine-tuned.

* **Objective**: To find the optimal hyperparameters for the selected models.
* **Process**: Techniques like `GridSearchCV` and `RandomizedSearchCV` are used to systematically search for the best combination of model parameters.
   The performance of the tuned model is then compared against the baseline version.

---

### Stage 7: Model Export & UI Development

The final stage involves saving the optimized model and building a user interface for real-world interaction.

* **Objective**: To create a saved model artifact and a functional user interface.
* **Process**:
  1. The best-performing, tuned model is saved into a `.pkl` file using `joblib` or `pickle` for later use.

---

## 📁 File Structure

The project repository is organized as follows:

```
Heart_Disease_Project/
├── data/
│   └── heart_disease.csv
├── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_pca_analysis.ipynb
│   ├── 03_feature_selection.ipynb
│   ├── 04_supervised_learning.ipynb
│   ├── 05_unsupervised_learning.ipynb
│   └── 06_hyperparameter_tuning.ipynb
├── models/
│   └── final_model.pkl
├── ui/
│   └── app.py
├── results/
│   └── evaluation_metrics.txt
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 Setup and Installation

To run this project locally, please follow these steps:

**1. Clone the Repository**

```bash
git clone [https://github.com/your-username/Heart_Disease_Project.git](https://github.com/your-username/Heart_Disease_Project.git)
cd Heart_Disease_Project
```

**2. Create and Activate a Virtual Environment**

It's highly recommended to use a virtual environment to manage project dependencies.

* **On macOS/Linux:**
  
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
* **On Windows:**
  
  ```bash
  python -m venv venv
  .\venv\Scripts\activate
  ```

**3. Install Dependencies**

Install all the required libraries using the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

---

## Usage

Once the installation is complete, you can run the Streamlit web application.

Navigate to the project's root directory and run the following command in your terminal:

```bash
streamlit run ui/app.py
```

This will launch the application in your default web browser, where you can input patient data and receive real-time predictions.

---

## 🛠️ Tools and Libraries Used

* **Programming Language**: Python 
* **Libraries**:
  * Pandas & NumPy for data manipulation
  * Scikit-learn for machine learning modeling and preprocessing 
  * Matplotlib & Seaborn for data visualization 
  * Streamlit for building the interactive web UI 

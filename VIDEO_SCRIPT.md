# Video Explanation Script (2–3 Minutes)

**Target Duration:** ~2 minutes 30 seconds  
**Tone:** Clear, confident, and beginner-friendly

---

### 1. Introduction (0:00 – 0:20)
"Hello everyone! My name is **Himanshuraj10**, and I am a Data Science Intern at **CodeAlpha**. Today, I am excited to present my first Machine Learning project for the CodeAlpha Data Science Internship: **Iris Flower Classification**."

### 2. Problem Statement (0:20 – 0:35)
"The goal of this project is to build a Machine Learning classification model that can automatically identify the species of an Iris flower—whether it is **Iris Setosa**, **Iris Versicolor**, or **Iris Virginica**—based on four physical measurements."

### 3. Dataset Overview (0:35 – 0:55)
"For this project, I used the classic **Iris dataset** from Scikit-learn. It contains **150 flower samples** evenly split across the 3 species—50 samples each. Each sample has four numerical features measured in centimeters: **Sepal Length**, **Sepal Width**, **Petal Length**, and **Petal Width**."

### 4. Technologies Used (0:55 – 1:10)
"I built the entire project using **Python** and open-source libraries: **Pandas** and **NumPy** for data handling, **Matplotlib** and **Seaborn** for data visualization, and **Scikit-learn** for preprocessing, model training, and evaluation."

### 5. Data Preprocessing & Visualization (1:10 – 1:35)
"First, I inspected the dataset and confirmed there were no missing values. During Exploratory Data Analysis, I generated histograms, scatter plots, a correlation heatmap, and a pairplot. These charts clearly showed that **Petal Length** and **Petal Width** strongly separate the three species, especially Iris Setosa.  
Next, I encoded the species labels, split the data into an **80% training set** and **20% testing set** using stratified sampling, and applied **StandardScaler** to normalize the feature values."

### 6. Machine Learning Algorithms & Evaluation (1:35 – 2:05)
"I trained and compared four classification algorithms: **Logistic Regression**, **K-Nearest Neighbors**, **Decision Tree**, and **Random Forest**.  
I evaluated all four models on the unseen test data using **Accuracy**, **Precision**, **Recall**, **F1-score**, and a **Confusion Matrix**. Logistic Regression, Decision Tree, and K-Nearest Neighbors all achieved **93.33% accuracy** on the test set, while Random Forest achieved **90.00%**. **Logistic Regression** was selected as the final model based on its balanced 93.33% accuracy and F1-score."

### 7. Prediction Demonstration (2:05 – 2:20)
"I also wrote a prediction function in `src/model.py` that takes four new flower measurements, scales them, and outputs the predicted species along with class confidence probabilities. For example, passing `[5.1, 3.5, 1.4, 0.2]` predicts **Iris Setosa** with 98.1% confidence."

### 8. Conclusion (2:20 – 2:35)
"This project gave me hands-on experience with the complete Machine Learning workflow—from EDA and preprocessing to model comparison and evaluation. All source code, visualizations, and documentation are available in my GitHub repository `CodeAlpha_IrisFlowerClassification`. Thank you for watching!"

# AI Sentiment Analysis System
### An Intelligent Machine Learning Solution for Understanding Customer Opinions

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-orange)
![NLP](https://img.shields.io/badge/Technology-NLP-green)
![Status](https://img.shields.io/badge/Project-Portfolio%20Project-purple)

## 1. Project Overview

The **AI Sentiment Analysis System** is a Natural Language Processing (NLP) and Machine Learning application designed to automatically identify and classify customer opinions expressed through written feedback and product reviews.

Businesses receive large volumes of customer feedback through online stores, product review platforms, customer surveys and service feedback channels. Manually analysing this information can be time-consuming and makes it difficult to identify overall customer satisfaction.

This project addresses that challenge by developing an automated sentiment classification system that processes textual customer reviews and categorises them into three sentiment classes:

- **Positive:** Identifies satisfied customers and favourable opinions about products or services.
- **Negative:** Detects customer dissatisfaction, complaints and unfavourable experiences.
- **Neutral:** Identifies objective feedback or reviews that do not express a clearly positive or negative opinion.

The system uses TF-IDF (Term Frequency–Inverse Document Frequency) for text feature extraction and Logistic Regression for sentiment classification.

An interactive Streamlit application provides a simple interface through which users can submit customer reviews and receive sentiment predictions.

## 2. Business Problem and Project Objectives

### Business Problem

Understanding customer satisfaction is essential for businesses to improve product quality, customer experience and service delivery.

However, analysing hundreds or thousands of customer reviews manually creates several challenges:

- Time-consuming manual review analysis.
- Difficulty identifying recurring customer complaints.
- Limited visibility into overall customer satisfaction.
- Delayed identification of negative customer experiences.
- Difficulty processing large volumes of unstructured textual feedback.

### Project Objectives

The primary objective is to develop a practical AI-powered solution that helps businesses understand customer opinions through automated text classification.

The project aims to:

1. Develop an automated customer review sentiment classification system.
2. Prepare and process textual data for machine learning.
3. Extract meaningful numerical features from customer reviews.
4. Train a supervised machine learning classification model.
5. Evaluate model performance using standard classification metrics.
6. Develop an interactive application for real-time sentiment predictions.
7. Implement automated testing to verify the reliability of the prediction system.

## 3. Technologies and Tools

The project uses Python-based data science, machine learning and application development technologies.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset management and data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning model development |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Matplotlib | Data visualisation |
| Seaborn | Confusion matrix visualisation |
| Streamlit | Interactive web application |
| Pytest | Automated software testing |
| VS Code | Development environment |
| Git and GitHub | Version control and project management |

## 4. End-to-End Machine Learning Workflow

The project follows a structured machine learning development lifecycle, from dataset creation to application deployment.

### Phase 1: Dataset Creation

A sample customer review dataset is created to develop and validate the sentiment classification workflow.

The dataset contains two primary columns:

- `review`: Textual customer feedback.
- `sentiment`: Corresponding sentiment classification.

Example:

| Customer Review | Sentiment |
|---|---|
| The product quality is excellent. | Positive |
| I am very disappointed with this purchase. | Negative |
| The product arrived yesterday. | Neutral |

The dataset is stored in CSV format for further processing.

### Phase 2: Data Preparation and Preprocessing

The collected review data is prepared for machine learning.

The preparation process includes:

- Checking missing and duplicate records.
- Cleaning unnecessary text elements.
- Standardising text data.
- Preparing sentiment labels.
- Separating review text from target sentiment categories.

This stage ensures that the input data is suitable for feature extraction and model training.

### Phase 3: Text Feature Extraction Using TF-IDF

Machine learning algorithms require numerical input rather than raw textual reviews.

TF-IDF converts customer review text into numerical feature representations.

It calculates the importance of words within a document relative to the complete collection of documents.

This helps the model identify words and expressions that contribute to sentiment classification.

### Phase 4: Training and Testing Data Separation

The processed dataset is divided into two subsets:

- Training dataset: Used to teach the machine learning model.
- Testing dataset: Used to evaluate the model using previously unseen examples.

A suitable train-test split is applied to assess the model's ability to generalise beyond the training data.

### Phase 5: Machine Learning Model Development

Logistic Regression is implemented as the primary supervised machine learning classification algorithm.

The model learns relationships between TF-IDF text features and their corresponding sentiment labels.

After training, it can classify new customer reviews into:

- Positive
- Negative
- Neutral

### Phase 6: Model Evaluation

The trained model is evaluated using standard machine learning performance metrics.

The evaluation includes:

- Accuracy: Measures the overall proportion of correct predictions.
- Precision: Measures how many predictions for a sentiment category are correct.
- Recall: Measures how effectively the model identifies actual examples of a sentiment category.
- F1-score: Provides a balance between precision and recall.
- Confusion Matrix: Shows correct and incorrect predictions across the sentiment categories.

Matplotlib and Seaborn are used to generate visual representations of model performance.

### Phase 7: Model Persistence

After training and evaluation, the trained machine learning model and associated TF-IDF vectoriser are saved for future use.

This allows the application to load the existing trained components without repeating the complete training process every time a user submits a review.

### Phase 8: Interactive Application Development

A Streamlit-based application provides an interface for interacting with the trained sentiment analysis model.

Users can:

1. Open the sentiment analysis application.
2. Enter a customer review into the text input area.
3. Submit the review for analysis.
4. Receive the predicted sentiment category.
5. View the classification result.

The application demonstrates how a machine learning model can be integrated into a practical business-facing solution.

### Phase 9: Automated Testing

Pytest is used to validate the sentiment classification functionality.

Test cases cover:

- Positive sentiment prediction.
- Negative sentiment prediction.
- Neutral sentiment prediction.
- Basic model prediction functionality.
- Expected output validation.

This helps identify potential issues and improves the reliability of the application.

## 5. System Architecture

The application follows the workflow below:

```text
Customer Reviews
       |
       v
Dataset Creation
       |
       v
Data Cleaning and Preparation
       |
       v
Text Feature Extraction
      (TF-IDF)
       |
       v
Training and Testing Split
       |
       v
Logistic Regression Model
       |
       v
Model Evaluation
       |
       v
Save Trained Model
       |
       v
Streamlit Application
       |
       v
Customer Review Input
       |
       v
Sentiment Prediction
       |
       v
Positive / Negative / Neutral
```

## 6. Project Directory Structure

The project follows a modular directory structure to maintain code organisation, readability and maintainability.

```text
AI-Sentiment-Analysis/
│
├── data/
│   └── reviews.csv
│
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── results/
│   └── confusion_matrix.png
│
├── create_dataset.py
├── train_model.py
├── app.py
├── test_model.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Main Components

| File / Folder | Responsibility |
|---|---|
| `data/` | Stores the customer review dataset. |
| `models/` | Stores trained machine learning components. |
| `results/` | Stores evaluation charts and results. |
| `create_dataset.py` | Generates the sample customer review dataset. |
| `train_model.py` | Performs preprocessing, feature extraction, model training and evaluation. |
| `app.py` | Runs the interactive Streamlit application. |
| `test_model.py` | Contains automated model testing scripts. |
| `requirements.txt` | Lists the required Python dependencies. |
| `.gitignore` | Excludes unnecessary files from version control. |



## 7. Running the Application

Execute the following commands in the project directory.

### Generate the Dataset

```bash
python create_dataset.py
```

### Train the Machine Learning Model

```bash
python train_model.py
```

### Launch the Streamlit Application

```bash
streamlit run app.py
```

### Execute Automated Tests

```bash
python -m pytest test_model.py -v
```

## 8. Model Performance and Evaluation

Model performance is assessed using multiple evaluation techniques to understand classification accuracy and prediction reliability.

The evaluation report includes:

| Evaluation Metric | Purpose |
|---|---|
| Accuracy | Overall prediction correctness |
| Precision | Reliability of positive predictions for each class |
| Recall | Ability to identify actual examples of each class |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Classification performance across all three sentiment categories |

Actual evaluation results are generated during model training.

No predefined accuracy score is assumed, as the final performance depends on the dataset, data quality and model configuration.

## 9. Practical Business Applications

This sentiment analysis solution demonstrates how machine learning can support business decision-making.

Potential applications include:

**E-commerce and Online Retail**

Automatically analyse product reviews to understand customer satisfaction and identify recurring product complaints.

**Customer Service Management**

Identify negative feedback and help customer service teams prioritise areas requiring attention.

**Product Quality Improvement**

Understand customer opinions about product performance, quality and usability.

**Small Business Analytics**

Help small businesses gain insights into customer feedback without manually reviewing every customer comment.

**Customer Experience Monitoring**

Track positive, negative and neutral feedback to understand customer experience trends.

## 10. Future Enhancements

The project provides a foundation for further development in Artificial Intelligence and Natural Language Processing.

Potential improvements include:

1. Integrating larger real-world customer review datasets.
2. Experimenting with advanced machine learning algorithms.
3. Implementing deep learning models such as LSTM and Transformer-based architectures.
4. Supporting multiple languages for international customer reviews.
5. Developing sentiment trend dashboards.
6. Integrating database storage for customer feedback.
7. Implementing cloud deployment for wider accessibility.
8. Developing business analytics reports from sentiment classification results.

## 11. Project Learning Outcomes

This project demonstrates practical implementation of several important AI and software engineering concepts:

- Natural Language Processing fundamentals.
- Text preprocessing and feature engineering.
- Supervised machine learning.
- Multi-class classification.
- Model training and performance evaluation.
- Data visualisation.
- Interactive application development.
- Python project organisation.
- Automated testing with Pytest.
- Version control and GitHub project management.

## 12. Author and Project Information

**Project:** AI Sentiment Analysis System

**Domain:** Artificial Intelligence and Machine Learning

**Programming Language:** Python

**Project Type:** Practical Machine Learning Portfolio Project

**Purpose:** Demonstrating the development of an end-to-end NLP-based sentiment classification application.

---

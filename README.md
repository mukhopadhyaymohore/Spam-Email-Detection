# Spam Email Detection using Deep Learning

## Overview

This project is an end-to-end Spam Email Classification system built using Deep Learning with TensorFlow and LSTM networks. The notebook processes raw email text, performs text preprocessing, balances the dataset, visualizes important words, tokenizes the text data, and trains a neural network model to classify emails as either **Spam** or **Ham (Not Spam)**.

The project demonstrates a complete Natural Language Processing (NLP) workflow for binary text classification.

---

## Features

* Email spam detection using Deep Learning
* Text preprocessing and cleaning
* Dataset balancing for improved model performance
* WordCloud visualization for spam and ham emails
* Tokenization and sequence padding
* LSTM-based neural network architecture
* Model evaluation using accuracy metrics
* Training visualization using Matplotlib

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* NLTK
* TensorFlow / Keras
* Scikit-learn
* WordCloud

---

## Dataset

The project uses the dataset:

`spam_ham_dataset.csv`

The dataset contains:

* Email text
* Label indicating whether the email is spam or ham

Example labels:

* `spam`
* `ham`

---

## Project Workflow

### 1. Import Required Libraries

The notebook imports all required libraries for:

* Data analysis
* Data visualization
* NLP preprocessing
* Deep learning model training

---

### 2. Load the Dataset

The dataset is loaded using Pandas:

```python
data = pd.read_csv('spam_ham_dataset.csv')
```

Basic exploration includes:

* Viewing dataset shape
* Displaying sample records
* Visualizing class distribution

---

### 3. Balance the Dataset

Since ham emails are usually more frequent than spam emails, the dataset is balanced by:

* Separating spam and ham messages
* Downsampling ham emails
* Combining balanced samples

This helps reduce model bias toward the majority class.

---

### 4. Text Cleaning

Several preprocessing steps are applied:

#### Remove "Subject"

```python
balanced_data['text'] = balanced_data['text'].str.replace('Subject', '')
```

#### Remove Punctuation

```python
string.punctuation
```

#### Remove Stopwords

Common English stopwords are removed using NLTK.

Examples:

* the
* is
* and
* in

This improves feature quality for the model.

---

### 5. WordCloud Visualization

WordClouds are generated separately for:

* Spam emails
* Ham emails

This helps visualize the most frequently occurring words.

---

### 6. Tokenization and Padding

The text data is converted into numerical sequences using Keras Tokenizer.

```python
Tokenizer()
```

Sequences are padded to maintain equal input length:

```python
pad_sequences()
```

Maximum sequence length:

```python
max_len = 100
```

---

### 7. Build the Deep Learning Model

The model architecture consists of:

* Embedding Layer
* LSTM Layer
* Dense Hidden Layer
* Sigmoid Output Layer

Model structure:

```python
model = tf.keras.models.Sequential([
    tf.keras.layers.Embedding(...),
    tf.keras.layers.LSTM(16),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
```

Loss Function:

```python
BinaryCrossentropy
```

Optimizer:

```python
Adam
```

Evaluation Metric:

```python
Accuracy
```

---

### 8. Train the Model

The model is trained using:

* EarlyStopping
* ReduceLROnPlateau

These callbacks help:

* Prevent overfitting
* Reduce learning rate automatically
* Restore best model weights

Training configuration:

```python
epochs = 20
batch_size = 32
```

---

### 9. Evaluate the Model

The model is evaluated on the test dataset using:

```python
model.evaluate()
```

Metrics:

* Test Loss
* Test Accuracy

---

### 10. Accuracy Visualization

Training and validation accuracy graphs are plotted using Matplotlib.

This helps analyze:

* Learning performance
* Overfitting
* Convergence behavior

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn nltk tensorflow scikit-learn wordcloud
```

Download NLTK stopwords:

```python
import nltk
nltk.download('stopwords')
```

---

## How to Run

1. Place `spam_ham_dataset.csv` in the project directory.
2. Open the notebook:

```bash
jupyter notebook spam_email.ipynb
```

3. Run all cells sequentially.

---

## Output

The project produces:

* Balanced dataset visualization
* Spam and ham WordClouds
* Trained LSTM classification model
* Accuracy graphs
* Test accuracy metrics

---

## Applications

* Email filtering systems
* Spam message detection
* NLP-based classification tasks
* Cybersecurity and phishing prevention

---

## License

This project is open-source and available for educational and research purposes.

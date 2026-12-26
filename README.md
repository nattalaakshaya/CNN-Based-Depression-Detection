# CNN-Based Depression Detection

A web-based depression-related classification project built using **Django, Python, and a Hybrid CNN-LSTM deep learning model**.

## About the Project

This project uses a deep learning model to classify numerical input features into one of seven categories:

- Addictive disorder
- Anxiety disorder
- Healthy control
- Mood disorder
- Obsessive compulsive disorder
- Schizophrenia
- Trauma and stress related disorder

The application provides a web interface where users can submit input features and view the model's predicted category.

**Disclaimer:** This project is for educational and research purposes only. Its predictions are not medical diagnoses and should not replace professional mental health assessment.

## Technologies Used

- Python 3.8
- Django 4.2
- TensorFlow 2.13
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn
- SQLite

## Project Structure

```text
CNN-Based-Depression-Detection/
│
├── App/
│   ├── Admins/
│   ├── Backend/
│   ├── Users/
│   ├── model/
│   ├── static/
│   ├── templates/
│   └── manage.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/nattalaakshaya/CNN-Based-Depression-Detection.git
```

### 2. Open the project folder

```bash
cd CNN-Based-Depression-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Navigate to the Django application

```bash
cd App
```

### 7. Apply database migrations

```bash
python manage.py migrate
```

### 8. Start the development server

```bash
python manage.py runserver
```

### 9. Open the application

Visit:

```text
http://127.0.0.1:8000/
```

## Model Information

The project includes a Hybrid CNN-LSTM model and supporting preprocessing files in the `App/model/` directory.

The application uses a scaler to preprocess input features before passing them to the trained model for classification.

## Future Improvements

- Improve model performance and evaluation.
- Enhance the user interface.
- Add more comprehensive model evaluation metrics.
- Improve deployment and security configuration.

## Author

**Akshaya Nattala**

GitHub: [@nattalaakshaya](https://github.com/nattalaakshaya)

# HealthSense AI

## Overview

HealthSense AI is an interactive healthcare analytics
dashboard that uses machine learning to identify
unusual patterns in wearable health data.

## Features

- Interactive healthcare dashboard
- Heart rate and sleep analysis
- Physical activity visualization
- Blood oxygen monitoring visualization
- Isolation Forest anomaly detection
- Adjustable anomaly detection sensitivity
- Custom CSV uploads
- Precision and recall evaluation
- Downloadable analysis reports

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly

## Dataset

The dataset contains 180 days of synthetic wearable
health records generated using NumPy.

Ten simulated anomalies were introduced for model
evaluation. No real patient information was used.

## Machine Learning

Isolation Forest is an unsupervised machine learning
algorithm used to identify unusual data patterns
across multiple health indicators.

## Installation

    git clone https://github.com/Pragathi-duttala26/healthsense-ai.git
    cd healthsense-ai
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python generate_data.py
    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

## Example Results

- Total records: 180
- Average heart rate: 77.3 BPM
- Average daily steps: 8,326
- Average sleep duration: 6.8 hours
- Detected unusual records: 9

## Testing

The dashboard was manually tested to verify health
metrics, data visualization, and anomaly detection.

Further testing includes CSV uploads, report
downloads, and sensitivity adjustments.

## Future Improvements

- Real wearable dataset integration
- Multiple machine learning models
- Independent model validation
- Advanced health trend visualization

## Limitations

This is an educational research prototype.
Model evaluation uses synthetic training data.
It is not clinically validated or intended for
medical diagnosis.

## Development

Pragathi Reddy Duttala

Developed with AI-assisted code, implementation
guidance, and manual testing.

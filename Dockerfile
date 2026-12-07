# ResortIQ: trains the model at build time, then serves the Streamlit dashboard.
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY resortiq/ resortiq/
COPY uc1/preprocessing/ uc1/preprocessing/
COPY uc1/data/raw/hotels.csv uc1/data/raw/hotels.csv
COPY .streamlit/ .streamlit/
COPY train.py app.py ./

# Build the forecast, SHAP, recommendations and dashboard tables inside the image.
RUN python train.py && python -m resortiq.eda

# Cloud Run sets $PORT; default to 8080 locally.
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]

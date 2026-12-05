# Container image for Hugging Face Spaces (Docker SDK) or any container host.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Hugging Face Spaces runs as a non-root user and expects port 7860.
RUN useradd -m appuser && chown -R appuser /app
USER appuser
ENV HOME=/home/appuser
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]

FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Install the package
RUN pip install -e .

# Create non-root user
RUN useradd -m -s /bin/bash ailab && \
    chown -R ailab:ailab /app
USER ailab

EXPOSE 8000 8501

CMD ["uvicorn", "dashboard.backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
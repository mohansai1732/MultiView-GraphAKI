# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set environment variables for low-memory production deployment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_ENV=production \
    PORT=5000 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# Set the working directory in the container
WORKDIR /app

# Copy and install production dependencies (CPU-only PyTorch configured in requirements.txt)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source and model artifacts into the container
COPY . /app/

# Make port 5000 available outside this container (Render overrides PORT dynamically)
EXPOSE 5000

# Run gunicorn honoring the platform's $PORT and limiting workers/threads for 512MB RAM tiers
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 2 --timeout 120 app:app"]

# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV FLASK_ENV=production
ENV PORT=5000

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt /app/

# Install CPU-only PyTorch first to save massive amounts of space and memory
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install dependencies (installing separately allows Docker to cache this step)
# Note: we need some build tools for some packages like torch, though we use python-slim
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container at /app
COPY . /app/

# Make port 5000 available to the world outside this container
EXPOSE 5000

# Run gunicorn when the container launches (limited to 1 worker/thread for memory)
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "1", "app:app"]

# Dockerfile
# We use a slim Python 3.10 image to keep the container size manageable

FROM python:3.10-slim

# Set working directory inside the container
WORKDIR /app

# Copy requirements first — this allows Docker to cache the pip install step
# if requirements.txt has not changed
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code and model files
COPY app/ ./app/
COPY *.pkl ./

# Expose port 8000 for the API
EXPOSE 8000

# Command to start the FastAPI server with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
# Use the official Python image.
FROM python:3.9-slim

# Set the working directory inside the container.
WORKDIR /app

# Copy the current directory contents into the container at /app.
COPY . /app

# Install any necessary dependencies listed in requirements.txt.
RUN pip install -r requirements.txt

# Make port 8501 available to the world outside this container.
EXPOSE 8501

# Run streamlit when the container launches.
CMD ["streamlit", "run", "app.py", "--server.enableCORS", "false", "--server.enableXsrfProtection", "false"]
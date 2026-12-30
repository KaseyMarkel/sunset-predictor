FROM python:3.14-slim
WORKDIR /app
COPY requirements-bot.txt .
RUN pip install --no-cache-dir -r requirements-bot.txt
COPY sunset sunset
COPY data/model.pkl data/cameras.json data/
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "sunset.service"]

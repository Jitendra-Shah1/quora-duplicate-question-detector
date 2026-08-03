FROM python:3.13-slim

WORKDIR  /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

EXPOSE 5000

CMD ["streamlit","run","app.py","--server.port","5000","--server.address","0.0.0.0"]
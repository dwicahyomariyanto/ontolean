FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m pytest -q
CMD ["sh", "-c", "python -m ontolean.bench && python -m ontolean.report && cat results/report.md"]

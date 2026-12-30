FROM python:3.12-slim

WORKDIR /app

# Dependencias (wheels manylinux -> no necesita compilador)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código
COPY wc2026/ ./wc2026/
COPY webapp/ ./webapp/
COPY server.py wc.py ./

# data/ se monta como volumen (caché, API key, ajustes, salidas)
EXPOSE 8000
ENV PORT=8000 WC_REFRESH_HOURS=6 WC_SIM_N=10000

CMD ["python", "server.py"]

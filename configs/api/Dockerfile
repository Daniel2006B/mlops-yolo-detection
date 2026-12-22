FROM yolo-inference:1.0
USER root
WORKDIR /app
COPY configs/api/requirements.txt /tmp/api-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/api-requirements.txt
COPY service/main.py /app/main.py
RUN mkdir -p /app/output && chown appuser:appuser /app/output
USER appuser
EXPOSE 8000
ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser virtual_resume_chat_agent.py cv_updates.py ./
COPY --chown=appuser:appuser data/public_portfolio.json data/cv_updates.json ./data/
USER appuser
EXPOSE 7860
CMD ["python", "virtual_resume_chat_agent.py"]

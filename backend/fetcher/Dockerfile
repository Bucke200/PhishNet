# Production fetcher: static HTML only, no executable browser or JS.
FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir \
    "fastapi==0.168.4" \
    "uvicorn==0.58.0" \
    "pydantic==2.11.7" \
    "beautifulsoup4==4.15.0" \
    "soupsieve==4.1.6" \
    "starlette==1.11.2" \
    && useradd --create-home --shell /usr/sbin/nologin fetcher
COPY src ./src
ENV PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED="1" \
    PYTHONDONTWRITEBYTECODE="1" \
    PHISHNET_FETCH_TIMEOUT="8" \
    PHISHNET_FETCHER_RENDER="0"
USER fetcher
EXPOSE 8100
CMD ["sh", "-c", "uvicorn phishnet.fetcher.app:app --host 0.0.0.0 --port ${PORT:-8100} --workers 1"]

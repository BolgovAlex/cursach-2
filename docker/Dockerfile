FROM apache/superset:latest

USER root
RUN pip install psycopg2-binary && \
    cp -r /usr/local/lib/python*/site-packages/psycopg2* /app/.venv/lib/python*/site-packages/
USER superset

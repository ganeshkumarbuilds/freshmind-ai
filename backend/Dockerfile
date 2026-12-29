FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

COPY pyproject.toml README.md ./
COPY src ./src

# Install CPU-only PyTorch and application dependencies.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 \
    && pip install '.[backend,rag,deep-learning]'

# Download, verify, normalize Windows paths, and extract runtime artifacts.
RUN python -c "import hashlib, urllib.request; p='/tmp/freshmind-runtime-artifacts.zip'; u='https://github.com/ganeshkumarbuilds/freshmind-ai/releases/download/runtime-artifacts-v1/freshmind-runtime-artifacts.zip'; urllib.request.urlretrieve(u,p); h=hashlib.sha256(open(p,'rb').read()).hexdigest(); expected='8b195273190b6c458576955fbfb5ecc142bd76e8a85c404e94125be0225e4ff9'; assert h==expected, f'Artifact SHA-256 mismatch: {h}'; print('Runtime artifact SHA-256 verified')" \
    && python -c "import zipfile; z=zipfile.ZipFile('/tmp/freshmind-runtime-artifacts.zip'); items=z.infolist(); [setattr(i,'filename',i.filename.replace(chr(92),'/')) for i in items]; z.extractall('/app', members=items); z.close(); print('Runtime artifacts extracted with normalized paths')" \
    && python -c "import os; p='/app/data/processed/reconstruction-v1/development-2f3e5fabb1-94e951c371/manifest.json'; print('DATA_DIRECTORY_EXISTS:', os.path.isdir('/app/data')); print('MANIFEST_EXISTS:', os.path.isfile(p)); assert os.path.isfile(p), 'Required reconstruction manifest missing after extraction'" \
    && rm /tmp/freshmind-runtime-artifacts.zip

COPY backend ./backend
COPY scripts ./scripts
COPY docs ./docs
COPY reports/*.md ./reports/
COPY configs ./configs

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','10000')+'/health/live',timeout=4)"

CMD ["sh","-c","exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-10000} --no-access-log"]
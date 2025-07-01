FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

RUN apt update && apt install -y python3 python3-pip

# Create symlink to ensure 'python' command exists
RUN ln -s /usr/bin/python3 /usr/bin/python

COPY requirements.txt /app/requirements.txt
WORKDIR /app

RUN pip3 install --no-cache-dir -U pip \
 && pip3 install --no-cache-dir -r /app/requirements.txt \
 && python - <<'PY'
import transformers, sys
print(">>>  Transformers WHEEL BAKED INTO IMAGE =", transformers.__version__, file=sys.stderr)
PY

COPY . /app
# Run the smoke-test on container start
CMD ["python", "-u", "test_translate.py"]

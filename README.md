# CI/CD de CardioSeg
#  - à chaque push et pull request : lint + tests, puis construction et test de l'image Docker
#  - à chaque push sur main, si tout est vert : déploiement sur le Space Hugging Face
name: CI/CD

on:
  push:
    branches: [main]
  pull_request:

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

jobs:
  quality:
    name: Lint & tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
        with:
          enable-cache: true
      - name: Install dependencies
        run: uv sync --frozen
      - name: Lint (ruff)
        run: uv run ruff check src app tests scripts
      - name: Unit and API tests (pytest)
        run: uv run pytest -v

  docker:
    name: Build & smoke-test the image
    needs: quality
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - uses: docker/setup-buildx-action@v3
      - name: Build image
        uses: docker/build-push-action@v6
        with:
          context: .
          load: true
          tags: cardioseg:ci
          cache-from: type=gha
          cache-to: type=gha,mode=max
      - name: Start container
        run: docker run -d --name cardioseg -p 7860:7860 cardioseg:ci
      - name: Wait for /health
        run: |
          for i in $(seq 1 60); do
            if curl -sf http://localhost:7860/health; then echo; exit 0; fi
            sleep 3
          done
          docker logs cardioseg
          exit 1
      - name: Smoke test /predict with the real models
        run: |
          uv run --no-project --with nibabel --with numpy python - <<'PY'
          import gzip
          import nibabel as nib
          import numpy as np
          data = np.random.default_rng(0).random((180, 200, 8)).astype("float32")
          img = nib.Nifti1Image(data, np.diag([1.5, 1.5, 10.0, 1.0]))
          open("fake.nii.gz", "wb").write(gzip.compress(img.to_bytes()))
          PY
          curl -sf -X POST http://localhost:7860/predict \
            -F ed_file=@fake.nii.gz -F es_file=@fake.nii.gz \
            -F height_cm=175 -F weight_kg=70 | tee response.json
          grep -q '"diagnosis"' response.json
      - name: Container logs
        if: always()
        run: docker logs cardioseg || true

  deploy:
    name: Deploy to Hugging Face Spaces
    needs: docker
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
      - name: Upload to the Space
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
        run: uv run --no-project --with huggingface_hub python scripts/deploy_space.py
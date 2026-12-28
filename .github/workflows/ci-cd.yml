# CI/CD de CardioSeg
#  - à chaque push et pull request : lint + tests, puis construction et test de l'image Docker
#  - à chaque push sur main, si tout est vert : publication de l'image sur ghcr.io
#    (livraison continue : docker run -p 7860:7860 ghcr.io/tcheunzy/cardioseg:latest)
name: CI/CD

on:
  push:
    branches: [main]
  pull_request:

# bash avec pipefail : une commande qui échoue dans un pipe fait échouer l'étape
defaults:
  run:
    shell: bash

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
          code=$(curl -s -o response.json -w "%{http_code}" -X POST http://localhost:7860/predict \
            -F ed_file=@fake.nii.gz -F es_file=@fake.nii.gz -F height_cm=175 -F weight_kg=70)
          echo "HTTP $code"; cat response.json; echo
          # Une image aléatoire ne contient pas de cœur. On vérifie que toute la chaîne
          # (vrais modèles compris) tourne et répond proprement : un diagnostic (200)
          # ou une erreur explicite (422), mais jamais un plantage (500).
          if [ "$code" != "200" ] && [ "$code" != "422" ]; then exit 1; fi
      - name: Container logs
        if: always()
        run: docker logs cardioseg || true

  publish:
    name: Publish the image (GitHub Container Registry)
    needs: docker
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write          # autorise GITHUB_TOKEN à publier l'image
    steps:
      - uses: actions/checkout@v4
      - uses: docker/setup-buildx-action@v3
      - name: Log in to ghcr.io
        uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - name: Image tags and labels
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ghcr.io/tcheunzy/cardioseg   # en minuscules : obligatoire sur ghcr.io
          tags: |
            type=raw,value=latest
            type=sha,format=short
      - name: Build and push
        uses: docker/build-push-action@v6
        with:
          context: .
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          cache-from: type=gha
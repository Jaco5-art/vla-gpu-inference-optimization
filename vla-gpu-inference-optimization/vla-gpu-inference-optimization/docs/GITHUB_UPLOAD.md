# GitHub repository publication

**Suggested repository name:** `vla-gpu-inference-optimization`

**GitHub Description:** `SmolVLA deployment and GPU inference optimization with ONNX Runtime CUDA, language-width ablations, numerical parity, and LIBERO closed-loop evaluation.`

Create a new **empty** repository on GitHub (do not initialize with an extra README). Then run from the extracted project directory:

```bash
git init
git add .
git commit -m "Initial SmolVLA ONNX CUDA deployment and LIBERO evaluation repository"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/vla-gpu-inference-optimization.git
git push -u origin main
```

If Git is already initialized and the remote is configured, use `git remote -v` and `git push -u origin main` instead of adding a duplicate remote.

Before publishing, check `git status --short` and `git ls-files` to make sure large ONNX graphs, pretrained weights, generated numerical test arrays, videos and model caches are excluded by `.gitignore`.

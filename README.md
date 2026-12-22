# Folio · Streamlit Community Cloud edition

This is a standalone inference package. Keep this repository and app private. The original local project remains separate. The cloud app processes uploaded resumes on the server. Use synthetic or anonymized examples only. Never use predictions to make hiring decisions.

## First deployment

1. Create an empty private GitHub repository named folio-resume-lab. Leave the README, license and .gitignore options unchecked.
2. From this folder in PowerShell, sign in to GitHub and push the files.

```powershell
git credential-manager github login --username mohamedmdi --browser --force
git init -b main
git add .gitignore .streamlit/config.toml README.md app demo models src reports/metrics.csv requirements.txt packages.txt
git status --short
git commit -m "Prepare Folio cloud demo"
git remote add origin https://github.com/mohamedmdi/folio-resume-lab.git
git push -u origin main
```

3. Go to [Streamlit Community Cloud](https://share.streamlit.io/), connect GitHub and grant private repository access if appropriate. Create an app from the repository above. Use branch `main`, file `app/streamlit_app.py` and Python 3.12 under Advanced settings. No secrets are needed.
4. Check the sharing settings and keep the app private. Open the app before the presentation and test an English and a French example. Test a new anonymized PDF and request MiniLM contributions if needed.

## Runtime

The calibrated SVM, both MiniLM encoders and the tokenizer load once per Streamlit process. The app uses ONNX Runtime with INT8 linear operations and a shared memory-mapped FP16 vocabulary. Both models cover the entire cleaned document with overlapping windows. To minimize latency on uploads, neural word occlusion runs on demand. The four synthetic examples have precomputed neural outputs. Regenerate them with `python -m src.demo` if model weights change.

The benchmark in reports/metrics.csv was measured on the same 492 held-out English resumes as the local project. Quantization can change predictions and word contributions. The demo accepts PDFs up to 10 MB, 10 pages and 40,000 extracted characters. Uploaded content is kept in the active session and is never written to the repository by this app.

## Credits

Base encoder and tokenizer adapted from [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42. The tuned variant incorporates Folio’s final two adapted layers and classifier. Noun morphology follows the NLTK WordNet lemmatizer and uses the included WordNet noun data and license. Training used the [Kaggle resume dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset). The four sample texts are synthetic.

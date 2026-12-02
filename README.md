# NalamAI: Trusted Health Information Assistant (RAG)

A chatbot that answers health questions **only from trusted documents** and shows the source (file + page) for every answer.
If the answer is not in the documents, it says "I couldn't find this" instead of guessing.

> General information only, not medical advice. Non-commercial portfolio project.

**Live demo:** https://divyasridhanasekran-nalamai-health-rag-app-v3bmgu.streamlit.app  |  **Built by:** Divya Sri D

## How it works
1. `rag.py` reads the PDFs in `docs/`, splits them into overlapping chunks (200 words, 40 overlap).
2. Each chunk is converted to an embedding (`all-MiniLM-L6-v2`) and stored in a FAISS index.
3. For each question, the closest chunks are retrieved. If the best similarity is below a threshold, the bot refuses.
4. `llm.py` sends the question and chunks to the Gemini API with strict rules: answer only from context, cite sources.
5. `app.py` is the Streamlit chat UI. Emergency keywords (e.g. chest pain, suicide) show helpline guidance instead of an AI answer.

## Documents used
WHO fact sheets: [list the ones you used]. Licence: CC BY-NC-SA 3.0 IGO (attribution given, non-commercial use).

## Run locally
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
# put your PDFs in docs/  (e.g. diabetes.pdf, hypertension.pdf ...)
python rag.py                  # builds the index
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then paste your Gemini key
streamlit run app.py
```

## Evaluate (free, no API calls)
Edit `test_questions.csv` (aim for 30 questions: ~22 in-scope, ~8 out-of-scope) and run `python eval.py`.

**My results:** [paste your real numbers, e.g. "Right source retrieved for X/Y in-scope questions; Z/W out-of-scope refused"]
**What I tuned:** [chunk size / overlap / similarity threshold and what changed]

## Limitations
- Only as good as the documents provided; it does not diagnose.
- Small test set; results may not generalise.
- English only.

## Deploy (Streamlit Community Cloud)
Push to GitHub (never upload your API key), create an app from the repo, add `GEMINI_API_KEY` under Secrets.

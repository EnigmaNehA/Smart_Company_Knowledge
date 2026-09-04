# Smart Company Knowledge Assistant

This project loads the company PDF handbook, splits it into searchable chunks, stores them in a FAISS vector database, and answers user questions using Groq-backed LLM responses.

## Run locally

1. Activate the project virtual environment:
   - Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
2. Install dependencies if needed:
   - `python -m pip install -r requirements.txt`
3. Create a local `.env` file with your Groq key:
   - `GROQ_API_KEY=your_groq_api_key_here`
4. Start the app:
   - `streamlit run app.py`

## Deploy to Streamlit Community Cloud

1. Push this repository to your GitHub remote.
2. In Streamlit Cloud, create a new app from the GitHub repo.
3. Set the secret `GROQ_API_KEY` in the app settings.
4. Select the main branch and `app.py` as the entry file.
5. Deploy.

## Notes

- The project expects the PDF file at `company_docs/Company_handbook.pdf`.
- The app uses the Groq model `openai/gpt-oss-20b`.
- The first run may download the embedding model and can take a minute or more.
- The frontend includes a polished purple theme and a footer with the credit: "Made by Neha Nayak 💜".

# Smart Company Knowledge Assistant

This project loads the company PDF handbook, splits it into searchable chunks, stores them in a FAISS vector database, and answers user questions using Groq-backed LLM responses.

## Deployed on streamlit 

## Click here to go live : https://smartcompanyknowledge-7eb7brqec2ehbdjp9paq8y.streamlit.app/

## Notes

- The project expects the PDF file at `company_docs/Company_handbook.pdf`.
- The app uses the Groq model `openai/gpt-oss-20b`.
- The first run may download the embedding model and can take a minute or more.

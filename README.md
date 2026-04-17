# Google Drive AI Chatbot

Streamlit application for uploading, tagging, searching, previewing, and deleting Google Drive files with AI-assisted metadata.

## Features

- Chat-style Google Drive search and file management
- Upload files directly from the chat box
- AI-generated descriptions and tags with custom user tags
- Compact inline image previews in search results
- Supabase metadata storage
- Optional local ChromaDB plus CLIP-style retrieval for stronger image search
- Safe metadata reset without deleting Drive files

## Project Structure

```text
DriveChatbot/
|-- main.py                  # Streamlit entrypoint
|-- app/
|   |-- config.py            # Shared configuration and paths
|   |-- ui.py                # Streamlit UI
|   |-- chatbot.py           # Tool orchestration and chat workflow
|   |-- tagger.py            # AI-based tag and description generation
|   |-- tools.py             # Tool schema exposed to the model
|   |-- services/
|   |   |-- drive_service.py # Google Drive API integration
|   |   |-- database.py      # Supabase metadata operations
|   |   |-- kilo_client.py   # Kilo gateway client
|   |-- retrieval/
|   |   |-- embedder.py      # Fallback text embedding helper
|   |   |-- vector_store.py  # Optional local semantic index
|-- supabase_setup.sql       # Database setup script
|-- requirements.txt         # Python dependencies
```

## Requirements

- Python 3.13
- Google Drive API credentials
- Supabase project and `files` table
- Kilo API key

## Environment Variables

Create a local `.env` file with at least:

```env
KILO_API_KEY=your_kilo_key
KILO_MODEL=anthropic/claude-sonnet-4.5
KILO_API_BASE=https://api.kilo.ai/api/gateway/chat/completions

SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key

DRIVE_FOLDER_ID=your_google_drive_folder_id

# Optional
CHROMA_DIR=.chroma
CHROMA_COLLECTION=drive_files
CLIP_MODEL_NAME=clip-ViT-B-32
```

Keep `credentials.json` in the project root. OAuth sign-in will create `token.json` locally.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the SQL in [supabase_setup.sql](supabase_setup.sql) inside Supabase before first use.

## Run

```bash
streamlit run main.py
```

## Notes

- `credentials.json`, `token.json`, `.env`, `.venv`, and `.chroma` are intentionally ignored by Git.
- The sidebar maintenance action clears indexed metadata only. It does not delete Google Drive files.
- If local vector dependencies are unavailable, the app falls back to the simpler Supabase search flow.
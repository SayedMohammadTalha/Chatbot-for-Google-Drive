TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "upload_and_tag_file",
            "description": "Upload a local file to Google Drive, generate AI tags and a description, create an embedding, and store the metadata in Supabase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Absolute or relative local path to the file that should be uploaded.",
                    },
                    "extra_tags": {
                        "type": "array",
                        "description": "Optional extra tags that should be merged with the AI-generated tags.",
                        "items": {"type": "string"},
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_and_retrieve_file",
            "description": "Search the indexed Google Drive files using natural language and return only the most relevant matching files with their Drive links. Respect the user's requested number of results and image constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query for the file you want to find. Keep the user's original description, including whether they asked for images, selfies, portraits, documents, colors, people, or places.",
                    },
                    "max_results": {
                        "type": "string",
                        "description": "Optional number of results to return as text, for example 1, 2, 3, or 5. Match the user's requested count when they ask for a specific number.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Find the best matching file for the user's query, delete it from Google Drive, and remove its metadata record from Supabase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language description or filename of the file to delete.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_all_files",
            "description": "List every indexed file currently available in the user's Google Drive knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_tags_to_file",
            "description": "Find the best matching file for the user's query and append new tags to its existing metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language description or filename of the file to update.",
                    },
                    "new_tags": {
                        "type": "array",
                        "description": "New tags to append to the file's existing tags.",
                        "items": {"type": "string"},
                    },
                },
                "required": ["query", "new_tags"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_indexed_data",
            "description": "Clear all indexed file metadata from Supabase and the local vector index. This does not delete any files from Google Drive.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

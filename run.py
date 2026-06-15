"""Local entry point for running the FastAPI NLP RAG server."""

import os
import sys
import uvicorn

# Add the src/ directory to the Python path so imports inside nlp_server work
src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

if __name__ == "__main__":
    print("Starting local RAG QA FastAPI Server...")
    print("Serving on http://localhost:5004")
    print("Health check: http://localhost:5004/health")
    
    # Run the server
    uvicorn.run(
        "nlp_server:app",
        host="0.0.0.0",
        port=5004,
        log_level="info",
        reload=False,  # Set to False to prevent reloading models repeatedly on file edits
    )

"""
Quick setup script for the GCP workbench.

This script:
1. Installs needed Python packages (using faiss-cpu instead of faiss-gpu)
2. Runs train.py to build the FAISS index
3. Prepares everything for Docker build

Run this on your GCP workbench with:
    python nlp/scripts/setup_data.py
"""

import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, desc):
    print(f"\n{'='*60}")
    print(f"STEP: {desc}")
    print(f"{'='*60}")
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"WARNING: Command exited with code {result.returncode}")
    else:
        print("✓ Done")
    return result


def main():
    print("=" * 60)
    print("NLP RAG Pipeline - Setup Script")
    print("=" * 60)
    print("This will install packages and build the FAISS index.")
    
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    train_script = script_dir / "train.py"
    
    # Step 1: Install packages (faiss-cpu instead of faiss-gpu)
    run_cmd(
        "pip install sentence-transformers faiss-cpu transformers accelerate",
        "Installing Python packages"
    )
    
    # Step 2: Run the training script
    # Find the documents directory
    home = Path.home()
    doc_candidates = [
        home / "novice" / "nlp" / "documents",
        home / "advanced" / "nlp" / "documents",
        repo_root / "documents",
        repo_root.parent / "data" / "documents",
    ]
    
    doc_path = None
    for p in doc_candidates:
        if p.exists() and any(p.glob("*.txt")):
            doc_path = p
            break
    
    if doc_path:
        print(f"\nFound documents at: {doc_path}")
        run_cmd(
            f"python {train_script} {doc_path}",
            "Building FAISS index from documents"
        )
    else:
        print("\nCould not auto-detect documents directory.")
        run_cmd(
            f"python {train_script}",
            "Building FAISS index (will prompt for path if needed)"
        )
    
    # Step 3: Verify the data was created
    data_dir = Path.cwd() / "data"
    if data_dir.exists():
        print(f"\n{'='*60}")
        print("Data directory contents:")
        print(f"{'='*60}")
        for f in data_dir.iterdir():
            size = f.stat().st_size
            if size > 1024 * 1024:
                print(f"  {f.name}: {size/1024/1024:.1f} MB")
            else:
                print(f"  {f.name}: {size/1024:.1f} KB")
        
        # Step 4: Copy data to repo directory for Docker build
        target_data_dir = repo_root / "data"
        if data_dir.resolve() != target_data_dir.resolve():
            print(f"\n{'='*60}")
            print(f"Copying data to {repo_root.name}/ directory for Docker build...")
            print(f"{'='*60}")
            target_data_dir.mkdir(parents=True, exist_ok=True)
            run_cmd(
                f"cp -r {data_dir}/* {target_data_dir}/",
                "Copying data folder"
            )
    
    print(f"\n{'='*60}")
    print("Setup complete!")
    print(f"{'='*60}")
    print("\nNext steps:")
    print("1. Build the Docker image:")
    print(f"   cd {repo_root.name} && docker build -t TEAM_ID-nlp:latest .")
    print("2. Go back and test:")
    print(f"   cd ~/til-26 && til test {repo_root.name}")


if __name__ == "__main__":
    main()


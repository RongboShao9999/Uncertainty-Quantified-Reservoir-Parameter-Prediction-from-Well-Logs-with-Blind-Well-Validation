"""Source-checkout entry point for the reviewer experiment suite."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bnn_inversion.review_revision.cli import main

if __name__=='__main__': main()

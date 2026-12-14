"""Command entry point for inversion-free action/live ICL sensitivity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.noiseicl.policy_sensitivity import main
if __name__=='__main__': main()

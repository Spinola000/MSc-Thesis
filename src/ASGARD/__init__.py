""" ASGARD - ASteroid GrAvity field Recovery from Deployed targets

ASGARD is a software package for the simulation and estimation of asteroid properties
via optical observation data from one or more observer spacecraft.

Author: Diogo Spinola
Contact: D.G.LINODESOUSASPINOLA@student.tudelft.nl
Scope: MSc Thesis, Delft University of Technology, 2026
"""
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data"
OUTPUT_DIR = Path(__file__).parent.parent.parent / "output"
INPUT_DIR = Path(__file__).parent.parent.parent / "input"

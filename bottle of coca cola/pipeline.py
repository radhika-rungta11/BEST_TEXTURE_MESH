#!/usr/bin/env python3
import os
import sys

# Get the path to the current directory (bottle of coca cola)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Get the path to the parent directory where pipeline_custom.py is located
PARENT_DIR = os.path.dirname(CURRENT_DIR)

# Add the parent directory to sys.path so we can import the pipeline module
sys.path.append(PARENT_DIR)

import pipeline_custom

def main():
    # Define our inputs and outputs based on the files present in the folder
    obj_path = os.path.join(CURRENT_DIR, "Bottle of coke.obj")
    tex_path = os.path.join(CURRENT_DIR, "coca cola logo texture.jpg")
    out_dir  = os.path.join(CURRENT_DIR, "output")
    
    print("=========================================================")
    print(f"Running custom pipeline for Bottle of Coca Cola")
    print(f"Mesh: {obj_path}")
    print(f"Texture: {tex_path}")
    print(f"Output directory: {out_dir}")
    print("=========================================================\n")

    # Pretend we passed these arguments via the command line
    # This invokes the generic pipeline using files specific to this folder
    sys.argv = [
        "pipeline_custom.py",
        "--obj", obj_path,
        "--texture", tex_path,
        "--out", out_dir,
        "--faces", "2500",      # You can specify the desired poly count
        "--tex-size", "2048",   # Resolution of the output texture
        "--dilate-iters", "64"  # UV-seam dilation
    ]
    
    try:
        pipeline_custom.main()
    except Exception as e:
        print(f"Pipeline failed: {e}")

if __name__ == "__main__":
    main()

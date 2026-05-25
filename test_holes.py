import sys
import trimesh
import numpy as np
from PIL import Image

# Check original mesh
mesh = trimesh.load('assets/original.obj', process=False, force='mesh')
centroid = mesh.vertices.mean(axis=0)
vecs = mesh.triangles.mean(axis=1) - centroid
vecs /= (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
normals = mesh.face_normals
dots = np.sum(vecs * normals, axis=1)

inward = np.sum(dots < 0)
outward = np.sum(dots >= 0)
print(f"Original Mesh:")
print(f"Inward facing faces: {inward}")
print(f"Outward facing faces: {outward}")

# Check decimate output or baked texture
try:
    tex = np.array(Image.open('output/baked_texture.png'))
    black_pixels = np.sum((tex[:,:,0] < 5) & (tex[:,:,1] < 5) & (tex[:,:,2] < 5))
    print(f"Bake Texture Size: {tex.shape}")
    print(f"Black pixels in baked texture: {black_pixels}")
    
    unique_colors = len(np.unique(tex.reshape(-1, 3), axis=0))
    print(f"Unique colors in texture: {unique_colors}")
except Exception as e:
    print(e)

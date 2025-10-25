from pathlib import Path

import numpy as np


def build_box_surface(
    Lx=2.0, Ly=1.0, Lz=1.0, nx=10, ny=6, nz=6, amp_ratio=0.03, seed=42, diag="\\"
):
    """
    Returns (V, F):
      V: (N,3) float array of unique boundary vertices (stitched across faces)
      F: (M,3) int array of triangle indices (0-based) oriented outward
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, Lx, nx + 1)
    y = np.linspace(0, Ly, ny + 1)
    z = np.linspace(0, Lz, nz + 1)

    amp = amp_ratio * Lz
    noise = rng.uniform(-amp, amp, size=(nx + 1, ny + 1, nz + 1))

    # Base rectilinear grid
    X3, Y3, Z3 = np.meshgrid(x, y, z, indexing="ij")
    I, J, K = np.meshgrid(
        np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij"
    )

    # Ownership: Z > Y > X (every boundary vertex perturbed once)
    dX = np.zeros_like(X3)
    dY = np.zeros_like(Y3)
    dZ = np.zeros_like(Z3)
    mask_k = (K == 0) | (K == nz)
    dZ[mask_k] = noise[mask_k]
    mask_j = ((J == 0) | (J == ny)) & (~mask_k)
    dY[mask_j] = noise[mask_j]
    mask_i = ((I == 0) | (I == nx)) & (~mask_k) & (~mask_j)
    dX[mask_i] = noise[mask_i]

    Xp = X3 + dX
    Yp = Y3 + dY
    Zp = Z3 + dZ

    def xyz(i, j, k):
        return np.array([Xp[i, j, k], Yp[i, j, k], Zp[i, j, k]], dtype=float)

    vid_of, V = {}, []

    def get_vid(i, j, k):
        key = (i, j, k)
        if key not in vid_of:
            vid_of[key] = len(V)
            V.append(xyz(i, j, k))
        return vid_of[key]

    def oriented_tri(a, b, c, n_out):
        pa, pb, pc = xyz(*a), xyz(*b), xyz(*c)
        n = np.cross(pb - pa, pc - pa)
        if np.dot(n, n_out) < 0:
            b, c = c, b
        return (get_vid(*a), get_vid(*b), get_vid(*c))

    F = []
    use_backslash = diag == "\\"

    # z = 0 (bottom), outward = -Z
    n_out = np.array([0.0, 0.0, -1.0])
    k = 0
    for i in range(nx):
        for j in range(ny):
            a = (i, j, k)
            b = (i + 1, j, k)
            c = (i, j + 1, k)
            d = (i + 1, j + 1, k)
            if use_backslash:
                F.append(oriented_tri(a, d, b, n_out))
                F.append(oriented_tri(a, c, d, n_out))
            else:
                F.append(oriented_tri(a, b, c, n_out))
                F.append(oriented_tri(b, d, c, n_out))

    # z = Lz (top), outward = +Z
    n_out = np.array([0.0, 0.0, 1.0])
    k = nz
    for i in range(nx):
        for j in range(ny):
            a = (i, j, k)
            b = (i + 1, j, k)
            c = (i, j + 1, k)
            d = (i + 1, j + 1, k)
            if use_backslash:
                F.append(oriented_tri(a, b, d, n_out))
                F.append(oriented_tri(a, d, c, n_out))
            else:
                F.append(oriented_tri(a, c, b, n_out))
                F.append(oriented_tri(c, d, b, n_out))

    # y = 0 (front), outward = -Y
    n_out = np.array([0.0, -1.0, 0.0])
    j = 0
    for i in range(nx):
        for k in range(nz):
            a = (i, j, k)
            b = (i + 1, j, k)
            c = (i, j, k + 1)
            d = (i + 1, j, k + 1)
            if use_backslash:
                F.append(oriented_tri(a, d, b, n_out))
                F.append(oriented_tri(a, c, d, n_out))
            else:
                F.append(oriented_tri(a, b, c, n_out))
                F.append(oriented_tri(b, d, c, n_out))

    # y = Ly (back), outward = +Y
    n_out = np.array([0.0, 1.0, 0.0])
    j = ny
    for i in range(nx):
        for k in range(nz):
            a = (i, j, k)
            b = (i + 1, j, k)
            c = (i, j, k + 1)
            d = (i + 1, j, k + 1)
            if use_backslash:
                F.append(oriented_tri(a, b, d, n_out))
                F.append(oriented_tri(a, d, c, n_out))
            else:
                F.append(oriented_tri(a, c, b, n_out))
                F.append(oriented_tri(c, d, b, n_out))

    # x = 0 (left), outward = -X
    n_out = np.array([-1.0, 0.0, 0.0])
    i = 0
    for j in range(ny):
        for k in range(nz):
            a = (i, j, k)
            b = (i, j + 1, k)
            c = (i, j, k + 1)
            d = (i, j + 1, k + 1)
            if use_backslash:
                F.append(oriented_tri(a, d, b, n_out))
                F.append(oriented_tri(a, c, d, n_out))
            else:
                F.append(oriented_tri(a, b, c, n_out))
                F.append(oriented_tri(b, d, c, n_out))

    # x = Lx (right), outward = +X
    n_out = np.array([1.0, 0.0, 0.0])
    i = nx
    for j in range(ny):
        for k in range(nz):
            a = (i, j, k)
            b = (i, j + 1, k)
            c = (i, j, k + 1)
            d = (i, j + 1, k + 1)
            if use_backslash:
                F.append(oriented_tri(a, c, d, n_out))
                F.append(oriented_tri(a, d, b, n_out))
            else:
                F.append(oriented_tri(a, d, c, n_out))
                F.append(oriented_tri(a, b, d, n_out))

    return np.asarray(V, float), np.asarray(F, int)


# exporters
def write_obj(path, V, F):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# stitched box surface\n")
        for p in V:
            f.write(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        for tri in F:
            a, b, c = (tri + 1).tolist()  # OBJ is 1-based
            f.write(f"f {a} {b} {c}\n")


def write_stl_ascii(path, V, F):
    def face_normal(a, b, c):
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        return n / nn if nn > 0 else n

    with open(path, "w", encoding="utf-8") as f:
        f.write("solid box_mesh\n")
        for tri in F:
            a, b, c = V[tri[0]], V[tri[1]], V[tri[2]]
            n = face_normal(a, b, c)
            f.write(f"  facet normal {n[0]:.9g} {n[1]:.9g} {n[2]:.9g}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {a[0]:.9g} {a[1]:.9g} {a[2]:.9g}\n")
            f.write(f"      vertex {b[0]:.9g} {b[1]:.9g} {b[2]:.9g}\n")
            f.write(f"      vertex {c[0]:.9g} {c[1]:.9g} {c[2]:.9g}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid box_mesh\n")


# visualization
def visualize_mesh_plotly(V, F, title="Stitched box mesh (faces + edges)"):
    import plotly.graph_objects as go
    import plotly.io as pio

    fig = go.Figure()

    # Triangles
    fig.add_trace(
        go.Mesh3d(
            x=V[:, 0],
            y=V[:, 1],
            z=V[:, 2],
            i=F[:, 0],
            j=F[:, 1],
            k=F[:, 2],
            flatshading=True,
            lighting=dict(ambient=0.5, diffuse=0.7, specular=0.2),
            name="mesh",
            opacity=1.0,
            showscale=False,
        )
    )

    # Unique wireframe edges overlaid
    edges = set()
    for a, b, c in F:
        for e in ((a, b), (b, c), (c, a)):
            i, j = sorted(e)
            edges.add((i, j))
    xs, ys, zs = [], [], []
    for i, j in edges:
        xs += [V[i, 0], V[j, 0], None]
        ys += [V[i, 1], V[j, 1], None]
        zs += [V[i, 2], V[j, 2], None]
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            line=dict(width=2),
            name="edges",
            showlegend=True,
        )
    )

    fig.update_scenes(
        xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"
    )
    fig.update_layout(title=title)

    # Show interactive and also write a standalone HTML viewer
    try:
        fig.show()
    except Exception:
        pass

    pio.write_html(
        fig, file="mesh_preview.html", auto_open=False, include_plotlyjs="cdn"
    )
    return "mesh_preview.html"


# example usage
if __name__ == "__main__":
    V, F = build_box_surface(
        Lx=2.0,
        Ly=1.0,
        Lz=1.0,
        nx=10,
        ny=6,
        nz=6,
        amp_ratio=0.03,
        seed=42,
        diag="\\",
    )

    out_dir = Path(".")
    obj_path = out_dir / "box_mesh.obj"
    stl_path = out_dir / "box_mesh.stl"
    html_path = out_dir / "mesh_preview.html"

    write_obj(obj_path, V, F)
    write_stl_ascii(stl_path, V, F)
    html_file = visualize_mesh_plotly(V, F)

    print(f"Wrote {len(V)} vertices, {len(F)} triangles.")
    print(f"OBJ: {obj_path.resolve()}")
    print(f"STL: {stl_path.resolve()}")
    print(f"Preview: {html_file}")

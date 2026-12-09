"""SAM 3D Objects preprocessing: the goldens its pipeline dumps do not cover, from the ORIGINAL code.

The official sam3d_objects code is imported from a checkout (--official, read only: nothing is copied
from it). The pipeline's own dumps (00_input, 01_pointmap, 02_ss_input, 02_slat_input) already pin
compute_pointmap with MoGe and both preprocessors; what they leave out is compute_pointmap's branch
for a pointmap given from outside, where the intrinsics are inferred from the points
(sam3d_objects.pipeline.utils.pointmap.infer_intrinsics_from_pointmap). This script runs that branch
on the case's own 01_pointmap, handed back as an external pointmap:

  ref_preprocess.safetensors
    external.intrinsics [3, 3]   infer_intrinsics_from_pointmap(R^-1 pointmap)["intrinsics"], R the
                                 pipeline's camera convention (diag(-1, -1, 1))

    python -I preprocess-reference.py --official <repo> --case <dir with 01_pointmap> --out <dir>
"""

import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True, type=Path)
    ap.add_argument("--case", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    os.environ.setdefault("LIDRA_SKIP_INIT", "true")   # the package's heavy init is not needed here
    sys.path.insert(0, str(a.official))
    import torch
    from safetensors.torch import load_file, save_file
    from sam3d_objects.pipeline.utils.pointmap import infer_intrinsics_from_pointmap

    torch.set_grad_enabled(False)
    pm = load_file(str(a.case / "01_pointmap.safetensors"))["pointmap"]   # [3, H, W], PyTorch3D convention
    pts = pm.permute(1, 2, 0).contiguous()                                 # as run(pointmap=...) takes it
    # compute_pointmap: camera_convention_transform.inverse().transform_points; the rotation is
    # diag(-1, -1, 1) (its own inverse), applied as PyTorch3D's row-vector product.
    R = torch.tensor([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])
    moge_pts = (pts.reshape(-1, 3) @ R).reshape(pts.shape)
    K = infer_intrinsics_from_pointmap(moge_pts, device=torch.device("cpu"))["intrinsics"]
    a.out.mkdir(parents=True, exist_ok=True)
    save_file({"external.intrinsics": K.float().contiguous()}, str(a.out / "ref_preprocess.safetensors"))
    print(f"external pointmap intrinsics: {K.tolist()}")


if __name__ == "__main__":
    main()

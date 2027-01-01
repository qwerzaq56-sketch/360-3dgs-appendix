"""Run CasDiffMVS depth estimation only (no built-in fusion) with the README parameters.
The paper used 17 views (the face + 16 sources) and the released checkpoint casdiffmvs_blendmvg.ckpt.
usage: python casdiff_run.py <diffmvs repository> <input dir> <outdir> [views 17]"""
import os, sys


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    R, tp, od = (os.path.abspath(p) for p in sys.argv[1:4])
    nv = sys.argv[4] if len(sys.argv) > 4 else "17"
    os.chdir(R); sys.path.insert(0, R)
    sys.argv = ["test.py", "--dataset=general", "--batch_size=1", f"--num_view={nv}", "--method=casdiffmvs", "--save_depth",
                f"--testpath={tp}", f"--outdir={od}", "--loadckpt=" + os.path.join(R, "casdiffmvs_blendmvg.ckpt"),
                "--numdepth_initial=48", "--numdepth=384", "--scale", "0.0", "0.125", "0.025",
                "--sampling_timesteps", "0", "1", "1", "--ddim_eta", "0", "1", "1", "--stage_iters", "1", "3", "3",
                "--cost_dim_stage", "4", "4", "4", "--CostNum", "0", "4", "4", "--hidden_dim", "0", "32", "20",
                "--context_dim", "32", "32", "16", "--unet_dim", "0", "16", "8", "--min_radius", "0.125", "--max_radius", "8",
                "--geo_pixel_thres", "0.125", "--geo_depth_thres", "0.01", "--geo_mask_thres", "2", "--photo_thres", "0.3", "0.5", "0.5"]
    import test  # noqa: E402  (parses sys.argv at import)
    test.save_depth([""])
    print("DEPTH DONE")


if __name__ == "__main__":
    main()

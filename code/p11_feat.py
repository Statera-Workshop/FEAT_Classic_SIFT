"""
Phase 11 W1 - local features (FEAT). Input: KITTI tracking 0005 left images (100 frames).
Known-truth test: 20 frames, each warped by a random homography (seeded, corner shift up to 15 %) with gain/blur/noise.
value = MMA@3px (share of mutual nearest-neighbour matches within 3 px of the true position); each image contributes
0 if it has fewer than 20 matches. Also reported: RANSAC (fundamental matrix) inlier ratio on real pairs (t, t+3).
Classic (CPU, OpenCV): sift orb akaze brisk kaze surf   pass: value >= shuffled-match reference + 0.20
Learned (public weights via kornia): keynet (KeyNet + AffNet-free HardNet8 pipeline, upright), hardnet / hynet / sosnet (patch
descriptors on the same upright DoG keypoints), dedode                pass: value >= ORB on the same images
SURF is non-free: normal OpenCV wheels do not contain it -> blocked(nonfree_module).
"""
import argparse
import cv2
import numpy as np
import p2common as P

SEQ = P.DATA / "kitti_seq0005" / "image_02"
MAXK = 2000


def classic(kind):
    X = getattr(cv2, "xfeatures2d", None)
    mk = {"sift": lambda: cv2.SIFT_create(MAXK), "orb": lambda: cv2.ORB_create(MAXK),
          "akaze": lambda: cv2.AKAZE_create() if hasattr(cv2, "AKAZE_create") else X.AKAZE_create(),
          "brisk": lambda: cv2.BRISK_create() if hasattr(cv2, "BRISK_create") else X.BRISK_create(),
          "kaze": lambda: cv2.KAZE_create() if hasattr(cv2, "KAZE_create") else X.KAZE_create(),
          "surf": lambda: X.SURF_create(400)}[kind]()

    def f(img):
        k, d = mk.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        if d is None or len(k) == 0:
            return np.zeros((0, 2), np.float32), None
        if len(k) > MAXK:
            o = np.argsort([-p.response for p in k])[:MAXK]; k = [k[i] for i in o]; d = d[o]
        return np.float32([p.pt for p in k]), d
    return f, ("ham" if kind in ("orb", "akaze", "brisk") else "l2")


def learned(kind, ex):
    import torch
    import kornia
    import kornia.feature as KF
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ex.update(kornia=kornia.__version__)
    if kind == "dedode":
        m = KF.DeDoDe.from_pretrained(detector_weights="L-upright", descriptor_weights="B-upright", amp_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()

        def f(img):
            h, w = img.shape[0] // 14 * 14, img.shape[1] // 14 * 14
            t = torch.from_numpy(img[:h, :w, ::-1].copy()).permute(2, 0, 1)[None].float().to(dev) / 255
            with torch.no_grad():
                k, s, d = m(t, n=MAXK, pad_if_not_divisible=True)
            return k[0].float().cpu().numpy(), d[0].float().cpu().numpy()
        return f, "l2"
    if kind == "keynet":
        m = KF.KeyNetHardNet(MAXK, upright=True, device=torch.device(dev)).to(dev).eval()

        def f(img):
            t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[None, None].float().to(dev) / 255
            with torch.no_grad():
                l, r, d = m(t)
            return l[0, :, :, 2].cpu().numpy(), d[0].cpu().numpy()
        return f, "l2"
    net = {"hardnet": KF.HardNet, "hynet": KF.HyNet, "sosnet": KF.SOSNet}[kind](pretrained=True).to(dev).eval()
    sift = cv2.SIFT_create(MAXK)

    def f(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); k = sift.detect(g, None)
        xy = np.float32([p.pt for p in k]); s = np.float32([p.size for p in k])
        t = torch.from_numpy(g)[None, None].float().to(dev) / 255
        laf = torch.zeros(1, len(k), 2, 3, device=dev); laf[0, :, 0, 0] = laf[0, :, 1, 1] = torch.from_numpy(s * 6 / 2).to(dev); laf[0, :, :, 2] = torch.from_numpy(xy).to(dev)
        with torch.no_grad():
            pt = KF.extract_patches_from_pyramid(t, laf, 32)[0]; d = torch.cat([net(pt[i:i + 512]) for i in range(0, len(pt), 512)])
        return xy, d.cpu().numpy()
    return f, "l2"


def mnn(a, b, kind):
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), int)
    m = cv2.BFMatcher(cv2.NORM_HAMMING if kind == "ham" else cv2.NORM_L2, crossCheck=True).match(a, b)
    return np.array([(x.queryIdx, x.trainIdx) for x in m], int).reshape(-1, 2)


def warp(img, rng):
    h, w = img.shape[:2]; c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); d = rng.uniform(-.15, .15, (4, 2)) * [h, h]
    H = cv2.getPerspectiveTransform(c, np.float32(c + d)); y = cv2.warpPerspective(img, H, (w, h)).astype(np.float32)
    y = cv2.GaussianBlur(y, (0, 0), rng.uniform(.3, 1.)) * rng.uniform(.7, 1.2) + rng.normal(0, 4, y.shape)
    return np.clip(y, 0, 255).astype(np.uint8), H


def evaluate(f, kind, files, seed):
    rng = np.random.RandomState(seed); mma, sh, nm, ir = [], [], [], []
    for i in np.linspace(0, len(files) - 4, 20).astype(int):
        A = cv2.imread(str(files[i])); B, H = warp(A, rng); (ka, da), (kb, db) = f(A), f(B); m = mnn(da, db, kind); nm.append(len(m))
        if len(m) >= 20:
            pr = cv2.perspectiveTransform(ka[m[:, 0]][None], H)[0]; mma.append(float((np.linalg.norm(pr - kb[m[:, 1]], axis=1) < 3).mean()))
            sh.append(float((np.linalg.norm(pr - kb[rng.permutation(m[:, 1])], axis=1) < 3).mean()))
        else:
            mma.append(0.); sh.append(0.)
        kc, dc = f(cv2.imread(str(files[i + 3]))); m = mnn(da, dc, kind)
        if len(m) >= 20:
            _, inl = cv2.findFundamentalMat(ka[m[:, 0]], kc[m[:, 1]], cv2.FM_RANSAC, 1., .999); ir.append(0. if inl is None else float(inl.mean()))
    return dict(mma3=float(np.mean(mma)), shuffled=float(np.mean(sh)), matches=float(np.mean(nm)), real_pair_inlier=float(np.mean(ir)) if ir else 0.)


CL = ("sift", "orb", "akaze", "brisk", "kaze", "surf")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--name", required=True); a = ap.parse_args()

    def body(job):
        files = sorted(SEQ.glob("*.png"))
        if len(files) < 20:
            job.finish(None, "blocked", "data_kitti_seq0005"); return
        ex = {}
        try:
            f, kind = classic(a.model) if a.model in CL else learned(a.model, ex)
        except Exception as e:                  # noqa: BLE001
            job.extra(error=f"{type(e).__name__}: {str(e)[:300]}"); job.finish(None, "blocked", "nonfree_module" if a.model == "surf" else "download_or_load"); return
        r = evaluate(f, kind, files, P.SEED); r2 = evaluate(f, kind, files, P.SEED)
        orb = evaluate(*classic("orb"), files, P.SEED)
        job.res["criteria"]["metric_min"] = round(r["shuffled"] + .2, 4) if a.model in CL else round(orb["mma3"], 4)
        job.extra(**ex, **r, orb_mma3=orb["mma3"], orb_real_pair_inlier=orb["real_pair_inlier"], repeat_diff=abs(r["mma3"] - r2["mma3"]), opencv=cv2.__version__, seed=P.SEED)
        job.finish(r["mma3"], *(("ok", "") if abs(r["mma3"] - r2["mma3"]) < 5e-3 else ("fail", "not_repeatable")))
    P.run_guarded(lambda: P.Job(a.name, "FEAT", "S-run" if a.model in CL else "S-infer", "MMA_3px", criteria={"metric_min": 0.}), body)

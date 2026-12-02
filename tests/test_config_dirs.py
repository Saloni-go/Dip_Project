"""Config inheritance (base:), configurable output directories and the H.264 (N/16) grid suppression."""
import numpy as np

from ffpp_dip.analysis.runner import branch_dir
from ffpp_dip.combination.pipeline import comb_dir
from ffpp_dip.config import REPO_ROOT, load_config
from ffpp_dip.evaluation.integrate import eval_dir
from ffpp_dip.resampling.nfa import excluded_integer_distances, jpeg_distances, nfa_paper


def test_base_inheritance_and_dirs(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("outputs: {dir: outputs/x}\nresampling: {jpeg_block: 8, r: 20}\nsampling: {n_frames: 7}\n")
    child = tmp_path / "child.yaml"
    child.write_text(f"base: {base}\nresampling: {{jpeg_block: 16}}\nbranch_dirs: {{resampling: resampling_grid16}}\n"
                     "evaluation: {dir_name: evaluation_grid16}\ncombination: {dir_name: combination_grid16}\n")
    cfg = load_config(child)
    assert cfg["resampling"]["jpeg_block"] == 16 and cfg["resampling"]["r"] == 20 and cfg["sampling"]["n_frames"] == 7
    root = branch_dir(cfg, "wavelet").parent
    assert branch_dir(cfg, "resampling").name == "resampling_grid16" and branch_dir(cfg, "wavelet").name == "wavelet"
    assert eval_dir(cfg) == root / "evaluation_grid16" and comb_dir(cfg) == root / "combination_grid16"
    plain = load_config(base)
    assert branch_dir(plain, "resampling").name == "resampling" and eval_dir(plain).name == "evaluation"
    assert comb_dir(plain).name == "combination"


def test_repo_grid16_configs_differ_only_where_intended():
    for study in ("main50", "compression50"):
        a = load_config(REPO_ROOT / "configs" / f"{study}.yaml")
        b = load_config(REPO_ROOT / "configs" / f"{study}_grid16.yaml")
        assert a["resampling"]["jpeg_block"] == 8 and b["resampling"]["jpeg_block"] == 16
        assert a["outputs"] == b["outputs"] and a["dataset"] == b["dataset"] and a["faces"] == b["faces"]
        assert {k: v for k, v in a["resampling"].items() if k not in ("jpeg_block", "plots")} == \
               {k: v for k, v in b["resampling"].items() if k not in ("jpeg_block", "plots")}
        assert branch_dir(b, "resampling") != branch_dir(a, "resampling") and eval_dir(b) != eval_dir(a)


def test_grid16_suppresses_odd_sixteenths_too():
    n = 320
    assert np.allclose(jpeg_distances(n, 8), np.arange(1, 8) * 40)
    assert np.allclose(jpeg_distances(n, 16), np.arange(1, 16) * 20)
    assert set(excluded_integer_distances(n, 8)) < set(excluded_integer_distances(n, 16))
    rng = np.random.default_rng(0)
    rho = rng.random((n, 60))
    rho[60, :] += 5.0                   # 3N/16: a block-grid peak that the N/8 rule does not remove
    lg8 = np.log10(nfa_paper(rho, 20, jpeg=True, block=8)["nfa"])
    lg16 = np.log10(nfa_paper(rho, 20, jpeg=True, block=16)["nfa"])
    assert lg8[60] < -5                 # detected with the JPEG rule
    assert lg16[60] >= 0                # suppressed with the H.264 rule
    rho2 = rng.random((n, 60))
    rho2[110, :] += 5.0                 # off-grid peak (10 from the nearest k N/16) survives the H.264 rule
    assert np.log10(nfa_paper(rho2, 20, jpeg=True, block=16)["nfa"])[110] < -5

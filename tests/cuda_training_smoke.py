"""Run with the repository on PYTHONPATH and a CUDA Triton installation."""
import importlib.util
import unittest
import torch
from test_training_numerics import Numerics

from adafactor_triton import build_triton_adafactor
from fused_adamw import build_fused_adafactor
from train_t2i_full_joint_cached import update_parameter


def check_triton():
    torch.manual_seed(42)
    x = torch.randn(257, 192, device="cuda", dtype=torch.bfloat16)
    params = [torch.nn.Parameter(x.clone()) for _ in range(2)]
    opts = [factory([p], lr=0.01, stochastic_rounding=False) for factory, p in
            zip((build_fused_adafactor, build_triton_adafactor), params)]
    for i in range(4):
        g = torch.randn_like(x)
        if i == 2:
            g[0, 0] = torch.nan
        for opt, p in zip(opts, params):
            p.grad = g.clone()
            group = opt.param_groups[0]
            group["name"] = "dit"
            update_parameter(opt, p, group, p.device, 0, True,
                             {"dit": x.new_zeros((), dtype=torch.float)},
                             {"n": x.new_zeros((), dtype=torch.long)})
        for key in ("exp_avg_sq_row", "exp_avg_sq_col", "step"):
            torch.testing.assert_close(opts[0].state[params[0]][key], opts[1].state[params[1]][key])
    assert opts[1]._sr_seed == 4
    diff = (params[0].float() - params[1].float()).abs()
    print("Adafactor max/mean error", diff.max().item(), diff.mean().item())
    torch.testing.assert_close(params[0], params[1], rtol=0.008, atol=0.0002)
    opts[1].stochastic_rounding = True
    params[1].grad = torch.randn_like(x)
    opts[1].step_parameter(params[1], opts[1].param_groups[0], 0, valid=torch.tensor(True, device="cuda"))
    assert params[1].isfinite().all()
    restored = build_triton_adafactor([params[1]], lr=0.01)
    restored.load_state_dict(opts[1].state_dict())
    assert restored._sr_seed == 5


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__)
    if importlib.util.find_spec("triton") is None:
        print("[SKIP] triton not installed", flush=True)
    else:
        check_triton()

    class CudaNumerics(Numerics):
        device = "cuda"

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CudaNumerics)
    from test_training_state import TrainingState
    for name in ("test_swapped_resume", "test_direct_optimizer_restore"):
        case = TrainingState(name)
        case.device = "cuda"
        suite.addTest(case)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    torch.cuda.synchronize()
    if not result.wasSuccessful():
        raise SystemExit(1)

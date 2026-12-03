"""Shared cell validator (eval_rule_20261021).  Byte-identical in both packages
(and in the CLEAR-LeWM v0.9 tree as clear_lewm/validator_20261021.py).

Two halves:
  * in-process helpers, called inside the evaluation process (need torch):
      numerics_snapshot(), apply_numerics(), FP32Check, process_snapshot(), imported_sources(),
      CostCallCounter
  * runner-side helpers, called by run_official_cell_20261021.py and
      run_clear_cell_20261021.py: host_gpu(), DatasetHashCache, egl_errors(),
      validate_cell() -> list of failures (empty list = valid), cell_status().
A cell with any failure gets status "failed", otherwise "complete".  Only a complete
cell with exactly REQUIRED_EPISODES episodes and no trace hooks is "table_valid".
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

RULE = "eval_rule_20261021"
REQUIRED_EPISODES = 100
OFFICIAL_WORLD_SHA256 = "39318b81ed151d8556d8540f460a63eedaed0ce4b2211ce0af9f8200e7d83bde"
GPU_MARK = "RTX 4090"
PINNED_PYTHON = "3.10.20"
PINNED_CUDNN = 90100
PINNED_PACKAGES = {
    "stable-worldmodel": "0.1.0",
    "stable-pretraining": "0.1.7", "transformers": "5.9.0", "dm-control": "1.0.41", "mujoco": "3.8.1",
    "gymnasium": "1.2.3", "ogbench": "1.2.1", "pymunk": "7.2.0", "numpy": "2.2.6", "h5py": "3.16.0",
}
# PyTorch 2.6 defaults = LeWM's official eval.py, which sets nothing (rule section 2).
DEFAULT_NUMERICS = {
    "matmul_allow_tf32": False, "cudnn_allow_tf32": True, "cudnn_benchmark": False,
    "cudnn_deterministic": False, "deterministic_algorithms": False, "float32_matmul_precision": "highest",
    "flash_sdp_enabled": True, "mem_efficient_sdp_enabled": True, "math_sdp_enabled": True,
    "cudnn_sdp_enabled": True,
}
# TF32-related flags are recorded but not enforced under the default mode: TF32 on or off moved
# search-planner cells by at most 1-4 of 100 episodes, in both directions (ablation 2026-10-23).
TF32_KEYS = ("matmul_allow_tf32", "cudnn_allow_tf32", "float32_matmul_precision")
# Numerics modes (job field "numerics"; default "pytorch_default" = rule section 2, nothing is set).
# "fp32": strict FP32 for the whole evaluated model, set in the evaluation process before the model
# is built: TF32 off for matmul and cuDNN, float32 matmul precision "highest"; SDPA backend
# selection is left on auto.  The value is the deviation from DEFAULT_NUMERICS.
NUMERICS_MODES = {
    "pytorch_default": {},
    "fp32": {"matmul_allow_tf32": False, "cudnn_allow_tf32": False, "float32_matmul_precision": "highest"},
}
ENV_PREFIXES = ("INVERSE_", "INTACT_", "MUJOCO_", "PYOPENGL_", "CUDA_VISIBLE_DEVICES", "CUBLAS_", "OMP_NUM",
                "MKL_NUM", "OPENBLAS_NUM", "NUMEXPR_NUM", "PYTHONHASHSEED", "EVAL20261021_", "CLEAR_LEWM_",
                "STABLEWM_HOME", "LD_LIBRARY_PATH", "LD_PRELOAD", "TORCH_", "NVIDIA_TF32", "PYTHONPATH")
MODEL_ENV_PREFIXES = ("INVERSE_", "INTACT_")
EGL_PATTERN = re.compile(r"(EGL[^\n]{0,200}(error|Error|ERROR|fail|FAIL))|eglMakeCurrent|0x8cdd|"
                         r"GLError|Cannot initialize a EGL device display|EGL_BAD_", re.M)


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_of(files: dict) -> str:
    """Order-independent digest of {name: sha256}."""
    return sha256_bytes("\n".join(f"{k}\t{v}" for k, v in sorted(files.items())).encode())


# ----------------------------------------------------------------- in-process helpers
def numerics_snapshot() -> dict:
    """Effective numerics flags (recorded; nothing is set here)."""
    import torch
    cuda = torch.backends.cuda
    rec = {
        "matmul_allow_tf32": bool(cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "flash_sdp_enabled": bool(cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(cuda.mem_efficient_sdp_enabled()),
        "math_sdp_enabled": bool(cuda.math_sdp_enabled()),
    }
    if hasattr(cuda, "cudnn_sdp_enabled"):
        rec["cudnn_sdp_enabled"] = bool(cuda.cudnn_sdp_enabled())
    rec["CUBLAS_WORKSPACE_CONFIG"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return rec


def expected_numerics(mode: str = "pytorch_default") -> dict:
    if mode not in NUMERICS_MODES:
        raise ValueError(f"unknown numerics mode {mode!r} (one of {sorted(NUMERICS_MODES)})")
    return {**DEFAULT_NUMERICS, **NUMERICS_MODES[mode]}


def apply_numerics(mode: str = "pytorch_default") -> dict:
    """Set the flags of a numerics mode in this process (nothing for "pytorch_default")."""
    import torch
    expected_numerics(mode)  # validates the name
    if mode == "fp32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return {"mode": mode, "set": dict(NUMERICS_MODES[mode])}


def _autocast_active() -> bool:
    import torch
    on = False
    for dev in ("cuda", "cpu"):
        try:
            on = on or bool(torch.is_autocast_enabled(dev))
        except TypeError:  # older torch: no device argument
            on = on or bool(torch.is_autocast_enabled() if dev == "cuda" else torch.is_autocast_cpu_enabled())
    return on


class FP32Check:
    """Record that the evaluated model runs in float32 (numerically transparent).

    * every floating parameter and buffer is float32 (when installed and at the end);
    * no autocast is active during policy.get_action or any module forward;
    * floating tensor inputs of module forwards that are not float32 are counted.
    """

    def __init__(self, model):
        self.get_action_calls = 0
        self.autocast_in_get_action = 0
        self.forward_calls = 0
        self.autocast_in_forward = 0
        self.non_fp32_inputs = 0
        self.examples = []
        self.at_build = self.dtypes(model)
        self.at_end = None
        self._handles = [m.register_forward_pre_hook(self._pre) for m in model.modules()]

    @staticmethod
    def dtypes(model) -> dict:
        import torch
        count, bad = {}, []
        for kind, items in (("param", model.named_parameters()), ("buffer", model.named_buffers())):
            for name, t in items:
                count[str(t.dtype)] = count.get(str(t.dtype), 0) + 1
                if t.is_floating_point() and t.dtype != torch.float32:
                    bad.append(f"{kind} {name}: {t.dtype}")
        return {"dtype_counts": dict(sorted(count.items())), "non_fp32": bad[:20], "n_non_fp32": len(bad)}

    def _pre(self, module, args):
        import torch
        self.forward_calls += 1
        if _autocast_active():
            self.autocast_in_forward += 1
        for x in args:
            if torch.is_tensor(x) and x.is_floating_point() and x.dtype != torch.float32:
                self.non_fp32_inputs += 1
                if len(self.examples) < 5:
                    self.examples.append(f"{type(module).__name__}: {x.dtype}")

    def wrap_policy(self, policy):
        """Count autocast state at every policy.get_action call (instance attribute)."""
        original = policy.get_action
        check = self

        def get_action(*a, **k):
            check.get_action_calls += 1
            if _autocast_active():
                check.autocast_in_get_action += 1
            return original(*a, **k)

        policy.get_action = get_action
        return policy

    def finish(self, model) -> dict:
        self.at_end = self.dtypes(model)
        for h in self._handles:
            h.remove()
        self._handles = []
        return self.record()

    def record(self) -> dict:
        return {"installed": True, "at_build": self.at_build, "at_end": self.at_end,
                "get_action_calls": self.get_action_calls, "autocast_in_get_action": self.autocast_in_get_action,
                "forward_calls": self.forward_calls, "autocast_in_forward": self.autocast_in_forward,
                "non_fp32_floating_inputs": self.non_fp32_inputs, "non_fp32_examples": self.examples}


def fp32_check_failures(fc) -> list[str]:
    if not fc or not fc.get("installed"):
        return ["float32/autocast check not recorded"]
    bad = []
    for stage in ("at_build", "at_end"):
        d = fc.get(stage) or {}
        if "n_non_fp32" not in d:
            bad.append(f"model dtypes {stage} not recorded")
        elif d["n_non_fp32"]:
            bad.append(f"model has non-float32 parameters/buffers {stage}: {d.get('non_fp32')}")
    if not fc.get("get_action_calls"):
        bad.append("get_action was never observed by the float32/autocast check")
    if fc.get("autocast_in_get_action") or fc.get("autocast_in_forward"):
        bad.append(f"autocast active: get_action {fc.get('autocast_in_get_action')}, "
                   f"forward {fc.get('autocast_in_forward')}")
    if fc.get("non_fp32_floating_inputs"):
        bad.append(f"non-float32 floating module inputs: {fc.get('non_fp32_floating_inputs')} "
                   f"{fc.get('non_fp32_examples')}")
    return bad


def _packages() -> dict:
    from importlib import metadata
    out = {}
    for d in metadata.distributions():
        name = (d.metadata.get("Name") or "").lower().replace("_", "-")
        if name:
            out[name] = d.version
    return dict(sorted(out.items()))


def env_record() -> dict:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)}


def process_snapshot() -> dict:
    """Software/GPU identity of the evaluation process."""
    import torch
    rec = {
        "python": sys.version.split()[0], "python_executable": sys.executable,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "packages": _packages(), "env": env_record(),
        "hostname": socket.gethostname(), "sitecustomize": None,
    }
    site_mod = sys.modules.get("sitecustomize")
    if site_mod is not None and getattr(site_mod, "__file__", None):
        rec["sitecustomize"] = os.path.realpath(site_mod.__file__)
    if torch.cuda.is_available():
        rec["gpu_name"] = torch.cuda.get_device_name(0)
        rec["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    else:
        rec["gpu_name"] = None
    try:
        import stable_worldmodel.world.world as w
        rec["world_py"] = os.path.realpath(w.__file__)
        rec["world_py_sha256"] = sha256_file(w.__file__)
    except Exception as exc:  # noqa: BLE001
        rec["world_py_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def imported_sources(roots) -> dict:
    """sha256 of every imported module file located under one of `roots` (realpaths)."""
    roots = [os.path.realpath(str(r)) for r in roots if r]
    out = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        f = os.path.realpath(f)
        if f.endswith((".pyc", ".pyo")):
            continue
        if any(f == r or f.startswith(r + os.sep) for r in roots) and os.path.isfile(f):
            out[f] = sha256_file(f)
    return dict(sorted(out.items()))


class CostCallCounter:
    """Count model.get_cost calls and candidate action steps (Direct identity check).

    Installed on the model instance before the solver is built; numerically transparent.
    """

    def __init__(self, model):
        self.calls = 0
        self.candidate_sequences = 0
        self.candidate_action_steps = 0
        self.installed = False
        original = getattr(model, "get_cost", None)
        if original is None:
            return
        counter = self

        def get_cost(info_dict, action_candidates, *a, **k):
            counter.calls += 1
            shape = getattr(action_candidates, "shape", ())
            if len(shape) >= 3:
                b, n, h = shape[:3]
                counter.candidate_sequences += int(b * n)
                counter.candidate_action_steps += int(b * n * h)
            return original(info_dict, action_candidates, *a, **k)

        object.__setattr__(model, "get_cost", get_cost)
        self.installed = True

    def record(self) -> dict:
        return {"get_cost_calls": self.calls, "candidate_sequences": self.candidate_sequences,
                "candidate_action_steps": self.candidate_action_steps, "installed": self.installed}


# ----------------------------------------------------------------- runner-side helpers
def host_gpu(index) -> dict:
    """nvidia-smi identity of physical GPU `index`."""
    q = "index,name,driver_version,uuid,pci.bus_id"
    try:
        p = subprocess.run(["nvidia-smi", f"--id={index}", f"--query-gpu={q}", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60)
        vals = [v.strip() for v in p.stdout.strip().split(",")]
        if p.returncode != 0 or len(vals) != 5:
            return {"error": (p.stderr or p.stdout).strip()[:500]}
        return dict(zip(["index", "name", "driver_version", "uuid", "pci_bus_id"], vals))
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


class DatasetHashCache:
    """Per-host content sha256 cache keyed by realpath + mtime_ns + size (big files hashed once)."""

    def __init__(self, cache_dir):
        self.path = Path(cache_dir) / f"dataset_sha256_{socket.gethostname()}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self):
        try:
            return json.loads(self.path.read_text())
        except Exception:  # noqa: BLE001
            return {}

    def sha256(self, file) -> dict:
        real = os.path.realpath(str(file))
        st = os.stat(real)
        key = f"{real}|{st.st_mtime_ns}|{st.st_size}"
        entry = self._load().get(key)
        if entry is None:
            lock = None
            try:
                import fcntl
                lock = open(str(self.path) + ".lock", "w")
                fcntl.flock(lock, fcntl.LOCK_EX)  # other lanes wait instead of hashing the same file
            except ImportError:
                pass
            try:
                entry = self._load().get(key)
                if entry is None:
                    t0 = time.time()
                    entry = {"sha256": sha256_file(real), "hash_seconds": round(time.time() - t0, 1)}
                    data = self._load()
                    data[key] = entry
                    tmp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
                    tmp.replace(self.path)
            finally:
                if lock is not None:
                    lock.close()
        return {"path": str(file), "realpath": real, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                "sha256": entry["sha256"], "host": socket.gethostname()}


def egl_errors(text: str) -> list[str]:
    return sorted({m.group(0)[:160] for m in EGL_PATTERN.finditer(text or "")})


def _version_ok(installed, pin):
    return installed is not None and (installed == pin or installed.startswith(pin + "+"))


def validate_cell(rec: dict, exp: dict) -> list[str]:
    """Check a cell record against its expectations; return failures (empty = valid).

    rec: returncode, host_gpu, process, numerics_mode, numerics_start, numerics_end, fp32_check,
         imported_sources,
         checkpoint {sha256}, dataset {realpath, sha256}, history, episodes [..],
         solver {resolved, actor_warmstart, trace, timing}, trace_hooks, log_text, clear
    exp: gpu, num_eval, history, planner (name/dict or None), numerics_mode, require_fp32_check,
         model_env, allowed_env,
         checkpoint_sha256, needs_checkpoint, dataset_basename, dataset_sha256,
         evaluator_sha256, clear, required_sources, trace_allowed
    """
    from planners_20261021 import expected_solver_mismatches, get as get_planner

    bad = []
    if rec.get("returncode") not in (0, None):
        bad.append(f"evaluator exit code {rec.get('returncode')}")
    # Direct (zero candidates) has no hardware or version restriction (rule clarification
    # 2026-10-23, junhan's cross-GPU tests); search planners and planner-free baselines keep them.
    planner_spec = None
    if exp.get("planner") is not None:
        try:
            planner_spec = get_planner(exp["planner"])
        except Exception:
            planner_spec = None
    is_direct = bool(planner_spec) and planner_spec.get("kind") == "direct"
    # hardware
    hg = rec.get("host_gpu") or {}
    pr = rec.get("process") or {}
    if not is_direct:
        if GPU_MARK not in str(pr.get("gpu_name")):
            bad.append(f"GPU is not an {GPU_MARK}: torch reports {pr.get('gpu_name')!r}")
        if GPU_MARK not in str(hg.get("name")) or not hg.get("driver_version"):
            bad.append(f"nvidia-smi GPU/driver not recorded or not {GPU_MARK}: {hg}")
    env = pr.get("env") or {}
    if str(env.get("CUDA_VISIBLE_DEVICES")) != str(exp["gpu"]) or str(env.get("MUJOCO_EGL_DEVICE_ID")) != str(exp["gpu"]):
        bad.append(f"CUDA_VISIBLE_DEVICES/MUJOCO_EGL_DEVICE_ID != {exp['gpu']}")
    if env.get("MUJOCO_GL") != "egl":
        bad.append("MUJOCO_GL is not egl")
    if "egl" in env.get("LD_LIBRARY_PATH", "").lower() or env.get("LD_PRELOAD"):
        bad.append("LD_LIBRARY_PATH/LD_PRELOAD overrides the system libEGL")
    if pr.get("sitecustomize"):
        bad.append(f"a sitecustomize module was loaded: {pr['sitecustomize']}")
    # software pins (not for Direct)
    if not is_direct:
        if pr.get("python") != PINNED_PYTHON:
            bad.append(f"python {pr.get('python')} != {PINNED_PYTHON}")
        # torch / torchvision / cuDNN versions are recorded but not pinned (ablation 2026-10-23)
        pk = pr.get("packages") or {}
        for name, pin in PINNED_PACKAGES.items():
            if not _version_ok(pk.get(name), pin):
                bad.append(f"package {name} {pk.get(name)} != {pin}")
    # evaluator identity
    if pr.get("world_py_sha256") != exp.get("evaluator_sha256", OFFICIAL_WORLD_SHA256):
        bad.append(f"world.py sha256 {pr.get('world_py_sha256')} != {exp.get('evaluator_sha256', OFFICIAL_WORLD_SHA256)}")
    if exp.get("clear"):
        got = rec.get("clear") or {}
        for k, v in exp["clear"].items():
            if got.get(k) != v:
                bad.append(f"CLEAR provenance {k}={got.get(k)!r} expected {v!r}")
    # numerics at evaluation start and end: PyTorch defaults (nothing forced) unless the job
    # declares another numerics mode (exp "numerics_mode"; the process must report the same mode)
    mode = exp.get("numerics_mode", "pytorch_default")
    try:
        want = expected_numerics(mode)
    except ValueError as exc:
        bad.append(str(exc))
        want = DEFAULT_NUMERICS
    if "numerics_mode" in exp and (rec.get("numerics_mode") or {}).get("mode") != mode:
        bad.append(f"numerics mode {(rec.get('numerics_mode') or {}).get('mode')!r} != {mode!r}")
    for when in ("numerics_start", "numerics_end"):
        nm = rec.get(when)
        if not nm:
            bad.append(f"{when} not recorded")
            continue
        for k, v in want.items():
            if mode == "pytorch_default" and k in TF32_KEYS:
                continue  # TF32 on or off does not matter (ablation 2026-10-23); recorded only
            if k in nm and nm[k] != v:
                bad.append(f"{when}.{k}={nm[k]!r} (expected {v!r}: "
                           + ("PyTorch default)" if v == DEFAULT_NUMERICS.get(k) else f"numerics mode {mode})"))
    if exp.get("require_fp32_check"):
        bad += fp32_check_failures(rec.get("fp32_check"))
    # sources actually imported
    src = rec.get("imported_sources") or {}
    if not src:
        bad.append("imported runtime/adapter sources not recorded")
    for name in exp.get("required_sources", []):
        if not any(os.path.basename(p) == name for p in src):
            bad.append(f"required source {name} not among the imported files")
    # checkpoint / dataset
    ck = rec.get("checkpoint") or {}
    if exp.get("needs_checkpoint", True):
        if not ck.get("sha256"):
            bad.append("checkpoint sha256 not recorded")
        elif exp.get("checkpoint_sha256") and ck["sha256"] != exp["checkpoint_sha256"]:
            bad.append(f"checkpoint sha256 {ck['sha256']} != {exp['checkpoint_sha256']}")
    ds = rec.get("dataset") or {}
    if not ds.get("sha256"):
        bad.append("dataset content sha256 not recorded")
    if exp.get("dataset_basename") and os.path.basename(ds.get("realpath", "")) != exp["dataset_basename"]:
        bad.append(f"dataset resolves to {ds.get('realpath')} (expected {exp['dataset_basename']})")
    if exp.get("dataset_sha256") and ds.get("sha256") != exp["dataset_sha256"]:
        bad.append("dataset sha256 differs from the expected value")
    # model env vars: declared ones present with the declared value, nothing undeclared
    declared = {k: str(v) for k, v in (exp.get("model_env") or {}).items()}
    for k, v in declared.items():
        if env.get(k) != v:
            bad.append(f"model env {k}={env.get(k)!r} expected {v!r}")
    allowed_extra = set(exp.get("allowed_env", []))
    for k in env:
        if k.startswith(MODEL_ENV_PREFIXES) and k not in declared and k not in allowed_extra:
            bad.append(f"undeclared model env var {k}")
    # history protocol
    if rec.get("history") != exp["history"]:
        bad.append(f"history protocol {rec.get('history')} != {exp['history']}")
    # episodes
    eps = rec.get("episodes") or []
    n = exp["num_eval"]
    if len(eps) != n:
        bad.append(f"expected {n} episodes, got {len(eps)}")
    slots = int(exp["history"].get("slots", 0))
    for e in eps:
        if not isinstance(e.get("success"), bool) or e.get("start_step") is None or e.get("episode") is None:
            bad.append(f"episode record incomplete: {e}")
            break
        ps = e.get("padded_slots")
        if ps is None or not (0 <= int(ps) <= slots):
            bad.append(f"padded_slots out of range: {e}")
            break
        if int(ps) != max(0, slots - int(e["start_step"])):
            bad.append(f"padded_slots != max(0, slots - start_step): {e}")
            break
    # solver
    if exp.get("planner") is not None:
        sv = rec.get("solver") or {}
        planner = get_planner(exp["planner"])
        bad += expected_solver_mismatches(planner, sv.get("resolved") or {}, sv.get("actor_warmstart"))
        tr = sv.get("trace") or {}
        if not tr.get("installed"):
            bad.append("cost-call counter was not installed")
        if planner["kind"] == "direct":
            if tr.get("get_cost_calls") != 0 or tr.get("candidate_action_steps") != 0:
                bad.append(f"Direct used candidates or cost calls: {tr}")
            tm = sv.get("timing") or {}
            for k in ("get_cost_calls_sum", "candidate_action_steps_sum"):
                if k in tm and float(tm[k]) != 0:
                    bad.append(f"Direct solver timing {k}={tm[k]}")
        elif not tr.get("get_cost_calls"):
            bad.append(f"search planner made no cost calls: {tr}")
    # trace hooks never produce scored cells
    if rec.get("trace_hooks") and not exp.get("trace_allowed"):
        bad.append("trace hooks were active")
    # rendering
    errs = egl_errors(rec.get("log_text", ""))
    if errs:
        bad.append(f"EGL errors in the log (rerun the cell): {errs[:3]}")
    return bad


def cell_status(failures: list[str], n_episodes: int, trace: bool = False) -> dict:
    """status complete|failed (lane contract) and whether the cell may enter a table."""
    status = "failed" if failures else "complete"
    return {"status": status,
            "table_valid": status == "complete" and n_episodes == REQUIRED_EPISODES and not trace,
            "run_kind": "trace" if trace else ("full" if n_episodes == REQUIRED_EPISODES else "smoke")}

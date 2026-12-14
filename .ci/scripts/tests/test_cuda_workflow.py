# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "cuda.yml").read_text())


def _supported_cuda_versions():
    import runpy

    versions = runpy.run_path(str(ROOT / "install_utils.py"))["SUPPORTED_CUDA_VERSIONS"]
    return [f"{major}.{minor}" for major, minor in versions]


def _matrix_cuda_versions(job):
    """The versions a job's gpu-arch-version takes, read from the key it names."""
    expression = re.fullmatch(
        r"\$\{\{ matrix\.([\w-]+) \}\}", job["with"]["gpu-arch-version"]
    )
    assert expression, job["with"]["gpu-arch-version"]
    key = expression.group(1)
    matrix = job["strategy"]["matrix"]
    axis = matrix.get(key, [])
    assert isinstance(axis, list), axis
    # GitHub drops a combination only when it matches every key of an exclude row, and
    # applies include after exclude. An exclude that names other keys too could drop
    # every row of a version without this seeing it, so it isn't allowed.
    excludes = [row for row in matrix.get("exclude", []) if key in row]
    assert all(row.keys() == {key} for row in excludes), excludes
    excluded = {row[key] for row in excludes}
    versions = [version for version in axis if version not in excluded]
    return versions + [row[key] for row in matrix.get("include", []) if key in row]


def _rendered_names(job):
    """The check names GitHub gives a job's include rows, with each row's values filled in."""
    names = []
    for row in job["strategy"]["matrix"]["include"]:
        name = job["name"]
        for key, value in row.items():
            name = name.replace(f"${{{{ matrix.{key} }}}}", str(value))
        assert "${{" not in name, name
        names.append(name)
    return names


WINDOWS_TRAIN_JOBS = (
    "export-model-cuda-windows-artifact",
    "test-model-cuda-windows-e2e",
    "unittest-cuda-runtime-windows",
)


def _all_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _all_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _all_keys(child)


def _model_quant(entry):
    return (entry["model"]["repo"], entry["model"]["name"], entry["quant"])


def _run_cuda_unittest_job(job, shard="", probe="", outcome=""):
    """Exercise the workflow's Bash without installing, building, or using a GPU."""
    stubs = """
bash() { echo "bash $*"; }
conda() { echo "conda $*"; }
pip() { echo "pip $*"; }
nproc() { echo 8; }
timeout() {
    echo "timeout $*"
    if [[ "$PROBE" == timeout ]]; then
        return 124
    fi
    shift 2
    export -f cmake ctest nproc
    command "$@"
}
cmake() {
    echo "cmake $*"
    if [[ "$PROBE" == "cmake $*" && "$OUTCOME" == fail ]]; then
        return 5
    fi
    if [[ "$*" == "--build cmake-out --target executor_runner "* ]]; then
        mkdir -p cmake-out
        touch cmake-out/executor_runner
        chmod +x cmake-out/executor_runner
    fi
}
ctest() {
    echo "ctest $*"
    if [[ "$1" == --preset && "$PWD" != */backends/cuda/runtime/shims/tests ]]; then
        return 6
    fi
    if [[ "$PROBE" == "ctest $*" ]]; then
        case "$OUTCOME" in
            fail) return 5 ;;
            skip) echo '[  SKIPPED ] CudaExecutor.Test' ;;
        esac
    fi
}
python() {
    echo "python $*"
    if [[ -n "$PROBE" && "$*" == *"$PROBE"* ]]; then
        case "$OUTCOME" in
            fail) return 5 ;;
            skip)
                if [[ "$1 $2" == "-m unittest" ]]; then
                    echo 'OK (skipped=1)'
                else
                    echo '========================= 1 skipped in 0.01s ========================='
                fi ;;
        esac
    fi
}
"""
    script = WORKFLOW["jobs"][job]["with"]["script"]
    env = {**os.environ, "LC_ALL": "C", "PROBE": probe, "OUTCOME": outcome}
    env.pop("LD_LIBRARY_PATH", None)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "backends/cuda/runtime/shims/tests").mkdir(parents=True)
        script = script.replace("${{ matrix.shard }}", shard).replace("/tmp/", "./")
        return subprocess.run(
            ["bash", "-c", stubs + script],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
        )


class CudaWorkflowTest(unittest.TestCase):
    def test_runtime_job_covers_system_paths(self):
        jobs = WORKFLOW["jobs"]
        system_paths = {
            line.strip() for line in jobs["unittest-cuda"]["if"].splitlines()
        }
        runtime_paths = {
            line.strip() for line in jobs["unittest-cuda-runtime"]["if"].splitlines()
        }
        self.assertEqual(system_paths - runtime_paths, set())

    def test_attention_shard_only_runs_varlen_sdpa(self):
        job = WORKFLOW["jobs"]["unittest-cuda"]
        self.assertEqual(
            job["strategy"]["matrix"], {"shard": ["kernel", "system", "attention"]}
        )
        result = _run_cuda_unittest_job("unittest-cuda", "attention")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "bash ./install_executorch.sh",
                "conda install -y -c conda-forge libstdcxx-ng>=12",
                "python -c import torch; raise SystemExit(not torch.cuda.is_available())",
                "python -m pytest backends/cuda/tests/test_sdpa_varlen.py "
                "-v -o addopts= --durations=20",
            ],
        )
        self._assert_timings(
            result.stderr,
            "ExecuTorch install",
            "libstdc++ install",
            "variable-length SDPA tests",
        )
        failed = _run_cuda_unittest_job(
            "unittest-cuda", "attention", "test_sdpa_varlen.py", "fail"
        )
        self.assertEqual(failed.returncode, 5, failed.stderr)

    def test_attention_stops_before_pytest_without_cuda(self):
        result = _run_cuda_unittest_job(
            "unittest-cuda", "attention", "torch.cuda.is_available()", "fail"
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("PyTorch cannot see a CUDA device", result.stdout)
        self.assertNotIn("python -m pytest", result.stdout)

    def test_shards_build_only_the_runner_and_keep_native_tests(self):
        for shard, native_test, timing in (
            ("kernel", "test_chunk_gated_delta_rule.py", "backend kernel tests"),
            (
                "system",
                "backends/cuda/tests backends/cuda/passes/tests",
                "backend system and pass tests",
            ),
        ):
            with self.subTest(shard=shard):
                result = _run_cuda_unittest_job("unittest-cuda", shard)
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = result.stdout.splitlines()
                cmake = [line for line in lines if line.startswith("cmake ")]
                self.assertEqual(
                    cmake,
                    [
                        "cmake --preset llm-release-cuda",
                        "cmake --build cmake-out --target executor_runner --parallel 8",
                    ],
                )
                pytest = next(line for line in lines if native_test in line)
                self.assertLess(lines.index(cmake[-1]), lines.index(pytest))
                stages = [
                    "ExecuTorch install",
                    "libstdc++ install",
                    "executor_runner configure and build",
                    "Qwen requirements install",
                    timing,
                ]
                attention_test = "backends/cuda/tests/test_sdpa_varlen.py"
                if shard == "kernel":
                    self.assertNotIn(attention_test, pytest.split())
                    for name in (
                        "test_chunk_gated_delta_rule.py",
                        "test_fused_moe.py",
                        "test_topk.py",
                        "test_tq4_sdpa.py",
                    ):
                        self.assertIn(f"backends/cuda/tests/{name}", pytest.split())
                else:
                    self.assertIn(f"--ignore={attention_test}", pytest.split())
                    self.assertNotIn(attention_test, pytest.split())
                    self.assertNotIn(
                        "--ignore=backends/cuda/tests/test_output_stride_rearrange.py",
                        pytest,
                    )
                    for name in ("test_cuda_weight_metadata.py", "test_merge_ptes.py"):
                        self.assertIn(f"--ignore=backends/cuda/tests/{name}", pytest)
                    for row in WORKFLOW["jobs"]["unittest-cuda-quantized-gemm"][
                        "strategy"
                    ]["matrix"]["include"]:
                        for path in row["tests"].split():
                            self.assertIn(f"--ignore={path}", pytest.split())
                    for name in (
                        "test_quantize_roundtrip.py",
                        "test_turboquant.py",
                        "test_sampler.py",
                    ):
                        self.assertIn(
                            f"examples/models/qwen3_5_moe/{name}", result.stdout
                        )
                    self.assertIn(
                        "--ignore=examples/models/gemma4_31b/tests/test_mlx_pipeline.py",
                        result.stdout,
                    )
                    stages.extend(
                        (
                            "Helion install and import",
                            "Helion lowering tests",
                            "GGUF install",
                            "Qwen 3.5 MoE tests",
                            "Gemma 4 31B tests",
                        )
                    )
                self._assert_timings(result.stderr, *stages)

    def _assert_timings(self, log, *stages):
        for stage in stages:
            self.assertRegex(log, rf"(?m)^CUDA CI: {re.escape(stage)}: \d+\.\d{{3}} s$")

    def test_system_stops_on_probe_failure_or_skip(self):
        for probe in (
            "test_device_planned_method",
            "test_device_placement.py",
            "test_lower_helion.py",
        ):
            for outcome, status in (("fail", 5), ("skip", 1)):
                with self.subTest(probe=probe, outcome=outcome):
                    result = _run_cuda_unittest_job(
                        "unittest-cuda", "system", probe, outcome
                    )
                    self.assertEqual(result.returncode, status, result.stderr)
                    self.assertNotIn("cmake ", result.stdout)

    def test_runtime_tests_use_the_installed_package_then_reuse_the_build(self):
        result = _run_cuda_unittest_job("unittest-cuda-runtime")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        commands = (
            "timeout --kill-after=30s 45m bash -eux",
            "cmake --preset llm-release-cuda -DEXECUTORCH_BUILD_TESTS=OFF",
            "cmake --build --preset llm-release-cuda-install",
            "cmake --preset default",
            "cmake --build --preset default --parallel 8",
            "ctest --preset default --no-tests=error -V",
            "python -m pytest backends/cuda/tests/test_cuda_weight_metadata.py "
            "backends/cuda/tests/test_merge_ptes.py -v -o addopts=",
            "cmake --preset llm-release-cuda -DEXECUTORCH_BUILD_TESTS=ON",
        )
        self.assertEqual([line for line in lines if line in commands], list(commands))
        build = next(
            line for line in lines if line.startswith("cmake --build cmake-out ")
        )
        targets = """
            test_cuda_allocator test_cuda_allocator_exit test_cuda_mutable_state
            test_cuda_weight_cache test_cuda_output_copy test_cuda_backend_execute
            test_cuda_sort_rand test_cuda_current_stream test_cuda_kv_cache
            test_cuda_guard test_cuda_stream_guard test_step_plan test_cuda_executor
        """.split()
        self.assertEqual(build.split()[4:-1], targets)
        # The allocator regex also runs its process-exit test.
        selectors = re.findall(
            r"(?m)^ctest --test-dir cmake-out -R (\w+) ", result.stdout
        )
        self.assertCountEqual(
            selectors, [t for t in targets if t != "test_cuda_allocator_exit"]
        )
        self._assert_timings(
            result.stderr,
            "shim/package suite total",
            "native package configure and install",
            "standalone CUDA shim tests",
            "weight metadata and PTE merge tests",
            "native runtime test build",
            "native runtime tests",
        )

    def test_shim_failure_does_not_stop_runtime_suite(self):
        for probe, not_run in (
            ("cmake --preset default", "cmake --build --preset default"),
            ("cmake --build --preset default --parallel 8", "ctest --preset default"),
            ("ctest --preset default --no-tests=error -V", None),
        ):
            with self.subTest(probe=probe):
                result = _run_cuda_unittest_job(
                    "unittest-cuda-runtime", probe=probe, outcome="fail"
                )
                self.assertEqual(result.returncode, 5, result.stderr)
                self.assertIn("CUDA shim suite failed", result.stdout)
                self.assertIn("-R test_cuda_stream_guard ", result.stdout)
                if not_run:
                    self.assertNotIn(not_run, result.stdout)

    def test_shim_timeout_still_runs_runtime_suite(self):
        result = _run_cuda_unittest_job("unittest-cuda-runtime", probe="timeout")
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertIn("CUDA shim suite timed out after 45 minutes", result.stdout)
        self.assertNotIn("-DEXECUTORCH_BUILD_TESTS=OFF", result.stdout)
        self.assertIn("-R test_cuda_stream_guard ", result.stdout)
        self._assert_timings(result.stderr, "shim/package suite total")

    def test_runtime_failure_or_skip_does_not_stop_shim_suite(self):
        for probe, outcome, status, not_run in (
            ("test_cuda_weight_metadata.py", "fail", 5, "-DEXECUTORCH_BUILD_TESTS=ON"),
            (
                "ctest --test-dir cmake-out -R test_cuda_mutable_state --output-on-failure -V",
                "fail",
                5,
                "-R test_cuda_weight_cache ",
            ),
            (
                "ctest --test-dir cmake-out -R test_cuda_executor --output-on-failure -V",
                "skip",
                1,
                "-R test_cuda_guard ",
            ),
        ):
            with self.subTest(probe=probe):
                result = _run_cuda_unittest_job(
                    "unittest-cuda-runtime", probe=probe, outcome=outcome
                )
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertIn(
                    "ctest --preset default --no-tests=error -V", result.stdout
                )
                self.assertIn("CUDA runtime suite failed", result.stdout)
                self.assertNotIn(not_run, result.stdout)
                if outcome == "skip":
                    self.assertIn("test_cuda_executor skipped", result.stdout)

    def test_build_matrix_covers_supported_cuda_versions(self):
        job = WORKFLOW["jobs"]["test-cuda-builds"]
        self.assertEqual(
            job["strategy"]["matrix"]["cuda-version"], _supported_cuda_versions()
        )
        self.assertEqual(job["with"]["gpu-arch-version"], "${{ matrix.cuda-version }}")

    def test_every_cuda_job_uses_a_supported_version(self):
        supported = _supported_cuda_versions()
        checked = 0
        for workflow in ("cuda.yml", "cuda-windows.yml"):
            jobs = yaml.safe_load(
                (ROOT / ".github" / "workflows" / workflow).read_text()
            )["jobs"]
            for name, job in jobs.items():
                with_ = job.get("with", {})
                if with_.get("gpu-arch-type") != "cuda":
                    continue
                if "${{" in str(with_["gpu-arch-version"]):
                    versions = _matrix_cuda_versions(job)
                else:
                    versions = [with_["gpu-arch-version"]]
                for version in versions:
                    checked += 1
                    with self.subTest(workflow=workflow, job=name, version=version):
                        self.assertIn(version, supported)
        self.assertGreater(checked, 0)

    def test_windows_jobs_cover_every_supported_train(self):
        jobs = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "cuda-windows.yml").read_text()
        )["jobs"]
        for name in WINDOWS_TRAIN_JOBS:
            with self.subTest(job=name):
                job = jobs[name]
                self.assertEqual(
                    job["with"]["gpu-arch-version"], "${{ matrix.cuda-version }}"
                )
                # GitHub cuts job names at 100 characters, so the train goes first.
                self.assertTrue(
                    job["name"].startswith(f"{name}-${{{{ matrix.cuda-version }}}}"),
                    job["name"],
                )
                # A name that uses a matrix expression stops GitHub appending the matrix
                # values, so the name itself has to tell every row apart, within 100
                # characters.
                if "include" in job["strategy"]["matrix"]:
                    rendered = _rendered_names(job)
                    self.assertEqual(len(set(rendered)), len(rendered), rendered)
                    for check in rendered:
                        self.assertLessEqual(len(check), 100, check)
                self.assertEqual(
                    sorted(set(_matrix_cuda_versions(job))),
                    sorted(_supported_cuda_versions()),
                )
        for name in ("test-model-cuda-windows-e2e", "unittest-cuda-runtime-windows"):
            with self.subTest(job=name):
                script = jobs[name]["with"]["script"]
                self.assertIn("CUDA\\v${{ matrix.cuda-version }}'", script)
                self.assertNotRegex(script, r"CUDA\\v\d")
                # The 13.x Windows toolkits keep their DLLs in bin\x64, so bin\x64 goes
                # ahead of bin on PATH. The toolkit has to lead PATH before setup, since
                # setup.py builds the CUDA extension with the first nvcc on PATH.
                path = script.index(
                    r"PATH = \"\$env:CUDA_HOME\bin\x64;\$env:CUDA_HOME\bin;"
                )
                self.assertLess(path, script.index(".ci/scripts/setup-windows.ps1"))
        export = jobs["export-model-cuda-windows-artifact"]["strategy"]["matrix"]
        e2e = jobs["test-model-cuda-windows-e2e"]["strategy"]["matrix"]
        self.assertEqual(export["include"], e2e["include"])
        # Only the tile-packed quant lowers to _weight_int4pack_mm, so each train needs it.
        for version in _supported_cuda_versions():
            with self.subTest(train=version):
                self.assertTrue(
                    any(
                        row["quant"] == "quantized-int4-tile-packed"
                        and row["cuda-version"] == version
                        for row in export["include"]
                    )
                )

    def test_one_failed_export_row_does_not_skip_the_others(self):
        jobs = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "cuda-windows.yml").read_text()
        )["jobs"]
        gate = jobs["test-model-cuda-windows-e2e"]["if"]
        self.assertNotIn("export-model-cuda-windows-artifact.result == 'success'", gate)
        self.assertIn("!cancelled()", gate)
        self.assertIn("export-model-cuda-windows-artifact.result != 'skipped'", gate)

    def test_windows_export_fetches_toolkits_the_image_lacks(self):
        build = (ROOT / ".ci" / "docker" / "build.sh").read_text()
        match = re.search(
            r"executorch-ubuntu-22\.04-cuda-windows\)(.*?);;", build, re.S
        )
        self.assertIsNotNone(match)
        image_version = re.search(r"CUDA_VERSION=(\S+)", match.group(1)).group(1)
        self.assertIn(image_version, _supported_cuda_versions())
        jobs = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "cuda-windows.yml").read_text()
        )["jobs"]
        export = jobs["export-model-cuda-windows-artifact"]
        rows = export["strategy"]["matrix"]["include"]
        # Every model runs on the image's own train, so only the extra rows download.
        models = {(row["model_repo"], row["model_name"], row["quant"]) for row in rows}
        on_image = {
            (row["model_repo"], row["model_name"], row["quant"])
            for row in rows
            if row["cuda-version"] == image_version
        }
        self.assertEqual(on_image, models)
        script = export["with"]["script"]
        self.assertIn('!= "${{ matrix.cuda-version }}" ]; then', script)
        for platform, destination in (
            ("linux-x86_64", "cuda-${{ matrix.cuda-version }}"),
            ("windows-x86_64", "cuda-windows-${{ matrix.cuda-version }}"),
        ):
            with self.subTest(platform=platform):
                self.assertIn(
                    f'--platform {platform} --dest "${{TOOLKITS}}/{destination}"',
                    script,
                )
        self.assertIn(
            'export WINDOWS_CUDA_HOME="${TOOLKITS}/cuda-windows-${{ matrix.cuda-version }}"',
            script,
        )
        # The fetched nvcc decides the torch train install_executorch picks, and the
        # e2e runs CPU torch on Windows, so only this assert sees which torch exported.
        for line in (
            'export PATH="${CUDA_HOME}/bin:${PATH}"',
            'export CUDACXX="${CUDA_HOME}/bin/nvcc"',
            "assert v == '${{ matrix.cuda-version }}'",
        ):
            with self.subTest(line=line):
                self.assertIn(line, script)

    def test_cuda_builds_take_the_node_driver_on_an_unpinned_v3(self):
        # This job used to pin linux_job_v2 to a test-infra SHA because that was
        # the only ref carrying driver-version / driver-download-url, and it
        # installed R615 for the 13.4 cell. On OSDC the driver belongs to the
        # node and a pod cannot replace it, so the job takes what the node has.
        job = WORKFLOW["jobs"]["test-cuda-builds"]
        self.assertEqual(
            job["uses"], "pytorch/test-infra/.github/workflows/linux_job_v3.yml@main"
        )
        for pin in ("test-infra-ref", "driver-version", "driver-download-url"):
            self.assertNotIn(pin, job["with"])

    def test_cuda_runtime_update_precedes_build_and_propagates_failure(self):
        script = WORKFLOW["jobs"]["test-cuda-builds"]["with"]["script"]
        stubs = """
bash() { printf 'SUBMODULES %s\n' "$*"; }
conda() { printf 'CONDA %s\n' "$*"; return "$CONDA_STATUS"; }
source() { printf 'BUILD %s\n' "$*"; printf 'LIBRARY PATH %s\n' "$LD_LIBRARY_PATH"; }
"""
        for version, conda_status in (
            (version, status)
            for version in _supported_cuda_versions()
            for status in (0, 1)
        ):
            with self.subTest(version=version, conda_status=conda_status):
                result = subprocess.run(
                    [
                        "bash",
                        "-c",
                        stubs + script.replace("${{ matrix.cuda-version }}", version),
                    ],
                    env={
                        **os.environ,
                        "CONDA_STATUS": str(conda_status),
                        "LD_LIBRARY_PATH": "/cuda/lib64",
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, conda_status, result.stderr)
                expected = [
                    "SUBMODULES .ci/scripts/update_submodules.sh",
                    "CONDA install -y -n base -c conda-forge "
                    "libstdcxx-ng=16.2.0 libgcc-ng=16.2.0",
                ]
                if conda_status == 0:
                    expected.extend(
                        (
                            f"BUILD .ci/scripts/test-cuda-build.sh {version}",
                            "LIBRARY PATH /opt/conda/lib:/cuda/lib64",
                        )
                    )
                self.assertEqual(result.stdout.splitlines(), expected)

    def test_cuda_probe_checks_the_result_and_torch_train(self):
        script = (ROOT / ".ci/scripts/test-cuda-build.sh").read_text()
        probes = [block.split('\n"', 1)[0] for block in script.split('python -c "')[1:]]
        probe = next(block for block in probes if "import torch" in block)
        fake_torch = """
import os
import sys
from types import SimpleNamespace
class Tensor:
    device = 'cuda'
    shape = (10, 10)
    def to(self, device):
        return self
    def cpu(self):
        return self
    def __matmul__(self, other):
        return self
def assert_close(actual, expected):
    print('RESULT CHECKED')
    assert os.environ['INVALID_CUDA_RESULT'] == '0', 'CUDA result mismatch'
sys.modules['torch'] = SimpleNamespace(
    __version__='test', version=SimpleNamespace(cuda='13.4'),
    cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
        current_device=lambda: 0, get_device_name=lambda: 'test',
    ),
    device=lambda name: name, randn=lambda *args: Tensor(),
    mm=lambda x, y: Tensor(),
    testing=SimpleNamespace(assert_close=assert_close),
)
"""
        for expected, invalid_result, succeeds in (
            ("13.4", "0", True),
            ("13.2", "0", False),
            ("13.4", "1", False),
        ):
            with self.subTest(expected=expected, invalid_result=invalid_result):
                result = subprocess.run(
                    [sys.executable, "-c", fake_torch + probe],
                    env={
                        **os.environ,
                        "EXPECTED_CUDA_VERSION": expected,
                        "INVALID_CUDA_RESULT": invalid_result,
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode == 0, succeeds, result.stdout)
                if succeeds:
                    self.assertIn("RESULT CHECKED", result.stdout)

    def test_pybind_runs_inline_for_the_expected_matrix_cells(self):
        job = WORKFLOW["jobs"]["test-model-cuda-e2e"]
        matrix = job["strategy"]["matrix"]
        pybind_rows = [row for row in matrix["include"] if "pybind_model" in row]

        actual = {
            (*_model_quant(row), row["pybind_model"], row["pybind_quantized"])
            for row in pybind_rows
        }
        expected = {
            (
                "google",
                "gemma-3-4b-it",
                "quantized-int4-tile-packed",
                "gemma3-4b",
                True,
            ),
            (
                "Qwen",
                "Qwen3-0.6B",
                "non-quantized",
                "qwen3-0.6b",
                False,
            ),
            (
                "Qwen",
                "Qwen3-0.6B",
                "quantized-int4-tile-packed",
                "qwen3-0.6b",
                True,
            ),
        }
        self.assertEqual(expected, actual)

        excluded = {_model_quant(row) for row in matrix["exclude"]}
        active = {
            (model["repo"], model["name"], quant)
            for model in matrix["model"]
            for quant in matrix["quant"]
        } - excluded
        self.assertTrue({_model_quant(row) for row in pybind_rows} <= active)

        script = job["with"]["script"]
        self.assertIn('if [ -n "${{ matrix.pybind_model }}" ]', script)
        self.assertIn("test_huggingface_optimum_model.py", script)
        self.assertIn("--run_only", script)
        self.assertGreaterEqual(script.count('"${MODEL_DIR}"'), 2)

    def test_model_e2e_only_uploads_benchmark_results(self):
        self.assertNotIn("test-cuda-pybind", WORKFLOW["jobs"])
        job = WORKFLOW["jobs"]["test-model-cuda-e2e"]
        self.assertNotIn("download-artifact", set(_all_keys(job)))
        self.assertTrue(job["with"]["upload-artifact"].startswith("cuda-bench-"))
        # Exported .pte/.ptd live outside RUNNER_ARTIFACT_DIR; only the
        # benchmark JSON under bench/ is uploaded.
        script = job["with"]["script"]
        self.assertIn('MODEL_DIR="$(mktemp -d "${RUNNER_TEMP:-/tmp}/', script)
        self.assertEqual(1, script.count("RUNNER_ARTIFACT_DIR"))
        self.assertIn('BENCH_RESULTS_DIR="${RUNNER_ARTIFACT_DIR}/bench"', script)

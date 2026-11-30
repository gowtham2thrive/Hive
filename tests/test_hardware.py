import tempfile
import unittest
from unittest.mock import patch

from backend.benchmark import GPUBenchmarkResult, decide_gpu_allocation
from backend.hardware import GPUDevice, detect_hardware, reconcile_ggml_devices


class TestHardwareReconciliation(unittest.TestCase):
    def test_uma_igpu_filtered_when_discrete_present(self):
        # Simulate Windows WMI returning Arc A530M (4GB) + UHD 770 (1GB),
        # while ggml_vulkan enumerates 0=UHD 770 (dev_type=2), 1=Arc A530M (dev_type=1).
        detected = [
            GPUDevice(index=0, name="Intel(R) Arc(TM) A530M Graphics", vendor="intel", gpu_type="discrete", vram_total_mb=4018, vram_free_mb=4018, backend="vulkan"),
            GPUDevice(index=1, name="Intel(R) UHD Graphics 770", vendor="intel", gpu_type="integrated", vram_total_mb=1024, vram_free_mb=1024, backend="vulkan"),
        ]
        ggml_devs = [
            {"ggml_index": 0, "backend_name": "Vulkan0", "description": "Intel(R) UHD Graphics 770", "dev_type": 2, "free_mb": 11373, "total_mb": 12141},
            {"ggml_index": 1, "backend_name": "Vulkan1", "description": "Intel(R) Arc(TM) A530M Graphics", "dev_type": 1, "free_mb": 3414, "total_mb": 4018},
        ]
        res = reconcile_ggml_devices(detected, ggml_devs)
        arc = next(g for g in res if "Arc" in g.name)
        uhd = next(g for g in res if "UHD" in g.name)

        self.assertEqual(arc.ggml_index, 1)
        self.assertEqual(arc.llama_index, 0)
        self.assertTrue(arc.usable_for_llama)
        self.assertEqual(arc.vram_free_mb, 3414)

        self.assertEqual(uhd.ggml_index, 0)
        self.assertIsNone(uhd.llama_index)
        self.assertFalse(uhd.usable_for_llama)

    def test_igpu_only_system_gets_llama_index_zero(self):
        detected = [
            GPUDevice(index=0, name="Intel(R) Iris(R) Xe Graphics", vendor="intel", gpu_type="integrated", vram_total_mb=2048, vram_free_mb=2048, backend="vulkan"),
        ]
        ggml_devs = [
            {"ggml_index": 0, "backend_name": "Vulkan0", "description": "Intel(R) Iris(R) Xe Graphics", "dev_type": 2, "free_mb": 6000, "total_mb": 8000},
        ]
        res = reconcile_ggml_devices(detected, ggml_devs)
        self.assertTrue(res[0].usable_for_llama)
        self.assertEqual(res[0].llama_index, 0)

    def test_benchmark_allocation_excludes_slow_secondary_gpu(self):
        gpus = [
            GPUDevice(index=0, llama_index=0, name="RTX 4070", gpu_type="discrete", vram_free_mb=10000, backend="cuda", usable_for_llama=True),
            GPUDevice(index=1, llama_index=1, name="Slow GT 1030", gpu_type="discrete", vram_free_mb=2000, backend="cuda", usable_for_llama=True),
        ]
        bench = [
            GPUBenchmarkResult("RTX 4070", 0, "cuda", 200.0, 90.0, 1.0, True),
            GPUBenchmarkResult("Slow GT 1030", 1, "cuda", 15.0, 8.0, 1.5, True),
        ]
        alloc = decide_gpu_allocation(bench, gpus)
        self.assertEqual(alloc["main_gpu"], 0)
        self.assertEqual(len(alloc["usable_gpus"]), 1)
        self.assertEqual(alloc["tensor_split"], [1.0, 0.0])
        self.assertIn("Slow GT 1030", alloc["excluded_gpus"])

    def test_live_hardware_detection(self):
        p = detect_hardware()
        self.assertGreaterEqual(p.cpu_physical_cores, 1)
        self.assertGreaterEqual(p.recommended_threads, 1)
        self.assertGreaterEqual(p.recommended_threads_batch, p.recommended_threads)
        if p.usable_gpus:
            self.assertEqual(p.gpu_index, 0)
            self.assertIn("Arc", p.gpu_name)


if __name__ == "__main__":
    unittest.main()

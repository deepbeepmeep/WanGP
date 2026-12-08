# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unit tests for the pipeline-parallel multi-GPU support (shared/multi_gpu.py).

These tests stay on the CPU: they check the block planner, quantized storage accounting, argument moving, the block-list discovery of
Wan/Kandinsky/LTX-2, the block wrappers, and LoRA adapter application. They are meant to run without a CUDA device:

    python -m unittest discover -s shared/tests -v
"""
from __future__ import annotations

import contextlib
import dataclasses
import types
import unittest
from unittest import mock

try:
    import torch
    from torch import nn
except ImportError:  # a checkout used without the application's environment: every test is skipped, but the module still imports
    torch = None
    nn = types.SimpleNamespace(Module=object)

if torch is not None:
    from shared import multi_gpu as mg
else:
    mg = None

requires_torch = unittest.skipUnless(torch is not None, "PyTorch is required")


@requires_torch
class ConfigureTests(unittest.TestCase):
    def tearDown(self):
        mg.configure(False)

    def _configure(self, count, exclude):
        with mock.patch.object(mg.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(mg.torch.cuda, "device_count", return_value=count):
            return mg.configure(True, exclude=exclude)

    def test_the_deepy_gpu_is_left_out_of_the_media_devices(self):
        devices = self._configure(4, exclude=2)
        self.assertEqual([device.index for device in devices], [0, 1, 3])
        self.assertTrue(mg.enabled())

    def test_cuda_0_stays_the_media_device(self):
        devices = self._configure(4, exclude=0)
        self.assertEqual([device.index for device in devices], [0, 1, 2, 3])
        self.assertTrue(mg.enabled())

    def test_reserving_a_gpu_can_disable_multi_gpu(self):
        devices = self._configure(2, exclude=1)
        self.assertEqual([device.index for device in devices], [0])
        self.assertFalse(mg.enabled())


@requires_torch
class PlanTests(unittest.TestCase):
    def test_equal_cards_are_contiguous_and_balanced(self):
        assignment = mg.plan([10] * 40, [1000, 1000], base_bytes=0)
        self.assertEqual(len(assignment), 40)
        self.assertEqual(assignment, sorted(assignment))
        self.assertEqual(set(assignment), {0, 1})
        self.assertEqual(sum(assignment.count(index) for index in range(2)), 40)
        self.assertEqual(assignment.count(0), 20)
        self.assertEqual(assignment.count(1), 20)

    def test_base_bytes_give_the_first_card_fewer_blocks(self):
        assignment = mg.plan([10] * 40, [1000, 1000], base_bytes=600)
        self.assertLess(assignment.count(0), assignment.count(1))
        self.assertEqual(assignment, sorted(assignment))

    def test_bigger_card_gets_more_blocks(self):
        assignment = mg.plan([10] * 40, [1000, 3000], base_bytes=0)
        self.assertGreater(assignment.count(1), assignment.count(0))
        self.assertEqual(assignment, sorted(assignment))

    def test_every_card_gets_a_block_when_there_are_enough(self):
        assignment = mg.plan([10] * 40, [1000, 1000, 1000], base_bytes=0)
        self.assertEqual(set(assignment), {0, 1, 2})
        self.assertEqual(assignment, sorted(assignment))

    def test_more_cards_than_blocks(self):
        self.assertEqual(mg.plan([10, 10], [100, 100, 100], base_bytes=0), [0, 1])

    def test_a_card_with_no_room_still_gets_one_block(self):
        assignment = mg.plan([10] * 4, [100, 100], base_bytes=1000)
        self.assertEqual(assignment, [0, 1, 1, 1])
        self.assertEqual(assignment, sorted(assignment))


@requires_torch
class TensorBytesTests(unittest.TestCase):
    class _QuantizedWeight:
        def __init__(self):
            self._qtype = object()
            self._data = torch.zeros(8, 8, dtype=torch.int8)
            self._scale = torch.zeros(8, 1, dtype=torch.float32)

    def test_quantized_weight_counts_its_real_storage(self):
        self.assertEqual(mg._tensor_bytes(self._QuantizedWeight()), 8 * 8 + 8 * 4)

    def test_plain_tensor_counts_elements_times_size(self):
        self.assertEqual(mg._tensor_bytes(torch.zeros(4, dtype=torch.float16)), 8)

    def test_parameter_bytes_of_a_linear(self):
        self.assertEqual(mg._parameter_bytes(nn.Linear(4, 2, bias=True)), 4 * 2 * 4 + 2 * 4)


@requires_torch
class MoveTreeTests(unittest.TestCase):
    @dataclasses.dataclass(frozen=True)
    class Payload:
        x: torch.Tensor
        context: torch.Tensor
        label: str = "payload"

    def test_unchanged_subtrees_keep_their_identity(self):
        value = [torch.zeros(2), {"a": (torch.zeros(1), "text")}]
        self.assertIs(mg._move_tree(value, torch.device("cpu")), value)

    def test_nested_tensors_move(self):
        value = {"a": [torch.zeros(2)], "b": (torch.zeros(3),)}
        moved = mg._move_tree(value, torch.device("meta"))
        self.assertEqual(moved["a"][0].device.type, "meta")
        self.assertEqual(moved["b"][0].device.type, "meta")
        self.assertEqual(value["a"][0].device.type, "cpu")

    def test_dataclass_fields_move(self):
        payload = self.Payload(torch.zeros(2), torch.zeros(3))
        moved = mg._move_tree(payload, torch.device("meta"))
        self.assertIsNot(moved, payload)
        self.assertEqual(moved.x.device.type, "meta")
        self.assertEqual(moved.context.device.type, "meta")
        self.assertEqual(moved.label, "payload")

    def test_dataclass_x_is_not_cached_but_context_is(self):
        payload = self.Payload(torch.zeros(2), torch.zeros(3))
        cache = {}
        token = mg._cache_var.set(cache)
        try:
            first = mg._move_tree(payload, torch.device("meta"))
            second = mg._move_tree(payload, torch.device("meta"))
        finally:
            mg._cache_var.reset(token)
        self.assertIsNot(first.x, second.x)  # the hidden state is new at every block
        self.assertIs(first.context, second.context)  # shared arguments are copied once per GPU


@requires_torch
class BlockDiscoveryTests(unittest.TestCase):
    def _linear(self, size=4):
        return nn.Linear(size, size)

    def _model(self, attr, count=4, size=4):
        model = nn.Module()
        setattr(model, attr, nn.ModuleList([self._linear(size) for _ in range(count)]))
        model.head = self._linear(size)
        return model

    def test_wan_blocks(self):
        model = self._model("blocks")
        self.assertTrue(mg.supports(model))
        total, name, blocks, leading, host = mg._main_blocks(model)
        self.assertEqual(name, "blocks")
        self.assertEqual(leading, 1)
        self.assertIs(host, model)
        self.assertEqual(list(blocks), list(model.blocks))

    def test_kandinsky_visual_blocks(self):
        model = self._model("visual_transformer_blocks")
        total, name, blocks, leading, host = mg._main_blocks(model)
        self.assertEqual(name, "visual_transformer_blocks")
        self.assertEqual(leading, 2)

    def test_ltx2_nested_velocity_model(self):
        velocity = nn.Module()
        velocity.transformer_blocks = nn.ModuleList([self._linear() for _ in range(3)])
        model = nn.Module()
        model.velocity_model = velocity
        self.assertTrue(mg.supports(model))
        total, name, blocks, leading, host = mg._main_blocks(model)
        self.assertEqual(name, "transformer_blocks")
        self.assertIs(host, velocity)
        self.assertEqual(list(blocks), list(velocity.transformer_blocks))

    def test_largest_supported_list_wins(self):
        model = nn.Module()
        model.blocks = nn.ModuleList([self._linear(4) for _ in range(2)])
        model.visual_transformer_blocks = nn.ModuleList([self._linear(16) for _ in range(2)])
        total, name, blocks, leading, host = mg._main_blocks(model)
        self.assertEqual(name, "visual_transformer_blocks")

    def test_a_model_without_blocks_is_not_supported(self):
        model = nn.Module()
        model.head = self._linear()
        self.assertFalse(mg.supports(model))
        self.assertIsNone(mg._main_blocks(model)[1])

    def test_quantized_checkpoint_formats(self):
        self.assertTrue(mg.quantized_checkpoint_supported("wan_quanto_mbf16_int8.safetensors"))
        self.assertTrue(mg.quantized_checkpoint_supported("k6_int8_convrot.safetensors", formats=("quanto", "int8_convrot")))
        self.assertFalse(mg.quantized_checkpoint_supported("k6_int8_convrot.safetensors"))
        self.assertFalse(mg.quantized_checkpoint_supported("model_nvfp4.safetensors"))


@requires_torch
class DistributedBlockTests(unittest.TestCase):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])
            self.head = nn.Linear(4, 4)

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    def _distribute_on_cpu(self):
        model = self.Model()
        with mock.patch.object(mg.torch.cuda, "get_device_properties", side_effect=lambda device: types.SimpleNamespace(total_memory=1 << 30)), \
             mock.patch.object(mg.torch.cuda, "device", lambda device: contextlib.nullcontext()):
            self.assertTrue(mg.distribute(model, [torch.device("cpu"), torch.device("cpu")]))
            self.assertTrue(model._wgp_multi_gpu)
            self.assertEqual(len(model._wgp_multi_gpu_devices), 2)
            output = model(torch.randn(2, 4))
        return model, output

    def test_distribution_wraps_blocks_and_keeps_the_model_callable(self):
        model, output = self._distribute_on_cpu()
        self.assertEqual(output.shape, (2, 4))
        self.assertTrue(all(hasattr(block, "_wgp_pipeline_state") for block in model.blocks))
        self.assertTrue(getattr(model, "_wgp_multi_gpu_root", False))


@requires_torch
class LoRATests(unittest.TestCase):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 3, bias=True)

        def forward(self, x):
            return self.linear(x)

    def test_prepare_loras_creates_slots_without_wrapping(self):
        model = self.Model()
        self.assertTrue(mg.prepare_loras(model))
        self.assertFalse(mg.prepare_loras(model))
        self.assertIn(model.linear, model._loras_model_data)
        self.assertEqual(model.linear._mm_lora_data, {})
        self.assertFalse(getattr(model.linear, "_mm_lora_attached", False))

    def test_refresh_loras_moves_adapters_and_applies_them(self):
        model = self.Model()
        mg.prepare_loras(model)
        data = model._loras_model_data[model.linear]
        a = torch.randn(2, 4)
        b = torch.randn(3, 2)
        data["0"] = [a, b, None, None, 1.0, {"type": "lora"}]
        model._loras_adapters = {"0": "adapter.safetensors"}
        model._loras_active_adapters = ["0"]
        model._loras_scaling = {"0": 1.0}
        model._lora_step_no = 0
        mg.refresh_loras(model)
        self.assertIn("0_GPU", data)
        self.assertTrue(model.linear._mm_lora_attached)
        x = torch.randn(2, 4)
        base = torch.nn.functional.linear(x, model.linear.weight, model.linear.bias)
        expected = base + x @ a.T @ b.T
        self.assertTrue(torch.allclose(model.linear(x), expected, atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()

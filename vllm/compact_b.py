"""Job-specific B cache for the dense CUDA pipeline in Pearl commit 11956cb."""

from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class BAnchor:
    ancestor: bytes
    key_b: bytes
    seed_b: bytes
    p_b: bytes
    leaf: int


class CompactLayer:
    """Keep the prepared operands read by mixed_gemm. Rebuild opening planes only on a hit."""

    def __init__(self, name, module, decode, validated_shapes, check_b_rows=None):
        from vllm_miner import state

        self.layer_name = name
        self.layer_id = next(state._NEXT_LAYER_ID)
        self.n, self.k = module.weight.shape
        self.module = module
        self.decode = decode
        self.validated_shapes = validated_shapes
        self.check_b_rows = check_b_rows
        self.anchor = None
        self.ctx = None
        self.bytes_retained = 0

    def _decode_weight(self):
        import torch

        with torch.inference_mode():
            dense = self.decode()
        if (
            dense.dtype != torch.bfloat16
            or dense.device != self.module.weight.device
            or tuple(dense.shape) != (self.n, self.k)
        ):
            raise ValueError("Decoded B must be this projection's full BF16 CUDA weight")
        return dense.contiguous()

    def _build(self, job):
        import torch
        from pearl_gemm import pre_quant, pre_quant_output_shapes
        from vllm_miner import job_prep, state

        dense = self._decode_weight()
        code_shape, scale_shape = pre_quant_output_shapes(self.n, self.k)
        device = dense.device
        codes = torch.empty(code_shape, dtype=torch.int8, device=device)
        scales = torch.empty(scale_shape, dtype=torch.bfloat16, device=device)
        # The official fused kernel encodes the same FP10 planes that its
        # PrequantMatrix reference encodes. Both encode paths are compared
        # independently against the GPU B roots when building a winning proof.
        pre_quant(dense, codes, scales)
        shape = [self.n, self.k]
        if shape not in self.validated_shapes:
            from miner_base.prequant import PrequantMatrix

            ids = [0, self.n // 2, self.n - 1]
            reference = PrequantMatrix.encode(dense[ids].cpu())
            if not torch.equal(codes[ids].cpu(), reference.int_values) or not torch.equal(
                scales[ids].cpu().view(torch.int16), reference.scales.view(torch.int16)
            ):
                raise ArithmeticError("Official CUDA B prequant differs from the CPU reference rows")
            self.validated_shapes.append(shape)
        del dense
        # No CPU helper runs in this dedicated worker. These empty sentinels
        # exist only in the temporary upstream object; it is never used to open B.
        scratch = state.LayerState(
            layer_name=self.layer_name,
            layer_id=self.layer_id,
            weight=codes,
            weight_scale=scales,
            weight_cpu=torch.empty(0, dtype=torch.int8),
            weight_scale_cpu=torch.empty(0, dtype=torch.bfloat16),
            n=self.n,
            k=self.k,
            mineable=True,
            buffers=state._allocate_buffers(self.n, self.k, device),
            w_fp8=None,
            w_fp8_scale=None,
        )
        initial = job_prep.prepare_layer(scratch, job)
        if initial is None or initial.job != job:
            raise RuntimeError("Official B preparation did not publish the requested job")
        bp = initial.b_proof
        anchor = BAnchor(
            bytes(bp.ancestor_header), bytes(bp.key_b), bytes(bp.seed_b), bytes(bp.p_b), int(bp.commit_leaf)
        )
        # The four-stage dense launch below reads exactly these B operands.
        # Their upstream allocations are independent; do not retain scratch,
        # initial.b_proof, the FP10 planes or the dense fallback weight buffers.
        ctx = SimpleNamespace(
            job=job,
            config=initial.config,
            key_a=bytes(initial.key_a),
            seed_b=anchor.seed_b,
            anchor=anchor,
            b_prime=initial.b_prime,
            b_peel=initial.b_peel,
            inv_alpha_b=initial.inv_alpha_b,
            f1_hl=initial.f1_hl,
            f2=initial.f2,
            key_a_dev=initial.key_a_dev,
            seed_b_dev=initial.seed_b_dev,
            threshold_dev=initial.threshold_dev,
        )
        if self.check_b_rows is not None:
            ctx.row_guard_b = self.check_b_rows(initial, scratch)
        self.bytes_retained = sum(
            x.untyped_storage().nbytes() for x in vars(ctx).values() if isinstance(x, torch.Tensor)
        )
        self.anchor, self.ctx = anchor, ctx
        return ctx

    def context(self, job, drain, reserve_headroom, stats):
        import torch
        from vllm_miner.mining_config import commitment_keys_for, threshold_bytes_for

        if self.ctx is not None and self.ctx.job == job:
            return self.ctx
        if self.anchor is None or not job.keeps_ancestor(self.anchor.ancestor):
            if self.ctx is not None:
                # The old model forward and its proof reader are finished
                # before reclaiming large immutable buffers for this projection.
                drain(True)
                self.ctx = self.anchor = None
                self.bytes_retained = 0
            reserve_headroom()
            result = self._build(job)
            stats.compact_b_preparations += 1
            return result
        key_a, key_b = commitment_keys_for(job, self.anchor.ancestor)
        if key_b != self.anchor.key_b:
            raise ValueError("The reusable B ancestor disagrees with its original key")
        previous = self.ctx
        device = self.module.weight.device
        target = threshold_bytes_for(job, self.k, self.n, device=previous.config.device)
        # New per-header tensors; pending launches may still own the previous
        # activation key or target. The heavy immutable B operands are shared.
        self.ctx = SimpleNamespace(
            **(
                vars(previous)
                | {
                    "job": job,
                    "key_a": bytes(key_a),
                    "key_a_dev": torch.tensor(list(key_a), dtype=torch.uint8, device=device),
                    "threshold_dev": torch.tensor(list(target), dtype=torch.uint8, device=device),
                }
            )
        )
        stats.compact_b_ancestor_reuses += 1
        return self.ctx

    def proof_planes(self, ctx):
        import torch
        from miner_base.prequant import PrequantMatrix
        from vllm_miner.state import BProofContext

        anchor = ctx.anchor
        dense = self._decode_weight()
        codes = torch.empty((self.n, self.k), dtype=torch.int8, device="cpu")
        scales = torch.empty((self.n, self.k // 8), dtype=torch.bfloat16, device="cpu")
        # Keep the independent CPU proof encoder's FP32 temporaries bounded.
        # Only the two final host planes must survive until the opening finishes.
        for start in range(0, self.n, 256):
            end = min(start + 256, self.n)
            encoded = PrequantMatrix.encode(dense[start:end].cpu())
            codes[start:end].copy_(encoded.int_values)
            scales[start:end].copy_(encoded.scales)
        del dense
        proof = BProofContext(
            key_b=anchor.key_b,
            ancestor_header=anchor.ancestor,
            seed_b=anchor.seed_b,
            p_b=anchor.p_b,
            codes=codes,
            scales=scales,
            commit_leaf=anchor.leaf,
        )
        # Builds both keyed plane trees on the host, then independently derives
        # seedB from them and refuses the opening if it differs from the GPU.
        return codes, scales, proof.prebuilt_commitment()

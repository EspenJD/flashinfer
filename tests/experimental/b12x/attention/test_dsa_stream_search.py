"""The streaming index search against the staged route: same scores, same positions, in a smaller scratch buffer."""

import pytest
import torch

from b12x.attention import dsa_indexer as dsa
from b12x.attention.dsa_indexer import stream_select
from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference
from b12x.preparation import PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x

PAGES, HEADS, TOPK = 1024, 8, stream_select.TOPK
KEYS = PAGES * 64


@torch.inference_mode()
def _search(route, cache_dir, device, tensors, cases):
    q, weights, cache, pages = tensors
    rows = int(q.shape[0])
    lengths = torch.full((rows,), KEYS, dtype=torch.int32, device=device)
    positions = torch.empty(rows, TOPK, dtype=torch.int32, device=device)
    scores = torch.empty(rows, TOPK, dtype=torch.float32, device=device)
    caps = dsa.Caps(
        device=device, num_q_heads=HEADS, max_q_rows=rows, max_page_table_width=PAGES, topk=TOPK, mode="prefill",
        page_size=64, cache_format="fp8", route=route,
    )
    operands = dict(
        q_fp8=q, query_weights=weights, index_k_cache=cache, page_table=pages, cache_lengths=lengths, active_width=None,
        output_indices=positions, output_scores=scores,
    )
    plan = dsa.plan(caps, invocation=dsa.invocation_from_tensors(caps, **operands))
    (spec,) = plan.scratch_specs()

    def prepare(state):
        scratch = torch.full(spec.shape, 0x7F, dtype=spec.dtype, device=device)
        binding = state.bind(
            scratch=scratch, real_page_table=pages, cache_seqlens_int32=lengths, active_width=None,
            expected_num_q_heads=HEADS, shared_page_table=True, output_physical_slots=False,
        )
        return PreparedCall(
            run=lambda: state.run(
                binding, q_fp8=q, query_weights=weights, index_k_cache=cache, output_indices=positions,
                output_scores=scores,
            )
        )

    results = []
    with PreparationSession(device=device, autotune=False, cache_dir=cache_dir) as session:
        session.prepare([plan.request(name="dsa-stream", prepare_call=prepare, benchmark_call=prepare)])
        scratch = torch.full(spec.shape, 0x7F, dtype=spec.dtype, device=device)
        session.freeze()
        binding = dsa.bind(plan, scratch=scratch, **operands)
        dsa.run(binding)
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph):
                dsa.run(binding)
            for ends in cases:
                lengths.copy_(ends)
                positions.fill_(-7)
                graph.replay()
                order = positions.sort(dim=1)
                results.append((order.values.clone(), scores.gather(1, order.indices).clone()))
        finally:
            graph.reset()
    return int(spec.shape[0]), results


@pytest.mark.parametrize("rows", [33, 256, 641])
@pytest.mark.parametrize("period", [0, 64], ids=["random", "repeating"])
def test_stream_search_matches_staged_route(rows, period, tmp_path):
    device = require_b12x()
    generator = torch.Generator(device).manual_seed(161)
    keys = torch.randn(KEYS, 128, generator=generator, device=device)
    if period:
        # Text that repeats: a sample at a fixed place in each group would see one phase only.
        keys = 0.05 * keys + keys[:period].repeat(KEYS // period, 1)
    packed = pack_index_k_cache_reference(keys)
    stride = 2 * 8192  # the route needs pages a multiple of 8,192 bytes apart; a serving pool keeps other data between them
    first_page = 2**31 // stride + 1  # addresses above 32 bits
    pool = torch.empty((first_page + PAGES) * stride, dtype=torch.uint8, device=device)
    cache = pool.as_strided((first_page + PAGES, packed.shape[1]), (stride, 1))
    order = torch.randperm(PAGES, generator=generator, device=device)
    cache[first_page + order] = packed
    pages = (first_page + order).to(torch.int32)[None].expand(rows, PAGES)
    q = torch.randn(rows, HEADS, 128, generator=generator, device=device).to(torch.float8_e4m3fn)
    weights = torch.rand(rows, HEADS, generator=generator, device=device)
    offsets = torch.arange(rows, device=device)
    cases = [(first + offsets).clamp(0, KEYS).to(torch.int32) for first in (1, 1900, 5000, 20000, KEYS)]
    cases.append(torch.where(offsets < 5, 6000, 0).to(torch.int32))

    tensors = (q, weights, cache, pages)
    staged_bytes, staged = _search("packed_contiguous", tmp_path, device, tensors, cases)
    stream_bytes, stream = _search("packed_stream", tmp_path, device, tensors, cases)
    assert stream_bytes < staged_bytes
    for (want_at, want), (got_at, got) in zip(staged, stream, strict=True):
        ranked = want.sort(dim=1, descending=True).values
        assert torch.equal(got.sort(dim=1, descending=True).values, ranked)
        # Rows may differ only in which of several equal scores at the end of the list they keep.
        differ = (want_at != got_at).any(dim=1)
        for row in differ.nonzero().flatten().tolist():
            extra = ~torch.isin(got_at[row], want_at[row])
            assert (got[row][extra] == ranked[row, -1]).all()

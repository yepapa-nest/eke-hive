#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Qwen3.8-Flash-Next engine — text contracts of host-side rules the GPU sources must keep (CPU, no build: the engine needs CUDA).

Each contract is a defect found 2026-11-11 by reading the code; the numerical checks run on the GPU (engine/tests/test_qwen_qsa.cu,
qwen_check, tools/validate_gpu.sh).

* Layer yield: every member forward() decides per forward (assigned before its layer loop) is saved by yield_enter and restored by
  yield_exit, and forward() re-checks the grouped-prefill route against the expert cache after a boundary that yielded. (A decode
  run inside the yield left pf_dev_ = false for the parked prefill.)
* qsa_select launches the scoring whenever it runs under a context cap (CUDA graph capture). (An MTP draft chain captured across the
  2,048-token boundary held steps without scoring launches.)
* The single-sequence MTP draft graph is not keyed by a sequence pointer and its chain reads no sequence buffer directly.
* The layer-major prefill synchronizes the stream after each block of the PLE layer (the n-gram rows live in one pinned buffer).
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
ENG = (ROOT / 'engine/src/qwen/qwen_engine.cpp').read_text()
HDR = (ROOT / 'engine/include/hive/qwen/qwen_engine.h').read_text()
MTP = (ROOT / 'engine/src/qwen/qwen_mtp.cpp').read_text()
PRE = (ROOT / 'engine/src/qwen/qwen_prefill.cpp').read_text()
QSA = (ROOT / 'engine/src/qwen/qsa.cu').read_text()


def fn(text, start):
    i = text.index(start)
    return text[i:text.index('\n}\n', i) + 3]


def yield_state():
    fwd = fn(ENG, 'void QwenEngine::forward(')
    prologue = fwd[:fwd.index('if (!prefill && graph_forward(')]
    # members assigned at statement level before the layer loop (chained assignments included): the per-forward decisions
    decided = set()
    for stmt in re.split(r'[;{}]', prologue):
        for m in re.finditer(r'(?<![\w.>\[])([a-z][a-z0-9_]*_)\s*=(?!=)', stmt):
            decided.add(m.group(1))
    decided -= {'gdn_ptr_pin_'}   # (element writes of the pinned pointer table — not matched, listed for clarity)
    assert {'dr_now_', 'hyb_now_', 'map_now_', 'pf_dev_', 'hyb_rows_'} <= decided, 'forward() prologue changed: %s' % sorted(decided)
    # + what the forwards run inside a yield set elsewhere: refresh_rec_table, combine_mlp, verify_batch, arm_mask, the graph phases, the MTP steps
    must = decided | {'nonres_now_', 'pre_normed_', 'verify_', 'vdyn_', 'mask_armed_', 'gphase_', 'graph_ctx_', 'mtp_slot_', 'route_rows_'}
    enter, leave = fn(ENG, 'bool QwenEngine::yield_enter('), fn(ENG, 'void QwenEngine::yield_exit(')
    i = HDR.index('  struct YieldSave {')
    save = HDR[i:HDR.index('\n  };\n', i)]
    for m in sorted(must):
        f = m.rstrip('_')
        assert re.search(r'sv\.%s = %s;' % (f, m), enter), 'yield_enter does not save %s' % m
        assert re.search(r'%s = sv\.%s;' % (m, f), leave), 'yield_exit does not restore %s' % m
        assert re.search(r'\b%s\b' % f, save), 'YieldSave has no field for %s' % m
    assert '++yields_;' in leave and 'CUDA_CHECK' not in leave and 'HIVE_CHECK' not in leave, 'yield_exit must count the yield and must not throw'
    assert ('      const uint64_t y0 = yields_;\n      layer_boundary(l);\n' in fwd and
            'if (yields_ != y0 && pf_dev_) pf_dev_ = device_route_ready() && refresh_rec_table();' in fwd), \
        'forward() must re-check pf_dev_ against the expert cache after a layer boundary that yielded'
    return len(must)


def qsa_cap():
    sel = fn(QSA, 'void qsa_select(')
    assert 'const bool scoring = ctx_cap > 0 || (max_pos + 1) / kQsaRatio > kQsaTopBlocks;' in sel, \
        'qsa_select: under a context cap (graph capture) the scoring launches must not depend on max_pos'
    # the dense rows of such a call stay dense: the kernels decide per row
    exp = fn(QSA, '__global__ void qsa_expand_kernel(')
    assert exp.index('if (V <= kQsaTopBlocks) {') < exp.index('const int32_t* tp = top'), 'qsa_expand_kernel: dense rows must not read top'
    assert 'T_rows[i] = V > kQsaTopBlocks ? V : 0;' in fn(QSA, '__global__ void qsa_visible_kernel('), 'qsa_visible_kernel: dense rows take T = 0'
    # the only caller that passes a cap does so in graph phases only
    assert ENG.count('qsa_select(') == 1 and 'stream_, gphase_ ? graph_ctx_ : 0, one_seq);' in ENG, 'attn_layer: the context cap belongs to the graph phases'


def mtp_key():
    d = fn(MTP, 'int QwenEngine::mtp_draft(')
    key = d[d.index('const std::string key ='):]
    key = key[:key.index(';')]
    assert 'h_last' not in key and 'uintptr_t' not in key, 'mtp_draft: the graph key must not hold a sequence pointer'
    chain = d[d.index('auto chain = [&] {'):d.index('// CUDA graph of the draft chain')]
    # (a continued chain, k0 > 0, starts from the ping-pong row the previous stage's last step wrote — an engine buffer as well)
    assert 'const bf16* hin = k0 == 0 ? hin0 : mtp_hout_.as<bf16>() + (size_t)((k0 - 1) & 1) * HC;' in chain and 's.h_last' not in chain, \
        'mtp_draft: the chain must read the hidden state from the engine buffer'
    assert 'if (k0 == 0) CUDA_CHECK(cudaMemcpyAsync(hin0, s.h_last.p, (size_t)HC * 2, cudaMemcpyDeviceToDevice, stream_));' in d[:d.index('auto chain = [&] {')]
    # a continuation is its own graph (steps k0 .. k − 1), and only the chain it continues may be continued
    assert '"mtp" + std::to_string(k0) + "-"' in key, 'mtp_draft: a continued chain must not share the graph key of a whole chain'
    assert 'if (k0 > 0 && (chain_seq_ != &s || chain_pos_ != p || chain_n_ != k0 || chain_sd_ || k0 >= k)) return k0;' in d, \
        'mtp_draft: a stale or sampled chain must not be continued'
    assert 'al(mtp_hout_, 3 * HC * 2);' in ENG, 'mtp_hout_ must hold the chain input row besides the two step outputs'
    # sampled native MTP shares the same engine-buffer / continuation invariants and must not continue a greedy chain
    ds = fn(MTP, 'int QwenEngine::mtp_draft_sampled(')
    skey = ds[ds.index('const std::string key ='):]
    skey = skey[:skey.index(';')]
    assert 'h_last' not in skey and 'uintptr_t' not in skey, 'mtp_draft_sampled: the graph key must not hold a sequence pointer'
    schain = ds[ds.index('auto chain = [&] {'):ds.index('static const bool graphs')]
    assert 'const bf16* hin = k0 == 0 ? hin0 : mtp_hout_.as<bf16>() + (size_t)((k0 - 1) & 1) * HC;' in schain and 's.h_last' not in schain, \
        'mtp_draft_sampled: the chain must read the hidden state from the engine buffer'
    assert 'CUDA_CHECK(cudaMemcpyAsync(hin0, s.h_last.p, (size_t)HC * 2, cudaMemcpyDeviceToDevice, stream_));' in ds[:ds.index('auto chain = [&] {')]
    assert '"mtps" + std::to_string(k0) + "-"' in skey, 'mtp_draft_sampled: a continued chain must not share the graph key of a whole chain'
    assert 'if (k0 > 0 && (chain_seq_ != &s || chain_pos_ != p || chain_n_ != k0 || !chain_sd_ || k0 >= k)) return k0;' in ds, \
        'mtp_draft_sampled: a stale or greedy chain must not be continued'


def ple_sync():
    lm = fn(PRE, 'void QwenEngine::prefill_layer_major(')
    loop = lm[lm.index('layer_front(l, brows[b], ids + r0, true, hcur_);'):lm.index('// MoE over all T rows')]
    assert 'if (L.ple) CUDA_CHECK(cudaStreamSynchronize(stream_));' in loop, 'layer-major prefill: sync after each block of the PLE layer'


def kv_reserve_retry():
    kr = fn(ENG, 'void QwenEngine::kv_reserve(')
    assert 'while (!ok) {' in kr and 'ex_->shrink_cache(rem)' in kr and 'fp8_->shrink_cache(rem, stream_)' in kr, \
        'kv_reserve: failed GrowBuf::ensure must retry after reclaiming idle sessions or shrinking expert cache'
    assert kr.index('freed = kv_reclaim_()') < kr.index('ex_->shrink_cache(rem)'), \
        'kv_reserve: idle sessions must be reclaimed before lending expert cache slots'


def scratch_vmm_and_batch_sd():
    # HIVE_QWEN_SCRATCH_VMM: scratch_trim synchronizes stream before trimming; own_vram_bytes includes extra scratch
    tr = fn(ENG, 'void QwenEngine::scratch_trim(')
    assert 'CUDA_CHECK(cudaStreamSynchronize(stream_));' in tr, 'scratch_trim must sync stream before unmapping'
    assert tr.index('cudaStreamSynchronize') < tr.index('.trim('), 'scratch_trim must sync before first trim()'
    ov = fn(ENG, 'size_t QwenEngine::own_vram_bytes(')
    assert 'scratch_mapped_bytes()' in ov, 'own_vram_bytes must account for dynamic scratch VMM growth'
    # forward() must grow prefill scratch before computing pf_dev_ / uploading rec_tab_ (make_room can unmap expert slots),
    # and must re-validate pf_dev_ after dflash2_->capture() which also calls make_room().
    fwd = fn(ENG, 'void QwenEngine::forward(')
    assert fwd.index('scratch_ensure(') < fwd.index('pf_dev_ ='), \
        'forward: scratch_ensure must run before pf_dev_ / refresh_rec_table (make_room can shrink expert cache)'
    assert 'pf_ws_.mapped >= pf_ws_bytes_' in fwd, \
        'forward: pf_dev_ must require pf_ws_ to be mapped under HIVE_QWEN_SCRATCH_VMM'
    cap_i = fwd.index('dflash2_->capture(')
    assert 'if (pf_dev_) pf_dev_ = device_route_ready() && refresh_rec_table();' in fwd[cap_i:cap_i + 400], \
        'forward: must re-validate pf_dev_ and rec_tab_ after dflash2_->capture() make_room()'
    se = fn(ENG, 'void QwenEngine::scratch_ensure(')
    assert 'vram_avail() >= pf_cost + kv_headroom_' in se, \
        'scratch_ensure: optional ex_ pf_ws_ must not shrink the expert cache'
    # DFlash2 without HIVE_QWEN_DFLASH2_DRAFT_VOCAB=1 must not allocate unused draft_q_ or log misleading reduced vocab
    ctor = fn(ENG, 'QwenEngine::QwenEngine(')
    assert 'const bool need_draft_head = m_.mtp() || (dflash2_ && (dflash2_->is_dmtp() || df2_use_dv));' in ctor, \
        'QwenEngine ctor: must guard draft_q_ allocation for DFlash2 unless DMTP or HIVE_QWEN_DFLASH2_DRAFT_VOCAB=1'
    # mtp_draft_batch_sampled: graph key must not embed a sequence pointer
    bs = fn(MTP, 'void QwenEngine::mtp_draft_batch_sampled(')
    bkey = bs[bs.index('const std::string key ='):]
    bkey = bkey[:bkey.index(';')]
    assert '"mtpbs"' in bkey and 'uintptr_t' not in bkey and 'h_last' not in bkey, \
        'mtp_draft_batch_sampled: graph key must not hold a sequence pointer'


def qwen_ckpt_inplace_and_chain():
    rt_src = (ROOT / 'engine/src/qwen/qwen_runtime.cpp').read_text()
    hv_src = (ROOT / 'engine/src/hived.cpp').read_text()
    # HIVE_QWEN_LOAD_INPLACE: load_image must require same generation, !broken, matching prefix, and mapped_ok before skipping KV H2D
    ld = fn(rt_src, 'void Runtime::load_image(')
    assert 'HIVE_QWEN_LOAD_INPLACE' in ld and '!s.broken && s.generation != 0 && s.generation == img.generation' in ld, \
        'load_image: in-place KV reuse must guard on !broken and exact generation match'
    assert 'keep_mtp = (size_t)std::min<int64_t>({(int64_t)keep_pos, s.mtp_written, img.mtp_written})' in ld, \
        'load_image: MTP KV reuse must be bounded by min(keep_pos, s.mtp_written, img.mtp_written)'
    assert 's.ckpt_fence->wait();' in ld and ld.index('s.ckpt_fence->wait();') < ld.index('stage_h2d_begin();'), \
        'load_image: must wait on s.ckpt_fence before overwriting mutable states or suffix rows'
    # HIVE_QWEN_CKPT_CHAIN: save_image chains base->fence onto worker dep_fence and orders per-step slot parts first
    sv = fn(rt_src, 'void Runtime::save_image(')
    wk = fn(rt_src, 'void Runtime::ckpt_worker(')
    assert 'HIVE_QWEN_CKPT_CHAIN' in sv and 'job->dep_fence = base ? base->fence : nullptr;' in sv, \
        'save_image: must chain base->fence onto worker dep_fence when HIVE_QWEN_CKPT_CHAIN is on'
    assert 'if (job->dep_fence) job->dep_fence->wait();' in wk and wk.index('job->dep_fence->wait()') < wk.index('job->img_fence->done()'), \
        'ckpt_worker: must wait dep_fence before signaling img_fence'
    assert 'if (n_slot > 0 && n_slot < job->parts.size())' in wk and wk.index('drain(0); drain(1);') < wk.index('slot_released = true;'), \
        'ckpt_worker: must drain staging before early-releasing ckpt_busy_[slot]'
    # hived.cpp DeferredLoad must defer reset_seq on pick == 0 until after shared_snaps lookup
    assert 'if (pick == 0) { deferred.reset = true; S->img_sig.clear(); }' in hv_src, \
        'hived.cpp: pick == 0 must defer reset_seq until after shared_snaps lookup'
    assert 'deferred.reset = false;' in hv_src, \
        'hived.cpp: taking a shared-prefix snapshot must clear deferred.reset before load_image'


def main():
    n = yield_state()
    qsa_cap()
    mtp_key()
    ple_sync()
    kv_reserve_retry()
    scratch_vmm_and_batch_sd()
    qwen_ckpt_inplace_and_chain()
    print('Qwen engine text contracts passed (%d per-forward members saved across a layer yield)' % n)


if __name__ == '__main__':
    sys.exit(main())

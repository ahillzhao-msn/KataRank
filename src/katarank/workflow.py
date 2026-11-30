"""
KataRank — Workflows

Two high-level patterns:

TrainingWorkflow   — online training from any stream of (moves_b, moves_w, info_b, info_w)
InferenceWorkflow  — rank inference for a batch of SGF files or strings

Usage::

    # Online training from a live stream
    engine = KataGoEngine(model='kata1-b18c384nbt.bin.gz')
    stream = engine.stream_to_tensors(sgfs, mode='full')
    wf = TrainingWorkflow(model, loss_fn, optimizer)
    wf.run_stream(stream, batch_size=16, max_steps=1000)

    # Batch inference
    inf = InferenceWorkflow(model, engine)
    results = inf.rank_files(['game1.sgf', 'game2.sgf'])
"""

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Iterable, Iterator, List, Optional, TypedDict, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from katarank.data.anchor_calibration import load_default_calibration
from katarank.schema import (
    KAB2Output, MoveRecord, ReviewOutput,
    kab2_make_sample, kab2_collate,
)

if TYPE_CHECKING:
    from katarank.engine import KataGoEngine

_log = logging.getLogger(__name__)

# ─── Opportunistic KAB2 caching ─────────────────────────────────────────────
# Cache logic lives in GOPredict's DAL (GameAnalysisDAL.cache_kab2).
# KataRank workflow accepts an injectable callable for zero coupling.

_kab2_cache_fn: Optional[Callable] = None


def set_kab2_cache_fn(fn: Optional[Callable]):
    """Inject a cache function: fn(game_id, moves_b, moves_w, info_b, info_w).

    Called by KataRank server startup to wire in the DAL's cache_kab2.
    Pass None to disable caching (pure streaming).
    """
    global _kab2_cache_fn
    _kab2_cache_fn = fn


def _cache_kab2_frames(game_id: str, moves_b: np.ndarray, moves_w: np.ndarray,
                       info_b: dict, info_w: dict):
    """Delegate to injected cache function if available."""
    if _kab2_cache_fn and game_id:
        try:
            _kab2_cache_fn(game_id, moves_b, moves_w, info_b, info_w)
        except Exception as e:
            _log.debug("KAB2 cache failed for %s: %s", game_id, e)


def _inject_sgf_ids(stream, strings: List[str],
                     game_ids: Optional[List[str]] = None):
    """Replace _string_NNN game_ids with explicit IDs or stable SGF hashes."""
    import hashlib
    id_map = {}
    for i, s in enumerate(strings):
        auto_id = f'_string_{i:06d}'
        if game_ids and i < len(game_ids) and game_ids[i]:
            id_map[auto_id] = game_ids[i]
        else:
            h = hashlib.md5(s.encode('utf-8', errors='replace')).hexdigest()[:16]
            id_map[auto_id] = f's_{h}'
    for side, moves, info in stream:
        gid = info.get('game_id', '')
        if gid in id_map:
            info['game_id'] = id_map[gid]
        yield side, moves, info


# ─── Inference result type ────────────────────────────────────────────────────

class RankResult(TypedDict):
    """Per-game inference output from InferenceWorkflow."""
    game_id:      str
    b_rating:     float            # continuous strength signal for Black
    w_rating:     float            # continuous strength signal for White
    b_rank_probs: Optional[torch.Tensor]  # (29,) probabilities over rank classes
    w_rank_probs: Optional[torch.Tensor]
    b_rank_top:   int              # argmax rank index (0=20k … 28=9d), -1 if unavailable
    w_rank_top:   int
    b_rank:       int              # calibrated posterior mean, rounded; -1 if unavailable
    w_rank:       int
    b_rank_exp:   Optional[float]  # calibrated posterior mean on the v3 anchor scale
    w_rank_exp:   Optional[float]


def output_calibration(model, calibration):
    """The calibration to apply to ``model``'s rank output: None when the model's
    training labels are already on the calibration's target scale."""
    if calibration is None:
        return None
    if getattr(model, 'rank_label_anchor', None) == calibration.target_anchor:
        return None
    return calibration


def rank_readout(probs, calibration=None):
    """(expected rank, rounded index, argmax index) from a 29-class posterior.

    The rank head is ordinal: its argmax is the peak of a scalar threshold
    model, not an estimate — the peak histogram has holes between adjacent
    classes even though the labels are dense. The posterior mean is continuous
    and is the squared-error-optimal point estimate. `calibration` maps it
    from the v2 anchor scale onto v3; output_calibration() passes None for a
    model whose labels were already on the v3 scale (rank_label_anchor == 3).
    """
    if probs is None:
        return None, -1, -1
    p = probs.detach().cpu().numpy() if hasattr(probs, 'detach') else np.asarray(probs, dtype=float)
    p = p.reshape(-1)
    top = int(np.argmax(p))
    total = float(p.sum())
    if total <= 0:
        return None, top, top
    exp_rank = float((p * np.arange(p.size)).sum() / total)
    if calibration is not None:
        exp_rank = float(calibration.apply(exp_rank)[0])
    idx = int(min(p.size - 1, max(0, np.floor(exp_rank + 0.5))))
    return exp_rank, idx, top



# ─── Training Workflow ────────────────────────────────────────────────────────

class TrainingWorkflow:
    """
    Trains a KataRankModel from any iterator of (moves_b, moves_w, info_b, info_w).

    The workflow owns the training loop; callers supply model, loss, optimizer,
    and an iterator (e.g. from KataGoEngine.stream_to_tensors() or a DataLoader).
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable,
        optimizer: optim.Optimizer,
        device: Optional[str] = None,
        gradient_clip: float = 1.0,
        log_every: int = 50,
    ):
        self.model         = model
        self.loss_fn       = loss_fn
        self.optimizer     = optimizer
        self.gradient_clip = gradient_clip
        self.log_every     = log_every

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.model.to(self.device)

        self._step     = 0
        self._total_loss = 0.0

    def run_stream(
        self,
        stream: Iterator,
        batch_size: int = 16,
        max_steps: int = 0,
    ) -> Dict:
        """
        Train from any iterator yielding (moves_b, moves_w, info_b, info_w).

        Accumulates samples into micro-batches of `batch_size` before
        each gradient step.

        Args:
            stream:    Iterator over (moves_b, moves_w, info_b, info_w) tuples.
                       Can be:
                         - KataGoEngine.stream_to_tensors()  (torch tensors)
                         - KAB2StreamDataset                  (KAB2Sample)
                         - Any custom iterable with the same tuple shape
            batch_size: Number of games per gradient step
            max_steps:  Max gradient steps (0 = unlimited)
        """
        buffer = []
        t0     = time.time()

        for item in stream:
            buffer.append(item)
            if len(buffer) < batch_size:
                continue

            batch = self._collate_raw(buffer)
            buffer.clear()
            if not batch['xlens']:
                continue

            loss = self._step_batch(batch)
            self._step += 1

            if self.log_every and self._step % self.log_every == 0:
                elapsed = time.time() - t0
                print(
                    f"  step={self._step:6d}  "
                    f"loss={loss:.4f}  "
                    f"games/s={self._step * batch_size / elapsed:.1f}"
                )

            if max_steps and self._step >= max_steps:
                break

        # Flush remaining buffer
        if buffer:
            batch = self._collate_raw(buffer)
            if batch['xlens']:
                self._step_batch(batch)

        return {'steps': self._step, 'elapsed': time.time() - t0}

    def run_loader(
        self,
        loader,
        epochs: int = 1,
    ) -> Dict:
        """Train from a DataLoader (KAB2Dataset or any map-style dataset)."""
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            for batch in loader:
                if not batch['xlens']:
                    continue
                loss = self._step_batch(batch)
                self._step += 1
                if self.log_every and self._step % self.log_every == 0:
                    print(f"  epoch={epoch} step={self._step}  loss={loss:.4f}")
        return {'steps': self._step, 'elapsed': time.time() - t0}

    # ── Internal ──────────────────────────────────────────────────────────────

    def _step_batch(self, batch: Dict) -> float:
        x     = batch['x'].to(self.device)
        xlens = batch['xlens']
        out   = self.model(x, xlens)

        # KataRankLoss convention: loss_fn(predictions, targets) -> dict with 'total'
        targets = {
            k: batch[k].to(self.device)
            for k in ('target_b', 'target_w', 'rank_b', 'rank_w',
                      'human_lp_b', 'human_lp_w')
        }
        losses = self.loss_fn(out, targets)
        loss = losses['total'] if isinstance(losses, dict) else losses

        self.optimizer.zero_grad()
        loss.backward()
        if self.gradient_clip > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
        self.optimizer.step()
        return loss.item()

    @staticmethod
    def _collate_raw(items) -> Dict:
        """
        Collate items into a batch dict.

        Items can be:
          - (moves_b, moves_w, info_b, info_w) tuples (from stream_to_tensors)
          - KAB2Sample dicts (from KAB2StreamDataset)
        """
        # Detect by shape: if first element is a dict, treat as KAB2Sample
        if items and isinstance(items[0], dict) and 'game_id' in items[0]:
            return kab2_collate(items)

        # Otherwise treat as stream_to_tensors output (torch tensors)
        samples = []
        for moves_b, moves_w, info_b, info_w in items:
            if isinstance(moves_b, torch.Tensor):
                moves_b = moves_b.cpu().numpy()
            if isinstance(moves_w, torch.Tensor):
                moves_w = moves_w.cpu().numpy()
            samples.append(kab2_make_sample(
                moves_b    = moves_b,
                moves_w    = moves_w,
                game_id    = info_b.get('game_id', ''),
                target_b   = info_b.get('mean_log_prior', 0.0),
                target_w   = info_w.get('mean_log_prior', 0.0),
                rank_b     = info_b.get('human_rank_idx', -1),
                rank_w     = info_w.get('human_rank_idx', -1),
                human_lp_b = info_b.get('human_log_prior', 0.0),
                human_lp_w = info_w.get('human_log_prior', 0.0),
            ))
        return kab2_collate(samples)


# ─── Inference Workflow ───────────────────────────────────────────────────────

class InferenceWorkflow:
    """
    Batch rank inference for SGF files or raw SGF strings.

    Returns per-game rank distributions without training.
    """

    def __init__(
        self,
        model: nn.Module,
        engine: 'KataGoEngine',
        device: Optional[str] = None,
    ):
        self.model  = model
        self.engine = engine
        self.device = torch.device(
            device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.model.to(self.device)
        self.model.eval()
        # The artifact maps the source anchor's scale onto the target's. A model trained
        # on labels already on the target scale (rank_label_anchor) needs no mapping;
        # applying it again would shift the output twice. Checkpoints that predate the
        # field were trained on v2 labels. Absent artifact -> raw posterior mean.
        self.calibration = output_calibration(model, load_default_calibration())

    def rank_files(
        self,
        sgfs: Union[List[str], str],
        mode: str = 'lite',
        min_moves: int = 10,
    ) -> List[RankResult]:
        """Rank players in a list of SGF file paths."""
        results = []
        for x_b, x_w, info_b, info_w in self.engine.stream_to_tensors(
            sgf_paths=sgfs, mode=mode, min_moves=min_moves
        ):
            result = self._infer_one(x_b, x_w, info_b, info_w)
            results.append(result)
        return results

    def rank_strings(
        self,
        sgf_strings: List[str],
        mode: str = 'lite',
        min_moves: int = 10,
    ) -> List[RankResult]:
        """Rank players from in-memory SGF strings."""
        results = []
        for x_b, x_w, info_b, info_w in self.engine.stream_to_tensors(
            sgf_strings=sgf_strings, mode=mode, min_moves=min_moves
        ):
            result = self._infer_one(x_b, x_w, info_b, info_w)
            results.append(result)
        return results

    def rank_frames(self, moves_b: np.ndarray, moves_w: np.ndarray,
                    game_id: str) -> RankResult:
        """Rank from precomputed KAB2 frames (e.g. the training cache), no
        KataGo run. Frames wider than the model's input — the full-width
        cache fed to a lite model — keep their leading columns, the same
        convention distillation and evaluation use."""
        dim = self.model.get_config().get('input_dim', moves_b.shape[1])
        x_b = torch.from_numpy(np.ascontiguousarray(moves_b[:, :dim], dtype=np.float32))
        x_w = torch.from_numpy(np.ascontiguousarray(moves_w[:, :dim], dtype=np.float32))
        return self._infer_one(x_b, x_w, {'game_id': game_id}, {})

    @torch.no_grad()
    def _infer_one(self, x_b, x_w, info_b, info_w) -> RankResult:
        gid = info_b.get('game_id', '')
        _cache_kab2_frames(gid, x_b.cpu().numpy(), x_w.cpu().numpy(), info_b, info_w)
        sample = kab2_make_sample(
            moves_b = x_b.cpu().numpy(),
            moves_w = x_w.cpu().numpy(),
            game_id = gid,
        )
        out = self.model(sample['x'].to(self.device), xlens=[sample['seq_len']])

        # KataRankModel.forward keys: b_rating / w_rating / rank_probs_b / rank_probs_w
        # (rank_probs_* are already probabilities — no softmax here)
        probs_b = out.get('rank_probs_b')
        probs_w = out.get('rank_probs_w')

        b_exp, b_rank, b_top = rank_readout(probs_b, self.calibration)
        w_exp, w_rank, w_top = rank_readout(probs_w, self.calibration)

        return RankResult(
            game_id      = sample['game_id'],
            b_rating     = out['b_rating'].item(),
            w_rating     = out['w_rating'].item(),
            b_rank_probs = probs_b.squeeze(0).cpu() if probs_b is not None else None,
            w_rank_probs = probs_w.squeeze(0).cpu() if probs_w is not None else None,
            b_rank_top   = b_top,
            w_rank_top   = w_top,
            b_rank       = b_rank,
            w_rank       = w_rank,
            b_rank_exp   = b_exp,
            w_rank_exp   = w_exp,
        )


# ─── RankResult / engine stats → KAB2Output ──────────────────────────────────
#
# Shared by the CLI (katarank-infer) and the REST API: both are thin shells
# over these functions.

def result_to_output(r: RankResult) -> KAB2Output:
    """Convert an InferenceWorkflow RankResult into a KAB2Output.

    b_rank/w_rank are the posterior mean on the v3 anchor scale, rounded (see
    rank_readout); the argmax stays in RankResult as b_rank_top/w_rank_top and
    is only a fallback when there is no posterior to read. b_rank_exp /
    w_rank_exp carry the continuous value so consumers do not re-derive it.

    Confidence = max rank-class probability (model's certainty about the
    predicted rank), 0.0 when the model produced no rank distribution.
    """
    def _conf(probs):
        return float(probs.max()) if probs is not None else 0.0

    return KAB2Output(
        game_id      = r['game_id'],
        metadata     = {'source': 'model'},
        b_rating     = r['b_rating'],
        w_rating     = r['w_rating'],
        b_rank       = r['b_rank'] if r['b_rank'] >= 0 else r['b_rank_top'],
        w_rank       = r['w_rank'] if r['w_rank'] >= 0 else r['w_rank_top'],
        b_rank_exp   = r.get('b_rank_exp'),
        w_rank_exp   = r.get('w_rank_exp'),
        b_confidence = _conf(r['b_rank_probs']),
        w_confidence = _conf(r['w_rank_probs']),
        b_rank_probs = r['b_rank_probs'].tolist() if r['b_rank_probs'] is not None else None,
        w_rank_probs = r['w_rank_probs'].tolist() if r['w_rank_probs'] is not None else None,
    )


def engine_stats_outputs(stream: Iterable) -> List[KAB2Output]:
    """Build KAB2Outputs from raw engine statistics, paired by game_id.

    Used when no KataRankModel checkpoint is loaded: b_rating/w_rating fall
    back to meanLogPrior; b_rank/w_rank to the HumanSL annotation (-1 if the
    engine ran without -human-model). Confidence here is a heuristic in
    [0, 1] derived from meanLogPrior magnitude — NOT comparable to the
    model-based confidence in result_to_output().
    """
    games: Dict[str, KAB2Output] = {}
    moves_buf: Dict[str, Dict] = {}  # gid → {'B': (moves, info), 'W': (moves, info)}
    order: List[str] = []
    for side, _moves, info in stream:
        gid = info.get('game_id') or f'game_{len(order):04d}'
        if gid not in moves_buf:
            moves_buf[gid] = {}
        moves_buf[gid][side] = (_moves, info)
        if len(moves_buf[gid]) == 2:
            bm, bi = moves_buf[gid].get('B', (np.zeros((0, _moves.shape[1]), dtype=np.float32), {}))
            wm, wi = moves_buf[gid].get('W', (np.zeros((0, _moves.shape[1]), dtype=np.float32), {}))
            _cache_kab2_frames(gid, bm, wm, bi, wi)
        if gid not in games:
            games[gid] = KAB2Output(
                game_id=gid,
                metadata={'source': 'engine'},
                b_rating=0.0, w_rating=0.0,
                b_rank=-1, w_rank=-1,
                b_confidence=0.0, w_confidence=0.0,
                b_rank_probs=None, w_rank_probs=None,
            )
            order.append(gid)
        entry = games[gid]
        confidence = max(0.0, min(1.0, 1.0 - abs(info['mean_log_prior']) / 10.0))
        if side == 'B':
            entry['b_rating']     = float(info['mean_log_prior'])
            entry['b_rank']       = info['human_rank_idx']
            entry['b_confidence'] = confidence
        elif side == 'W':
            entry['w_rating']     = float(info['mean_log_prior'])
            entry['w_rank']       = info['human_rank_idx']
            entry['w_confidence'] = confidence
    return [games[g] for g in order]


def run_rank_files(
    engine, inf_workflow: Optional[InferenceWorkflow],
    paths: List[str], mode: str = 'lite', min_moves: int = 10,
) -> List[KAB2Output]:
    """Rank SGF files: model inference if a workflow is given, engine stats otherwise.

    KAB2Output.metadata is populated from the SGF headers (players, date,
    rules, komi, result, ...), matched by game id = filename stem.
    """
    if inf_workflow is not None:
        rr = inf_workflow.rank_files(paths, mode=mode, min_moves=min_moves)
        outputs = [result_to_output(r) for r in rr]
    else:
        outputs = engine_stats_outputs(
            engine.stream_games(sgf_paths=paths, mode=mode, min_moves=min_moves)
        )
    _attach_metadata_from_files(outputs, paths)
    return outputs


def run_rank_strings(
    engine, inf_workflow: Optional[InferenceWorkflow],
    strings: List[str], mode: str = 'lite', min_moves: int = 10,
    game_ids: Optional[List[str]] = None,
) -> List[KAB2Output]:
    """Rank SGF strings: model inference if a workflow is given, engine stats otherwise.

    When game_ids are provided, they are used as cache keys (matching DB UUIDs).
    Otherwise, SGF content hashes are used as stable fallback keys.
    """
    if inf_workflow is not None:
        rr = inf_workflow.rank_strings(strings, mode=mode, min_moves=min_moves)
        outputs = [result_to_output(r) for r in rr]
    else:
        stream = engine.stream_games(sgf_strings=strings, mode=mode, min_moves=min_moves)
        outputs = engine_stats_outputs(_inject_sgf_ids(stream, strings, game_ids))
    _attach_metadata_from_strings(outputs, strings)
    return outputs


# ─── Per-move review (docs/REVIEW_API_DESIGN.md) ─────────────────────────────

def _move_records(moves_b: np.ndarray, moves_w: np.ndarray) -> List[MoveRecord]:
    """Convert raw KAB2 move matrices into mover-perspective MoveRecords.

    Scalar layout (white's perspective, batch_analysis.cpp appendMoveRecord):
      [0] whiteWinProb [1] whiteLossProb [2] whiteNoResultProb
      [3] whiteScoreMean/50 [4] shorttermScoreError/10
      [5] policyPrior [6] policyRank/361 [7] isWhite
      [8] winDelta [9] scoreDelta/50

    Move numbers assume strict B/W alternation, Black first — the same
    assumption DualViewSetTransformer uses for causal masking.
    """
    records: List[MoveRecord] = []
    for stream, color in ((moves_b, 'B'), (moves_w, 'W')):
        sign = 1.0 if color == 'W' else -1.0
        for i, row in enumerate(stream):
            records.append(MoveRecord(
                move_no      = 2 * i + (1 if color == 'B' else 2),
                color        = color,
                winrate      = float(row[0] if color == 'W' else row[1]),
                score_lead   = float(sign * row[3] * 50.0),
                score_stdev  = float(row[4] * 10.0),
                policy_prior = float(row[5]),
                policy_rank  = int(round(float(row[6]) * 361.0)),
                win_delta    = float(sign * row[8]),
                score_delta  = float(sign * row[9] * 50.0),
            ))
    records.sort(key=lambda r: r['move_no'])
    return records


def _review_from_stream(
    stream: Iterable,
    inf_workflow: Optional[InferenceWorkflow],
) -> List[ReviewOutput]:
    """Build ReviewOutputs from one pass over a (side, moves, info) stream.

    The whole-game verdict reuses the /rank logic: model inference when a
    workflow is given, meanLogPrior heuristics otherwise — review never
    costs a second katago run.
    """
    games: Dict[str, Dict] = {}
    order: List[str] = []
    for side, moves, info in stream:
        gid = info.get('game_id') or f'game_{len(order):04d}'
        if gid not in games:
            games[gid] = {}
            order.append(gid)
        games[gid][side] = (moves, info)

    outputs: List[ReviewOutput] = []
    for gid in order:
        entry = games[gid]
        dim = next(m.shape[1] for m, _ in entry.values())
        empty = np.zeros((0, dim), dtype=np.float32)
        moves_b, info_b = entry.get('B', (empty, {}))
        moves_w, info_w = entry.get('W', (empty, {}))
        _cache_kab2_frames(gid, moves_b, moves_w, info_b, info_w)
        recs = _move_records(moves_b, moves_w)

        if inf_workflow is not None:
            rr = inf_workflow._infer_one(
                torch.from_numpy(np.ascontiguousarray(moves_b)),
                torch.from_numpy(np.ascontiguousarray(moves_w)),
                {**info_b, 'game_id': gid}, info_w,
            )
            base = result_to_output(rr)
        else:
            def _frames():
                for side_, (m, i) in entry.items():
                    yield side_, m, {**i, 'game_id': gid}
            base = engine_stats_outputs(_frames())[0]

        outputs.append(ReviewOutput(**base, moves=recs))
    return outputs


def _renumber_from_sgf(output: ReviewOutput, sgf: str) -> None:
    """Replace _move_records' Black-first alternation numbering with the
    SGF's real move numbers (White-first handicap games, passes).

    Each side's records are already in that side's move order, so the i-th
    record of a color takes that color's i-th non-pass move number. Left
    as-is when the SGF has fewer moves of a color than records (a parse
    mismatch — better the old numbering than a misaligned one).
    """
    from katarank._sgf_parse import move_numbers_by_color

    numbers = move_numbers_by_color(sgf)
    moves = output.get('moves') or []
    by_color: Dict[str, list] = {'B': [], 'W': []}
    for rec in moves:
        by_color[rec['color']].append(rec)
    if any(len(recs) > len(numbers[c]) for c, recs in by_color.items()):
        logging.getLogger(__name__).warning(
            'review: SGF/record count mismatch, keeping alternation numbering')
        return
    for c, recs in by_color.items():
        for rec, n in zip(recs, numbers[c]):
            rec['move_no'] = n
    moves.sort(key=lambda r: r['move_no'])


def run_review_files(
    engine, inf_workflow: Optional[InferenceWorkflow],
    paths: List[str], mode: str = 'lite', min_moves: int = 10,
) -> List[ReviewOutput]:
    """Review SGF files: whole-game verdict + per-move records, one engine pass."""
    outputs = _review_from_stream(
        engine.stream_games(sgf_paths=paths, mode=mode, min_moves=min_moves),
        inf_workflow,
    )
    _attach_metadata_from_files(outputs, paths)
    for out, path in zip(outputs, paths):
        try:
            _renumber_from_sgf(out, Path(path).read_text(encoding='utf-8', errors='replace'))
        except OSError:
            pass
    return outputs


def run_review_strings(
    engine, inf_workflow: Optional[InferenceWorkflow],
    strings: List[str], mode: str = 'lite', min_moves: int = 10,
    include_ownership: bool = False,
    analysis_daemon=None,
    game_ids: Optional[List[str]] = None,
) -> List[ReviewOutput]:
    """Review SGF strings: whole-game verdict + per-move records, one engine pass.

    When game_ids are provided, they are used as cache keys (matching DB UUIDs).
    Otherwise, SGF content hashes are used as stable fallback keys.
    """
    stream = engine.stream_games(sgf_strings=strings, mode=mode, min_moves=min_moves)
    outputs = _review_from_stream(
        _inject_sgf_ids(stream, strings, game_ids),
        inf_workflow,
    )
    _attach_metadata_from_strings(outputs, strings)
    for out, sgf in zip(outputs, strings):
        _renumber_from_sgf(out, sgf)

    if include_ownership:
        for out, sgf in zip(outputs, strings):
            try:
                ownership_map = engine.fetch_ownership(sgf, daemon=analysis_daemon)
            except Exception:
                ownership_map = {}
            for rec in out['moves']:
                # move_no is 1-based; turn N = state after N moves played
                rec['ownership'] = ownership_map.get(rec['move_no'])

    return outputs


def _attach_metadata_from_files(outputs: List[KAB2Output], paths: List[str]):
    from katarank.sgf_meta import read_sgf_metadata
    by_stem = {Path(p).stem: p for p in paths}
    for o in outputs:
        p = by_stem.get(o['game_id'])
        if p:
            o['metadata'].update(read_sgf_metadata(p))


def _attach_metadata_from_strings(outputs: List[KAB2Output], strings: List[str]):
    import re
    from katarank.sgf_meta import parse_sgf_metadata
    for o in outputs:
        m = re.fullmatch(r'_string_(\d+)', o['game_id'])
        if m:
            idx = int(m.group(1))
            if idx < len(strings):
                o['metadata'].update(parse_sgf_metadata(strings[idx]))

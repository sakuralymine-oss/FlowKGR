import math
from contextlib import contextmanager
from typing import Dict

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR

from models import FMGNNReasoner
from utils import cal_performance, cal_ranks


class BaseModel:
    def __init__(self, args, loader):
        self.model = FMGNNReasoner(args, loader).to(args.device)
        self.loader = loader
        self.n_ent = loader.n_ent
        self.n_batch = args.n_batch
        self.optimizer = Adam(
            self.model.parameters(), lr=args.lr, weight_decay=args.lamb
        )
        self.scheduler = ExponentialLR(self.optimizer, args.decay_rate)
        self.params = args
        self.loss_weights = self._build_loss_weights(args)
        self.ema_enabled = bool(getattr(args, "ema", False))
        self.ema_decay = float(getattr(args, "ema_decay", 0.999))
        self.ema_updates = 0
        self.ema_state = {}
        if self.ema_enabled:
            self._reset_ema_state()
        self.inductive = bool(getattr(args, "inductive", False))
        reciprocal_opt = getattr(args, "reciprocal_eval", None)
        self.reciprocal_eval = (
            self.inductive if reciprocal_opt is None else bool(reciprocal_opt)
        )
        self.snapshot_k = max(
            int(getattr(args, "snapshot_k", 3 if self.inductive else 1)), 1
        )
        self.snapshot_states = []

    def export_eval_state_cpu(self):
        source = self.ema_state if self.ema_enabled else self.model.state_dict()
        return {
            name: value.detach().cpu().clone() for name, value in source.items()
        }

    def _reset_ema_state(self, source_state=None):
        source_state = self.model.state_dict() if source_state is None else source_state
        self.ema_state = {
            name: value.detach().to(self.params.device).clone()
            for name, value in source_state.items()
        }

    @torch.no_grad()
    def _update_ema(self):
        if not self.ema_enabled:
            return
        self.ema_updates += 1
        decay = min(
            self.ema_decay,
            (1.0 + float(self.ema_updates)) / (10.0 + float(self.ema_updates)),
        )
        for name, value in self.model.state_dict().items():
            shadow = self.ema_state[name]
            if torch.is_floating_point(value) or torch.is_complex(value):
                shadow.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                shadow.copy_(value.detach())

    def checkpoint_weights(self):
        if not self.ema_enabled:
            return {"model_state_dict": self.model.state_dict()}
        return {
            "model_state_dict": self.ema_state,
            "raw_model_state_dict": self.model.state_dict(),
            "ema_updates": self.ema_updates,
            "ema_decay": self.ema_decay,
        }

    def load_checkpoint_weights(self, saved, resume: bool = False):
        if resume and "raw_model_state_dict" in saved:
            live_state = saved["raw_model_state_dict"]
        else:
            live_state = saved["model_state_dict"]
        self.model.load_state_dict(live_state, strict=True)
        if self.ema_enabled:
            self._reset_ema_state(saved["model_state_dict"])
            self.ema_updates = int(saved.get("ema_updates", 0))
        raw_snaps = saved.get("snapshot_state_dicts") or []
        self.snapshot_states = [
            {name: value.detach().cpu().clone() for name, value in snap.items()}
            for snap in raw_snaps[: self.snapshot_k]
        ]

    @contextmanager
    def _eval_rng_context(self, data: str):
        device_index = (
            self.params.device.index if self.params.device.type == "cuda" else None
        )
        devices = [] if device_index is None else [device_index]
        with torch.random.fork_rng(devices=devices):
            eval_seed = int(getattr(self.params, "seed", 1234)) + (
                100_003 if data == "valid" else 200_003
            )
            torch.manual_seed(eval_seed)
            if device_index is not None:
                torch.cuda.manual_seed(eval_seed)
            yield

    @contextmanager
    def _evaluation_context(self, data: str):
        raw_state = None
        if self.ema_enabled:
            raw_state = {
                name: value.detach().clone()
                for name, value in self.model.state_dict().items()
            }
            self.model.load_state_dict(self.ema_state, strict=True)

        try:
            with self._eval_rng_context(data):
                yield
        finally:
            if raw_state is not None:
                self.model.load_state_dict(raw_state, strict=True)

    @staticmethod
    def _build_loss_weights(args) -> Dict[str, float]:
        return {
            "rec": args.rec_weight,
            "con": args.con_weight,
            "vae_rec": args.vae_rec_weight,
            "kl": args.kl_weight,
            "fm": args.fm_weight,
            "temperature": args.con_temperature,
            "num_negatives": args.con_negatives,
            "hard_negative_ratio": 0.0,
            "top10": 0.0,
            "top10_margin": args.top10_margin,
        }

    @staticmethod
    def _schedule_progress(epoch: int, warmup: int, ramp: int) -> float:
        if epoch <= warmup:
            return 0.0
        if ramp <= 0:
            return 1.0
        return min(max((epoch - warmup) / float(ramp), 0.0), 1.0)

    def _set_epoch_loss_weights(self, epoch: int):
        progress = self._schedule_progress(
            epoch, self.params.fm_warmup, self.params.fm_ramp
        )
        self.loss_weights["fm"] = (
            float(self.params.fm_weight)
            * progress
            * float(self.params.fm_max_weight)
        )
        total_epochs = max(int(self.params.epochs), 1)
        warmup = float(self.params.con_hard_warmup_fraction) * total_epochs
        ramp = float(self.params.con_hard_ramp_fraction) * total_epochs
        final_ratio = float(self.params.con_hard_final_ratio)
        if epoch <= warmup:
            hard_ratio = 0.0
        elif ramp <= 0.0:
            hard_ratio = final_ratio
        else:
            hard_ratio = final_ratio * min(
                max((epoch - warmup) / ramp, 0.0), 1.0
            )
        self.loss_weights["hard_negative_ratio"] = hard_ratio

        top10_warmup = float(self.params.top10_warmup_fraction) * total_epochs
        top10_ramp = float(self.params.top10_ramp_fraction) * total_epochs
        if epoch <= top10_warmup:
            top10_progress = 0.0
        elif top10_ramp <= 0.0:
            top10_progress = 1.0
        else:
            top10_progress = min(
                max((epoch - top10_warmup) / top10_ramp, 0.0), 1.0
            )
        self.loss_weights["top10"] = (
            float(self.params.top10_loss_weight) * top10_progress
        )

    def train_batch(self, epoch: int) -> float:
        self._set_epoch_loss_weights(epoch)
        n_batch = math.ceil(self.loader.n_train / self.n_batch)
        total_loss = 0.0
        self.model.train()

        for batch_id in range(n_batch):
            start = batch_id * self.n_batch
            end = min(self.loader.n_train, start + self.n_batch)
            batch = self.loader.get_batch(np.arange(start, end), data="train")
            if len(batch) == 4:
                subs, rels, labels, ignore_mask = batch
            else:
                subs, rels, labels = batch
                ignore_mask = None
            self.optimizer.zero_grad(set_to_none=True)
            losses = self.model.compute_losses(
                subs, rels, labels, mode="train", weights=self.loss_weights,
                ignore_mask=ignore_mask,
            )
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"non-finite loss at batch {batch_id}: {loss.item()}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.params.grad_clip
            )
            self.optimizer.step()
            self._update_ema()
            total_loss += loss.detach().item()

        self.loader.shuffle_train()
        self.scheduler.step()
        return total_loss / max(n_batch, 1)

    @staticmethod
    def _logmeanexp_scores(score_views) -> np.ndarray:
        stacked = np.stack(score_views, axis=0).astype(np.float64)
        max_val = np.max(stacked, axis=0)
        unreached = max_val <= -1e8
        safe_max = np.where(unreached, 0.0, max_val)
        shifted = np.where(unreached[None, ...], 0.0, stacked - safe_max[None, ...])
        lme = safe_max + np.log(np.mean(np.exp(shifted), axis=0))
        lme = np.where(unreached, stacked[0], lme)
        return lme.astype(np.float32)

    def _drop_eval_edges(
        self,
        edges: torch.Tensor,
        drop_rate: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        if drop_rate <= 0.0 or edges.numel() == 0:
            return edges
        n_rel = int(self.loader.n_rel)
        is_fact_edge = edges[:, 2] < 2 * n_rel
        if not torch.any(is_fact_edge):
            return edges
        facts = edges[is_fact_edge]
        is_forward = facts[:, 2] < n_rel
        canonical_rel = torch.where(is_forward, facts[:, 2], facts[:, 2] - n_rel)
        canonical_head = torch.where(is_forward, facts[:, 1], facts[:, 3])
        canonical_tail = torch.where(is_forward, facts[:, 3], facts[:, 1])
        canonical_facts = torch.stack(
            [facts[:, 0], canonical_rel, canonical_head, canonical_tail], dim=1
        )
        _, fact_group = torch.unique(canonical_facts, dim=0, return_inverse=True)
        n_unique = int(fact_group.max().item()) + 1
        retain_fact = (
            torch.rand(n_unique, device=edges.device, generator=generator) >= drop_rate
        )
        keep = torch.ones(edges.size(0), dtype=torch.bool, device=edges.device)
        keep[is_fact_edge] = retain_fact[fact_group]
        return edges[keep]

    @contextmanager
    def _eval_dropedge_context(self, drop_rate: float, seed: int):
        if drop_rate <= 0.0:
            yield
            return
        orig_get_edges = self.loader.get_subgraph_edges
        gen = torch.Generator(device=self.params.device)
        gen.manual_seed(int(seed))

        def wrapped_get_edges(nodes, batch_size, mode="train"):
            edges = orig_get_edges(nodes, batch_size, mode)
            return self._drop_eval_edges(edges, drop_rate, gen)

        self.loader.get_subgraph_edges = wrapped_get_edges
        try:
            yield
        finally:
            self.loader.get_subgraph_edges = orig_get_edges

    def _forward_eval_scores(
        self, subs: np.ndarray, rels: np.ndarray, data: str, batch_id: int
    ) -> np.ndarray:
        drop_rate = float(getattr(self.params, "dropedge_rate", 0.0))
        clean = self.model(
            subs,
            rels,
            mode=data,
            sample_z=False,
            return_aux=False,
        ).detach().cpu().numpy()
        if drop_rate <= 0.0:
            return clean
        views = [clean]
        base_seed = (
            int(getattr(self.params, "seed", 1234))
            + (300_007 if data == "valid" else 400_009)
            + batch_id * 97
        )
        for view_idx in range(1, 5):
            with self._eval_dropedge_context(drop_rate, base_seed + view_idx * 9_137):
                perturbed = self.model(
                    subs,
                    rels,
                    mode=data,
                    sample_z=False,
                    return_aux=False,
                ).detach().cpu().numpy()
            views.append(perturbed)
        return self._logmeanexp_scores(views)

    def _prepare_reciprocal_requests(
        self,
        all_subs: np.ndarray,
        all_rels: np.ndarray,
        all_scores: np.ndarray,
        top_m: int = 64,
    ):
        n_queries = all_scores.shape[0]
        n_rel = int(self.loader.n_rel)
        reached_floor = -1e8
        top_cands_list = []
        rev_requests = {}

        for q_idx in range(n_queries):
            row_scores = all_scores[q_idx]
            reached_idx = np.flatnonzero(row_scores > reached_floor)
            if reached_idx.size <= 1:
                top_cands_list.append(None)
                continue
            k = min(int(top_m), int(reached_idx.size))
            reached_vals = row_scores[reached_idx]
            if k < reached_idx.size:
                part = np.argpartition(-reached_vals, kth=k - 1)[:k]
                top_idx = reached_idx[part]
            else:
                top_idx = reached_idx
            top_cands_list.append(top_idx)

            h = int(all_subs[q_idx])
            r = int(all_rels[q_idx])
            r_inv = r + n_rel if r < n_rel else r - n_rel
            for pos, t in enumerate(top_idx):
                key = (int(t), r_inv)
                req = rev_requests.get(key)
                if req is None:
                    rev_requests[key] = [(q_idx, pos, h)]
                else:
                    req.append((q_idx, pos, h))

        return top_cands_list, rev_requests

    def _collect_reverse_scores(self, top_cands_list, rev_requests, data: str):
        reached_floor = -1e8
        bwd_buf = [
            None if cands is None else np.full(len(cands), -1e9, dtype=np.float32)
            for cands in top_cands_list
        ]
        unique_keys = list(rev_requests.keys())
        n_unique = len(unique_keys)
        n_rev_batch = math.ceil(n_unique / self.n_batch)
        for batch_id in range(n_rev_batch):
            start = batch_id * self.n_batch
            end = min(n_unique, start + self.n_batch)
            chunk = unique_keys[start:end]
            rev_subs = np.asarray([item[0] for item in chunk], dtype=np.int64)
            rev_rels = np.asarray([item[1] for item in chunk], dtype=np.int64)
            rev_scores = self.model(
                rev_subs,
                rev_rels,
                mode=data,
                sample_z=False,
                return_aux=False,
            ).detach().cpu().numpy()
            for local_i, key in enumerate(chunk):
                rev_row = rev_scores[local_i]
                for q_idx, pos, h in rev_requests[key]:
                    val = float(rev_row[h])
                    if val > reached_floor:
                        bwd_buf[q_idx][pos] = val
        return bwd_buf

    @staticmethod
    def _apply_reciprocal_fusion(
        all_scores: np.ndarray,
        top_cands_list,
        bwd_buf,
        beta: float = 0.35,
    ) -> np.ndarray:
        reached_floor = -1e8
        n_ent = all_scores.shape[1]
        reranked = all_scores.copy()
        for q_idx, top_idx in enumerate(top_cands_list):
            if top_idx is None:
                continue
            bwd_vals = bwd_buf[q_idx]
            observed_mask = bwd_vals > reached_floor
            if int(observed_mask.sum()) < 2:
                continue
            neutral = float(np.median(bwd_vals[observed_mask]))
            bwd_filled = np.where(observed_mask, bwd_vals, neutral).astype(np.float64)
            row_scores = all_scores[q_idx]
            combined = row_scores[top_idx].astype(np.float64) + float(beta) * bwd_filled
            if top_idx.size < n_ent:
                outside_mask = row_scores > reached_floor
                outside_mask[top_idx] = False
                if np.any(outside_mask):
                    cut = float(row_scores[outside_mask].max())
                    combined = combined - float(combined.min()) + cut + 1e-4
            reranked[q_idx, top_idx] = combined.astype(reranked.dtype)
        return reranked

    def _reciprocal_rerank_split(
        self,
        all_subs: np.ndarray,
        all_rels: np.ndarray,
        all_scores: np.ndarray,
        data: str,
        top_m: int = 64,
        beta: float = 0.35,
    ) -> np.ndarray:
        if all_scores.shape[0] == 0 or top_m <= 0 or beta <= 0.0:
            return all_scores
        top_cands_list, rev_requests = self._prepare_reciprocal_requests(
            all_subs, all_rels, all_scores, top_m=top_m
        )
        if not rev_requests:
            return all_scores
        bwd_buf = self._collect_reverse_scores(top_cands_list, rev_requests, data)
        return self._apply_reciprocal_fusion(
            all_scores, top_cands_list, bwd_buf, beta=beta
        )

    def _snapshot_eval_scores(
        self,
        subs_parts,
        rels_parts,
        data: str,
        snapshot_states,
        use_reciprocal: bool = True,
        top_m: int = 64,
        beta: float = 0.35,
    ) -> np.ndarray:
        orig_model_state = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        try:
            fwd_model_views = []
            for snap_state in snapshot_states:
                self.model.load_state_dict(snap_state, strict=True)
                with self._eval_rng_context(data):
                    self.model.eval()
                    with torch.inference_mode():
                        if use_reciprocal:
                            parts = [
                                self._forward_eval_scores(subs, rels, data, batch_id)
                                for batch_id, (subs, rels) in enumerate(
                                    zip(subs_parts, rels_parts)
                                )
                            ]
                        else:
                            parts = [
                                self.model(
                                    subs,
                                    rels,
                                    mode=data,
                                    sample_z=False,
                                    return_aux=False,
                                ).detach().cpu().numpy()
                                for subs, rels in zip(subs_parts, rels_parts)
                            ]
                fwd_model_views.append(np.concatenate(parts, axis=0))

            all_scores = self._logmeanexp_scores(fwd_model_views)
            if not use_reciprocal or top_m <= 0 or beta <= 0.0:
                return all_scores

            all_subs = np.concatenate(subs_parts, axis=0)
            all_rels = np.concatenate(rels_parts, axis=0)
            top_cands_list, rev_requests = self._prepare_reciprocal_requests(
                all_subs, all_rels, all_scores, top_m=top_m
            )
            if not rev_requests:
                return all_scores

            bwd_per_model = []
            for snap_state in snapshot_states:
                self.model.load_state_dict(snap_state, strict=True)
                with self._eval_rng_context(data):
                    self.model.eval()
                    with torch.inference_mode():
                        bwd_per_model.append(
                            self._collect_reverse_scores(
                                top_cands_list, rev_requests, data
                            )
                        )

            bwd_ens = []
            for q_idx, cands in enumerate(top_cands_list):
                if cands is None:
                    bwd_ens.append(None)
                else:
                    bwd_ens.append(
                        self._logmeanexp_scores(
                            [model_buf[q_idx] for model_buf in bwd_per_model]
                        )
                    )
            return self._apply_reciprocal_fusion(
                all_scores, top_cands_list, bwd_ens, beta=beta
            )
        finally:
            self.model.load_state_dict(orig_model_state, strict=True)

    def evaluate_split(
        self, data: str, use_reciprocal=None, use_snapshots: bool = False
    ):
        if data not in {"valid", "test"}:
            raise ValueError(f"unknown evaluation split: {data}")
        n_data = self.loader.n_valid if data == "valid" else self.loader.n_test
        filters_dict = (
            self.loader.val_filters if data == "valid" else self.loader.tst_filters
        )
        n_ent = (
            int(self.loader.entity_count(data))
            if hasattr(self.loader, "entity_count")
            else int(self.n_ent)
        )
        n_batch = math.ceil(n_data / self.n_batch)
        ranking = []
        masks = []

        active_reciprocal = (
            self.reciprocal_eval if use_reciprocal is None else bool(use_reciprocal)
        )
        active_snapshots = (
            self.snapshot_states[: self.snapshot_k]
            if (
                self.inductive
                and use_snapshots
                and self.snapshot_k > 1
                and len(self.snapshot_states) >= 2
            )
            else []
        )
        if active_snapshots:
            subs_parts = []
            rels_parts = []
            labels_parts = []
            for batch_id in range(n_batch):
                start = batch_id * self.n_batch
                end = min(n_data, start + self.n_batch)
                subs, rels, labels = self.loader.get_batch(
                    np.arange(start, end), data=data
                )
                subs_parts.append(subs)
                rels_parts.append(rels)
                labels_parts.append(labels)
            if subs_parts:
                all_scores = self._snapshot_eval_scores(
                    subs_parts,
                    rels_parts,
                    data,
                    active_snapshots,
                    use_reciprocal=active_reciprocal,
                )
                offset = 0
                for subs, rels, labels in zip(subs_parts, rels_parts, labels_parts):
                    bsz = len(subs)
                    scores = all_scores[offset : offset + bsz]
                    offset += bsz
                    filters = np.zeros_like(labels, dtype=bool)
                    for row, (sub, rel) in enumerate(zip(subs, rels)):
                        known = filters_dict.get((int(sub), int(rel)), [])
                        filters[row, np.asarray(known, dtype=np.int64)] = True
                        masks.extend(
                            [max(n_ent - len(known), 1)]
                            * int(labels[row].sum())
                        )
                    ranking.extend(cal_ranks(scores, labels, filters))
            return cal_performance(np.asarray(ranking), masks)

        with self._evaluation_context(data):
            self.model.eval()
            with torch.inference_mode():
                if self.inductive and active_reciprocal:
                    subs_parts = []
                    rels_parts = []
                    labels_parts = []
                    scores_parts = []
                    for batch_id in range(n_batch):
                        start = batch_id * self.n_batch
                        end = min(n_data, start + self.n_batch)
                        subs, rels, labels = self.loader.get_batch(
                            np.arange(start, end), data=data
                        )
                        scores = self._forward_eval_scores(
                            subs, rels, data, batch_id
                        )
                        subs_parts.append(subs)
                        rels_parts.append(rels)
                        labels_parts.append(labels)
                        scores_parts.append(scores)
                    if scores_parts:
                        all_subs = np.concatenate(subs_parts, axis=0)
                        all_rels = np.concatenate(rels_parts, axis=0)
                        all_scores = np.concatenate(scores_parts, axis=0)
                        all_scores = self._reciprocal_rerank_split(
                            all_subs, all_rels, all_scores, data
                        )
                        offset = 0
                        for subs, rels, labels in zip(
                            subs_parts, rels_parts, labels_parts
                        ):
                            bsz = len(subs)
                            scores = all_scores[offset : offset + bsz]
                            offset += bsz
                            filters = np.zeros_like(labels, dtype=bool)
                            for row, (sub, rel) in enumerate(zip(subs, rels)):
                                known = filters_dict.get((int(sub), int(rel)), [])
                                filters[row, np.asarray(known, dtype=np.int64)] = True
                                masks.extend(
                                    [max(n_ent - len(known), 1)]
                                    * int(labels[row].sum())
                                )
                            ranking.extend(cal_ranks(scores, labels, filters))
                else:
                    for batch_id in range(n_batch):
                        start = batch_id * self.n_batch
                        end = min(n_data, start + self.n_batch)
                        subs, rels, labels = self.loader.get_batch(
                            np.arange(start, end), data=data
                        )
                        scores = self.model(
                            subs,
                            rels,
                            mode=data,
                            sample_z=False,
                            return_aux=False,
                        ).detach().cpu().numpy()

                        filters = np.zeros_like(labels, dtype=bool)
                        for row, (sub, rel) in enumerate(zip(subs, rels)):
                            known = filters_dict.get((int(sub), int(rel)), [])
                            filters[row, np.asarray(known, dtype=np.int64)] = True
                            masks.extend(
                                [max(n_ent - len(known), 1)]
                                * int(labels[row].sum())
                            )
                        ranking.extend(cal_ranks(scores, labels, filters))

        return cal_performance(np.asarray(ranking), masks)

    @staticmethod
    def format_metrics(prefix: str, metrics):
        mrr, mr, h1, h3, h10, _ = metrics
        return (
            f"[{prefix}] MRR:{mrr:.4f} MR:{mr:.1f} "
            f"H@1:{h1:.4f} H@3:{h3:.4f} H@10:{h10:.4f}"
        )

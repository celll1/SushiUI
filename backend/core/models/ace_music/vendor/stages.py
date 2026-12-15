# Adapted from ACE-Music/ACE-Music-V1-Flash commit 6a0c54cd3d9c, Apache-2.0:
# acemusic/lm/stages.py (LMStages.run_stages) and acemusic/backend/pytorch/lm_transformers.py (sampling).
# Modifications: synchronous single-song driver without the worker protocol, pause or resume events;
# forced plan re-prefills are bounded and count as a failed plan attempt; CUDA-graph decode; a per-stage hook;
# the music budget takes an end allowance; music stop tokens can be masked for a minimum count (extend); a stage
# ended by the context cap reports reason "context"; teacher-forced scoring of given tokens (prepend search).
"""Plan, optional ABC score and music-token stages of the ACE Music language model."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from . import protocol as p
from .lm import GraphStep

STAGE_LIMITS = {"plan": p.PLAN_TOKENS, "abc": p.ABC_TOKENS}


def penalize(logits, history, penalty, window):
    """Window repetition penalty: negative logits times, positive logits divided by, penalty**count."""
    if not window or penalty == 1 or not history:
        return logits
    counts = {}
    for token in history[-window:]:
        counts[token] = counts.get(token, 0) + 1
    rows = torch.tensor(list(counts), dtype=torch.long, device=logits.device)
    factor = torch.tensor([float(penalty) ** count for count in counts.values()], dtype=torch.float32,
                          device=logits.device)
    out = logits if logits.dtype == factor.dtype else logits.to(factor.dtype)
    values = out[rows]
    return out.index_put((rows,), torch.where(values < 0, values * factor, values / factor))


def truncate(probs, top_p=1.0, top_k=0):
    """Top-k, then top-p, with ties kept by the lowest token id."""
    size = probs.numel()
    top_p = 1.0 if top_p is None else float(top_p)
    top_k = int(top_k or 0)
    limit = min(top_k, size) if 0 < top_k else size
    if limit == size and top_p >= 1.0:
        return probs
    values, indices = torch.sort(probs, descending=True, stable=True)
    order = torch.arange(size, device=probs.device)
    keep = order < limit
    if top_p < 1.0:
        before = torch.cumsum(values, 0) - values
        keep = keep & ((before < top_p * values.sum()) | (order == 0))
    kept = values * keep
    out = torch.zeros_like(probs)
    out[indices] = kept / kept.sum()
    return out


class Cancelled(Exception):
    pass


@dataclass
class StageResult:
    ids: list[int]
    reason: str
    tokens: int
    seconds: float
    prefill_seconds: float


@dataclass
class SongPlan:
    """Everything the language model wrote for one song; the DiT and sidecar read it."""
    chat: str
    plan: str
    metadata: dict
    condition: p.Condition
    abc: str | None
    abc_prompt_ids: list[int]
    abc_ids: list[int]
    music_prefix_ids: list[int]
    music_ids: list[int]
    music_tokens: list[int]
    attempts: int
    warnings: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)


class StageRunner:
    def __init__(self, lm, tokenizer, *, device, context: int = 24576, graphs: bool = True):
        self.lm = lm
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.context = context
        self.first, self.last = p.validate_music_tokenizer(tokenizer)
        self.think_id = tokenizer.convert_tokens_to_ids("</think>")
        self.text_limit = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.stops = p.stop_token_ids(tokenizer)
        self.cot_stops = p.cot_stop_token_ids(tokenizer)
        self._masks = {}
        self.graphs = graphs and self.device.type == "cuda"
        self.warnings = []

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def mask(self, stage, allow_stop=True):
        key = stage if allow_stop else (stage, "no_stop")
        if key not in self._masks:
            vocab = self.lm.embed_tokens.num_embeddings
            allowed = torch.ones(vocab, dtype=torch.bool)
            if stage == "plan":
                allowed[self.first:self.last + 1] = False
            elif stage == "abc":
                allowed[self.text_limit:] = False
            else:
                allowed[:] = False
                allowed[self.first:self.last + 1] = True
                if allow_stop:
                    for token in self.stops:
                        allowed[token] = True
            self._masks[key] = (~allowed).to(self.device)
        return self._masks[key]

    def pick(self, logits, stage, recipe, history, generator, allow_stop=True):
        logits = logits.masked_fill(self.mask(stage, allow_stop), float("-inf"))
        logits = penalize(logits, history, recipe["penalty"], recipe["window"])
        logits = logits / max(float(recipe["temperature"]), 1e-5)
        probs = truncate(torch.softmax(logits, dim=-1), top_p=recipe["top_p"], top_k=recipe["top_k"])
        return int(torch.multinomial(probs, 1, generator=generator).item())

    @torch.inference_mode()
    def sample(self, stage, prefix, ids, *, seed, limit, recipe, cancelled=None, on_token=None,
               min_new=0) -> StageResult:
        """Prefill ``prefix + ids`` on a fresh cache, then decode one token at a time.

        Music stop tokens cannot be sampled until ``min_new`` new tokens exist.
        """
        ids = list(ids)
        full = list(prefix) + ids
        remaining = min(limit - len(ids), self.context - len(full))
        # "context": the 24,576-token cap, not the stage budget, ended the stage.
        cap_reason = "context" if self.context - len(full) < limit - len(ids) else "length"
        if remaining <= 0:
            return StageResult(ids, cap_reason, 0, 0.0, 0.0)
        history = list(ids)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        cache = self.lm.new_cache(len(full) + remaining)
        started = time.perf_counter()
        tokens = torch.tensor([full], dtype=torch.long, device=self.device)
        logits = self.lm.logits(self.lm(tokens, cache)[:, -1:])[0, -1].float()
        prefill = time.perf_counter() - started
        reason, produced, graph = cap_reason, 0, None
        for index in range(remaining):
            if cancelled is not None and cancelled():
                raise Cancelled
            token = self.pick(logits, stage, recipe, history, generator, allow_stop=produced >= min_new)
            history.append(token)
            ids.append(token)
            produced += 1
            if on_token is not None:
                on_token(stage, produced)
            if stage == "music":
                if token in self.stops:
                    reason = "stop"
                    break
            else:
                if stage == "abc" and "</abc>" in self.decode(ids[-8:]):
                    reason = "</abc>"
                    break
                if token in self.cot_stops:
                    reason = "stop"
                    break
            if index + 1 < remaining:
                position = len(full) + index
                if self.graphs and graph is None:
                    try:
                        graph = GraphStep(self.lm, cache, token, position)
                    except RuntimeError as error:
                        self.graphs = False
                        self.warnings.append(f"CUDA-graph decode was unavailable ({error}); decoding eagerly")
                if graph is not None:
                    logits = graph(token, position)
                else:
                    step = torch.tensor([[token]], dtype=torch.long, device=self.device)
                    logits = self.lm.logits(self.lm(step, cache))[0, -1].float()
        return StageResult(ids, reason, produced, time.perf_counter() - started, prefill)

    @torch.inference_mode()
    def score(self, stage, prefix, targets, *, chunk=128) -> list[float]:
        """Teacher-forced log-probability of each of ``targets`` after ``prefix`` under the stage's vocabulary mask.

        Prefills ``prefix`` on a fresh cache, then feeds ``targets[:-1]`` in one cached pass.
        """
        prefix, targets = list(prefix), list(targets)
        if not prefix or not targets:
            raise ValueError("Scoring needs a prefix and at least one target token")
        cache = self.lm.new_cache(len(prefix) + len(targets))
        hidden = [self.lm(torch.tensor([prefix], dtype=torch.long, device=self.device), cache)[:, -1:]]
        if len(targets) > 1:
            hidden.append(self.lm(torch.tensor([targets[:-1]], dtype=torch.long, device=self.device), cache))
        hidden = torch.cat(hidden, dim=1)[0]
        wanted = torch.tensor(targets, dtype=torch.long, device=self.device)
        mask = self.mask(stage)
        scores = []
        for start in range(0, len(targets), chunk):
            logits = self.lm.logits(hidden[start:start + chunk]).float().masked_fill(mask, float("-inf"))
            picked = torch.log_softmax(logits, dim=-1).gather(1, wanted[start:start + chunk, None])
            scores.extend(picked[:, 0].tolist())
        return scores

    def run(self, options: dict, *, cancelled=None, on_token=None, log=None, on_stage=None) -> SongPlan:
        """Plan, optional ABC and music tokens for one song (``acemusic.lm.stages.run_stages``).

        ``on_stage(stage)`` runs before the first sampling call of each stage that samples.
        """
        on_stage = on_stage or (lambda _stage: None)
        o = options
        sampling = o["sampling"]
        seed = int(o["seed"])
        chat = p.chat_for(o["caption"], o["lyrics"], o["abc"])
        maximum = o.get("max_duration") or p.MAX_DURATION_SECONDS
        music_limit = p.music_token_budget(o.get("duration") or maximum, float(o.get("end_allowance") or 0))
        given = {}
        for key in ("bpm", "keyscale", "timesignature"):
            if o.get(key) is not None:
                value = o[key]
                given[key] = str(int(value) if isinstance(value, float) and value.is_integer() else value)
        if o.get("duration"):
            given["duration"] = format(min(o["duration"], maximum), ".15g")
        timings, warnings = {}, self.warnings
        prefix, ids, attempt, forced_passes = self.encode(chat), [], 0, 0

        def timed(stage, result):
            entry = timings.setdefault(stage, {"tokens": 0, "seconds": 0.0, "prefill_seconds": 0.0, "passes": 0})
            entry["tokens"] += result.tokens
            entry["seconds"] += result.seconds
            entry["prefill_seconds"] += result.prefill_seconds
            entry["passes"] += 1
            entry["reason"] = result.reason

        on_stage("plan")
        while True:
            if not ids and "bpm" in given:
                ids = self.encode(f"<think>\nbpm: {given['bpm']}\n")
            result = self.sample("plan", prefix, ids, seed=p.cot_retry_seed(seed, attempt), limit=p.PLAN_TOKENS,
                                 recipe=sampling["plan"], cancelled=cancelled, on_token=on_token)
            timed("plan", result)
            ids = result.ids
            try:
                plan, complete = p.extract_cot(self.decode(ids))
                if not complete:
                    raise ValueError("The language model did not close the plan")
                forced = p.given_plan_prefix(plan, given)
                if forced is not None:
                    forced_passes += 1
                    if forced_passes > len(given):
                        raise ValueError("The plan did not keep the given field values")
                    ids = self.encode(forced)
                    continue
                meta = p.parse_cot_metadata(plan)
                duration = p.inferred_duration_seconds(meta) if "duration" in given else p.automatic_duration(meta)
            except (ValueError, TypeError) as error:
                attempt += 1
                if attempt >= 5:
                    raise ValueError(f"ACE Music plan failed after 5 attempts: {error}") from error
                if log is not None:
                    log(f"plan retry {attempt}: {error}")
                ids, forced_passes = [], 0
                continue
            break
        duration = min(duration, maximum)
        if duration != p.inferred_duration_seconds(meta):
            plan = p.replace_cot_duration(plan, duration)
            meta = p.parse_cot_metadata(plan)
        condition = p.Condition(
            caption=meta.get("caption") or o["caption"], lyrics=o["lyrics"], duration_seconds=duration,
            bpm=meta.get("bpm"), timesignature=meta.get("timesignature"), keyscale=meta.get("keyscale"),
            vocal_language=meta.get("language"), caption_source="cot" if meta.get("caption") else "user_input")
        abc, abc_prompt_ids, abc_ids = None, [], []
        if o.get("score"):
            score = o["score"] + "\n</abc>"
            abc_prompt_ids = self.encode(chat + plan + "\n<abc>\n")
            abc_ids = self.encode(score)
            abc = o["score"] + "\n"
            music_prefix = self.encode(chat + plan + "\n<abc>\n" + score + "\n\n")
        elif o["abc"]:
            abc_prompt_ids = self.encode(chat + plan + "\n<abc>\n")
            on_stage("abc")
            result = self.sample("abc", abc_prompt_ids, [], seed=seed, limit=p.ABC_TOKENS, recipe=sampling["abc"],
                                 cancelled=cancelled, on_token=on_token)
            timed("abc", result)
            abc_ids = result.ids
            score = self.decode(abc_ids)
            if result.reason == "</abc>" and "</abc>" in score and not score.endswith("</abc>"):
                score = score[:score.index("</abc>") + len("</abc>")]
                abc_ids = self.encode(score)
            if result.reason != "</abc>" or not score.endswith("</abc>"):
                complete = p.completed_abc_prefix(score)
                if complete:
                    warnings.append("The ABC score was not closed; its complete bars were kept")
                    score = complete + "\n</abc>"
                    abc_ids = self.encode(score)
                else:
                    warnings.append("The ABC score has no complete bar; music was written without a score")
                    score = None
            if score is None:
                abc_prompt_ids, abc_ids = [], []
                music_prefix = self.encode(p.chat_for(o["caption"], o["lyrics"], False) + plan + "\n\n")
            else:
                abc = score.removesuffix("</abc>")
                music_prefix = self.encode(chat + plan + "\n<abc>\n" + score + "\n\n")
        else:
            music_prefix = self.encode(chat + plan + "\n\n")
        on_stage("music")
        result = self.sample("music", music_prefix, [], seed=seed + 1, limit=music_limit, recipe=sampling["music"],
                             cancelled=cancelled, on_token=on_token)
        timed("music", result)
        music_tokens = p.raw_music_tokens(result.ids, self.first, self.last)
        if not music_tokens:
            raise ValueError("The ACE Music language model emitted no music tokens")
        if result.reason == "context":
            warnings.append(f"The music stage reached the {self.context}-token context limit")
        return SongPlan(chat=chat, plan=plan, metadata=meta, condition=condition, abc=abc,
                        abc_prompt_ids=abc_prompt_ids, abc_ids=abc_ids, music_prefix_ids=music_prefix,
                        music_ids=result.ids, music_tokens=music_tokens, attempts=attempt + 1,
                        warnings=warnings, timings=timings)

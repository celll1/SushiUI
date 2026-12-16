"""ACE Music V1 Flash audio generation dispatch."""
import random


class AceMusicMixin:
    @staticmethod
    def _ace_music_resolve_lora_path(raw_path):
        from core.extensions.lora_manager import lora_manager
        return lora_manager._resolve_lora_path(raw_path)

    @staticmethod
    def _ace_music_lora_warn(message, code):
        try:
            from api.generation_status import add_warning
            add_warning(message, code=code)
        except Exception:
            pass

    @staticmethod
    def _ace_music_prepare_lora_file(file):
        from core.adapters import AdapterIncompatible
        from core.models.ace_music.ace_music_lora import group_lora_tensors, normalize_stages
        declared = str(file.metadata.get("model_type") or file.metadata.get("modelspec.architecture") or "").lower()
        if declared and declared != "ace_music":
            raise AdapterIncompatible(
                f"ACE Music LoRA '{file.name}' must declare model_type='ace_music', got {declared}")
        try:
            stages = normalize_stages(str(file.metadata.get("ace_music_apply_stages") or ""))
        except ValueError as exc:
            raise AdapterIncompatible(f"ACE Music LoRA '{file.name}': {exc}") from exc
        grouped = group_lora_tensors(file.tensors)
        if not grouped:
            raise AdapterIncompatible(f"ACE Music LoRA '{file.name}' has no recognized complete branches")
        return {"stages": stages, "grouped": grouped}

    @staticmethod
    def _ace_music_declared_branches(tensors, _components):
        from core.adapters.groups import declared_groups
        from core.models.ace_music.ace_music_lora import STEM_PREFIX
        return len(declared_groups(tensors, lambda stem: stem if stem.startswith(STEM_PREFIX) else None))

    @property
    def _ace_music_lora_session(self):
        session = getattr(self, "_ace_music_lora_session_instance", None)
        if session is None:
            from core.adapters import AdapterSession
            session = AdapterSession(
                resolve_path=self._ace_music_resolve_lora_path, warn=self._ace_music_lora_warn,
                architecture="ace_music", label="ACE Music LoRA",
                prepare_file=self._ace_music_prepare_lora_file,
                count_declared_branches=self._ace_music_declared_branches)
            self._ace_music_lora_session_instance = session
        return session

    @staticmethod
    def _ace_music_build_lora_branch(request):
        from core.adapters import PreparedBranch, SHAPE_MISMATCH, build_adapter_branch, lora_branch_dtype
        from core.models.ace_music.ace_music_lora import lora_stem
        group = request.prepared["grouped"].get(lora_stem(request.module_path))
        if group is None:
            return None
        alpha = request.file.metadata.get("lora_alpha")
        branch = build_adapter_branch(
            request.base, group, metadata_alpha=float(alpha) if alpha else None,
            lora_dtype=lora_branch_dtype(request.base), lora_name=request.module_path)
        if branch is SHAPE_MISMATCH:
            return branch
        return PreparedBranch(branch, request.file.strength)

    def _ace_music_lm_component(self):
        from core.adapters import AdapterComponent
        from core.models.ace_music.ace_music_lora import iter_ace_music_lora_targets

        def targets(lm):
            for target in iter_ace_music_lora_targets(lm, {"attention": True, "mlp": True}):
                yield target.parent, target.attr, target.path

        return AdapterComponent(name="lm", module=(self.ace_music_components or {}).get("lm"), kind="unet",
                                iter_targets=targets, build_branch=self._ace_music_build_lora_branch)

    def _prepare_ace_music_loras(self, configs, loop_depth):
        """Read and check every selected file before the language model moves to the device."""
        session = self._ace_music_lora_session
        session.unload([self._ace_music_lm_component()])
        files = session.parse(configs or [])
        for file in files:
            session.prepare(file)
            trained = str(file.metadata.get("ace_music_loop_depth") or "")
            if trained.isdigit() and int(trained) != int(loop_depth):
                self._ace_music_lora_warn(
                    f"ACE Music LoRA '{file.name}' was trained at loop depth {trained}; "
                    f"this generation uses {int(loop_depth)}", "ace_music_lora_loop_depth")
        return files

    def _set_ace_music_adapter_stage(self, files, stage):
        """Install exactly the files whose stages include ``stage``; ``None`` unloads every file."""
        session = self._ace_music_lora_session
        component = self._ace_music_lm_component()
        session.unload([component])
        selected = [file for file in files if stage is not None and stage in session.prepare(file)["stages"]]
        if not selected:
            return 0
        return session.load(selected, [component]).applied

    def _generate_txt2aud_ace_music(self, params, progress_callback=None, step_callback=None):
        from core.inference.cancellation import raise_if_cancelled
        from core.models.ace_music.pipeline import generate
        from core.models.ace_music.vendor.protocol import LanguageUnavailable
        if not self.ace_music_components:
            raise ValueError("Load the ACE Music V1 Flash release directory before generating music")
        seed = params.get("seed")
        seed = random.randrange(2**32) if seed is None or int(seed) < 0 else int(seed)

        def cancelled():
            raise_if_cancelled()
            return False

        bands = {"plan": (0, 500), "abc": (500, 1500), "music": (2000, 5500), "dit": (7500, 2000),
                 "decode": (9500, 500)}

        def progress(stage, n, total):
            if progress_callback:
                start, width = bands[stage]
                progress_callback(start + int(width * min(n, total) / max(total, 1)), 10000)

        self._ace_music_check_score(params.get("ace_music_score"))
        lora_files = self._prepare_ace_music_loras(params.get("loras") or [], params["ace_music_loop_depth"])
        overlay = self.ace_music_components.get("lm_overlay")
        if overlay is not None and overlay.loop_depth.isdigit() and \
                int(overlay.loop_depth) != int(params["ace_music_loop_depth"]):
            self._ace_music_lora_warn(
                f"ACE Music finetune '{overlay.name}' was trained at loop depth {overlay.loop_depth}; "
                f"this generation uses {int(params['ace_music_loop_depth'])}", "ace_music_finetune_loop_depth")
        applied = {}

        def on_stage(stage):
            count = self._set_ace_music_adapter_stage(lora_files, stage)
            if stage is not None:
                applied[stage] = count

        try:
            result = generate(self.ace_music_components, params, self.device, seed, cancelled, progress,
                              on_stage=on_stage if lora_files else None)
        except LanguageUnavailable as exc:
            from api.error_handlers import ValidationError
            raise ValidationError("ACE Music needs the lyrics language", detail=str(exc)) from exc
        finally:
            if lora_files:
                self._set_ace_music_adapter_stage(lora_files, None)
        if lora_files:
            result.effective_config["lora_modules_by_stage"] = applied
            for file in lora_files:
                stages = self._ace_music_lora_session.prepare(file)["stages"]
                if not set(stages) & set(applied):
                    self._ace_music_lora_warn(
                        f"ACE Music LoRA '{file.name}' applies to {', '.join(stages)}; "
                        f"this generation ran {', '.join(applied)}", "ace_music_lora_stage_not_run")
        finetune = result.effective_config.get("lm_finetune")
        if finetune is not None and not finetune["stages"]:
            self._ace_music_lora_warn(
                f"ACE Music finetune '{finetune['file']}' applies to {', '.join(finetune['apply_stages'])}; "
                f"this generation ran none of them", "ace_music_finetune_stage_not_run")
        return result

    def _ace_music_check_score(self, score):
        """The stripped ABC score, refused when it is longer than the score stage."""
        from core.models.ace_music.vendor.protocol import ABC_TOKENS
        score = str(score or "").strip()
        if score:
            count = len(self.ace_music_components["lm_tokenizer"].encode(score, add_special_tokens=False))
            if count > ABC_TOKENS:
                from api.error_handlers import ValidationError
                raise ValidationError("ACE Music score is too long",
                                      detail=f"The score has {count} tokens; the score stage holds {ABC_TOKENS}.")
        return score

    def _ace_music_edit(self, params, reference_audio, progress_callback, run):
        """Load the song's sidecar and audio, then run one edit with the request's seed."""
        import soundfile as sf
        from api.error_handlers import ValidationError
        from core.inference.cancellation import raise_if_cancelled
        from core.models.ace_music.artifacts import load_ace_music_sidecar
        from core.models.ace_music.loader import RELEASE_ID
        from core.models.ace_music.vendor.protocol import SAMPLE_RATE, SAMPLES_PER_FRAME
        if not self.ace_music_components:
            raise ValueError("Load the ACE Music V1 Flash release directory before editing music")
        if params.get("loras"):
            raise ValidationError(
                "ACE Music edits do not apply LoRA",
                detail="Edits run only the music stage of the language model; LoRA applies during txt2aud stages.")
        if not isinstance(reference_audio, str):
            raise ValidationError("ACE Music edits need a song generated on this server")
        self._ace_music_check_score(params.get("ace_music_edit_score"))
        try:
            artifacts = load_ace_music_sidecar(reference_audio)
        except ValueError as exc:
            raise ValidationError("ACE Music edits need the song's generation sidecar", detail=str(exc)) from exc
        if artifacts.metadata.get("model_identity", {}).get("release") != RELEASE_ID:
            raise ValidationError("The song was not generated by ACE Music V1 Flash")
        audio, rate = sf.read(reference_audio, dtype="float32", always_2d=True)
        if rate != SAMPLE_RATE or audio.shape[1] != 2 or len(audio) != len(artifacts.music_tokens) * SAMPLES_PER_FRAME:
            raise ValidationError("The audio file does not match its ACE Music sidecar")
        seed = params.get("seed")
        seed = random.randrange(2**32) if seed is None or int(seed) < 0 else int(seed)

        def cancelled():
            raise_if_cancelled()
            return False

        bands = {"music": (0, 6000), "dit": (6000, 3500), "decode": (9500, 500)}

        def progress(stage, n, total):
            if progress_callback:
                start, width = bands[stage]
                progress_callback(start + int(width * min(n, total) / max(total, 1)), 10000)

        try:
            result = run(self.ace_music_components, artifacts, audio, seed, self.device, cancelled, progress)
        except ValueError as exc:
            raise ValidationError("ACE Music edit refused", detail=str(exc)) from exc
        if result.effective_config["edit"].get("lm_reason") == "context":
            self._ace_music_lora_warn("The music stage reached the 24576-token context limit",
                                      "ace_music_language_model")
        return result

    @staticmethod
    def _ace_music_guide(params, artifacts):
        """The edit's DiT guide from the request (None at strength 0): the edited song's latents, or those of the
        gallery song the route resolved into ``_ace_music_guide_path``."""
        from core.models.ace_music import edit
        from core.models.ace_music.artifacts import load_ace_music_sidecar
        path = params.get("_ace_music_guide_path")
        latents = None
        if params.get("ace_music_guide_strength"):
            latents = load_ace_music_sidecar(path).latents if path else artifacts.latents
        return edit.guide_spec(latents, params.get("ace_music_guide_start_sec"),
                               params.get("ace_music_guide_strength"), params.get("ace_music_guide_span"),
                               other_song=bool(path), seconds=params.get("ace_music_guide_seconds"))

    def _generate_aud2aud_ace_music(self, params, reference_audio, progress_callback=None):
        from api.error_handlers import ValidationError
        from core.models.ace_music import edit
        if params.get("mode") != "repaint":
            raise ValidationError(
                "ACE Music V1 Flash has no audio cover",
                detail="The release ships no audio encoder; a cover comes from an ABC score through "
                       "/generate/txt2aud with ace_music_score.")
        mode = params.get("ace_music_repaint_mode")
        if mode not in edit.REPAINT_MODES:
            raise ValidationError(f"ace_music_repaint_mode must be one of {list(edit.REPAINT_MODES)}")
        start, end = float(params["repaint_start"]), float(params["repaint_end"])
        score = str(params.get("ace_music_edit_score") or "").strip()
        lyrics = str(params.get("ace_music_edit_lyrics") or "").strip()
        reference = float(params.get("ace_music_reference_strength") or 0.0)
        reference_start = params.get("ace_music_reference_start_sec")
        reference_seconds = params.get("ace_music_reference_seconds")
        strength = params.get("ace_music_rerender_strength")
        strength = 1.0 if strength is None else float(strength)
        if mode == "rerender":
            if score or lyrics or reference or reference_start is not None or reference_seconds is not None:
                raise ValidationError(
                    "ace_music_edit_score, ace_music_edit_lyrics and the reference fields apply to retake and "
                    "rearrange",
                    detail="A re-render keeps the music tokens; ace_music_rerender_strength sets how much of it is "
                           "redrawn.")
            run = lambda c, a, audio, seed, device, cancelled, progress: edit.rerender_range(
                c, a, audio, start, end, seed, device, cancelled, progress, strength=strength,
                guide=self._ace_music_guide(params, a), render_mode=params.get("ace_music_render_mode"))
        else:
            if strength != 1.0:
                raise ValidationError("ace_music_rerender_strength applies to rerender",
                                      detail="Retake and rearrange write new music tokens, which the DiT draws from "
                                             "noise.")
            if mode == "rearrange":
                run = lambda c, a, audio, seed, device, cancelled, progress: edit.rearrange(
                    c, a, audio, start, end, seed, device, cancelled, progress, score=score,
                    reference_strength=reference, reference_start=reference_start,
                    reference_seconds=reference_seconds, guide=self._ace_music_guide(params, a),
                    render_mode=params.get("ace_music_render_mode"), lyrics=lyrics)
            else:
                run = lambda c, a, audio, seed, device, cancelled, progress: edit.retake(
                    c, a, audio, start, seed, device, cancelled, progress,
                    end_allowance=params["ace_music_end_allowance_sec"], end_fade=params["ace_music_end_fade_sec"],
                    score=score, reference_strength=reference, reference_start=reference_start,
                    reference_seconds=reference_seconds, guide=self._ace_music_guide(params, a),
                    render_mode=params.get("ace_music_render_mode"), lyrics=lyrics)
        return self._ace_music_edit(params, reference_audio, progress_callback, run)

    def _generate_audoutpaint_ace_music(self, params, reference_audio, progress_callback=None):
        from api.error_handlers import ValidationError
        from core.models.ace_music import edit
        placement = params.get("placement")
        if placement not in ("extend_forward", "extend_backward"):
            raise ValidationError(
                "ACE Music V1 Flash extends songs forward or prepends an intro",
                detail="placement must be 'extend_forward' or 'extend_backward'.")
        seconds = float(params.get("extend_duration_sec") or 0)
        if seconds <= 0:
            raise ValidationError("extend_duration_sec must be positive")
        score = str(params.get("ace_music_edit_score") or "").strip()
        lyrics = str(params.get("ace_music_edit_lyrics") or "").strip()
        reference = float(params.get("ace_music_reference_strength") or 0.0)
        reference_start = params.get("ace_music_reference_start_sec")
        reference_seconds = params.get("ace_music_reference_seconds")
        if placement == "extend_backward":
            if (score or lyrics or reference or reference_start is not None or reference_seconds is not None
                    or params.get("ace_music_guide_strength")
                    or params.get("ace_music_guide_start_sec") is not None
                    or params.get("ace_music_guide_seconds") is not None
                    or params.get("ace_music_guide_image_id") is not None):
                raise ValidationError(
                    "ace_music_edit_score, ace_music_edit_lyrics, the reference and the guide fields apply to "
                    "retake, rearrange and extend forward",
                    detail="An intro is sampled before the song and scored against its opening.")
            return self._ace_music_edit(
                params, reference_audio, progress_callback,
                lambda c, a, audio, seed, device, cancelled, progress: edit.extend_backward(
                    c, a, audio, seconds, seed, device, cancelled, progress,
                    candidates=params["ace_music_prepend_candidates"],
                    score_sec=params["ace_music_prepend_score_sec"],
                    transition_sec=params["ace_music_prepend_transition_sec"],
                    intro_tag=params["ace_music_prepend_intro_tag"]))
        result = self._ace_music_edit(
            params, reference_audio, progress_callback,
            lambda c, a, audio, seed, device, cancelled, progress: edit.extend_forward(
                c, a, audio, seconds, seed, device, cancelled, progress,
                extend_from=params["ace_music_extend_from_sec"], end_allowance=params["ace_music_end_allowance_sec"],
                end_fade=params["ace_music_end_fade_sec"], score=score, reference_strength=reference,
                reference_start=reference_start, reference_seconds=reference_seconds,
                guide=self._ace_music_guide(params, a), render_mode=params.get("ace_music_render_mode"),
                lyrics=lyrics))
        info = result.effective_config["edit"]
        if info["join_source"] == "moved_to_ending_start":
            self._ace_music_lora_warn(
                f"The extend point {info['extend_from_sec']:g} s lies in the ending the model gave the song; the "
                f"extension resumes where that ending starts, {info['join_seconds']:g} s",
                "ace_music_extend_point_moved")
        return result

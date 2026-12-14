"""Wave 1 Verification (TG-9 / P1): Local-first intent classifiers & pipeline gating."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from aurarouter.analyzers import AnalyzerRegistry
from aurarouter.analyzers.keyword_fastpath import KeywordFastClassifier
from aurarouter.analyzers.onnx_vector import ONNXVectorAnalyzer, _WARNED_MISSING
from aurarouter.config import ConfigLoader
from aurarouter.intent_registry import IntentDefinition, IntentRegistry


class TestKeywordFastClassifier:
    """Verify deterministic zero-LLM fast-path intent classification (priority=150)."""

    def test_priority_and_id(self) -> None:
        clf = KeywordFastClassifier()
        assert clf.analyzer_id == "keyword-fastpath"
        assert clf.priority == 150

    @pytest.mark.parametrize(
        ("prompt", "expected_intent"),
        [
            ("hello!", "DIRECT"),
            ("Good morning", "DIRECT"),
            ("What is dependency injection?", "DIRECT"),
            ("Write a Python function to parse ISO timestamps", "SIMPLE_CODE"),
            ("Fix this bug in the parser helper", "SIMPLE_CODE"),
            ("Add unit tests for the token bucket", "SIMPLE_CODE"),
            ("Design a distributed microservices architecture with event sourcing", "COMPLEX_REASONING"),
            ("Review this pull request for race conditions", "REVIEW"),
            ("Audit the code security in auth.py", "REVIEW"),
        ],
    )
    def test_classifies_unambiguous_intents(self, prompt: str, expected_intent: str) -> None:
        clf = KeywordFastClassifier(confidence_threshold=0.85)
        result = clf.analyze(prompt)
        assert result is not None
        assert result.intent == expected_intent
        assert result.confidence >= 0.85
        assert result.analyzer_id == "keyword-fastpath"
        assert result.metadata.get("fastpath") is True

    def test_abstains_on_multi_intent_ambiguity(self) -> None:
        clf = KeywordFastClassifier()
        ambiguous = (
            "Review this code and also design a scalable distributed microservices architecture"
        )
        assert clf.analyze(ambiguous) is None

    def test_abstains_on_empty_or_below_threshold(self) -> None:
        clf = KeywordFastClassifier(confidence_threshold=0.99)
        assert clf.analyze("") is None
        assert clf.analyze("   ") is None
        assert clf.analyze("Write a Python function to reverse a list") is None

    def test_respects_config_keyword_fastpath_disabled(self) -> None:
        cfg = ConfigLoader(allow_missing=True)
        cfg.config = {
            "system": {
                "analyzer_pipeline": {
                    "keyword_fastpath_enabled": False,
                }
            }
        }
        clf = KeywordFastClassifier(config=cfg)
        assert clf.supports("hello") is False
        assert clf.analyze("hello") is None


class TestPipelineEnablementAndAutoRegistration:
    """Verify ConfigLoader.is_analyzer_pipeline_enabled() and AnalyzerRegistry auto-wiring."""

    def test_is_analyzer_pipeline_enabled_resolution(self) -> None:
        empty_cfg = ConfigLoader(allow_missing=True)
        empty_cfg.config = {}
        assert empty_cfg.is_analyzer_pipeline_enabled() is False

        active_cfg = ConfigLoader(allow_missing=True)
        active_cfg.config = {"system": {"active_analyzer": "aurarouter-default"}}
        assert active_cfg.is_analyzer_pipeline_enabled() is True

        explicit_off = ConfigLoader(allow_missing=True)
        explicit_off.config = {
            "system": {
                "active_analyzer": "aurarouter-default",
                "analyzer_pipeline": {"enabled": False},
            }
        }
        assert explicit_off.is_analyzer_pipeline_enabled() is False

        explicit_on = ConfigLoader(allow_missing=True)
        explicit_on.config = {"system": {"analyzer_pipeline": {"enabled": True}}}
        assert explicit_on.is_analyzer_pipeline_enabled() is True

    def test_build_pipeline_auto_registers_keyword_and_onnx_without_catalog_yaml(self) -> None:
        cfg = ConfigLoader(allow_missing=True)
        cfg.config = {"models": {}, "roles": {}}
        intent_reg = IntentRegistry()
        registry = AnalyzerRegistry(cfg)

        pipeline = registry.build_pipeline(fabric=None, intent_registry=intent_reg)
        registered_ids = {a.analyzer_id for a in registry.all()}
        assert "keyword-fastpath" in registered_ids
        assert "onnx-vector" in registered_ids

        # Stage 2 classifiers must run in descending priority order: 150 -> 100
        priorities = [c.priority for c in pipeline._classifiers]
        assert priorities == sorted(priorities, reverse=True)
        assert priorities[0] == 150
        assert priorities[1] == 100

    def test_intent_registry_deterministic_choice_ordering(self) -> None:
        reg = IntentRegistry()
        reg.register(
            IntentDefinition(
                name="zeta_custom",
                description="Zeta custom intent",
                target_role="coding",
                source="custom-plugin",
                priority=10,
            )
        )
        reg.register(
            IntentDefinition(
                name="alpha_custom",
                description="Alpha custom intent",
                target_role="reasoning",
                source="custom-plugin",
                priority=10,
            )
        )
        choices_text = reg.build_classifier_choices()
        names_in_order = [
            line.split(":", 1)[0].removeprefix("- ").strip()
            for line in choices_text.splitlines()
            if line.startswith("- ")
        ]
        builtin_names = sorted(d.name for d in IntentRegistry.BUILTIN_INTENTS)
        assert names_in_order == [*builtin_names, "alpha_custom", "zeta_custom"]


class TestONNXVectorAnalyzerGuardsAndWordPiece:
    """Verify WordPiece tokenization, zero-norm/zero-margin guards, and missing-onnxruntime fallback."""

    @pytest.fixture(autouse=True)
    def _ensure_real_numpy_in_sys_modules(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys

        monkeypatch.setitem(sys.modules, "numpy", np)

    def test_wordpiece_punctuation_and_subword_matching(self, tmp_path: Path) -> None:
        tok_file = tmp_path / "tokenizer.json"
        vocab = {
            "[UNK]": 0,
            "[CLS]": 101,
            "[SEP]": 102,
            "refactor": 10,
            "micro": 11,
            "##service": 12,
            "##s": 13,
            "auth": 14,
            "##entication": 15,
            "!": 16,
        }
        tok_file.write_text(json.dumps({"model": {"vocab": vocab}}), encoding="utf-8")

        analyzer = ONNXVectorAnalyzer(
            intent_registry=IntentRegistry(),
            tokenizer_path=str(tok_file),
            max_sequence_length=32,
        )
        analyzer._load_tokenizer()

        tokens = analyzer._wordpiece_tokenize(
            "Refactor microservices authentication unknownword!"
        )
        assert tokens == [
            "refactor",
            "micro",
            "##service",
            "##s",
            "auth",
            "##entication",
            "[UNK]",
            "!",
        ]
        input_ids, mask = analyzer._tokenize("Refactor microservices!")
        assert input_ids.shape == mask.shape
        assert int(input_ids[0, 0]) == 101
        assert int(input_ids[0, -1]) == 102

    def test_zero_norm_embedding_and_zero_margin_threshold_guards(self) -> None:
        reg = IntentRegistry()
        analyzer = ONNXVectorAnalyzer(
            intent_registry=reg,
            similarity_threshold=-1.0,
            margin_threshold=0.0,
        )
        analyzer._loaded = True

        # Mock ONNX session requiring token_type_ids and returning all-zero hidden states
        mock_session = MagicMock()
        in_ids = MagicMock()
        in_ids.name = "input_ids"
        in_mask = MagicMock()
        in_mask.name = "attention_mask"
        in_tt = MagicMock()
        in_tt.name = "token_type_ids"
        mock_session.get_inputs.return_value = [in_ids, in_mask, in_tt]
        mock_session.run.side_effect = lambda _out, feed: [
            np.zeros((1, feed["input_ids"].shape[1], 8), dtype=np.float32)
        ]

        analyzer._session = mock_session
        analyzer._input_names = {"input_ids", "attention_mask", "token_type_ids"}

        # Zero-norm output must not produce NaN or ZeroDivisionError
        zero_vec = analyzer._embed("test zero norm")
        assert zero_vec is not None
        assert np.all(np.isfinite(zero_vec))
        assert float(np.linalg.norm(zero_vec)) == 0.0

        # Verify token_type_ids was supplied to session.run
        _, passed_feed = mock_session.run.call_args.args
        assert "token_type_ids" in passed_feed

        # Now test margin_threshold=0.0 with non-zero unit embeddings
        analyzer._build_intent_matrix()
        # Even with all-zero intent matrix rows, norms are guarded via np.maximum(norms, 1e-9)
        assert analyzer._intent_matrix is not None
        assert np.all(np.isfinite(analyzer._intent_matrix))

        # Inject distinct unit embeddings with tiny margin and margin_threshold=0.0
        n_intents = len(analyzer._intent_names)
        mat = np.zeros((n_intents, 8), dtype=np.float32)
        mat[0, 0] = 1.0
        mat[1, 0] = 0.99
        mat[1, 1] = float(np.sqrt(max(0.0, 1.0 - 0.99**2)))
        analyzer._intent_matrix = mat

        mock_session.run.side_effect = lambda _out, feed: [
            np.tile(
                np.array([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
                (1, feed["input_ids"].shape[1], 1),
            )
        ]
        res = analyzer.analyze("Write code")
        assert res is not None
        assert 0.0 <= res.confidence <= 1.0
        assert np.isfinite(res.confidence)

    def test_missing_onnxruntime_degrades_gracefully(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins

        real_import = builtins.__import__

        def _blocked_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "onnxruntime":
                raise ImportError("onnxruntime intentionally unavailable")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _blocked_import)
        _WARNED_MISSING.discard("onnxruntime")

        analyzer = ONNXVectorAnalyzer(intent_registry=IntentRegistry())
        assert analyzer.supports("hello") is False
        assert analyzer.analyze("hello") is None
        assert "onnxruntime" in _WARNED_MISSING

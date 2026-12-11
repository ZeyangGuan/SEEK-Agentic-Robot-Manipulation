import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from seek.policy import gateway_limit
from seek.policy.model_gateway import ModelGateway, RequestTransportError
from tools.review_transport import send_review


class GatewayLimitTest(unittest.TestCase):
    def test_success_clears_the_current_request_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "episode_1"
            for status in (502, 400, 503):
                with self.assertRaises(RequestTransportError):
                    gateway_limit.run(episode, "action", b"body",
                        Mock(side_effect=RequestTransportError(f"HTTP {status}; error")))
            counter, = (episode / ".gateway_counts").glob("*.json")
            self.assertEqual(json.loads(counter.read_text())["failures"], 2)
            self.assertEqual(gateway_limit.run(episode, "action", b"body", lambda: 42), 42)
            self.assertFalse(counter.exists())
            self.assertEqual(gateway_limit.gateway_error(RequestTransportError("HTTP 429", retryable=True)),
                             ("http_429", 429))
            self.assertEqual(gateway_limit.gateway_error(TimeoutError()), ("TimeoutError", None))

    def test_restarted_actor_keeps_failure_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "episode_1"
            dispatch = Mock(side_effect=RequestTransportError("HTTP 502; bad gateway", retryable=True))

            def actor(attempt):
                gateway = ModelGateway.__new__(ModelGateway)
                folder = episode / attempt / "trace"
                folder.mkdir(parents=True, exist_ok=True)
                gateway.budget = lambda: Mock(folder=folder)
                gateway._trace_reasoning = Mock()
                gateway._attempt = dispatch
                gateway._final = Mock(return_value=True)
                return gateway

            first = actor("attempt_01")
            for _ in range(31):
                with self.assertRaises(RequestTransportError):
                    first.send({"input": []}, turn=3)
            second = actor("attempt_02")
            for _ in range(18):
                with self.assertRaises(RequestTransportError):
                    second.send({"input": ["restarted"]}, turn=3)
            with self.assertRaises(gateway_limit.GatewayHold):
                second.send({"input": ["restarted"]}, turn=3)
            with self.assertRaises(gateway_limit.GatewayHold):
                actor("attempt_03").send({"input": []}, turn=1)
            self.assertEqual(dispatch.call_count, 50)
            self.assertEqual(json.loads((episode / "gateway_hold.json").read_text())["failures"], 50)

    def test_restarted_review_does_not_dispatch_after_hold(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"SEEK_RESILIENT_TRANSPORT": "1"}):
            folder = Path(tmp) / "review_1"
            response = Mock(status_code=503, headers={}, text="gateway unavailable")
            with patch("requests.post") as post, patch("seek.policy.transport_retry.time.sleep"):
                post.return_value.__enter__.return_value = response
                for i in range(2):
                    attempt = folder / f"attempt_{i}"
                    attempt.mkdir(parents=True)
                    with self.assertRaises(gateway_limit.GatewayHold):
                        send_review("https://example.invalid", "test", {"input": []}, {}, attempt)
                self.assertEqual(post.call_count, 50)
                self.assertEqual(json.loads((folder / "attempt_0" / "receipt.json").read_text())["failed_requests"], 50)
                self.assertFalse((folder / "attempt_1" / "receipt.json").exists())
            other = Path(tmp) / "episode_2"
            self.assertEqual(gateway_limit.run(other, "action", b"a", lambda: 1), 1)

    def test_visual_grounding_respects_hold_across_calls(self):
        from seek.policy.unified_vision import UnifiedVision
        with tempfile.TemporaryDirectory() as tmp:
            vision = UnifiedVision.__new__(UnifiedVision)
            vision.folder = Path(tmp) / "episode_1"
            vision.camera = "cam_head"
            vision._ground_once = Mock(side_effect=RuntimeError("Perception HTTP 500"))
            for _ in range(49):
                self.assertFalse(vision.ground({"step": 7}))
            for _ in range(2):
                with self.assertRaises(gateway_limit.GatewayHold):
                    vision.ground({"step": 7})
            self.assertEqual(vision._ground_once.call_count, 50)

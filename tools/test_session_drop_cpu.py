#!/usr/bin/env python3
"""CPU-only unit tests for ephemeral requests, session drop endpoints, and SessionStore::drop_ckpt."""
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import hive_server  # noqa: E402


CPP_STORE_TEST = r"""
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include "hive/session_store.h"

namespace fs = std::filesystem;

struct FakeImage {
  int64_t pos = 0;
  uint32_t generation = 0;
  std::vector<int32_t> tokens;
  std::vector<uint8_t> payload;
  void wait_ready() const {}
  template <class Ar> void fields(Ar& ar) {
    ar.i64(pos);
    ar.vi32(tokens);
    ar.bytes(payload);
  }
};

static std::shared_ptr<FakeImage> make_img(int64_t pos, uint8_t fill) {
  auto img = std::make_shared<FakeImage>();
  img->pos = pos;
  img->tokens.resize((size_t)pos);
  for (int64_t i = 0; i < pos; ++i) img->tokens[(size_t)i] = (int32_t)(i + 1);
  img->payload.assign(4096, fill);
  return img;
}

int main(int argc, char** argv) {
  assert(argc == 2);
  const std::string root = argv[1];
  {
    hive::store::SessionStore<FakeImage> st(root, "drop-test-v1", 64ULL << 20, 0);
    st.put_ckpt("sess-a", make_img(32, 0x11), {1.0f, 2.0f}, {}, false);
    st.put_ckpt("sess-b", make_img(48, 0x22), {3.0f, 4.0f}, {}, false);
    st.drain();
    assert(st.has_ckpt("sess-a"));
    assert(st.has_ckpt("sess-b"));
    const size_t bytes_both = st.stats()["bytes"].get<size_t>();
    assert(bytes_both > 0);

    // Dropping sess-a removes its checkpoint and unreferenced pack while preserving sess-b.
    assert(st.drop_ckpt("sess-a"));
    assert(!st.has_ckpt("sess-a"));
    assert(st.has_ckpt("sess-b"));
    assert(!st.drop_ckpt("sess-a"));
    assert(!st.drop_ckpt("nonexistent"));

    auto loaded_b = st.load_ckpt("sess-b");
    assert(loaded_b && loaded_b->image && loaded_b->image->pos == 48);
    assert(!st.load_ckpt("sess-a"));

    // Drop sess-b too: disk bytes should return to 0.
    assert(st.drop_ckpt("sess-b"));
    assert(!st.has_ckpt("sess-b"));
    assert(st.stats()["bytes"].get<size_t>() == 0);
  }
  printf("session_store_drop_ckpt: PASS\n");
  return 0;
}
"""


class SessionDropServerTests(unittest.TestCase):
    def test_conversation_key_extracts_json_session_id(self):
        body = {
            "user": json.dumps({
                "device_id": "abc123",
                "account_uuid": "",
                "session_id": "683eb64d-7149-494e-adba-cbe25e0c3695",
                "cc_entrypoint": "sdk-cli",
            })
        }
        self.assertEqual(
            hive_server.conversation_key(body),
            "683eb64d-7149-494e-adba-cbe25e0c3695",
        )
        # Plain string user stays intact
        self.assertEqual(hive_server.conversation_key({"user": "plain-user-1"}), "plain-user-1")
        # Explicit prompt_cache_key still takes precedence over user
        body2 = dict(body, prompt_cache_key="room-key-1")
        self.assertEqual(hive_server.conversation_key(body2), "room-key-1")

    def test_is_ephemeral_request(self):
        class _Req:
            def __init__(self, headers):
                self.headers = headers

        self.assertFalse(hive_server.is_ephemeral_request({}, _Req({})))
        self.assertFalse(hive_server.is_ephemeral_request({"store": True}, _Req({})))
        self.assertTrue(hive_server.is_ephemeral_request({"store": False}, _Req({})))
        self.assertTrue(hive_server.is_ephemeral_request({}, _Req({"x-hive-ephemeral": "1"})))
        self.assertTrue(hive_server.is_ephemeral_request({}, _Req({"x-hive-ephemeral": "true"})))
        self.assertFalse(hive_server.is_ephemeral_request({}, _Req({"x-hive-ephemeral": "0"})))

    def test_conv_sessions_pop_and_drop_endpoint(self):
        cs = hive_server.CONV_SESSIONS
        cs.note("conv-drop-1", "1111222233334444")
        cs.note("conv-drop-2", "5555666677778888")
        self.assertEqual(cs.get("conv-drop-1"), "1111222233334444")

        mock_ctrl = AsyncMock(return_value={"ok": True, "dropped": 2, "vram": 2, "ram": 0, "disk": 0, "deferred": 0})
        with patch.object(hive_server, "DAEMON", SimpleNamespace(control=mock_ctrl)):
            res = asyncio.run(
                hive_server._drop_sessions(["conv-drop-1", "deadbeefcafebabe"], ["5555666677778888"], disk=True)
            )

        self.assertTrue(res["ok"])
        self.assertEqual(res["dropped"], 2)
        self.assertIsNone(cs.get("conv-drop-1"))
        self.assertIsNone(cs.get("conv-drop-2"))
        mock_ctrl.assert_awaited_once()
        args, kwargs = mock_ctrl.await_args
        self.assertEqual(args[0], "drop")
        self.assertEqual(kwargs["sessions"], ["1111222233334444", "5555666677778888", "deadbeefcafebabe"])
        self.assertTrue(kwargs["disk"])

    def test_drop_unknown_key_is_noop(self):
        mock_ctrl = AsyncMock()
        with patch.object(hive_server, "DAEMON", SimpleNamespace(control=mock_ctrl)):
            res = asyncio.run(hive_server._drop_sessions(["nonexistent-key"], [], disk=True))
        self.assertTrue(res["ok"])
        self.assertEqual(res["dropped"], 0)
        self.assertEqual(res["sessions"], [])
        mock_ctrl.assert_not_awaited()

    def test_ephemeral_skips_lead_snapshot_contract(self):
        hived_src = (ROOT / "engine" / "src" / "hived.cpp").read_text(encoding="utf-8")
        self.assertIn(
            'if (prefix_share && !A->ephemeral && !fake_head && (!has_images || image_ckpt) && q.contains("lead")',
            hived_src,
            "hived.cpp must guard lead boundary snapshots with !A->ephemeral",
        )
        srv_src = (ROOT / "server" / "hive_server.py").read_text(encoding="utf-8")
        self.assertIn(
            '**({"lead": lead_at} if not ephemeral and hints and lead_at and env_on("HIVE_PREFIX_LEAD") else {})',
            srv_src,
            "hive_server.py must not send lead on ephemeral requests",
        )

    def test_session_store_drop_ckpt_cpp(self):
        with tempfile.TemporaryDirectory(prefix="hive-drop-store-") as td:
            src = Path(td) / "test_drop.cpp"
            exe = Path(td) / "test_drop"
            store_dir = Path(td) / "store"
            src.write_text(CPP_STORE_TEST, encoding="utf-8")
            cmd = [
                "g++", "-std=c++20", "-O2", "-pthread",
                f"-I{ROOT / 'engine' / 'include'}",
                f"-I{ROOT / 'engine' / 'third_party'}",
                str(src), "-o", str(exe),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"compile failed:\n{r.stderr}")
            r2 = subprocess.run([str(exe), str(store_dir)], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, f"run failed:\n{r2.stdout}\n{r2.stderr}")
            self.assertIn("PASS", r2.stdout)


if __name__ == "__main__":
    unittest.main()

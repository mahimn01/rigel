"""The command line against PyTorch in 32 bits on the CPU, with a tiny random model: `write`, `choose` and `score` must give
what the model really says, line by line and in the order of the input. Read-only apart from a temporary folder."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rigel.chat import find
from tests.make_reference import need
from tests.tiny import build

LINES = [
    {"id": "a", "prompt": "The Grand River starts near Dundalk and flows south to", "ending": " Lake Erie, past Guelph."},
    {"id": "b", "messages": [{"role": "user", "content": "Name the seasons."}], "ending": "Spring"},
    {"id": "c", "prompt": "Water boils at a lower temperature on a mountain. " * 30, "ending": " Why?", "most": 3},
    {"id": "d", "prompt": "1, 2, 3,", "ending": " 4, 5, 6, 7, 8, 9, 10"},
]


def test_find(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    model = tmp_path / "models--some--model"
    (model / "snapshots/aaa").mkdir(parents=True)
    assert find("some/model") == model / "snapshots/aaa" and find(tmp_path) == tmp_path  # a folder is taken as it is
    (model / "snapshots/bbb").mkdir()
    for name, words in (("some/model", "aaa, bbb"), ("some/other", "neither")):
        with pytest.raises(FileNotFoundError, match=words):
            find(name)
    (model / "refs").mkdir()
    (model / "refs/main").write_text("bbb")
    assert find("some/model") == model / "snapshots/bbb"


def rigel(folder: Path, *words: str) -> list[dict]:
    done = subprocess.run([sys.executable, "-m", "rigel", words[0], "--model", str(folder), "--exact", *words[1:]],
                          input="\n".join(map(json.dumps, LINES)), capture_output=True, text=True, timeout=100)
    assert done.returncode == 0, done.stderr
    return [json.loads(line) for line in done.stdout.splitlines()]


@pytest.mark.parametrize("like", ["0.8B", "granite"])
def test_cli(like: str, tmp_path: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = build(tmp_path, need(like))
    model, tok = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32), AutoTokenizer.from_pretrained(folder)
    texts = [line["prompt"] if "prompt" in line else tok.apply_chat_template(line["messages"], tokenize=False, add_generation_prompt=True) for line in LINES]
    prompts = [tok.encode(text, add_special_tokens=False) for text in texts]

    def logs(start: list[int], rest: list[int]) -> np.ndarray:
        """Log-probabilities of all words at the places where `rest` stands after `start`."""
        with torch.inference_mode():
            return torch.log_softmax(model(torch.tensor([start + rest])).logits[0, len(start) - 1 :], -1).numpy()

    words = [" A", " B", " yes"]
    numbers = [tok.encode(w, add_special_tokens=False)[0] for w in words]
    chosen, scored, written = rigel(folder, "choose", "--words", *words), rigel(folder, "score"), rigel(folder, "write", "--most", "12", "--logs")
    assert [line["id"] for line in chosen] == [line["id"] for line in scored] == [line["id"] for line in written] == ["a", "b", "c", "d"]
    off = []
    for line, prompt, c, s, w in zip(LINES, prompts, chosen, scored, written):
        want = logs(prompt, [])[0]
        off += [abs(c["words"][word]["log"] - want[n]) for word, n in zip(words, numbers)]
        assert c["best"] == words[int(np.argmax(want[numbers]))]
        ending = tok.encode(line["ending"], add_special_tokens=False)
        want = logs(prompt, ending)[np.arange(len(ending)), ending]
        assert len(s["logs"]) == len(ending) and s["log"] == pytest.approx(sum(s["logs"]))
        off += list(np.abs(np.array(s["logs"]) - want))
        assert w["tokens"] == line.get("most", 12) and w["finish"] == "length" and len(w["logs"]) == w["tokens"]
        # A written text is judged with its own words read back in, if they give the same tokens again.
        again = tok.encode(w["text"], add_special_tokens=False)
        if len(again) == w["tokens"]:
            table = logs(prompt, again)[:-1]
            gaps = table.max(-1) - table[np.arange(len(again)), again]
            assert gaps.max() < 0.01  # the best word, or as good as the best
            entropy = -(np.exp(table) * table).sum(-1)
            off += list(np.abs(np.array(w["logs"])[:, 1] - entropy))
    print(f"{like}: {len(off)} numbers off by {np.mean(off):.4f} on average and {np.max(off):.4f} at most")
    assert max(off) < 0.05

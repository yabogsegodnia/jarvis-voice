"""Конвертер голоса RVC — отдельный процесс в .rvc-venv (Python 3.10: fairseq не ставится на 3.14).

Протокол по stdin/stdout: кадр = 4 байта длины (little-endian) + PCM int16 моно 24 кГц.
На каждый входной кадр — один выходной кадр той же частоты. Пустой кадр — выход.
Запуск: .rvc-venv/bin/python -I jarvis/rvc_worker.py <model.pth> [index] [pitch] [index_rate] [gate_db]
gate_db > 0 — шумовой гейт: где вход тише пика на gate_db дБ, выход глушится (модель шипит в паузах).
"""
import os
import struct
import sys

# протокол идёт по настоящему stdout, а всё, что печатают fairseq/rvc, — в stderr
_out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import fairseq.data.dictionary  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

# hubert_base.pt хранит словарь fairseq; разрешаем только этот класс, weights_only остаётся включён
torch.serialization.add_safe_globals([fairseq.data.dictionary.Dictionary])
torch.set_num_threads(int(os.environ.get("RVC_THREADS", "4")))

from rvc_python.infer import RVCInference  # noqa: E402
from rvc_python.modules.vc.utils import load_hubert  # noqa: E402

RATE = 24000
FRAME = 240  # 10 мс


def gate(src: np.ndarray, out: np.ndarray, db: float) -> np.ndarray:
    """Глушит выход там, где во входе тишина; усиление сглажено, чтобы не щёлкало."""
    n = min(len(src), len(out)) // FRAME
    if n < 3:
        return out
    rms = np.sqrt(np.mean(src[: n * FRAME].reshape(n, FRAME) ** 2, axis=1)) + 1e-9
    level = 20 * np.log10(rms / rms.max())
    g = np.clip((level + db) / 6 + 1, 0, 1)  # ниже порога — 0, переход 6 дБ
    g = np.convolve(g, np.ones(5) / 5, mode="same")  # ±20 мс
    gain = np.interp(np.arange(len(out)), np.arange(n) * FRAME + FRAME / 2, g)
    return out * gain


def main() -> None:
    model = sys.argv[1]
    index = sys.argv[2] if len(sys.argv) > 2 else ""
    pitch = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    index_rate = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    gate_db = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    r = RVCInference(device="cpu:0")
    r.load_model(model, index_path=index)
    vc = r.vc
    vc.hubert_model = load_hubert(vc.config, r.lib_dir)
    inp = sys.stdin.buffer
    _out.write(b"RDY!")
    _out.flush()
    while True:
        head = inp.read(4)
        if len(head) < 4:
            return
        n = struct.unpack("<I", head)[0]
        if n == 0:
            return
        pcm = np.frombuffer(inp.read(n), dtype=np.int16).astype(np.float32) / 32768.0
        audio = resample_poly(pcm, 2, 3).astype(np.float32)  # 24 → 16 кГц
        peak = np.abs(audio).max() / 0.95
        if peak > 1:
            audio /= peak
        out = vc.pipeline.pipeline(
            vc.hubert_model, vc.net_g, 0, audio, "", [0, 0, 0], pitch, "rmvpe", index, index_rate,
            vc.if_f0, 3, vc.tgt_sr, 0, 0.25, vc.version, 0.33, None,
        )
        g = np.gcd(RATE, vc.tgt_sr)
        res = resample_poly(out.astype(np.float32), RATE // g, vc.tgt_sr // g)
        if gate_db > 0:
            res = gate(pcm, res, gate_db)
        data = res.clip(-32768, 32767).astype(np.int16).tobytes()
        _out.write(struct.pack("<I", len(data)) + data)
        _out.flush()


if __name__ == "__main__":
    main()

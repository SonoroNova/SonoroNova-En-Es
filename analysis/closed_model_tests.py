#!/usr/bin/env python3
"""Finding 3: the four released cascades vs Gemini 3.1 Pro and GPT-4o-audio-preview
on the 97 shared items. Holm within each reference's family of eight tests."""
import numpy as np
import pandas as pd

from common import BASELINES, HERE, RECOMMENDED, add_holm_and_verdict, cascades, compare

REFERENCES = {   # name: (score file, metrics compared; Gemini is text-only, GPT-4o audio-only)
    "Gemini 3.1 Pro": ("gemini",
                       [("TTT_COMETKiwi_Score", "COMETKiwi"), ("BLASER_TTT_Score", "BLASER-T2T")]),
    "GPT-4o-audio-preview": ("gpt4o",
                             [("DNSMOS_OVRL", "DNSMOS"), ("BLASER_TTS_Score", "BLASER-T2S")]),
}


def main() -> None:
    rng = np.random.default_rng(42)
    released = {(t, s): df for t, s, df in cascades() if (t, s) in RECOMMENDED}
    rows = []
    for ref_name, (path, metrics) in REFERENCES.items():
        ref = pd.read_csv(BASELINES[path])
        for (ttt, tts), cdf in sorted(released.items()):
            for col, label in metrics:
                rows.append(dict(reference=ref_name, system=f"{ttt} x {tts}", metric=label,
                                 **compare(ref, cdf, col, rng)))
    out = add_holm_and_verdict(pd.DataFrame(rows), ["reference"])
    out.to_csv(HERE / "closed_model_tests.csv", index=False)
    pd.set_option("display.width", 240)
    print(out.drop(columns=["n_speakers", "p_raw"]).to_string(index=False))


if __name__ == "__main__":
    main()

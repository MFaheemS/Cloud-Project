#!/usr/bin/env python3
"""
Write paper/revised/main.tex from article_template.tex and the measured values.

    python src/build_article.py

<<key>> is replaced by the value of that key from src/paper_values.py, and the @...@ marks by table
rows or by the text that belongs to the result (the fixed-clock test is accepted only if the plan's
5% limit is met for both models). References are put in the order of their first citation. Values
that are not measured yet print in red. The script stops if a mark or a key is left over.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_values  # noqa: E402

HERE = Path(__file__).resolve().parents[1] / "paper" / "revised"
CONFIG = {"q15b_q4": r"1.5B Q4\_K\_M", "q15b_q8": r"1.5B Q8\_0", "l1b_q4": r"Llama 1B Q4\_K\_M", "l1b_q8": r"Llama 1B Q8\_0"}


def clock_text(V):
    """Texts for the fixed-clock test. They accept the explanation only if the limit of the plan (5%) is met."""
    v = {k: V[k][0] for k in V}
    method = (r"Both 1.5B models were also run at <<clk_levels>> fixed GPU clocks on the RTX 3050, in 40-s runs without thermal slowdown. If the lower "
              r"clock alone explains the loss, the rate at the clock that each model sustains must equal its sustained rate. This explanation was to be "
              r"accepted only if the prediction was within 5\% for both models.")
    if not all(float(v[f"clk_err.{m}"].replace("$-$", "-")) <= 5 for m in ("q15b_q4", "q15b_q8")):
        sys.exit("the fixed-clock test does not meet the limit of the plan: rewrite the clock texts")
    result = (r"At the clocks sustained after 20 minutes, <<clk_mhz.q15b_q4>>~MHz (Q4) and <<clk_mhz.q15b_q8>>~MHz (Q8), the fixed-clock runs predict "
              r"<<clk_pred.q15b_q4>> and <<clk_pred.q15b_q8>>~\tps{}, against <<ref.3050.q15b_q4>> and <<ref.3050.q15b_q8>>~\tps{} under sustained load, an "
              r"error of <<clk_err.q15b_q4>>\% and <<clk_err.q15b_q8>>\%. For Q8, the line is extended slightly below the lowest fixed clock. The lower "
              r"clock therefore explains the sustained rate of both models. The runs also show why the lead of Q4 shrinks: Q4 is <<clk_adv.high>>\% faster at "
              r"the highest clock setting (<<clk_real.high>>~MHz reached), but only <<clk_adv.low>>\% faster at <<clk_real.low>>~MHz. In Eq.~\eqref{eq:clock}, "
              r"the part of the time per token that does not scale with the GPU clock is <<clk_fixed.q15b_q4>>\% for Q4 and <<clk_fixed.q15b_q8>>\% for Q8 at "
              r"the highest clock ($R^2$ of <<clk_r2.q15b_q4>> and <<clk_r2.q15b_q8>>). The memory clock was constant, so this part fits the time to read the "
              r"weights, which is longer for the larger Q8 files. Q4 depends more on the clock and loses more when it falls.")
    discussion = (r"The fixed-clock runs explain both facts: Q4 is limited mostly by the GPU clock, and Q8 to a large part by something that does not scale with it "
                  r"(Section~\ref{sec:res-clocks}). Per token, Q4\_K\_M needs about <<clk_cycles>>\% more clock cycles than Q8\_0 in Eq.~\eqref{eq:clock}. The "
                  r"reason was not measured. Unpacking the block-quantized weights is a possible one, but it is an unverified hypothesis, and no conclusion depends on it.")
    return {"METHOD": method, "": result, "DISCUSSION": discussion,
            "ABSTRACT": "Fixed-clock runs show that the lower GPU clock explains the loss (1.5B)."}


def fill(s, V):
    v = {k: x for k, (x, _) in V.items()}
    for name, text in clock_text(V).items():
        mark = f"@@CLOCKS_{name}@@" if name else "@@CLOCKS@@"
        assert s.count(mark) == 1, mark
        s = s.replace(mark, text)

    def sustained(m):                                                        # one configuration, one number in each cell
        k, main_run = m[1], f"del_cold.{m[1]}" in v
        names = (f"runs.{k}", f"cold.{k}", f"ref.{k}", f"loss.{k}", f"loss_min.{k}", f"loss_max.{k}", f"del_cold.{k}", f"del_ref.{k}", f"clock0.{k}",
                 f"clock1.{k}", f"p0.{k}", f"p1.{k}", f"j0.{k}", f"j1.{k}", f"temp.{k}", f"slow.{k}")
        return " & ".join([m[2]] + [v[n] if main_run or not n.startswith("del_") else "n/a" for n in names]) + r" \\"

    s = re.sub(r"@s@([\w.]+)@(.+?)@s@", sustained, s)
    s = re.sub(r"@t@(\w+)@(.+?)@t@", lambda m: " & ".join([m[2]] + [v[k] for k in (
        f"x.3050.time.{m[1]}", f"x.3050.{m[1]}", f"x.3050.worst.{m[1]}", f"x.3050.in5.{m[1]}", f"x.4070.{m[1]}", f"x.both.{m[1]}", f"x.in5.{m[1]}", f"xw.{m[1]}")]) + r" \\", s)

    def runs_of(m):                                                          # the mean of the real runs, and the lowest and highest run
        keys = (f"real.{m[1]}.late", f"trace.gpt35.{m[1]}", f"trace.gpt4.{m[1]}", f"real.{m[1]}.cloud", f"finished.{m[1]}", f"p95.{m[1]}")
        return " & ".join([m[2]] + [v[k] for k in keys]) + " \\\\\n" + " & ".join([r"\enspace range"] + [v[f"{k}.span"] for k in keys]) + r" \\"

    s = re.sub(r"@p@(\w+)@(.+?)@p@", runs_of, s)
    missing = sorted({k for k in re.findall(r"<<([^<>]+)>>", s) if k not in v})
    if missing:
        sys.exit(f"no value for: {', '.join(missing)}")
    s = re.sub(r"<<([^<>]+)>>", lambda m: v[m[1]], s)
    left = re.findall(r"@@|@[stp]@|<<|>>", s)
    if left:
        sys.exit(f"marks left over: {left}")
    return s


def order_references(s):
    """thebibliography in the order of first citation."""
    text, rest = s.split("\\begin{thebibliography}", 1)
    bib, tail = rest.split("\\end{thebibliography}", 1)
    entries = {m[1]: m[0].strip() for m in re.finditer(r"\\bibitem\{([^}]+)\}.*?(?=\\bibitem|\Z)", bib, re.S)}
    order = list(dict.fromkeys(k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", re.sub(r"(?m)(?<!\\)%.*$", "", text)) for k in g.split(",")))
    if set(order) != set(entries):
        sys.exit(f"cited but not listed: {set(order) - set(entries)}; listed but not cited: {set(entries) - set(order)}")
    body = "\n\n".join(entries[k] for k in order)
    return f"{text}\\begin{{thebibliography}}{{{len(order)}}}\n\n{body}\n\n\\end{{thebibliography}}{tail}"


def main():
    paper_values.main()
    V = paper_values.build()
    s = order_references(fill((HERE / "article_template.tex").read_text(encoding="utf8"), V))
    (HERE / "main.tex").write_text(s, encoding="utf8", newline="\n")
    print("wrote", HERE / "main.tex", "with", len(re.findall(r"\\nr\{", s.split("\\begin{document}")[1])), "red values")


if __name__ == "__main__":
    main()

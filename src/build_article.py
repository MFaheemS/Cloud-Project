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
    v = {k: V[k][0] for k in V}
    if v["clk_err.q15b_q4"] == paper_values.PENDING or v["clk_err.q15b_q8"] == paper_values.PENDING:
        return (r"Both 1.5B models were also run at fixed GPU clocks on the RTX 3050. \nr{results of the fixed-clock runs}",
                r"\nr{result of the fixed-clock test}", r"Objective~2: \nr{result of the fixed-clock test}.")
    ok = all(float(v[f"clk_err.{m}"].replace("$-$", "-")) <= 5 for m in ("q15b_q4", "q15b_q8"))
    test = (r"Both 1.5B models were also run at <<clk_levels>> fixed GPU clocks on the RTX 3050, in 40-s runs without thermal slowdown. If the lower "
            r"clock alone explains the loss, the rate at the clock that each model sustains must equal its sustained rate. This explanation was to be "
            r"accepted only if the prediction was within 5\% for both models. At the sustained clocks of <<clk_mhz.q15b_q4>>~MHz (Q4) and "
            r"<<clk_mhz.q15b_q8>>~MHz (Q8), the fixed-clock runs predict <<clk_pred.q15b_q4>> and <<clk_pred.q15b_q8>>~\tps{}, against "
            r"<<ref.3050.q15b_q4>> and <<ref.3050.q15b_q8>>~\tps{} under sustained load, an error of <<clk_err.q15b_q4>>\% and <<clk_err.q15b_q8>>\%. ")
    if ok:
        return (test + r"For Q8, the line is extended slightly below the lowest fixed clock. The lower clock therefore explains the sustained rate of both "
                r"models. The runs also show why the lead of Q4 shrinks: Q4 is <<clk_adv.high>>\% faster at the highest clock setting "
                r"(<<clk_real.high>>~MHz reached), but only <<clk_adv.low>>\% faster at <<clk_real.low>>~MHz. Most of the lead that remains under sustained load "
                r"comes from the higher clock that Q4 can hold. At <<clk_real.low>>~MHz it also draws less power than Q8 (<<clk_w.low.q4>> and <<clk_w.low.q8>>~W).",
                r"The fixed-clock test supports this explanation: the clock that each model can hold predicts its sustained rate, and the lead of Q4 at equal "
                r"clocks is small when the clock is low (Section~\ref{sec:res-clocks}). The role of unpacking the weights itself was not tested.",
                r"Objective~2 is met for the 1.5B models: the lower clock explains their sustained rates. Why Q4\_K\_M is more sensitive to the clock was not "
                r"tested directly.")
    return (test + "The limit is not met, so the lower clock alone is not confirmed as the explanation.",
            r"The fixed-clock test does not confirm that the lower clock alone explains the loss (Section~\ref{sec:res-clocks}), so this remains a hypothesis.",
            r"Objective~2 is not met: the fixed-clock test did not confirm the lower clock as the only cause of the loss.")


def fill(s, V):
    v = {k: x for k, (x, _) in V.items()}
    ci = lambda k: f"({v[f'loss_ci.{k}'].replace(' to ', ', ')})"  # noqa: E731
    head = lambda k, name: (f"{name} & {v[f'cold.{k}']} $\\pm$ {v[f'cold_sd.{k}']} & {v[f'ref.{k}']} $\\pm$ {v[f'ref_sd.{k}']} & ")  # noqa: E731
    clock = lambda k: f"{v[f'clock0.{k}']} $\\rightarrow$ {v[f'clock1.{k}']} \\\\"  # noqa: E731
    clocks = clock_text(V)
    room = {"1": "read by hand once, before the runs", "2": "read by hand twice, but not during the second placement round and the additional workloads on the RTX 3050"}[v["room_n"]]
    for mark, text in (("@@CLOCKS@@", clocks[0]), ("@@CLOCKS_DISCUSSION@@", clocks[1]), ("@@CLOCKS_OBJECTIVE@@", clocks[2]), ("@@ROOM@@", room)):
        assert s.count(mark) == 1, mark
        s = s.replace(mark, text)
    s = re.sub(r"@@(\d{4}\.(\w+))@@", lambda m: head(m[1], CONFIG[m[2]]) + f"{v[f'loss.{m[1]}']} {ci(m[1])} & {clock(m[1])}", s)
    s = re.sub(r"@w@([\w.]+)@(.+?)@w@", lambda m: head(m[1], m[2]) + f"{v[f'loss_range.{m[1]}'].replace(' and ', '; ')} & {clock(m[1])}", s)
    s = re.sub(r"@e@([\w.]+)@(.+?)@e@", lambda m: f"{m[2]} & {v[f'j0.{m[1]}']} $\\rightarrow$ {v[f'j1.{m[1]}']} & {v[f'p0.{m[1]}']} $\\rightarrow$ "
               f"{v[f'p1.{m[1]}']} & {v[f'temp.{m[1]}']} & {v[f'slow.{m[1]}']} \\\\", s)
    s = re.sub(r"@t@(\w+)@(.+?)@t@", lambda m: f"{m[2]} & {v[f'time.main.{m[1]}']} & {v[f'err.3050.{m[1]}']} & {v[f'err.4070.{m[1]}']} & "
               f"{v[f'err.main.{m[1]}']} ({v[f'err_ci.main.{m[1]}']}) & {v[f'worst.main.{m[1]}']} & {v[f'in5.main.{m[1]}']} \\\\", s)

    def runs_of(m):                                                          # one row for each real run
        cells = [v[f"{k}.tab"].split(" / ") for k in (f"real.{m[1]}.late", f"real.{m[1]}.cloud", f"p95.{m[1]}", f"replay.{m[1]}.late", f"replay.{m[1]}.cloud")]
        return "\n".join(" & ".join((m[2] if i == 0 else "", str(i + 1), *c)) + r" \\" for i, c in enumerate(zip(*cells, strict=True)))

    s = re.sub(r"@p@(\w+)@(.+?)@p@", runs_of, s)
    missing = sorted({k for k in re.findall(r"<<([^<>]+)>>", s) if k not in v})
    if missing:
        sys.exit(f"no value for: {', '.join(missing)}")
    s = re.sub(r"<<([^<>]+)>>", lambda m: v[m[1]], s)
    left = re.findall(r"@@|@[wetp]@|<<|>>", s)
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

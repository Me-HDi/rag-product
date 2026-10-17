"""FinanceBench open-dataset analysis. Stdlib only (json, collections, io, re)."""
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
QS_PATH = os.path.join(BASE, "financebench_open_source.jsonl")
DI_PATH = os.path.join(BASE, "financebench_document_information.jsonl")
PDF_LIST = os.path.join(BASE, "pdfs_list.txt")
DOCS20 = os.path.join(BASE, "docs_20_candidate.txt")
REPORT = os.path.join(BASE, "facts.md")

sys.stdout.reconfigure(errors="replace")  # cp1252 console: don't crash on exotic glyphs

out = io.StringIO()


def say(line=""):
    print(line)
    out.write(line + "\n")


def trunc(s, n=200):
    s = (s or "").replace("\n", " ").replace("\r", " ")
    return s[:n] + ("..." if len(s) > n else "")


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


questions = load_jsonl(QS_PATH)
docinfo = load_jsonl(DI_PATH)

with open(PDF_LIST, "r", encoding="utf-8-sig") as f:
    pdfs = [l.strip() for l in f if l.strip()]

say("# FinanceBench open-source dataset — facts")
say()
say(f"- questions file: {QS_PATH}")
say(f"- doc info file: {DI_PATH}")
say(f"- pdf list file: {PDF_LIST} ({len(pdfs)} entries)")
say()

# ---------- (a) counts and keys ----------
say("## (a) Row counts and record keys")
say()
say(f"- Number of questions: {len(questions)}")
q_keys = sorted(set(k for q in questions for k in q.keys()))
say(f"- Question record keys ({len(q_keys)}): {q_keys}")
first_q_keys = list(questions[0].keys())
say(f"- First question record keys (in file order): {first_q_keys}")
say(f"- Number of document_information rows: {len(docinfo)}")
di_first_keys = list(docinfo[0].keys())
say(f"- document_information first-record keys (in file order): {di_first_keys}")
di_keys = sorted(set(k for d in docinfo for k in d.keys()))
say(f"- document_information key union across rows ({len(di_keys)}): {di_keys}")
say()

# ---------- (b) question_type distribution ----------
say("## (b) question_type distribution")
say()
qt = Counter(q.get("question_type") for q in questions)
for k, v in sorted(qt.items(), key=lambda x: (-x[1], x[0])):
    say(f"- `{k}`: {v}")
say(f"- TOTAL: {sum(qt.values())}")
say()

# ---------- evidence helper ----------
def ev_doc(e, default):
    return e.get("doc_name", default)


def ev_page(e):
    p = e.get("evidence_page_num", e.get("page_num"))
    return p


# ---------- (c) evidence coverage / multi-doc evidence ----------
say("## (c) evidence[] analysis")
say()
empty_ev = [q["financebench_id"] for q in questions if not q.get("evidence")]
say(f"- Questions with empty/missing evidence: {len(empty_ev)}" +
    (f" (e.g. {empty_ev[:5]})" if empty_ev else " (all questions have non-empty evidence)"))
ev_keys_union = sorted(set(k for q in questions for e in q["evidence"] for k in e.keys()))
say(f"- Evidence entry key union: {ev_keys_union}")

multi_doc = []  # questions whose evidence spans >1 distinct doc_name
multi_qids = []
for q in questions:
    docs = set(ev_doc(e, q["doc_name"]) for e in q["evidence"])
    if len(docs) > 1:
        multi_doc.append(q)
        multi_qids.append((q["financebench_id"], q["doc_name"], sorted(docs)))

same_as_top = all(
    set(ev_doc(e, q["doc_name"]) for e in q["evidence"]) == {q["doc_name"]}
    for q in questions
)
say(f"- All evidence doc_names equal the question top-level doc_name: {same_as_top}")
say(f"- Questions whose evidence spans >1 distinct doc_name: {len(multi_doc)}")
for qid, top, docs in multi_qids[:10]:
    say(f"  - {qid}: top={top} evidence_docs={docs}")
say()

# ---------- (d) evidence_page_num stats ----------
say("## (d) evidence_page_num stats")
say()
pages = [ev_page(e) for q in questions for e in q["evidence"]]
say(f"- Evidence entries total: {len(pages)}")
say(f"- Global min evidence_page_num: {min(pages)}")
say(f"- Global max evidence_page_num: {max(pages)}")
say(f"- Count of evidence_page_num == 0: {sum(1 for p in pages if p == 0)}")

# top-level document with most questions
doc_counts = Counter(q["doc_name"] for q in questions)
top_doc, top_doc_n = doc_counts.most_common(1)[0]
say(f"- Top-level document with most questions: {top_doc} ({top_doc_n} questions)")
dist = Counter(ev_page(e) for q in questions if q["doc_name"] == top_doc for e in q["evidence"])
say(f"- evidence_page_num distribution for {top_doc} (page: count):")
say("  " + ", ".join(f"{p}: {c}" for p, c in sorted(dist.items())))
say(f"  -> range {min(dist)}..{max(dist)} within this doc; globally min page = 0 "
    f"(6 evidence entries at page 0) => pages are 0-indexed")
say()

# ---------- (e) greedy document selection ----------
say("## (e) Greedy document selection")
say()

# needed docs per question = top-level doc + all evidence doc_names
needed = []
for q in questions:
    nd = {q["doc_name"]}
    for e in q["evidence"]:
        nd.add(ev_doc(e, q["doc_name"]))
    needed.append(nd)

q_by_doc = defaultdict(list)
for i, q in enumerate(questions):
    q_by_doc[q["doc_name"]].append(i)

selected = []
covered = set()
covered_by_pick = []
cum = []
order = []
target = 30
remaining = {d: set(idxs) for d, idxs in q_by_doc.items()}
while len(selected) < target:
    # doc covering most NOT-yet-covered questions (tie -> lexicographically smallest doc_name)
    best = max(remaining.items(), key=lambda kv: (len(kv[1] - covered), kv[0]))
    d, idxs = best
    gain = len(idxs - covered)
    if gain <= 0:
        break
    selected.append(d)
    order.append((d, gain))
    covered |= idxs
    cum.append(len(covered))

for k, (d, gain) in enumerate(order[:20], 1):
    say(f"- pick {k:2d}: {d}  (+{gain} questions, cumulative {cum[k-1]})")
say()
say(f"- Cumulative covered (top-level doc_name) after 20 picks: {cum[19]} of {len(questions)}")

with open(DOCS20, "w", encoding="utf-8") as f:
    for d in selected[:20]:
        f.write(d + "\n")
say(f"- Wrote final 20 docs to {DOCS20}")
say()


def eval_size(k):
    sel = set(selected[:k])
    return sum(1 for nd in needed if nd <= sel)


for k in (15, 18, 20, 25, 30):
    say(f"- Eval-set size at {k} docs (questions whose ALL needed docs ⊆ selected {k}): {eval_size(k)}")
say()
all_needed_union = set().union(*needed)
say(f"- Distinct needed docs overall (top-level ∪ evidence docs): {len(all_needed_union)}")
say()

# ---------- (f) doc_name <-> pdf matching ----------
say("## (f) doc_name ↔ pdf filename matching")
say()
pdf_stems = set(os.path.splitext(p)[0] for p in pdfs)
doc_names_q = set(q["doc_name"] for q in questions)
doc_names_di = set(d["doc_name"] for d in docinfo)

no_pdf_q = sorted(d for d in doc_names_q if d not in pdf_stems)
extra_pdfs = sorted(s for s in pdf_stems if s not in doc_names_q and s not in doc_names_di)
say(f"- Distinct doc_names in questions: {len(doc_names_q)}; in document_information: {len(doc_names_di)}; pdf files: {len(pdfs)}")
say(f"- Question doc_names with NO '<doc_name>.pdf' in pdfs/: {len(no_pdf_q)}" +
    (f" first 10: {no_pdf_q[:10]}" if no_pdf_q else ""))
no_pdf_di = sorted(d for d in doc_names_di if d not in pdf_stems)
say(f"- document_information doc_names with NO matching pdf: {len(no_pdf_di)}" +
    (f" first 10: {no_pdf_di[:10]}" if no_pdf_di else ""))
say(f"- pdfs with no matching doc_name (in either file): {len(extra_pdfs)}" +
    (f" first 10: {extra_pdfs[:10]}" if extra_pdfs else ""))
partial_q = [d for d in doc_names_q if d not in pdf_stems and any(s.startswith(d) for s in pdf_stems)]
if partial_q:
    say(f"- Question doc_names with a near-miss (some pdf stem starts with doc_name): {len(partial_q)}")
    for d in partial_q[:10]:
        near = [s for s in pdf_stems if s.startswith(d)][:3]
        say(f"  - {d} -> near matches: {near}")
say()

# ---------- (g) doc types / patterns ----------
say("## (g) doc types and patterns")
say()
di_doc_type = Counter(d.get("doc_type") for d in docinfo)
dt_items = ", ".join(f"`{k}`: {v}" for k, v in sorted(di_doc_type.items(), key=lambda x: (-x[1], str(x[0]))))
say(f"- document_information doc_type counts: {dt_items}")


def name_pattern(doc_name):
    m = re.match(r"^(?P<co>.*?)_(?P<fy>\d{4})_(?P<pat>.+)$", doc_name)
    if m:
        return f"*_{m.group('pat')}"
    return "OTHER:" + doc_name.split("_")[-1]


pat_counts = Counter(name_pattern(d["doc_name"]) for d in docinfo)
say("- doc_name suffix patterns (document_information): " +
    ", ".join(f"`{k}`: {v}" for k, v in sorted(pat_counts.items(), key=lambda x: (-x[1], x[0]))))
pat_counts_q = Counter(name_pattern(d) for d in doc_names_q)
say("- doc_name suffix patterns (question doc_names): " +
    ", ".join(f"`{k}`: {v}" for k, v in sorted(pat_counts_q.items(), key=lambda x: (-x[1], x[0]))))
companies_di = sorted(set(d.get("company") for d in docinfo))
companies_q = sorted(set(q.get("company") for q in questions))
say(f"- Distinct companies in document_information: {len(companies_di)}")
say(f"- Distinct companies in questions: {len(companies_q)}")
years = Counter(str(d.get("doc_period")) for d in docinfo)
say(f"- doc_period range (document_information): {min(years)}..{max(years)} distinct years: {len(years)}")
per_comp = Counter(d.get("company") for d in docinfo)
mc = per_comp.most_common(3)
say(f"- Docs per company: max={mc[0][1]} ({mc[0][0]}), median-ish sample: {mc[1]}, min={per_comp.most_common()[-1]}")
same_co_diff_years = sum(1 for c, n in Counter(d["company"] for d in docinfo).items() if n > 1)
say(f"- Companies with multiple docs (multiple years): {same_co_diff_years} of {len(per_comp)}")
say()

# ---------- (h) sample questions ----------
say("## (h) Sample questions")
say()
samples = []
with0 = next((q for q in questions if any(ev_page(e) == 0 for e in q["evidence"])), None)
if with0:
    samples.append(("evidence_page_num == 0", with0))
sl = sorted(pages)
median_page = sl[len(sl) // 2]
cand_mid = [q for q in questions
            if any(ev_page(e) == median_page for e in q["evidence"]) and len(q["evidence"]) == 1]
midq = (cand_mid or [q for q in questions if any(ev_page(e) == median_page for e in q["evidence"])] or [None])[0]
if midq:
    samples.append((f"mid-range page {median_page} (median of all evidence pages)", midq))
multi_ev = next((q for q in questions if len(q["evidence"]) > 1), None)
if multi_ev:
    samples.append((">1 evidence entries", multi_ev))

for label, q in samples:
    say(f"### Sample ({label})")
    say(f"- financebench_id: {q['financebench_id']}")
    say(f"- question_type: {q['question_type']}")
    say(f"- question: {trunc(q.get('question'))}")
    say(f"- answer: {trunc(q.get('answer'))}")
    say(f"- doc_name: {q['doc_name']}")
    say(f"- evidence entries: {len(q['evidence'])}")
    for j, e in enumerate(q["evidence"]):
        fp = e.get("evidence_text_full_page")
        say(f"  - evidence[{j}]: page_num={ev_page(e)}, doc={ev_doc(e, q['doc_name'])}, "
            f"evidence_text={trunc(e.get('evidence_text'))}")
        say(f"            evidence_text_full_page chars: {len(fp) if fp is not None else 'N/A'}")
    say()

with open(REPORT, "w", encoding="utf-8") as f:
    f.write(out.getvalue())
print("REPORT_WRITTEN:", REPORT)

import time

from dispatchvoice.rag.hybrid import HybridRAG


def _top_docs(hits, n=3):
    return [h.doc_id for h in hits[:n]]


def test_index_built(engine):
    st = engine.rag.stats()
    assert st["documents"] >= 12 and st["chunks"] > st["documents"]
    assert st["dense_backend"] == "local-tfidf-svd"


def test_retrieval_accuracy_and_citations(engine):
    rag = engine.rag
    cases = [
        ("how do I check in at the gate?", {"facility_id": "FAC-COLD-ATL"}, "KB-FAC-COLD-ATL"),
        ("where do I show the appointment QR code?", {"facility_id": "FAC-AMZ-DAL"}, "KB-FAC-AMZ-DAL"),
        ("do I need a gate pass and customs seal check?", {"facility_id": "FAC-PORT-NSA"}, "KB-FAC-PORT-NSA"),
        ("can I get my lumper fee reimbursed, I have a receipt", {}, "KB-LUMPER"),
        (
            "I arrived after hours, how does the drop trailer procedure work?",
            {"facility_id": "FAC-DC-BLR"},
            "KB-DROP-AFTERHOURS",
        ),
        ("what do I do if the reefer alarm goes off?", {"load_id": "LD-5104"}, "KB-REEFER-SOP"),
        ("how much does detention pay per hour after free time?", {}, None),
    ]
    for q, kw, expected in cases:
        hits = rag.search(q, **kw)
        assert hits, q
        if expected:
            assert expected in _top_docs(hits), (q, _top_docs(hits))
        else:
            assert hits[0].doc_type == "detention_policy", (q, _top_docs(hits))
        for h in hits:
            assert " > " in h.source_section and h.source_section.startswith(h.title)
            assert h.score > 0


def test_facility_filter_prefers_own_facility(engine):
    hits = engine.rag.search("check-in instructions", facility_id="FAC-XDOCK-CHI", top_k=3)
    assert hits[0].facility_id == "FAC-XDOCK-CHI"
    strict = engine.rag.search("check-in instructions", facility_id="FAC-XDOCK-CHI", strict_facility=True, top_k=10)
    assert all(h.facility_id in ("FAC-XDOCK-CHI", None) for h in strict)


def test_other_loads_rate_confirmation_not_cited(engine):
    hits = engine.rag.search("rate confirmation temperature appointment", load_id="LD-4822", top_k=10)
    assert not any(h.doc_type == "rate_confirmation" and h.load_id not in (None, "LD-4822") for h in hits)


def test_doc_type_filter(engine):
    hits = engine.rag.search("detention", doc_type="detention_policy", top_k=10)
    assert hits and all(h.doc_type == "detention_policy" for h in hits)


def test_query_latency_under_30ms(engine):
    qs = ["detention free time", "lumper receipt", "drop trailer after hours", "gate check in", "reefer excursion"]
    lats = []
    for q in qs * 10:
        t = time.perf_counter()
        engine.rag.search(q, facility_id="FAC-COLD-ATL", load_id="LD-5105")
        lats.append((time.perf_counter() - t) * 1000)
    lats.sort()
    assert lats[-1] < 30, lats[-1]


def test_runtime_document_ingestion(engine, tmp_path):
    rag: HybridRAG = engine.rag
    did = rag.add_document(
        "## Overnight parking\nDrivers for the Laredo yard must park overnight in row Z and keep headlights off.",
        title="Laredo Yard Overnight Rules",
        doc_type="facility_guide",
    )
    hits = rag.search("overnight parking row Z Laredo yard")
    assert hits[0].doc_id == did
    assert hits[0].source_section == "Laredo Yard Overnight Rules > Overnight parking"
    p = tmp_path / "tulsa_guide.md"
    p.write_text("## Scale house\nAt the Tulsa terminal every truck must stop at the scale house for a weight ticket.")
    did2 = rag.add_file(p)
    assert rag.search("scale house weight ticket Tulsa")[0].doc_id == did2


def test_pdf_ingestion(engine, tmp_path):
    # build a tiny PDF with a text stream
    content = b"BT /F1 12 Tf 50 700 Td (Memphis rail ramp: chassis must be returned to lane R4 before exit.) Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    p = tmp_path / "memphis.pdf"
    p.write_bytes(out)
    did = engine.rag.add_file(p)
    hits = engine.rag.search("Memphis rail ramp chassis returned to lane R4")
    assert hits and hits[0].doc_id == did

"""Realistic seed data for the DispatchVoice TMS: 6 drivers, 8 loads, 5 facilities,
detention history, and prior check-call episodes with temporal memory facts (including
already-superseded ETAs so returning callers have real cross-call context)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dispatchvoice.data.tms import TMSStore

# Anchor "today" for seed timestamps so data always looks recent.
NOW = datetime.now(UTC).replace(microsecond=0)


def _ago(**kw) -> str:
    return (NOW - timedelta(**kw)).isoformat()


def _today(hhmm: str, day_offset: int = 0) -> str:
    d = (NOW + timedelta(days=day_offset)).date().isoformat()
    return f"{d} {hhmm}"


DRIVERS = [
    # driver_id, name, phone, carrier, home_base, equipment, truck, lang, notes
    (
        "DRV-101",
        "Ramesh Yadav",
        "+91-98450-11201",
        "Konkan Roadlines",
        "Pune, MH",
        "reefer 32ft",
        "MH-12-KT-4410",
        "hi-en",
        "Prefers Hindi-English mix. Night driver on the Pune-Bengaluru reefer lane.",
    ),
    (
        "DRV-102",
        "Marcus Johnson",
        "+1-404-555-0182",
        "Peach State Freight LLC",
        "Atlanta, GA",
        "dry van 53ft",
        "GA-88213",
        "en",
        "Owner-operator. Likes short answers, usually calls from the road.",
    ),
    (
        "DRV-103",
        "Gurpreet Singh",
        "+1-559-555-0147",
        "Golden State Carriers",
        "Fresno, CA",
        "reefer 53ft",
        "CA-4T91220",
        "pa-en",
        "Runs California produce reefers. Very particular about pulp temperature logs.",
    ),
    (
        "DRV-104",
        "Lakshmi Devi",
        "+91-90030-77412",
        "Deccan Logistics",
        "Hyderabad, TS",
        "flatbed 40ft",
        "TS-09-UB-2281",
        "te-en",
        "Flatbed steel coils. Sends photos of strapping after loading.",
    ),
    (
        "DRV-105",
        "Tanya Brooks",
        "+1-832-555-0119",
        "Gulf Coast Transport",
        "Houston, TX",
        "hazmat tanker",
        "TX-HZ-5510",
        "en",
        "Hazmat endorsed. Follows tanker SOPs strictly.",
    ),
    (
        "DRV-106",
        "Imran Sheikh",
        "+91-99860-33019",
        "BlueDart Surface Partners",
        "Bengaluru, KA",
        "dry van 32ft",
        "KA-01-MJ-7765",
        "kn-en",
        "City and regional runs around Bengaluru; often does after-hours drop trailers.",
    ),
]

FACILITIES = [
    (
        "FAC-COLD-ATL",
        "PolarFresh Cold Storage Atlanta",
        "cold_storage",
        "Atlanta, GA",
        "4200 Fulton Industrial Blvd, Atlanta, GA",
        "Receiving 05:00-22:00 daily",
        "Reefer loads only. Temp guns checked at gate.",
    ),
    (
        "FAC-XDOCK-CHI",
        "Lakefront Cross-Dock Chicago",
        "cross_dock",
        "Joliet, IL",
        "1800 Logistics Pkwy, Joliet, IL",
        "24/7",
        "Live unload cross-dock; trailer pool on the north lot.",
    ),
    (
        "FAC-AMZ-DAL",
        "Amazon-style Fulfillment Center DAL7",
        "fulfillment_center",
        "Dallas, TX",
        "2600 W Bethel Rd, Dallas, TX",
        "Appointments 24/7",
        "Appointment required via carrier portal; check in at guard shack with QR code.",
    ),
    (
        "FAC-PORT-NSA",
        "Nhava Sheva Port Terminal 3",
        "port_terminal",
        "Navi Mumbai, MH",
        "JNPT Terminal 3, Nhava Sheva",
        "06:00-23:00",
        "Container pickups need gate pass and customs seal check.",
    ),
    (
        "FAC-DC-BLR",
        "Bengaluru Distribution Center Hoskote",
        "distribution_center",
        "Hoskote, KA",
        "NH-75 Hoskote Industrial Area, Bengaluru",
        "07:00-21:00; after-hours drop yard open 24/7",
        "Drop-trailer yard behind the main building.",
    ),
]

LOADS = [
    # load_id, driver, origin, dest, shipper, facility, appt, eta, status, temp, detention, notes, equipment
    (
        "LD-4821",
        "DRV-101",
        "Pune, MH",
        "Bengaluru, KA",
        "Sahyadri Foods Pvt Ltd",
        "FAC-DC-BLR",
        _today("18:00"),
        _today("18:00"),
        "in_transit",
        "2-4 C",
        0,
        "Reefer dairy load. Drop trailer if arriving after 21:00.",
        "reefer",
    ),
    (
        "LD-4822",
        "DRV-102",
        "Atlanta, GA",
        "Joliet, IL",
        "Peach State Retail Co",
        "FAC-XDOCK-CHI",
        _today("15:00", 1),
        _today("15:00", 1),
        "in_transit",
        None,
        0,
        "Dry van, 22 pallets of retail goods.",
        "dry_van",
    ),
    (
        "LD-5104",
        "DRV-103",
        "Fresno, CA",
        "Dallas, TX",
        "Valley Harvest Produce",
        "FAC-AMZ-DAL",
        _today("09:00", 1),
        _today("09:00", 1),
        "in_transit",
        "34 F continuous",
        0,
        "Produce reefer, appointment QR in rate confirmation.",
        "reefer",
    ),
    (
        "LD-5105",
        "DRV-105",
        "Houston, TX",
        "Atlanta, GA",
        "GulfChem Industries",
        "FAC-COLD-ATL",
        _today("13:00"),
        _today("14:30"),
        "at_facility",
        None,
        95,
        "Hazmat tanker. Driver arrived 12:10, waiting at gate.",
        "hazmat",
    ),
    (
        "LD-5230",
        "DRV-104",
        "Hyderabad, TS",
        "Navi Mumbai, MH",
        "Deccan Steel Works",
        "FAC-PORT-NSA",
        _today("20:00"),
        _today("20:00"),
        "in_transit",
        None,
        0,
        "Flatbed steel coils for export container stuffing.",
        "flatbed",
    ),
    (
        "LD-5231",
        "DRV-106",
        "Bengaluru, KA",
        "Hoskote, KA",
        "BlueDart Surface Partners",
        "FAC-DC-BLR",
        _today("22:30"),
        _today("22:30"),
        "dispatched",
        None,
        0,
        "After-hours drop trailer run.",
        "dry_van",
    ),
    (
        "LD-4710",
        "DRV-102",
        "Savannah, GA",
        "Atlanta, GA",
        "Peach State Retail Co",
        "FAC-COLD-ATL",
        _today("10:00", -2),
        _today("12:40", -2),
        "delivered",
        "36 F",
        160,
        "Delivered. Detention of 160 min claimed, paperwork pending.",
        "reefer",
    ),
    (
        "LD-4690",
        "DRV-101",
        "Bengaluru, KA",
        "Pune, MH",
        "Sahyadri Foods Pvt Ltd",
        "FAC-DC-BLR",
        _today("08:00", -3),
        _today("08:20", -3),
        "delivered",
        "2-4 C",
        30,
        "Delivered on time.",
        "reefer",
    ),
]

PREFERENCES = [
    ("DRV-101", "language", "hi-en", 0.9, 4),
    ("DRV-101", "reply_style", "concise", 0.8, 3),
    ("DRV-101", "contact_method", "sms", 0.7, 2),
    ("DRV-102", "reply_style", "concise", 0.9, 5),
    ("DRV-102", "contact_method", "sms", 0.8, 3),
    ("DRV-103", "language", "en", 0.9, 3),
    ("DRV-103", "reply_style", "detailed", 0.7, 2),
    ("DRV-103", "equipment_constraint", "reefer unit must run continuous, not cycle", 0.8, 2),
    ("DRV-104", "language", "te-en", 0.6, 1),
    ("DRV-105", "contact_method", "email", 0.8, 2),
    ("DRV-106", "language", "kn-en", 0.6, 1),
    ("DRV-106", "contact_method", "sms", 0.7, 2),
]


def _seed_history(store: TMSStore) -> None:
    """Prior check-calls + temporal facts."""
    from dispatchvoice.memory.episodic import EpisodicMemory
    from dispatchvoice.memory.semantic import SemanticMemory

    epi = EpisodicMemory(store)
    sem = SemanticMemory(store)

    history = [
        # call_id, driver, load, hours ago, turns [(speaker, text)], summary, facts
        (
            "CALL-H-1001",
            "DRV-101",
            "LD-4821",
            20,
            [
                ("agent", "DispatchVoice here, hi Ramesh. Checking on LD-4821 to Hoskote."),
                ("driver", "Haan, loaded in Pune. I will reach by 6 PM tomorrow, ETA 6:00 PM."),
                ("agent", "Got it, ETA 6 PM at Hoskote DC. Drive safe."),
            ],
            "Ramesh loaded LD-4821 in Pune and gave ETA 6:00 PM at Bengaluru DC Hoskote.",
            [
                ("load", "LD-4821", "eta", "eta", "6:00 PM", "active"),
            ],
        ),
        (
            "CALL-H-1002",
            "DRV-101",
            "LD-4821",
            9,
            [
                ("driver", "Traffic near Kolhapur, I will be late. Make it 7:30 PM instead of 6:00 PM."),
                ("agent", "Updated, new ETA 7:30 PM. Do you want me to tell Sahyadri Foods?"),
                ("driver", "No, not yet, I might make up time."),
            ],
            "Ramesh hit traffic near Kolhapur and pushed ETA to 7:30 PM; declined shipper notification for now.",
            [
                ("load", "LD-4821", "eta", "eta", "7:30 PM", "supersede"),
                ("load", "LD-4821", "delay", "delay_reason", "traffic near Kolhapur", "active"),
            ],
        ),
        (
            "CALL-H-1003",
            "DRV-101",
            "LD-4690",
            70,
            [
                ("driver", "Reached Hoskote, unloading done. Waited only 30 minutes at dock."),
                ("agent", "Thanks, LD-4690 closed out."),
            ],
            "LD-4690 delivered; 30 min dock wait, no detention.",
            [],
        ),
        (
            "CALL-H-2001",
            "DRV-102",
            "LD-4710",
            50,
            [
                ("driver", "I was held at PolarFresh Atlanta for 160 minutes past my appointment. I want detention."),
                ("agent", "Logged detention of 160 minutes for LD-4710, please send the BOL photo with arrival time."),
                ("driver", "Sent it. Also, text me updates, don't email."),
            ],
            "Marcus claimed 160 min detention at PolarFresh Cold Storage Atlanta on LD-4710; prefers SMS updates.",
            [
                (
                    "load",
                    "LD-4710",
                    "detention",
                    "detention_claim",
                    "160 min detention claim at PolarFresh Atlanta",
                    "active",
                ),
            ],
        ),
        (
            "CALL-H-2002",
            "DRV-102",
            "LD-4710",
            40,
            [
                (
                    "driver",
                    "Actually cancel the detention claim on LD-4710, the receiver says they already paid the broker.",
                ),
                ("agent", "Okay, I've cancelled the detention claim on LD-4710."),
            ],
            "Marcus cancelled the LD-4710 detention claim; receiver had already paid the broker.",
            [
                ("load", "LD-4710", "detention", "detention_claim", "cancelled", "cancel"),
            ],
        ),
        (
            "CALL-H-2003",
            "DRV-102",
            "LD-4822",
            6,
            [
                ("driver", "Rolling to Joliet. ETA 3 PM tomorrow at the cross-dock."),
                ("agent", "Copy, ETA 3 PM at Lakefront Cross-Dock."),
            ],
            "Marcus en route to Joliet cross-dock with ETA 3:00 PM.",
            [
                ("load", "LD-4822", "eta", "eta", "3:00 PM", "active"),
            ],
        ),
        (
            "CALL-H-3001",
            "DRV-103",
            "LD-5104",
            12,
            [
                ("driver", "Loaded Fresno. Reefer set to 34 continuous. ETA 9 AM tomorrow at DAL7."),
                ("agent", "Noted. Keep the pulp temp log handy at the guard shack."),
            ],
            "Gurpreet loaded LD-5104 in Fresno, reefer at 34 F continuous, ETA 9:00 AM at DAL7.",
            [
                ("load", "LD-5104", "eta", "eta", "9:00 AM", "active"),
                ("load", "LD-5104", "equipment", "reefer_setting", "34 F continuous", "active"),
            ],
        ),
        (
            "CALL-H-3002",
            "DRV-103",
            "LD-5104",
            3,
            [
                ("driver", "Reefer alarm went off near Bakersfield, box temp read 39 F for about 20 minutes."),
                (
                    "agent",
                    "Thanks for flagging. Follow the excursion SOP: keep unit running, note times, call receiver QA.",
                ),
            ],
            "Reefer excursion on LD-5104 near Bakersfield: 39 F for ~20 min.",
            [
                (
                    "load",
                    "LD-5104",
                    "equipment",
                    "reefer_excursion",
                    "box temp 39 F for ~20 min near Bakersfield",
                    "active",
                ),
            ],
        ),
        (
            "CALL-H-4001",
            "DRV-105",
            "LD-5105",
            2,
            [
                ("driver", "I'm at PolarFresh Atlanta gate since 12:10, still waiting. Dock 4 is closed."),
                (
                    "agent",
                    "Sorry about the wait. I'll note dock 4 is closed and start tracking detention after free time.",
                ),
            ],
            "Tanya waiting at PolarFresh Atlanta since 12:10; dock 4 closed.",
            [
                ("load", "LD-5105", "dock", "dock", "dock 4 closed, waiting at gate", "active"),
                ("facility", "FAC-COLD-ATL", "dock", "dock_status", "dock 4 closed", "active"),
            ],
        ),
        (
            "CALL-H-5001",
            "DRV-104",
            "LD-5230",
            8,
            [
                ("driver", "Coils strapped, leaving Hyderabad. ETA Nhava Sheva 8 PM."),
                ("agent", "Got it. Carry the gate pass for Terminal 3."),
            ],
            "Lakshmi left Hyderabad with strapped coils, ETA 8:00 PM at Nhava Sheva Terminal 3.",
            [
                ("load", "LD-5230", "eta", "eta", "8:00 PM", "active"),
            ],
        ),
    ]

    for call_id, driver, load, hours, turns, summary, facts in history:
        start = NOW - timedelta(hours=hours)
        epi.create_call(driver, load, call_id=call_id, started_at=start, seeded=True)
        turn_ids = []
        for i, (spk, text) in enumerate(turns):
            tid = epi.add_turn(call_id, spk, text, text, timestamp=start + timedelta(seconds=25 * i))
            turn_ids.append(tid)
        epi.end_call(call_id, summary=summary, ended_at=start + timedelta(minutes=3))
        src_turn = turn_ids[1] if len(turn_ids) > 1 else turn_ids[0]
        for etype, eid, cat, key, value, mode in facts:
            ts = start + timedelta(minutes=1)
            if mode == "cancel":
                sem.cancel(
                    eid,
                    cat,
                    key,
                    reason="driver cancelled",
                    source_call_id=call_id,
                    source_turn_id=src_turn,
                    at=ts,
                    entity_type=etype,
                )
            else:
                sem.upsert_fact(eid, etype, cat, key, value, source_call_id=call_id, source_turn_id=src_turn, at=ts)

    for driver_id, key, value, conf, obs in PREFERENCES:
        store.execute(
            "INSERT OR REPLACE INTO driver_preferences(driver_id, key, value, confidence, observations, updated_at) VALUES (?,?,?,?,?,?)",
            (driver_id, key, value, conf, obs, _ago(hours=5)),
        )

    # detention history
    store.execute(
        "INSERT INTO detention_logs(detention_id, load_id, driver_id, facility_id, arrival_time, minutes, billable_minutes,"
        " amount_usd, status, bol_photo, call_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "DET-SEED4710",
            "LD-4710",
            "DRV-102",
            "FAC-COLD-ATL",
            _today("10:00", -2),
            160,
            40,
            50.0,
            "cancelled",
            1,
            "CALL-H-2001",
            _ago(hours=50),
        ),
    )
    store.execute(
        "INSERT INTO shipper_alerts(alert_id, load_id, shipper, message, channel, status, idempotency_key, call_id, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (
            "ALERT-SEED01",
            "LD-4710",
            "Peach State Retail Co",
            "Driver delayed at Savannah pickup, ETA pushed to 12:40.",
            "email",
            "sent",
            "seed-alert-01",
            "CALL-H-2001",
            _ago(hours=52),
        ),
    )


def seed_all(store: TMSStore, with_kb: bool = True) -> None:
    for d in DRIVERS:
        store.execute(
            "INSERT OR REPLACE INTO drivers(driver_id, name, phone, carrier, home_base, equipment, truck_number,"
            " preferred_language, notes) VALUES (?,?,?,?,?,?,?,?,?)",
            d,
        )
    for f in FACILITIES:
        store.execute(
            "INSERT OR REPLACE INTO facilities(facility_id, name, facility_type, city, address, hours, notes) VALUES (?,?,?,?,?,?,?)",
            f,
        )
    for ld in LOADS:
        store.execute(
            "INSERT OR REPLACE INTO loads(load_id, driver_id, origin, destination, shipper, facility_id, appointment_time,"
            " current_eta, status, temp_requirement, detention_minutes, notes, equipment_type) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ld,
        )
    _seed_history(store)
    if with_kb:
        from dispatchvoice.data.kb_docs import ingest_builtin_docs

        ingest_builtin_docs(store)
    store.audit("seed", "database", None, {"drivers": len(DRIVERS), "loads": len(LOADS), "facilities": len(FACILITIES)})


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"

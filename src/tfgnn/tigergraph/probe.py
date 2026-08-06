"""Measure the resident corpus. This is what produced `docs/CORPUS_PROFILE.md`.

It uses INTERPRETED GSQL, so it runs against an instance where none of the 29
queries are installed -- which is the state the instance was actually found in,
and the reason the profile could be taken before anything else worked.

A full scan of 43.8M vertices costs 20-50 seconds. That is the most useful
operational fact in the whole project: profiling is cheap, so no design question
at this level ever needs to be answered by assumption.

Usage::

    python -m tfgnn.tigergraph.probe            # all sections
    python -m tfgnn.tigergraph.probe --section labels
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from tfgnn.contract import CorpusMismatch, assert_measured_invariants
from tfgnn.tigergraph.client import Client

GRAPH = "TransactionFraud_GNN"


def _q(body: str) -> str:
    return f"INTERPRET QUERY () FOR GRAPH {GRAPH} SYNTAX v2 {{\n{body}\n}}"


SECTIONS: dict[str, str] = {
    # -- scale, clocks, and the label cross-tab -------------------------
    "labels": _q(
        """
  MinAccum<UINT> @@min_ts, @@min_seq;  MaxAccum<UINT> @@max_ts, @@max_seq;
  SumAccum<INT> @@n, @@fraud_known, @@fraud_unknown, @@legit_known, @@legit_unknown;
  SumAccum<INT> @@d31_90, @@d91_180, @@d_other;
  MaxAccum<UINT> @@max_delay_ms;
  MinAccum<UINT> @@unk_min_seq;  MaxAccum<UINT> @@known_max_seq;

  T = {Payment_Transaction.*};
  A = SELECT t FROM T:t ACCUM
        @@n += 1,
        @@min_ts += t.event_ts_ms, @@max_ts += t.event_ts_ms,
        @@min_seq += t.event_seq,  @@max_seq += t.event_seq,
        CASE WHEN t.label_known AND t.fraud_label == 1 THEN @@fraud_known += 1
             WHEN (NOT t.label_known) AND t.fraud_label == 1 THEN @@fraud_unknown += 1
             WHEN t.label_known AND t.fraud_label == 0 THEN @@legit_known += 1
             ELSE @@legit_unknown += 1 END,
        CASE WHEN t.label_known THEN
               @@known_max_seq += t.event_seq,
               @@max_delay_ms += (t.label_available_ts_ms - t.event_ts_ms),
               CASE WHEN t.label_available_ts_ms - t.event_ts_ms < 2592000000 THEN @@d_other += 1
                    WHEN t.label_available_ts_ms - t.event_ts_ms < 7776000000 THEN @@d31_90 += 1
                    WHEN t.label_available_ts_ms - t.event_ts_ms < 15552000000 THEN @@d91_180 += 1
                    ELSE @@d_other += 1 END
             ELSE @@unk_min_seq += t.event_seq END;

  PRINT @@n AS transactions, @@fraud_known AS fraud, @@fraud_unknown AS fraud_immature,
        @@legit_known AS legit, @@legit_unknown AS label_immature,
        @@min_seq AS event_seq_min, @@max_seq AS event_seq_max,
        @@min_ts AS event_ts_ms_min, @@max_ts AS event_ts_ms_max,
        @@d31_90 AS delay_31_90d, @@d91_180 AS delay_91_180d, @@d_other AS delay_other,
        @@max_delay_ms AS max_label_delay_ms,
        @@unk_min_seq AS immature_min_seq, @@known_max_seq AS mature_max_seq;
"""
    ),
    # -- where fraud concentrates, per entity type ----------------------
    "concentration": _q(
        """
  SumAccum<INT> @txn, @fraud;
  SumAccum<INT> @@m_n, @@m_fraud_n, @@m_hot, @@c_n, @@c_fraud_n, @@c_hot, @@d_n, @@d_fraud_n, @@d_hot;
  MaxAccum<INT> @@m_max_txn, @@m_max_fraud, @@c_max_txn, @@c_max_fraud, @@d_max_txn, @@d_max_fraud;
  SumAccum<INT> @@cf1, @@cf2_5, @@cf6_20, @@cf20p;

  T = {Payment_Transaction.*};
  M = SELECT m FROM T:t -(Transaction_At_Merchant>)- Merchant:m
      ACCUM m.@txn += 1, CASE WHEN t.fraud_label == 1 THEN m.@fraud += 1 END;
  C = SELECT c FROM T:t -(Transaction_Used_Card>)- Card:c
      ACCUM c.@txn += 1, CASE WHEN t.fraud_label == 1 THEN c.@fraud += 1 END;
  D = SELECT d FROM T:t -(Transaction_Used_Device>)- Device:d
      ACCUM d.@txn += 1, CASE WHEN t.fraud_label == 1 THEN d.@fraud += 1 END;

  X1 = SELECT m FROM M:m ACCUM @@m_n += 1, @@m_max_txn += m.@txn, @@m_max_fraud += m.@fraud,
        CASE WHEN m.@fraud > 0 THEN @@m_fraud_n += 1 END,
        CASE WHEN m.@txn > 0 AND (m.@fraud * 1.0 / m.@txn) > 0.012 THEN @@m_hot += 1 END;
  X2 = SELECT c FROM C:c ACCUM @@c_n += 1, @@c_max_txn += c.@txn, @@c_max_fraud += c.@fraud,
        CASE WHEN c.@fraud > 0 THEN @@c_fraud_n += 1 END,
        CASE WHEN c.@txn > 0 AND (c.@fraud * 1.0 / c.@txn) > 0.012 THEN @@c_hot += 1 END,
        CASE WHEN c.@fraud == 1 THEN @@cf1 += 1
             WHEN c.@fraud >= 2 AND c.@fraud <= 5 THEN @@cf2_5 += 1
             WHEN c.@fraud >= 6 AND c.@fraud <= 20 THEN @@cf6_20 += 1
             WHEN c.@fraud > 20 THEN @@cf20p += 1 END;
  X3 = SELECT d FROM D:d ACCUM @@d_n += 1, @@d_max_txn += d.@txn, @@d_max_fraud += d.@fraud,
        CASE WHEN d.@fraud > 0 THEN @@d_fraud_n += 1 END,
        CASE WHEN d.@txn > 0 AND (d.@fraud * 1.0 / d.@txn) > 0.012 THEN @@d_hot += 1 END;

  PRINT @@m_n AS merchants, @@m_fraud_n AS merchants_with_fraud, @@m_hot AS merchants_over_10x,
        @@m_max_txn AS merchant_max_txn, @@m_max_fraud AS merchant_max_fraud,
        @@c_n AS cards, @@c_fraud_n AS cards_with_fraud, @@c_hot AS cards_over_10x,
        @@c_max_txn AS card_max_txn, @@c_max_fraud AS card_max_fraud,
        @@cf1 AS cards_1_fraud, @@cf2_5 AS cards_2_5_fraud,
        @@cf6_20 AS cards_6_20_fraud, @@cf20p AS cards_20plus_fraud,
        @@d_n AS devices, @@d_fraud_n AS devices_with_fraud, @@d_hot AS devices_over_10x,
        @@d_max_txn AS device_max_txn, @@d_max_fraud AS device_max_fraud;
"""
    ),
    # -- does the graph bridge compromised cards? the R-GCN's case ------
    "bridging": _q(
        """
  MaxAccum<STRING> @card_id;  SetAccum<STRING> @fcards;
  SumAccum<INT> @nfraud;  MinAccum<UINT> @min_ts;  MaxAccum<UINT> @max_ts;
  SumAccum<INT> @@d1, @@d2_5, @@d6_20, @@d21_100, @@d100p;
  SumAccum<INT> @@m1, @@m2_5, @@m6_20, @@m21_100, @@m100p;
  MaxAccum<INT> @@d_max, @@m_max;
  SumAccum<INT> @@s_1h, @@s_1d, @@s_7d, @@s_30d, @@s_30dp;

  ALL_T = {Payment_Transaction.*};
  F  = SELECT t FROM ALL_T:t WHERE t.fraud_label == 1;
  FC = SELECT t FROM F:t -(Transaction_Used_Card>)- Card:c ACCUM t.@card_id += c.card_id;
  FD = SELECT d FROM FC:t -(Transaction_Used_Device>)- Device:d ACCUM d.@fcards += t.@card_id;
  FM = SELECT m FROM FC:t -(Transaction_At_Merchant>)- Merchant:m ACCUM m.@fcards += t.@card_id;
  CD = SELECT c FROM F:t -(Transaction_Used_Card>)- Card:c
       ACCUM c.@nfraud += 1, c.@min_ts += t.event_ts_ms, c.@max_ts += t.event_ts_ms;

  XD = SELECT d FROM FD:d ACCUM @@d_max += d.@fcards.size(),
        CASE WHEN d.@fcards.size() == 1 THEN @@d1 += 1
             WHEN d.@fcards.size() <= 5 THEN @@d2_5 += 1
             WHEN d.@fcards.size() <= 20 THEN @@d6_20 += 1
             WHEN d.@fcards.size() <= 100 THEN @@d21_100 += 1 ELSE @@d100p += 1 END;
  XM = SELECT m FROM FM:m ACCUM @@m_max += m.@fcards.size(),
        CASE WHEN m.@fcards.size() == 1 THEN @@m1 += 1
             WHEN m.@fcards.size() <= 5 THEN @@m2_5 += 1
             WHEN m.@fcards.size() <= 20 THEN @@m6_20 += 1
             WHEN m.@fcards.size() <= 100 THEN @@m21_100 += 1 ELSE @@m100p += 1 END;
  XC = SELECT c FROM CD:c ACCUM
        CASE WHEN c.@max_ts - c.@min_ts < 3600000 THEN @@s_1h += 1
             WHEN c.@max_ts - c.@min_ts < 86400000 THEN @@s_1d += 1
             WHEN c.@max_ts - c.@min_ts < 604800000 THEN @@s_7d += 1
             WHEN c.@max_ts - c.@min_ts < 2592000000 THEN @@s_30d += 1
             ELSE @@s_30dp += 1 END;

  PRINT @@d_max AS device_max_distinct_fraud_cards, @@m_max AS merchant_max_distinct_fraud_cards,
        @@d1 AS dev_1card, @@d2_5 AS dev_2_5cards, @@d6_20 AS dev_6_20cards,
        @@d21_100 AS dev_21_100cards, @@d100p AS dev_100plus_cards,
        @@m1 AS mer_1card, @@m2_5 AS mer_2_5cards, @@m6_20 AS mer_6_20cards,
        @@m21_100 AS mer_21_100cards, @@m100p AS mer_100plus_cards,
        @@s_1h AS fraudspan_lt_1h, @@s_1d AS fraudspan_1h_1d, @@s_7d AS fraudspan_1d_7d,
        @@s_30d AS fraudspan_7d_30d, @@s_30dp AS fraudspan_30d_plus;
"""
    ),
    # -- do party-level identity rings carry any lift? ------------------
    "rings": _q(
        """
  SumAccum<INT> @deg;  MaxAccum<INT> @ring_dev, @ring_doc, @ring_addr, @ring_ip;
  SumAccum<INT> @@n_dev, @@f_dev, @@n_nodev, @@f_nodev;
  SumAccum<INT> @@n_doc, @@f_doc, @@n_addr, @@f_addr, @@n_ip, @@f_ip;

  P = {Party.*};
  DV = SELECT d FROM P:p -(Party_Has_Device>)- Device:d ACCUM d.@deg += 1;
  ID = SELECT i FROM P:p -(Party_Has_Identity_Document>)- Identity_Document:i ACCUM i.@deg += 1;
  AD = SELECT a FROM P:p -(Party_Has_Address>)- Address:a ACCUM a.@deg += 1;
  XP = SELECT x FROM P:p -(Party_Has_IP>)- IP_Address:x ACCUM x.@deg += 1;

  R1 = SELECT p FROM DV:d -(Device_Associated_With_Party>)- Party:p WHERE d.@deg > 1 ACCUM p.@ring_dev += 1;
  R2 = SELECT p FROM ID:i -(Identity_Document_Belongs_To_Party>)- Party:p WHERE i.@deg > 1 ACCUM p.@ring_doc += 1;
  R3 = SELECT p FROM AD:a -(Address_Belongs_To_Party>)- Party:p WHERE a.@deg > 1 ACCUM p.@ring_addr += 1;
  R4 = SELECT p FROM XP:x -(IP_Associated_With_Party>)- Party:p WHERE x.@deg > 1 ACCUM p.@ring_ip += 1;

  ACC = SELECT a FROM P:p -(Party_Owns_Account>)- Account:a
        ACCUM a.@ring_dev += p.@ring_dev, a.@ring_doc += p.@ring_doc,
              a.@ring_addr += p.@ring_addr, a.@ring_ip += p.@ring_ip;
  TX = SELECT t FROM ACC:a -(Account_Initiated_Transaction>)- Payment_Transaction:t ACCUM
        CASE WHEN a.@ring_dev == 1 THEN @@n_dev += 1, CASE WHEN t.fraud_label==1 THEN @@f_dev += 1 END
             ELSE @@n_nodev += 1, CASE WHEN t.fraud_label==1 THEN @@f_nodev += 1 END END,
        CASE WHEN a.@ring_doc == 1 THEN @@n_doc += 1, CASE WHEN t.fraud_label==1 THEN @@f_doc += 1 END END,
        CASE WHEN a.@ring_addr == 1 THEN @@n_addr += 1, CASE WHEN t.fraud_label==1 THEN @@f_addr += 1 END END,
        CASE WHEN a.@ring_ip == 1 THEN @@n_ip += 1, CASE WHEN t.fraud_label==1 THEN @@f_ip += 1 END END;

  PRINT @@n_dev AS txn_shared_device, @@f_dev AS fraud_shared_device,
        @@n_nodev AS txn_no_shared_device, @@f_nodev AS fraud_no_shared_device,
        @@n_doc AS txn_shared_doc, @@f_doc AS fraud_shared_doc,
        @@n_addr AS txn_shared_addr, @@f_addr AS fraud_shared_addr,
        @@n_ip AS txn_shared_ip, @@f_ip AS fraud_shared_ip;
"""
    ),
}


def run(client: Client, sections: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"counts": {}, "sections": {}}

    print("== vertex counts ==")
    vc = client.vertex_counts()
    out["counts"]["vertices"] = vc
    for k, v in sorted(vc.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<24} {v:>12,}")

    for name in sections:
        print(f"\n== {name} ==")
        start = time.monotonic()
        result = client.interpret(SECTIONS[name])
        payload = result[0] if result else {}
        out["sections"][name] = payload
        for k, v in sorted(payload.items()):
            print(f"  {k:<36} {v:>14,}" if isinstance(v, int) else f"  {k:<36} {v}")
        print(f"  ({time.monotonic() - start:.1f}s)")

    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--section", action="append", choices=sorted(SECTIONS), default=None)
    p.add_argument("--json", help="write the raw payload here")
    args = p.parse_args(argv)

    client = Client()
    out = run(client, tuple(args.section or SECTIONS))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)

    # Every design decision in tfgnn/contract.py was taken from these numbers.
    # A reload that changes them invalidates the design, and that must surface
    # here rather than as a quietly worse metric three days into training.
    labels = out["sections"].get("labels")
    if labels:
        observed = {
            "transactions": labels["transactions"],
            "fraud": labels["fraud"],
            "label_immature": labels["label_immature"],
            "event_seq_max": labels["event_seq_max"],
            "event_ts_ms_min": labels["event_ts_ms_min"],
            "event_ts_ms_max": labels["event_ts_ms_max"],
            "max_label_delay_ms": labels["max_label_delay_ms"],
        }
        try:
            assert_measured_invariants(observed)
            print("\nmeasured invariants: unchanged since docs/CORPUS_PROFILE.md")
        except CorpusMismatch as exc:
            print(f"\n!! {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

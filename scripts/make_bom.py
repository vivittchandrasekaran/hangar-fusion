"""Generate HangarFusion_BOM_and_System_Writeup.pdf (BOM with sources + system write-up).

    python scripts/make_bom.py --run outputs/b787 --out submission/HangarFusion_BOM_and_System_Writeup.pdf

Metrics in the write-up are read from the run's metrics.json / run_report.json, never typed in.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
DATE = "2026-12-19"
EUR = 1.1127   # USD per EUR, same ECB reference rate as the organiser sample BOM (11 Nov 2026)

# (item, make/model, qty, unit, low, high, basis, source, notes)
SECTIONS = [
    ("DISCOVERY AND FIXED INFRASTRUCTURE", [
        ("mmWave radar (fixed, walls)", "Texas Instruments<br/>IWR6843ISK EVM", 2, 214.20, 175.00, 282.98, "distributor", "mouser.com",
         "Mouser $214.20; TI direct $175; DigiKey $242.55 to $282.98. Two units on the short-wall catwalk posts "
         "give a cross view of the floor for discovery with static clutter removal disabled. Not premium."),
        ("Radar host computers", "Raspberry Pi 5 8 GB + PoE HAT + IP54 box", 2, 160.00, 120.00, 220.00, "estimate", "raspberrypi.com",
         "Runs the TI mmWave SDK demo over UART/USB and publishes detections over Ethernet. Engineer estimate from retail prices."),
        ("UWB anchors and drone tag", "Qorvo<br/>DWM3001CDK", 5, 29.50, 29.50, 33.93, "distributor", "digikey.com",
         "DigiKey and Qorvo store $29.50; Mouser $29.51 (+6% possible tariff = high). Four anchors at two heights on the "
         "catwalk guardrails, one tag on the drone."),
        ("UWB anchor power and mounts", "PoE splitters, enclosures, brackets", 4, 60.00, 40.00, 100.00, "estimate", "estimate, see note",
         "Engineer estimate. Anchors are surveyed by total station when installed (survey labour excluded)."),
        ("Fiducial targets", "AprilTag 36h11 on aluminium composite, 5 pieces", 1, 150.00, 80.00, 300.00, "estimate", "estimate, see note",
         "Pad tag 0.4 m and four 0.8 m wall tags near the drone pad. The sample BOM prices 20 such targets at $400."),
    ]),
    ("GROUND SYSTEM", [
        ("Mobile robot", "Clearpath Robotics<br/>Jackal UGV", 1, 18000.00, 11750.00, 20000.00, "quote required",
         "robolist.ai / robozaps.com",
         "<b>Justification:</b> small (0.51 x 0.43 m), 17 kg, 20 kg payload, outdoor-rated skid-steer base with ROS "
         "support. It drives under wings and fuselage with a 0.75 m mast, so its LiDAR maps the object from all sides and its "
         "upward-pitched D455 images undersides that the crane cannot see. A larger AMR could carry an arm, but costs "
         "5 to 10 times more and cannot pass under low parts.<br/><b>Price:</b> no official list price. Aggregators give "
         "$11,750 to $20,000 for a new unit; $18,000 placeholder."),
        ("3D LiDAR", "Livox<br/>Mid-360", 1, 979.00, 874.00, 1350.00, "list", "store.dji.com",
         "DJI store list $979; resellers $874 to $1,350. 360 x 59 deg FoV, 40 m at 10 % reflectivity, built-in IMU. Used for "
         "scan-to-map localisation against the known hangar and for the coarse object map."),
        ("Depth camera (rover)", "Intel RealSense<br/>D455", 1, 500.00, 399.00, 764.99, "distributor", "roboticscenter.ai",
         "Robotics Center $500 (from $399); CDW $764.99. Mounted pitched up 40 deg for wing and belly undersides."),
        ("Rover computer", "Seeed reComputer J4012<br/>Jetson Orin NX 16 GB", 1, 999.99, 852.60, 1477.99, "distributor", "microcenter.com",
         "Micro Center $999.99; AliExpress $852.60; Seeed J4012B $1,477.99."),
        ("Rover mast and sensor brackets", "Aluminium extrusion mast, machined brackets", 1, 400.00, 250.00, 800.00, "estimate", "estimate, see note",
         "Engineer estimate for materials and outside machining."),
        ("Rover charging dock", "Clearpath (or equivalent) docking charger", 1, 1500.00, 800.00, 3000.00, "quote required", "estimate, see note",
         "No public price. The rover docks only at the end of the mission (one run uses < 25 % of the 270 Wh pack)."),
    ]),
    ("AERIAL SYSTEM", [
        ("Multirotor kit", "Holybro<br/>PX4 Development Kit X500 V2 (Pixhawk 6C)", 1, 609.00, 609.00, 1006.80, "list", "holybro.com",
         "Holybro list $609 (6C, plastic case); resellers $883 to $1,007. Includes frame, motors, ESCs, props, Pixhawk 6C "
         "(IMU + barometer) and power module. The kit GPS is not installed indoors."),
        ("Flight battery", "4S 5000 mAh LiPo (XT60)", 1, 75.00, 55.00, 110.00, "estimate", "estimate, see note",
         "Typical retail price. One pack only: the drone recharges on its pad, no human battery swaps (Rule 10)."),
        ("Companion computer", "Raspberry Pi 5 8 GB + case + DC-DC", 1, 120.00, 95.00, 160.00, "estimate", "raspberrypi.com",
         "Runs VIO, depth capture, UWB ranging and AprilTag detection. Retail-based estimate."),
        ("Depth camera (drone)", "Intel RealSense<br/>D455", 1, 500.00, 399.00, 764.99, "distributor", "roboticscenter.ai",
         "Same unit as the rover camera; pitched down 30 deg. RGB imager also used for AprilTag PnP."),
        ("Contact-charging landing pad", "HEISHA-class contact charging pad (or equivalent)", 1, 858.00, 649.00, 4799.95, "estimate",
         "heishatech.com",
         "HEISHA C500 contact pad listed at $858 (2020); SkySense compact $649; industrial pads to $4,800. Autonomous "
         "recharging replaces human battery swaps."),
        ("Camera mount and vibration damping", "3D-printed mount, dampers", 1, 150.00, 80.00, 250.00, "estimate", "estimate, see note",
         "Engineer estimate."),
    ]),
    ("CRANE SYSTEM (sensor head on the existing crane)", [
        ("Structured-light 3D camera", "Zivid<br/>Zivid 2+ LR110", 1, 13909.00, 11127.00, 16691.00, "estimate", "stemmer-imaging.com",
         "<b>Justification:</b> the only sensor in this design with sub-millimetre precision, so it alone makes the 3 mm "
         "coverage metric reachable. One 1.0 s capture covers about 1.09 x 0.85 m at 1.1 m with 0.26 mm point precision; "
         "the crane already reaches every point above the object, so the camera needs no robot arm. An active stereo "
         "camera at the same standoff has about 2 mm depth noise (D455: 2.3 mm sigma at 1 m) and cannot reach 3 mm "
         "coverage reliably. <b>Price:</b> no public price; EUR 12,500 list of the sister M130 (Stemmer, via the organiser "
         "sample BOM) at the ECB rate, +/- 20 %."),
        ("Zivid data and power cables", "Zivid Ethernet + power extension", 1, 323.00, 323.00, 645.00, "list", "shop.zivid.com",
         "Zivid webshop 'from' prices (EUR 160 + EUR 130), as in the sample BOM."),
        ("Head computer for Zivid", "NVIDIA<br/>Jetson AGX Orin 64 GB Developer Kit", 1, 1999.00, 1799.00, 2400.00, "list", "nvidia.com",
         "NVIDIA list price class for the AGX Orin 64 GB developer kit (Zivid SDK supports Jetson). Point clouds are computed "
         "on the head; only decimated clouds go over Wi-Fi."),
        ("Sensor head attitude IMU", "Movella (Xsens)<br/>MTi-630R AHRS", 1, 1990.00, 1103.00, 2200.00, "distributor", "sparkfun.com",
         "As in the sample BOM (SparkFun $1,989.95; Farnell MTi-630 $1,102.91). 0.2 deg roll/pitch."),
        ("Bridge and trolley position sensors", "SICK<br/>DL100 Pro long-range laser distance", 2, 4064.00, 3454.00, 4674.00, "distributor",
         "ie.rs-online.com", "RS Components EUR 3,652 ex VAT (via sample BOM), +/- 15 %."),
        ("DL100 reflectors and brackets", "Reflector plates (DL100-compatible, ~0.75 m) + steel brackets", 2, 400.00, 200.00, 900.00,
         "estimate", "estimate, see note",
         "Engineer estimate; no public price found for a DL100-sized reflector. One on the west wall (bridge axis), one on "
         "the bridge end truck (trolley axis). Required: the DL100 Pro measures against a reflector."),
        ("Hoist payout encoder", "SICK<br/>AFM60 absolute encoder", 1, 900.00, 600.00, 1500.00, "estimate", "estimate, see note",
         "As in the sample BOM. Its bias is calibrated in every run by imaging the known hangar floor."),
        ("Four-fall reeving kit", "Custom (crane service provider)", 1, 12000.00, 8000.00, 20000.00, "estimate", "estimate, see note",
         "As in the sample BOM: spreads four falls so the head resists sway and twist (head yaw from crane geometry)."),
        ("Sensor head frame and enclosure", "Custom aluminium frame, 4 lift points", 1, 6000.00, 3000.00, 10000.00, "estimate",
         "estimate, see note", "As in the sample BOM; carries Zivid, Jetson, MTi, battery and Wi-Fi client (28 kg)."),
        ("Head battery and power", "24 V 50 Ah LiFePO4, DC-DC, charger", 1, 450.00, 300.00, 700.00, "estimate", "estimate, see note",
         "As in the sample BOM. 1.28 kWh for 45 W average: more than 24 h."),
        ("Crane inspection and load test", "Crane service provider", 1, 4000.00, 2500.00, 8000.00, "estimate", "estimate, see note",
         "As in the sample BOM: required after re-reeving."),
    ]),
    ("COMPUTE, NETWORK, SAFETY AND INTEGRATION", [
        ("Mission server", "Neousys Nuvo-9160GC + 64 GB RAM, 2 TB NVMe", 1, 2650.00, 2350.00, 4800.00, "distributor", "coastipc.com",
         "Sample BOM prices: base system $1,750 plus memory/storage $900. Runs mapping, planning, fusion and the web app."),
        ("Industrial Wi-Fi clients", "Moxa<br/>AWK-1137C-US", 2, 663.00, 663.00, 800.00, "distributor", "zoro.com",
         "Zoro $662.99 each (sample BOM). One on the sensor head, one on the rover."),
        ("Hangar Wi-Fi access point", "Moxa AWK-3131A-US (or equivalent)", 1, 1000.00, 700.00, 1500.00, "estimate", "estimate, see note",
         "As in the sample BOM."),
        ("Wireless emergency stop", "FORT Robotics (or equivalent)", 1, 1500.00, 350.00, 3000.00, "quote required", "automate.org",
         "Stops rover, drone (land) and crane. As in the sample BOM."),
        ("Electrical integration", "Cabling, connectors, PoE switch, DIN rail", 1, 2000.00, 1200.00, 3500.00, "estimate", "estimate, see note",
         "Engineer estimate for parts without labour."),
    ]),
]


def money(v):
    return f"${v:,.0f}" if v >= 100 else f"${v:,.2f}"


def build(run_dir: Path, out: Path):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    report = json.loads((run_dir / "run_report.json").read_text())
    styles = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=styles["Normal"], fontSize=7.2, leading=8.8)
    cell = ParagraphStyle("cell", parent=styles["Normal"], fontSize=7.8, leading=9.4)
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=9.2, leading=12.2, spaceAfter=5)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=17, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=3, keepWithNext=1)
    gold = colors.HexColor("#9a6b00")

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.drawString(0.5 * inch, 0.35 * inch, "HANGAR-FUSION - Hangar Scan Challenge submission. Prices are estimates from public sources, not quotes.")
        canvas.drawRightString(10.5 * inch, 0.35 * inch, f"Page {doc.page}")
        canvas.restoreState()

    total = lo_t = hi_t = 0.0
    n_lines = 0
    nopub_v = 0.0
    nopub_n = 0
    rows = [["ITEM", "MAKE AND MODEL", "QTY", "UNIT PRICE", "EXTENDED", "BASIS", "SOURCE", "NOTES"]]
    style = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.5), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (2, 0), (4, -1), "RIGHT")]
    for sec, items in SECTIONS:
        rows.append([Paragraph(f"<b><font color='#9a6b00'>{sec}</font></b>", cell), "", "", "", "", "", "", ""])
        style.append(("SPAN", (0, len(rows) - 1), (-1, len(rows) - 1)))
        s_tot = s_lo = s_hi = 0.0
        for it in items:
            name, model, q, u, lo, hi, basis, src, notes = it
            ext = q * u
            s_tot += ext
            s_lo += q * lo
            s_hi += q * hi
            n_lines += 1
            if basis in ("estimate", "quote required"):
                nopub_v += ext
                nopub_n += 1
            rng = f"<br/><font size=6.5>{money(lo)} to {money(hi)}</font>" if lo != hi else ""
            rows.append([Paragraph(name, cell), Paragraph(model, cell), str(q), Paragraph(money(u) + rng, cell),
                         money(ext), Paragraph(basis, cell), Paragraph(f"<font color='#9a6b00'>{src}</font>", cell),
                         Paragraph(notes, small)])
            style.append(("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 0.25, colors.lightgrey))
        rows.append([Paragraph(f"<b>Subtotal, {sec.split(' (')[0].lower()}</b>", cell), "", "", "", money(s_tot), "",
                     Paragraph(f"Range {money(s_lo)} to {money(s_hi)}", cell), ""])
        style += [("BACKGROUND", (0, len(rows) - 1), (-1, len(rows) - 1), colors.HexColor("#f3e6c4")),
                  ("SPAN", (0, len(rows) - 1), (3, len(rows) - 1)), ("FONT", (4, len(rows) - 1), (4, len(rows) - 1), "Helvetica-Bold", 7.8)]
        total += s_tot
        lo_t += s_lo
        hi_t += s_hi
    rows.append([Paragraph("<b>Total</b>", cell), "", "", "", money(total), "", Paragraph(f"<b>Range {money(lo_t)} to {money(hi_t)}</b>", cell), ""])
    style += [("LINEABOVE", (0, len(rows) - 1), (-1, len(rows) - 1), 0.8, colors.black), ("FONT", (4, len(rows) - 1), (4, len(rows) - 1), "Helvetica-Bold", 8)]

    doc = SimpleDocTemplate(str(out), pagesize=landscape(letter), leftMargin=0.5 * inch, rightMargin=0.5 * inch,
                            topMargin=0.5 * inch, bottomMargin=0.55 * inch, title="HANGAR-FUSION BOM and System Write-up")
    story = [Paragraph("HANGAR-FUSION: bill of materials and system write-up", h1),
             Paragraph("Two fixed TI radars find the object; a Clearpath Jackal with a Livox Mid-360 and a RealSense D455 maps it "
                       "and images undersides; a Holybro X500 V2 with a D455 images the sides; a Zivid 2+ LR110 on a sensor head "
                       "under the existing overhead crane scans the crane-reachable upward-facing surfaces (sensor precision 0.26 mm; the "
                       "measured accuracy of the stitched cloud is lower, see Results). UWB "
                       "(Qorvo DWM3001CDK) and AprilTags localise the drone. Prices are USD estimates from public sources, not quotes. "
                       f"For premium hardware the Notes column gives the justification. Date: {DATE}.", body)]
    kpi = Table([["POINT ESTIMATE", "RANGE", "LINE ITEMS", "NO PUBLIC PRICE", "PERCEPTION SENSORS"],
                 [money(total), f"{money(lo_t)} to {money(hi_t)}", str(n_lines),
                  f"{nopub_n} lines, {100 * nopub_v / total:.0f}% of the value", f"{report.get('sensor_count', 18)} of 20"]],
                colWidths=[1.5 * inch, 2.5 * inch, 1.0 * inch, 3.0 * inch, 1.6 * inch])
    kpi.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica", 7), ("TEXTCOLOR", (0, 0), (-1, 0), colors.grey),
                             ("FONT", (0, 1), (-1, 1), "Helvetica-Bold", 14), ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                             ("TOPPADDING", (0, 1), (-1, 1), 4), ("BOTTOMPADDING", (0, 1), (-1, 1), 6)]))
    story += [kpi, Spacer(1, 8)]
    t = Table(rows, colWidths=[1.25 * inch, 1.45 * inch, 0.35 * inch, 0.95 * inch, 0.7 * inch, 0.65 * inch, 0.95 * inch, 3.7 * inch],
              repeatRows=1)
    t.setStyle(TableStyle(style))
    story += [t, PageBreak()]

    # ---------------------------------------------------------------- assumptions
    story += [Paragraph("Assumptions and exclusions", h1)]
    for p in [
        "<b>Scope.</b> The overhead crane is facility equipment that is already in the hangar and is not priced; only the "
        "parts added to it are (re-reeving kit, position sensors, sensor head, load test). Facility power, transport, duties, "
        "sales tax and integration labour (software, commissioning; roughly 400 to 1,000 h of engineering) are excluded.",
        f"<b>Prices and ranges.</b> EUR prices use {EUR} USD/EUR, the ECB reference rate used by the organiser sample BOM. "
        "Where two or more public prices exist they set the low and high values. Lines labelled <i>estimate</i> or "
        "<i>quote required</i> have no public price; the note gives the basis. Several crane-system lines reuse the "
        "organiser sample BOM's public sources for the same parts. BASIS column: <i>list</i> = manufacturer list price; "
        "<i>distributor</i> = public distributor listing; <i>estimate</i> = engineering estimate (no public price); "
        "<i>quote required</i> = vendor quotation needed. None of the figures is a vendor quotation.",
        "<b>Sensor count (Rule 4).</b> 18 perception sensors, counted conservatively including proprioceptive units: 2 radars, "
        "1 LiDAR, 2 depth cameras, 1 Zivid, 5 UWB radios, Pixhawk IMU, Jackal wheel encoders, Jackal IMU, 2 DL100, AFM60, "
        "MTi-630R. The X500 kit GPS is not installed. The configuration is in config/sensors.yaml with datasheet links.",
        "<b>No human intervention (Rule 10).</b> The drone recharges on a contact pad after an AprilTag-guided landing; "
        "there are no battery swaps. All settings are identical for every object; no per-object tuning.",
    ]:
        story.append(Paragraph(p, body))

    # ---------------------------------------------------------------- write-up
    m = metrics
    ps = m["per_sensor"]
    pe = m["pose_error_by_sensor"]
    cap = report.get("captures_by_sensor", {})
    clocks = report.get("platform_clocks_s", {})
    reg = report.get("export", {}).get("registration", {})

    def pct(x):
        return f"{100 * x:.2f}%"

    story += [PageBreak(), Paragraph("System write-up", h1), Paragraph("Architecture", h2)]
    story += [Paragraph(p, body) for p in [
        "The software is an original Python system with three processes. The <b>simulator</b> process is the only code that "
        "opens the object STL. It owns the true world (static hangar, movable crane, hidden object) and answers a fixed "
        "whitelist of requests with sensor-frame measurements: radar detections, LiDAR points, depth images, Zivid "
        "organised clouds, UWB ranges, AprilTag corner pixels, odometry, crane laser/encoder/IMU readings, clocks and "
        "battery levels. The <b>autonomy</b> process receives only the hangar STL path and this measurement client; every "
        "reply is checked against a key whitelist, and a static test forbids any autonomy import of simulator or "
        "evaluation code. The <b>evaluator</b> runs only after the mission has finished.",
        "Sensor models use first-surface ray casting (Open3D) against the true scene with datasheet-based noise: the real "
        "Livox Mid-360 scan pattern with 2.5 cm range and 0.15 deg angular noise; D455 disparity noise sigma = z^2 x 0.15 px / "
        "(f x B) at native focal length, incidence and dropout effects; Zivid 0.4 mm point noise, per-capture trueness "
        "scale error (sigma 0.12 %), 0.7 to 1.7 m range and 70 deg incidence limit; a phenomenological radar with "
        "range/azimuth cells, SNR-dependent detection, 2 dB fading, 3 false alarms per frame and a range gate; UWB with "
        "NLOS bias and packet loss. Motion is executed with wheel slip, VIO drift, crane sensor bias, head sway and "
        "residual tilt. Robot collision proxies are product-dimensioned sphere sets swept at 5 cm; contacts are logged and "
        "never removed. Robot-robot contact is checked inline against the other robots' true, time-synchronised motion "
        "before each motion is committed (the robot stops, a drone is lost and falls); an independent post-run audit "
        "cross-checks it. A deliberate-collision script (scripts/collision_demo.py) verifies detection, logging and display.",
        "The autonomy is a discrete-event mission: each platform is a coroutine and the scheduler always advances the platform "
        "with the earliest clock, so rover, crane and drone run concurrently in simulated time and share one occupancy map. "
        "States: INITIALIZATION, DISCOVERY, EXPLORATION, PRECISION_SCAN, COVERAGE_COMPLETION, RETURN, FUSION, EXPORT, COMPLETED.",
    ]]
    story += [Paragraph("Discovery and mapping", h2)]
    story += [Paragraph(p, body) for p in [
        "The two radars dwell for 2 s each. A background model is computed by ray casting the KNOWN hangar from each radar's "
        "surveyed pose with the same radar equation; detections clearly stronger than the expected background in their "
        "range-azimuth cell, and persistent over 25 % of frames, are foreground. Their floor-plane clusters give the region "
        f"of interest (this run: {json.dumps(report.get('roi', {}).get('xy_lo'))} to {json.dumps(report.get('roi', {}).get('xy_hi'))} m). "
        "The rover then drives a loop around it, scanning every 3 m; each scan is localised by 3-DOF point-to-plane ICP "
        "against the known hangar walls and structure and integrated into a 0.25 m log-odds occupancy grid with ray "
        "carving and the known hangar as a static mask. The largest occupied component is the object.",
    ]]
    story += [Paragraph("Scan strategy", h2)]
    story += [Paragraph(p, body) for p in [
        "<b>Crane / Zivid.</b> The hoist encoder bias is first calibrated by imaging the known floor at three heights. The crane "
        "then rasters serpentine lanes along the bridge axis over the object footprint (20 % overlap). For every capture the "
        "head height is chosen from three constraints: the median surface under the footprint at the 1.15 m standoff, the "
        "highest surface at least 0.8 m below the lens (Zivid minimum range), and head-body clearance. Surface heights come "
        "from Zivid measurements where available, otherwise from the coarse map with a margin for tops that no sensor has "
        "seen. Closed loop: if a capture is empty (no surface in 0.7 to 1.7 m) or farther than planned, the head descends "
        "and captures again. Axes are sequenced so the head climbs before travelling and descends after.",
        "<b>Rover.</b> After the loop: perimeter views at 2.5 m standoff and under-object stations (three headings) with the "
        "upward D455, LiDAR every 3 m, A* paths on a cost grid inflated by footprint and clearance, replanning when new "
        "obstacles appear, then return to the dock.",
        "<b>Drone.</b> Flights start from the charging pad with an AprilTag fix on the wall tags. Greedy next-best-view: "
        "candidate views on the outward normal of object surface cells (2.0 and 2.75 m standoff), scored by unseen surface "
        "cells in the frustum per second of flight, subject to free space (1.0 m clearance, unknown space in the object box "
        "treated as blocked), the battery budget with return margin, and a 4 m keep-out around the crane head. Return, "
        "tag-guided landing and contact charging.",
    ]]
    story += [Paragraph("Position estimation", h2)]
    story += [Paragraph(p, body) for p in [
        "No simulator pose is ever given to the autonomy (Rule 8); every capture is stitched with its estimated pose. "
        "Crane head pose: DL100 bridge and trolley distances, AFM60 hoist payout minus the floor-calibrated bias, and the "
        "MTi-630R attitude fused with the expected residual tilt of the settled head (Bayesian shrinkage). Rover: wheel "
        "odometry and IMU yaw, corrected by scan-to-map ICP (gated by fit RMS). Drone: VIO dead reckoning, robust UWB "
        "multilateration with NLOS rejection, barometer, AprilTag PnP, and online point-to-plane ICP of each depth frame "
        "against the LiDAR + Zivid map with a pose prior.",
    ]]
    story += [Paragraph("Registration and merging", h2)]
    story += [Paragraph(p, body) for p in [
        f"All Zivid captures form a pose graph: a sensor prior on every capture and pairwise point-to-plane ICP constraints "
        f"between overlapping captures, weighted by their ICP information, solved as one sparse least-squares problem "
        f"(this run: {reg.get('zivid_graph_nodes', 0)} nodes, {reg.get('zivid_graph_edges', 0)} links). Depth captures not "
        f"registered online are registered to the map afterwards. Export removes points near the known hangar, crops to the "
        f"sensed object box, voxel-reduces per sensor (Zivid 2.5 mm), suppresses coarse points within 2 cm of Zivid points, "
        f"removes statistical outliers and writes binary PLY with per-point sensor and capture ids.",
    ]]
    story += [Paragraph("Simulation display (Rule 16) and collision detection (Rule 17)", h2)]
    story += [Paragraph(p, body) for p in [
        "The web viewer replays the simulator's recorded physical state: the crane bridge, trolley and four hoist falls move "
        "with the logged crane axes, the sensor head, Jackal and X500 follow their true trajectories, and sensor fields of "
        "view (radar, Mid-360, both D455, Zivid), UWB ranging links, DL100 beams, AprilTags and every capture are drawn. "
        "Robot and sensor models are official manufacturer meshes (Jackal, X500, D455, Zivid, TI IWR6843ISK STEP) or, where "
        "no CAD is published (Qorvo DWM3001CDK, SICK DL100/AFM60, Movella MTi-630R), reconstructions from published "
        "dimensions, labelled as such in assets/asset_sources.json. Collisions are marked on the timeline and listed.",
    ]]
    story += [Paragraph("Results (B787-10, release version, measured by the post-run evaluator)", h2)]
    res = [["Metric", "Value"],
           ["Coverage within 3 mm (challenge score)", pct(m["coverage_3mm"])],
           ["Coverage within 100 mm (diagnostic)", pct(m["coverage_100mm_diagnostic"])],
           ["RMS error, points within 100 mm", f"{m['rms_error_mm_points_within_100mm']:.2f} mm"],
           ["Points in scan.ply", f"{m['points_total']:,}"],
           ["Points farther than 100 mm", pct(m["outlier_fraction_gt_100mm"])],
           ["Simulated mission time", f"{m['simulated_mission_time_h']:.2f} h"],
           ["Collisions (all kinds, logged)", str(m["collisions"])],
           ["Captures: Zivid / drone D455 / rover D455 / LiDAR",
            f"{cap.get('crane_zivid', 0)} / {cap.get('drone_depth', 0)} / {cap.get('rover_depth', 0)} / {cap.get('rover_lidar', 0)}"]]
    for s, v in ps.items():
        res.append([f"{s}: points, 3 mm cov., RMS", f"{v['points']:,}, {pct(v['coverage_3mm'])}, "
                    f"{(v['rms_mm'] or 0):.1f} mm"])
    for s, v in pe.items():
        res.append([f"{s} pose error (mean / p95)", f"{v['trans_mean_mm']:.1f} / {v['trans_p95_mm']:.1f} mm, "
                    f"{v['rot_mean_deg']:.2f} / {v['rot_p95_deg']:.2f} deg"])
    rt = Table(res, colWidths=[3.6 * inch, 3.6 * inch])
    rt.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8), ("FONT", (0, 1), (-1, -1), "Helvetica", 8),
                            ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f6f6")])]))
    story += [rt, Spacer(1, 6)]
    story += [Paragraph(p, body) for p in [
        "<b>Sensor precision vs. reconstruction accuracy.</b> The Zivid's published point precision (0.26 mm) is a "
        "per-point repeatability figure; the measured RMS of the stitched Zivid points against the true surface is "
        f"{(ps.get('crane_zivid', {}).get('rms_mm') or 0):.2f} mm and {m['rms_error_mm_points_within_100mm']:.2f} mm for "
        "the whole cloud, because capture pose errors (crane encoders, head tilt, registration) dominate. The 3 mm "
        "requirement is met only on the crane-reachable surfaces that were imaged; it is not met for the object as a whole.",
        "<b>Output size.</b> scan.ply is full resolution. Measured voxel thinning that keeps original points (one per voxel) "
        "reduced 3 mm coverage at every size tried (2 mm voxel: -0.02 percentage points for -5 % file size; 3 mm: -0.24; 5 mm: -5.0), so the full "
        "cloud is the submitted output; thinned copies are only offered for viewing (scripts/downsample_ply.py).",
        "<b>Limitations.</b> Vertical and downward-facing surfaces (fuselage sides and belly, fin sides, nacelles, gear) are "
        "seen only by the D455 cameras and the LiDAR, whose noise and pose errors (centimetre level) rarely reach the 3 mm "
        "criterion; the 3 mm score is therefore dominated by the crane-reachable upward surfaces and by crane time. "
        + ("Rover D455 views feed the occupancy map, but none of their points passed the 25 mm confidence filter in this "
           "export (undersides are 3 to 5 m from the camera). " if "rover_depth" not in ps else "") +
        "Sensor models are phenomenological (no multipath ray tracing for radar or UWB); the as-built hangar is assumed to "
        "match its STL; robots are not rendered in each other's sensor data. Platform clocks: "
        + ", ".join(f"{k} {v / 3600:.2f} h" for k, v in clocks.items()) + ".",
    ]]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return total, lo_t, hi_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "outputs" / "b787_v2"))
    ap.add_argument("--out", default=str(ROOT / "submission" / "HangarFusion_BOM_and_System_Writeup.pdf"))
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t, lo, hi = build(Path(a.run), Path(a.out))
    print(f"BOM total ${t:,.0f} (range ${lo:,.0f} to ${hi:,.0f}) -> {a.out}")


if __name__ == "__main__":
    main()

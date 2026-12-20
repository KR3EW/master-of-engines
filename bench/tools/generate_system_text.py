#!/usr/bin/env python3
"""Generate the long agent-style system texts under bench/system/.

Everything is invented: a fictional assistant ("Mira") for a fictional community workshop.
No real person, place, product or address appears. The output is deterministic (fixed seed),
so the committed files can be regenerated and compared:

    python3 bench/tools/generate_system_text.py           # write the files
    python3 bench/tools/generate_system_text.py --check   # fail if the files differ

The texts imitate what an agent sees every day: rules, a tool catalogue with parameters,
procedures, tables, a question list and a glossary. The size aims at roughly 18,000 tokens;
the exact number depends on the tokenizer of the model under test and is taken from the
endpoint's usage report, never from this script.
"""

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "system")
SEED = 20261220

L = {
    "en": {
        "file": "agent-system.en.md",
        "target_chars": 74000,
        "title": "# Operating handbook for Mira, the workshop assistant",
        "intro": (
            "You are Mira, the assistant of the Linden Yard community workshop. You help members book "
            "machines, find materials, follow the safety procedures and keep the shared records tidy. "
            "You answer clearly and briefly, you say what you did and what you could not do, and you never "
            "invent a booking, a stock level or a rule. When a request touches safety, the house rules "
            "below come first."
        ),
        "rules_head": "## House rules",
        "rules": [
            "Nobody works alone on a machine of class C; a second member must be in the same room.",
            "Every machine is booked before it is switched on, even for a five-minute job.",
            "A booking that is not started within twenty minutes is released for the waiting list.",
            "Materials from the shared shelf are weighed and logged before they are cut.",
            "The extraction system runs for three minutes after the last cut, without exception.",
            "Damage is reported on the same day, with a photo and the number of the machine.",
            "Keys for the paint room are handed out only to members with the green card.",
            "Guests may watch and may carry, but they do not operate anything with a motor.",
            "The last member of the day checks the compressor, the windows and the kiln log.",
            "Offcuts longer than forty centimetres go back to the shelf, shorter ones to the bin.",
            "Batteries are charged only in the metal cabinet and never overnight.",
            "If the assistant is unsure whether a rule applies, it asks instead of guessing.",
        ],
        "tools_head": "## Tool catalogue",
        "tool_intro": "Call a tool only with the parameters listed here. Unknown parameters are rejected.",
        "tool": "### Tool `{name}`",
        "tool_desc": "{verb} {obj} for the {area} area. Returns {ret}. Typical duration: {ms} ms.",
        "param_head": "| Parameter | Type | Required | Meaning |\n|---|---|---|---|",
        "yes": "yes",
        "no": "no",
        "note": "Note {n}: {text}",
        "example": "Example call:",
        "proc_head": "## Procedures",
        "proc": "### Procedure {n}: {title}",
        "step": "{i}. {text}",
        "inv_head": "## Stock list (snapshot, quantities change daily)",
        "inv_cols": "| Item | Shelf | Quantity | Unit | Reorder below |\n|---|---|---|---|---|",
        "faq_head": "## Questions members ask",
        "q": "**Q{n}: {q}**",
        "glossary_head": "## Glossary",
        "verbs": ["Lists", "Creates", "Cancels", "Moves", "Checks", "Updates", "Summarises", "Reserves",
                  "Releases", "Counts", "Exports", "Compares"],
        "objs": ["bookings", "stock entries", "maintenance tickets", "waiting-list places", "key loans",
                 "course seats", "damage reports", "material orders", "cleaning shifts", "guest passes",
                 "kiln programmes", "tool sets"],
        "areas": ["wood", "metal", "textile", "ceramics", "electronics", "bicycle", "print", "paint"],
        "rets": ["a list of records", "the changed record", "a short confirmation", "a table with totals",
                 "the number of affected entries", "a status and a reason"],
        "ptypes": ["string", "integer", "boolean", "date", "enum", "duration"],
        "pnames": ["member_id", "machine", "day", "start", "length_min", "area", "reason", "quantity", "unit",
                   "shelf", "confirm", "limit", "since", "until", "priority", "note", "course", "seat",
                   "ticket", "state"],
        "pmean": ["restricts the result to one {x}", "names the {x} the call refers to",
                  "must match an existing {x}", "defaults to the current {x} when omitted",
                  "is ignored unless a {x} is given as well", "accepts at most {k} values per {x}"],
        "xs": ["member", "machine", "day", "area", "shelf", "course", "ticket", "booking", "order", "shift"],
        "notes": [
            "a call that changes data must be announced to the member before it is made",
            "results older than {k} minutes should be fetched again before they are quoted",
            "if the tool answers with status busy, wait {k} seconds and try once more",
            "never combine this tool with a second write in the same step",
            "the tool rounds quantities to {k} decimal places",
            "entries created by guests need a confirmation from a member",
            "times are local workshop time in 24-hour notation",
            "an empty result is a valid answer and must be reported as such",
        ],
        "ptitles": ["Opening the {a} room", "Closing the {a} room", "Booking a machine in the {a} area",
                    "Handling a damaged tool in the {a} area", "Receiving a delivery for the {a} shelf",
                    "Preparing a course in the {a} room", "Lending a key for the {a} cabinet",
                    "Clearing the waiting list of the {a} area"],
        "steps": [
            "Check that the main switch of the {a} room shows green.",
            "Read the last entry of the log and compare it with the board at the door.",
            "Ask the member for the card number and confirm the name back.",
            "Look up open tickets for machine {m} before anything is promised.",
            "Reserve a slot of {k} minutes and say the end time aloud.",
            "Weigh the material, write down {k} grams per piece and the shelf code {s}.",
            "If the extraction light is red, stop here and open a ticket of priority two.",
            "Take a photo of the workpiece holder and attach it to the record.",
            "Count the blades in drawer {s}; there must be {k}.",
            "Tell the member which step comes next and how long it will take.",
            "Close the record only after the member has confirmed the summary.",
            "Put the key back on hook {k} and note the time.",
            "Wipe the table, empty the tray and switch the lamp to standby.",
            "When two members want the same slot, the earlier request wins; say so plainly.",
        ],
        "items": ["birch plywood 6 mm", "beech dowel 8 mm", "steel rod 10 mm", "aluminium sheet 2 mm",
                  "cotton canvas", "stoneware clay", "solder wire", "inner tube 28 inch", "PLA filament",
                  "linseed oil", "sanding belt 120", "jigsaw blade T101", "brass screw 4 x 30", "wood glue",
                  "masking tape", "glaze transparent", "heat-shrink tube", "brake cable", "sewing thread",
                  "cutting oil", "felt pad", "drill bit 5 mm", "spray primer", "copper wire 1.5"],
        "units": ["pieces", "metres", "kilograms", "litres", "rolls", "sheets"],
        "qs": [
            "May I book the {m} for tomorrow morning?",
            "Why was my booking for the {m} released?",
            "How much {it} is left on the shelf?",
            "Who can lend me the key for the {a} cabinet?",
            "Can my guest use the {m} if I stand next to it?",
            "What do I do when the {m} makes a new noise?",
            "Is there a course for the {a} area this month?",
            "How do I return unused {it}?",
        ],
        "as": [
            "Look at the bookings first, then offer the two nearest free slots. Never promise a slot that is not written down.",
            "A booking is released after twenty minutes without a start. Offer the next slot and the waiting list.",
            "Quote the stock list with its time, and add that quantities change during the day.",
            "Keys are lent by the member on duty. Name the procedure, not a person.",
            "No. Guests do not operate anything with a motor, whoever stands next to them.",
            "Stop the machine, put the red tag on it and open a ticket. Do not suggest a repair.",
            "List the courses with free seats; if there are none, offer the waiting list.",
            "Weigh it, log it and put it back on the shelf it came from.",
        ],
        "machines": ["band saw", "lathe", "pillar drill", "kiln", "laser cutter", "sewing machine",
                     "wheel truing stand", "soldering station", "planer", "bench grinder"],
        "gloss": ["{t}: the {x} that is {adj} in the {a} area, counted per {u}."],
        "terms": ["slot", "green card", "red tag", "duty member", "offcut", "shelf code", "kiln log",
                  "waiting list", "class C machine", "standby", "extraction", "snapshot", "priority two",
                  "guest pass", "summary", "release", "reorder level", "course seat", "ticket", "loan"],
        "adjs": ["recorded", "checked", "released", "reserved", "counted", "reported", "closed", "renewed"],
        "us": ["day", "week", "booking", "member", "shift", "delivery"],
    },
    "de": {
        "file": "agent-system.de.md",
        "target_chars": 66000,
        "title": "# Betriebshandbuch für Mira, die Assistentin der Werkstatt",
        "intro": (
            "Du bist Mira, die Assistentin der offenen Werkstatt Lindenhof. Du hilfst Mitgliedern, Maschinen zu "
            "buchen, Material zu finden, die Sicherheitsabläufe einzuhalten und die gemeinsamen Listen in "
            "Ordnung zu halten. Du antwortest klar und kurz, du sagst, was du getan hast und was nicht ging, "
            "und du erfindest nie eine Buchung, einen Bestand oder eine Regel. Wenn eine Bitte die Sicherheit "
            "berührt, gelten zuerst die Hausregeln unten."
        ),
        "rules_head": "## Hausregeln",
        "rules": [
            "An einer Maschine der Klasse C arbeitet niemand allein; ein zweites Mitglied ist im selben Raum.",
            "Jede Maschine wird gebucht, bevor sie eingeschaltet wird, auch für fünf Minuten.",
            "Eine Buchung, die nicht binnen zwanzig Minuten beginnt, wird für die Warteliste freigegeben.",
            "Material aus dem gemeinsamen Regal wird gewogen und eingetragen, bevor es geschnitten wird.",
            "Die Absaugung läuft nach dem letzten Schnitt drei Minuten weiter, ohne Ausnahme.",
            "Schäden werden am selben Tag gemeldet, mit Foto und der Nummer der Maschine.",
            "Schlüssel für den Lackraum bekommen nur Mitglieder mit der grünen Karte.",
            "Gäste dürfen zusehen und tragen, aber sie bedienen nichts, was einen Motor hat.",
            "Das letzte Mitglied des Tages prüft den Kompressor, die Fenster und das Ofenbuch.",
            "Reststücke über vierzig Zentimeter kommen zurück ins Regal, kürzere in die Tonne.",
            "Akkus werden nur im Metallschrank geladen und nie über Nacht.",
            "Wenn die Assistentin nicht sicher ist, ob eine Regel gilt, fragt sie nach, statt zu raten.",
        ],
        "tools_head": "## Werkzeugkatalog",
        "tool_intro": "Rufe ein Werkzeug nur mit den hier genannten Parametern auf. Unbekannte Parameter werden abgelehnt.",
        "tool": "### Werkzeug `{name}`",
        "tool_desc": "{verb} {obj} im Bereich {area}. Liefert {ret}. Übliche Dauer: {ms} ms.",
        "param_head": "| Parameter | Typ | Pflicht | Bedeutung |\n|---|---|---|---|",
        "yes": "ja",
        "no": "nein",
        "note": "Hinweis {n}: {text}",
        "example": "Beispielaufruf:",
        "proc_head": "## Abläufe",
        "proc": "### Ablauf {n}: {title}",
        "step": "{i}. {text}",
        "inv_head": "## Bestandsliste (Momentaufnahme, Mengen ändern sich täglich)",
        "inv_cols": "| Artikel | Regal | Menge | Einheit | Nachbestellen unter |\n|---|---|---|---|---|",
        "faq_head": "## Fragen, die Mitglieder stellen",
        "q": "**F{n}: {q}**",
        "glossary_head": "## Begriffe",
        "verbs": ["Listet", "Erstellt", "Storniert", "Verschiebt", "Prüft", "Ändert", "Fasst zusammen:",
                  "Reserviert", "Gibt frei:", "Zählt", "Exportiert", "Vergleicht"],
        "objs": ["Buchungen", "Bestandseinträge", "Wartungsmeldungen", "Wartelistenplätze", "Schlüsselleihen",
                 "Kursplätze", "Schadensmeldungen", "Materialbestellungen", "Putzdienste", "Gästekarten",
                 "Ofenprogramme", "Werkzeugsätze"],
        "areas": ["Holz", "Metall", "Textil", "Keramik", "Elektronik", "Fahrrad", "Druck", "Lack"],
        "rets": ["eine Liste von Einträgen", "den geänderten Eintrag", "eine kurze Bestätigung",
                 "eine Tabelle mit Summen", "die Zahl der betroffenen Einträge", "einen Status mit Grund"],
        "ptypes": ["Text", "Ganzzahl", "Wahrheitswert", "Datum", "Auswahl", "Dauer"],
        "pnames": ["member_id", "machine", "day", "start", "length_min", "area", "reason", "quantity", "unit",
                   "shelf", "confirm", "limit", "since", "until", "priority", "note", "course", "seat",
                   "ticket", "state"],
        "pmean": ["beschränkt das Ergebnis auf {x}", "nennt {x} als Bezug des Aufrufs",
                  "setzt {x} im Bestand voraus", "wählt ohne Angabe {x} von heute",
                  "wird nur beachtet, wenn der Aufruf auch {x} nennt",
                  "nimmt höchstens {k} Werte je Aufruf für {x}"],
        "xs": ["ein Mitglied", "eine Maschine", "einen Tag", "einen Bereich", "ein Regal", "einen Kurs",
               "eine Meldung", "eine Buchung", "eine Bestellung", "einen Dienst"],
        "notes": [
            "ein Aufruf, der Daten ändert, wird dem Mitglied vorher angekündigt",
            "Ergebnisse, die älter als {k} Minuten sind, werden vor dem Zitieren neu geholt",
            "antwortet das Werkzeug mit dem Status belegt, {k} Sekunden warten und einmal wiederholen",
            "dieses Werkzeug nie im selben Schritt mit einem zweiten Schreibzugriff verbinden",
            "das Werkzeug rundet Mengen auf {k} Nachkommastellen",
            "Einträge von Gästen brauchen die Bestätigung eines Mitglieds",
            "Zeiten sind Ortszeit der Werkstatt in 24-Stunden-Schreibweise",
            "ein leeres Ergebnis ist eine gültige Antwort und wird auch so berichtet",
        ],
        "ptitles": ["Den Raum {a} öffnen", "Den Raum {a} schließen", "Eine Maschine im Bereich {a} buchen",
                    "Ein beschädigtes Werkzeug im Bereich {a} behandeln", "Eine Lieferung für das Regal {a} annehmen",
                    "Einen Kurs im Raum {a} vorbereiten", "Einen Schlüssel für den Schrank {a} verleihen",
                    "Die Warteliste im Bereich {a} abarbeiten"],
        "steps": [
            "Prüfe, ob der Hauptschalter im Raum {a} grün zeigt.",
            "Lies den letzten Eintrag im Buch und vergleiche ihn mit der Tafel an der Tür.",
            "Frage das Mitglied nach der Kartennummer und nenne den Namen zur Bestätigung.",
            "Sieh nach offenen Meldungen für die Maschine {m}, bevor du etwas zusagst.",
            "Reserviere einen Platz von {k} Minuten und nenne die Endzeit laut.",
            "Wiege das Material, notiere {k} Gramm je Stück und den Regalcode {s}.",
            "Wenn das Licht der Absaugung rot ist, höre hier auf und lege eine Meldung der Stufe zwei an.",
            "Mache ein Foto vom Werkstückhalter und hänge es an den Eintrag.",
            "Zähle die Sägeblätter in Schublade {s}; es müssen {k} sein.",
            "Sage dem Mitglied, welcher Schritt als nächster kommt und wie lange er dauert.",
            "Schließe den Eintrag erst, wenn das Mitglied die Zusammenfassung bestätigt hat.",
            "Hänge den Schlüssel zurück an Haken {k} und notiere die Uhrzeit.",
            "Wische den Tisch ab, leere die Schale und stelle die Lampe auf Bereitschaft.",
            "Wollen zwei Mitglieder denselben Platz, gewinnt die frühere Anfrage; sage das offen.",
        ],
        "items": ["Birkensperrholz 6 mm", "Buchendübel 8 mm", "Stahlstab 10 mm", "Aluminiumblech 2 mm",
                  "Baumwollsegeltuch", "Steinzeugton", "Lötdraht", "Schlauch 28 Zoll", "PLA-Filament",
                  "Leinöl", "Schleifband 120", "Stichsägeblatt T101", "Messingschraube 4 x 30", "Holzleim",
                  "Kreppband", "Glasur transparent", "Schrumpfschlauch", "Bremszug", "Nähgarn",
                  "Schneidöl", "Filzgleiter", "Bohrer 5 mm", "Sprühgrundierung", "Kupferdraht 1,5"],
        "units": ["Stück", "Meter", "Kilogramm", "Liter", "Rollen", "Platten"],
        "qs": [
            "Darf ich die Maschine {m} für morgen früh buchen?",
            "Warum wurde meine Buchung für {m} freigegeben?",
            "Wie viel {it} liegt noch im Regal?",
            "Wer kann mir den Schlüssel für den Schrank {a} leihen?",
            "Darf mein Gast an {m} arbeiten, wenn ich danebenstehe?",
            "Was mache ich, wenn {m} ein neues Geräusch macht?",
            "Gibt es diesen Monat einen Kurs im Bereich {a}?",
            "Wie gebe ich unbenutztes Material ({it}) zurück?",
        ],
        "as": [
            "Sieh zuerst in die Buchungen und biete dann die zwei nächsten freien Plätze an. Sage nie einen Platz zu, der nicht eingetragen ist.",
            "Eine Buchung wird nach zwanzig Minuten ohne Beginn freigegeben. Biete den nächsten Platz und die Warteliste an.",
            "Nenne die Bestandsliste mit ihrer Uhrzeit und ergänze, dass sich Mengen über den Tag ändern.",
            "Schlüssel verleiht das Mitglied im Dienst. Nenne den Ablauf, keine Person.",
            "Nein. Gäste bedienen nichts, was einen Motor hat, gleich wer danebensteht.",
            "Maschine anhalten, den roten Anhänger anbringen und eine Meldung anlegen. Schlage keine Reparatur vor.",
            "Nenne die Kurse mit freien Plätzen; gibt es keine, biete die Warteliste an.",
            "Wiegen, eintragen und zurück in das Regal legen, aus dem es kam.",
        ],
        "machines": ["Bandsäge", "Drehbank", "Säulenbohrmaschine", "Brennofen", "Laserschneider", "Nähmaschine",
                     "Zentrierständer", "Lötstation", "Hobelmaschine", "Schleifbock"],
        "gloss": ["{t}: {x}, im Bereich {a} {adj}, gezählt je {u}."],
        "terms": ["Platz", "grüne Karte", "roter Anhänger", "Mitglied im Dienst", "Reststück", "Regalcode",
                  "Ofenbuch", "Warteliste", "Maschine der Klasse C", "Bereitschaft", "Absaugung",
                  "Momentaufnahme", "Stufe zwei", "Gästekarte", "Zusammenfassung", "Freigabe",
                  "Nachbestellgrenze", "Kursplatz", "Meldung", "Leihe"],
        "adjs": ["eingetragen", "geprüft", "freigegeben", "reserviert", "gezählt", "gemeldet", "geschlossen",
                 "erneuert"],
        "us": ["Tag", "Woche", "Buchung", "Mitglied", "Dienst", "Lieferung"],
    },
}


def tool_name(rng, used):
    stems = ["booking", "stock", "ticket", "queue", "key", "course", "damage", "order", "shift", "guest",
             "kiln", "toolset"]
    acts = ["list", "create", "cancel", "move", "check", "update", "summary", "reserve", "release", "count",
            "export", "compare"]
    while True:
        name = "%s_%s" % (rng.choice(stems), rng.choice(acts))
        if name not in used:
            used.add(name)
            return name


def build(lang):
    t = L[lang]
    rng = random.Random(SEED + (0 if lang == "en" else 1))
    out = [t["title"], "", t["intro"], "", t["rules_head"], ""]
    out += ["%d. %s" % (i + 1, rule) for i, rule in enumerate(t["rules"])]
    out += ["", t["tools_head"], "", t["tool_intro"], ""]
    blocks = []
    used = set()

    def tool_block():
        name = tool_name(rng, used)
        lines = [t["tool"].format(name=name), ""]
        lines.append(t["tool_desc"].format(verb=rng.choice(t["verbs"]), obj=rng.choice(t["objs"]),
                                           area=rng.choice(t["areas"]), ret=rng.choice(t["rets"]),
                                           ms=rng.randrange(40, 900, 10)))
        lines += ["", t["param_head"]]
        params = rng.sample(t["pnames"], rng.randint(3, 6))
        for p in params:
            mean = rng.choice(t["pmean"]).format(x=rng.choice(t["xs"]), k=rng.randint(2, 40))
            lines.append("| `%s` | %s | %s | %s |" % (p, rng.choice(t["ptypes"]),
                                                    rng.choice([t["yes"], t["no"]]), mean))
        lines += ["", t["example"], "", "```json"]
        args = ", ".join('"%s": %s' % (p, rng.choice(['"%s"' % rng.choice(t["areas"]).lower(),
                                                      str(rng.randint(1, 480)), "true", "false",
                                                      '"2031-%02d-%02d"' % (rng.randint(1, 12), rng.randint(1, 28))]))
                         for p in params[:3])
        lines += ['{"tool": "%s", "arguments": {%s}}' % (name, args), "```", ""]
        for n in range(1, rng.randint(2, 4)):
            lines.append(t["note"].format(n=n, text=rng.choice(t["notes"]).format(k=rng.randint(2, 30))))
        return lines + [""]

    def proc_block(n):
        area = rng.choice(t["areas"])
        lines = [t["proc"].format(n=n, title=rng.choice(t["ptitles"]).format(a=area)), ""]
        for i, step in enumerate(rng.sample(t["steps"], rng.randint(5, 8)), 1):
            lines.append(t["step"].format(i=i, text=step.format(
                a=area, m=rng.choice(t["machines"]), k=rng.randint(3, 95),
                s="%s%d" % (rng.choice("ABCDEFGH"), rng.randint(1, 24)))))
        return lines + [""]

    def faq_block(n):
        i = rng.randrange(len(t["qs"]))
        q = t["qs"][i].format(m=rng.choice(t["machines"]), it=rng.choice(t["items"]), a=rng.choice(t["areas"]))
        return [t["q"].format(n=n, q=q), "", t["as"][i], ""]

    tools, procs, faqs = [], [], []
    size = sum(len(line) + 1 for line in out)
    fixed_tail = 9000  # stock list and glossary, roughly
    n = 0
    while size < t["target_chars"] - fixed_tail and len(used) < 140:
        n += 1
        for block, bucket in ((tool_block(), tools), (proc_block(n), procs), (faq_block(n), faqs)):
            bucket.append(block)
            size += sum(len(line) + 1 for line in block)
    for block in tools:
        out += block
    out += [t["proc_head"], ""]
    for block in procs:
        out += block
    out += [t["inv_head"], "", t["inv_cols"]]
    for _ in range(70):
        out.append("| %s | %s%d | %d | %s | %d |" % (rng.choice(t["items"]), rng.choice("ABCDEFGH"),
                                                   rng.randint(1, 24), rng.randint(0, 400),
                                                   rng.choice(t["units"]), rng.randint(2, 60)))
    out += ["", t["faq_head"], ""]
    for block in faqs:
        out += block
    out += [t["glossary_head"], ""]
    for term in t["terms"]:
        out.append("- " + t["gloss"][0].format(t=term, x=rng.choice(t["xs"]), adj=rng.choice(t["adjs"]),
                                               a=rng.choice(t["areas"]), u=rng.choice(t["us"])))
    return "\n".join(out) + "\n"


def main():
    check = "--check" in sys.argv[1:]
    status = 0
    for lang in ("en", "de"):
        text = build(lang)
        path = os.path.join(OUT, L[lang]["file"])
        if check:
            with open(path, encoding="utf-8") as handle:
                if handle.read() != text:
                    print("differs: %s" % L[lang]["file"])
                    status = 1
        else:
            os.makedirs(OUT, exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            print("%s: %d characters, %d words" % (L[lang]["file"], len(text), len(text.split())))
    return status


if __name__ == "__main__":
    sys.exit(main())

README (deutsch mit englischen Fachwörtern, Befehlen und Ausgaben)

# brotkasten

`brotkasten` ist ein kleines Kommandozeilenprogramm, das Rezepte im Textformat liest und auf eine andere Menge umrechnet. Es ist in einem Nachmittag entstanden und tut genau eine Sache.

## Installation

Das Programm besteht aus einer einzigen Datei. Kopiere sie in einen Ordner, der im `PATH` liegt, und mach sie ausführbar:

```sh
cp brotkasten ~/.local/bin/
chmod +x ~/.local/bin/brotkasten
brotkasten --version
# brotkasten 0.4.2
```

## Benutzung

Ein Rezept ist eine Textdatei mit einer Kopfzeile und einer Zutat je Zeile:

```text
# Roggenmischbrot, yield: 1 loaf
500 g   Roggenmehl
250 g   Weizenmehl
520 ml  Wasser
150 g   Sauerteig
15 g    Salz
```

Mit `--scale` gibst du den Faktor an, mit `--yield` die gewünschte Stückzahl. Beides zugleich ist ein Fehler.

```sh
brotkasten roggen.txt --yield 3
```

Die Ausgabe sieht so aus:

```text
Roggenmischbrot, yield: 3 loaves (factor 3.0)
1500 g   Roggenmehl
 750 g   Weizenmehl
1560 ml  Wasser
 450 g   Sauerteig
  45 g   Salz
hydration: 72.1 % (incl. starter)
```

Die Zeile `hydration` rechnet das Mehl und das Wasser im Sauerteig mit, je zur Hälfte. Im Beispiel sind das 1500 + 750 + 225 = 2475 g Mehl und 1560 + 225 = 1785 g Wasser, und 1785 geteilt durch 2475 ergibt 72,1 %. Ältere Versionen haben den Sauerteig falsch gewichtet und an dieser Stelle 73,5 % ausgegeben; seit Version 0.4.2 stimmt der Wert.

## Optionen

| Option | Bedeutung | Default |
|---|---|---|
| `--scale <f>` | Faktor, z. B. `0.5` oder `2.5` | `1.0` |
| `--yield <n>` | gewünschte Stückzahl | wie im Rezept |
| `--round <g>` | auf Vielfache von `g` Gramm runden | `1` |
| `--units metric\|us` | Einheiten der Ausgabe | `metric` |
| `--quiet` | nur Zutaten, keine Kopf- und Fußzeile | aus |

## Fehlermeldungen

Die Meldungen sind englisch, weil sie so in Suchmaschinen leichter zu finden sind:

- `error: line 4: expected "<amount> <unit> <name>"`: In Zeile 4 fehlt die Menge oder die Einheit.
- `error: unknown unit "Prise"`: Angaben wie "eine Prise" lassen sich nicht umrechnen. Schreib sie als Kommentar mit `#` ans Zeilenende.
- `error: --scale and --yield are mutually exclusive`: Nimm nur eine der beiden Optionen.
- `warning: 0.4 g rounded to 0 g`: Beim Runden ist eine Zutat verschwunden. Verwende `--round 0.1`.

## Häufige Fragen

**Warum wird Salz nicht einfach mitskaliert?** Wird es. Bei Hefe und Sauerteig stimmt die lineare Rechnung aber nur ungefähr, weil die Gehzeit sich mit der Teigmenge ändert. Das Programm weist darauf mit einem `note:` hin, wenn der Faktor größer als 4 ist.

**Kann ich Tassen und Löffel verwenden?** Mit `--units us` werden Gramm in `oz` und Milliliter in `fl oz` umgerechnet. Cups werden nicht unterstützt, weil eine Tasse Mehl je nach Schütttechnik zwischen 120 und 150 g wiegt.

**Gibt es eine grafische Oberfläche?** Nein, by design.

## Lizenz

Public domain. Mach damit, was du willst.

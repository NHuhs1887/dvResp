# Notizen: dvResp für die Dissertation

Stand 15.12.2026, Commit `6742bbe`. Beschrieben in `Dissertation_NH/kapitel/methods.tex`, Abschnitt `sec:event_rr_cnn`.
Der Platz im Ergebniskapitel ist angelegt (`kapitel/evaluation.tex`, Unterabschnitt „CNN-basiert“), aber noch leer.
Ziel: ein belastbarer Testfehler bis 08.01.2027, mit unveränderter Architektur.

## Warum der bisherige Testfehler nicht verwendbar ist

1. **Aufteilung je Datei:**
   - `datamodule.py` teilt per `random_split` (Seed 42) auf.
   - Gefilterte Varianten derselben Aufnahme und Aufnahmen derselben Person landen in Training und Test.
   - Das Netz kann Personen wiedererkennen, statt die Atmung zu lernen.
2. **Falsches Zeitfenster bei den Daten 2026:**
   - Eingang sind die ersten 10 s ab dem ersten Ereignis (`max_time=10`).
   - Bei den Aufnahmen 2026 liegt die Messung in den letzten 30 s der Datei (siehe `Neuromorphic_vitals/auswertung_diss.py`, `ANALYSIS_S`).
   - Die ersten 10 s können vor der Messung liegen, teils über eine Stunde davor.
3. **Gradient Clipping nicht aktiv:** Der Eintrag in `configure_optimizers` wird von Lightning ignoriert (Warnung im Notebook). Im `Trainer` setzen: `gradient_clip_val=1.0`.
4. **Kein echter Testfehler:** `evaluate.ipynb` wertet den gesamten Datensatz 2025 aus, einschließlich der Trainingsdaten (MAE 1,55).

## Fehlerhafte Daten ausschließen (mit Begründung, vor dem Training)

Dieselben Gründe wie in der klassischen Event-Auswertung, damit beide Verfahren auf denselben Aufnahmen verglichen werden:

| Ausschluss | Begründung |
|---|---|
| P38, P43, P46 je 1,0 m (2026) | Keine Messung in der Datei (`NO_MEASUREMENT`) |
| Aufnahmen kürzer als 29,5 s | Messung unvollständig |
| Referenz außerhalb 8–30/min | Bereits im Code (`rr_range`). Begründung: zu wenige Beispiele, um diese Frequenzen zu lernen |
| Referenzen mit nachgewiesenem Gurtfehler | Wie in den ToF-Notizen: nur nach Sichtprüfung des Gurtsignals |

**Nicht** nach dem Fehler des Netzes ausschließen.

## Saubere Neuauswertung (Architektur unverändert)

1. **Eingangsfenster:** die letzten 10 s (oder besser 30 s) der Datei statt der ersten.
   - `CropTime` am Ende ansetzen.
   - Bei 30 s die Anzahl der Zeitfenster anpassen (z. B. 300 × 100 ms) und prüfen, ob der Speicher reicht.
   - Die Referenz mittelt über 30 s. 10 s decken bei 8/min nur etwa 1,3 Atemzüge ab.
2. **Probandengetrennte Aufteilung:**
   - Gruppen = (Studie, Proband), da sich die Probandennummern 2025 und 2026 überschneiden.
   - `GroupShuffleSplit` oder besser k-fache Kreuzvalidierung über Probanden (z. B. 5 Folds), damit jede Aufnahme genau einmal Testaufnahme ist.
3. **Augmentierung nur im Training:** Die gefilterten Varianten nur in die Trainingsdaten. Im Test nur die ungefilterte Aufnahme, sonst zählt jede Aufnahme mehrfach.
4. **Gradient Clipping** im Trainer setzen.
5. **Vergleich mit dem zählratenbasierten Verfahren** (`Neuromorphic_vitals/auswertung_diss.py`):
   - auf denselben Testaufnahmen und mit denselben Ausschlüssen,
   - Bland-Altman und MAE je Abstand,
   - gepaarter Test (Wilcoxon) auf den absoluten Fehlern.
6. **Ergebnis so berichten, wie es ist.** Ist das Netz nicht besser, ist das ein Befund für FF2. Keine Hyperparametersuche auf den Testdaten.

## Reihenfolge in der Praxisphase

1. Ausschlüsse und Fenster umsetzen, Aufteilung nach Probanden, Clipping. Training in Woche 1 starten.
2. Kreuzvalidierung auswerten (Woche 2–3).
3. Vergleich mit dem zählratenbasierten Verfahren, Bland-Altman-Daten für `evaluation.tex` exportieren (Woche 3).
4. AUTOMED-Text prüfen: Lernrate (dort 1e-4, im Code 5e-5), Gradient Clipping, Aufteilung.

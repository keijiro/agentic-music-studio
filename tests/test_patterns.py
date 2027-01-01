"""Accompaniment from the chart. Nothing here needs the SoundFont."""
import itertools
import unittest

from studio import harmony, listen
from studio.patterns import arp, bassline, chords, drums, hold, tumble, wall
from studio.score import Section, name

ROOTS = "C Db D Eb E F F# G Ab A Bb B".split()


def rub(pitches):
    return any((b - a) % 12 == 1 for a, b in itertools.combinations(sorted(pitches), 2))


class Base(unittest.TestCase):
    def part(self, chart="C | F | G7 | C", **kw):
        return Section("demo", bars=chart.count("|") + 1, tempo=120, chart=chart, **kw).part("x", (0, 4))

    def notes(self, part):
        """[(beat, length, names from the lowest)]"""
        by = {}
        for n in sorted(part.notes, key=lambda n: (n.t, n.p)):
            by.setdefault((round(n.t, 3), round(n.d, 3)), []).append(name(n.p))
        return [(t, d, " ".join(v)) for (t, d), v in by.items()]


class HarmonyTests(unittest.TestCase):
    def test_every_chord_has_a_voicing(self):
        self.assertEqual(harmony.Q.keys(), harmony.COLOUR.keys())
        for root, q in itertools.product(ROOTS, harmony.Q):
            for centre, lo, hi in ((64, 52, 78), (74, 60, 88), (64, 54, 75)):
                v = harmony.inversion(root + q, None, centre, lo, hi)
                self.assertFalse(rub(v), (root + q, v))
                self.assertGreaterEqual(v[0], lo - 1)
                self.assertLessEqual(v[-1], hi + 1)

    def test_moves_little(self):
        prev = harmony.inversion("C")
        for sym in "Am F G C".split():
            v = harmony.inversion(sym, prev)
            self.assertLessEqual(max(abs(a - b) for a, b in zip(v, prev)), 3, sym)
            prev = v

    def test_no_room(self):
        with self.assertRaisesRegex(ValueError, "no voicing"):
            harmony.inversion("C", None, 64, 300, 320)

    def test_under(self):
        for root, q, top in itertools.product(ROOTS, harmony.Q, (67, 72, 78)):
            self.assertFalse(rub([top] + harmony.under(root + q, top, 4)), (root + q, top))
        self.assertEqual([name(p) for p in harmony.under("C", 72, 3)], ["G4", "E4", "C4"])
        self.assertEqual([name(p) for p in harmony.under("C", 72, 3, lo=63)], ["G4", "E4"])

    def test_shift(self):
        self.assertEqual(harmony.shift("| Am7 D7/F#:2 G:2 | C |", 3), "Cm7 F7/A:2 Bb:2 | Eb")


class ChordTests(Base):
    def test_rhythm(self):
        p = chords(self.part(), 1, ["X--x--x-........", "..x-x--- -------|-"], centre=62)
        self.assertEqual([(t, d) for t, d, _ in self.notes(p)], [(0, 0.75), (0.75, 0.75), (1.5, 0.5), (4.5, 0.5), (5, 3)])
        self.assertEqual(p.notes[0].v / p.notes[3].v, 1.16)

    def test_ties_end_with_the_chord(self):
        p = chords(self.part("C:2 F:2"), 1, "x---------------")
        self.assertEqual([(t, d) for t, d, _ in self.notes(p)], [(0, 2)])

    def test_pushed(self):
        p = chords(self.part("C | F"), 1, ["x-------......P-", "--------......P-"])
        a, b, c = self.notes(p)
        self.assertEqual((a[:2], b[:2], c[:2]), ((0, 2), (3.5, 2.5), (7.5, 0.5)))
        self.assertEqual({n[:-1] for n in b[2].split()}, {"F", "A", "C"})
        self.assertEqual(b[2], c[2])                            # after the last chord there is nothing to push

    def test_top_and_grow(self):
        p = chords(self.part("Am7"), 1, "xxxxxxxxxxxxxxxx", vel=60, top=2, grow=1.0)
        self.assertEqual(len(p.notes), 32)
        self.assertGreater(p.notes[-1].v, 1.7 * p.notes[0].v)

    def test_hold(self):
        p = hold(self.part("C | Am | Am7 | F"), 1, 4)
        v = {}
        for n in p.notes:
            v.setdefault(name(n.p)[:-1], []).append((n.t, n.d))
        self.assertEqual(v["C"], [(0, 16)])                     # common to all four
        self.assertEqual(v["G"], [(0, 4), (8, 4)])

    def test_hold_leaves_an_early_chord_to_the_next_block(self):
        p = self.part("C:3.5 F:4.5 | G")
        self.assertEqual({(n.t, n.d) for n in hold(p, 1, 1).notes}, {(0, 3.5)})
        p.notes.clear()
        self.assertEqual({n.t for n in hold(p, 2, 1).notes}, {4})

    def test_wall(self):
        p = wall(self.part("C:2 F:2"), 1, "G4:1.5 A4! C5:1", size=2, tr=12)
        self.assertEqual(self.notes(p), [(0, 1.5, "C5 E5 G5"), (1.5, 0.5, "C5 E5 A5"), (3, 1, "F5 A5 C6")])
        self.assertEqual({n.tag for n in p.notes if n.t == 1.5}, {"!"})
        self.assertEqual(self.notes(wall(self.part("C"), 1, "C5:4", size=1, top=False)), [(0, 4, "G4")])


class LineTests(Base):
    def test_degrees(self):
        p = bassline(self.part("Am7/G | Dm7"), 1, ["R..r8.5.7.3.g.a-", "R.A............."])
        self.assertEqual([name(n.p) for n in p.notes], "G1 G1 G2 E2 G2 C2 G1 C#2 D2 Eb2".split())
        self.assertEqual(p.notes[6].d, 0.125)

    def test_degrees_that_a_chord_does_not_have(self):
        p = bassline(self.part("Csus4 | Cm7b5"), 1, ["3567............"] * 2)
        self.assertEqual([name(n.p) for n in p.notes], "F2 G2 G2 G2 Eb2 F#2 F#2 Bb2".split())

    def test_next_root_is_held_over_the_bar_line(self):
        p = bassline(self.part("C | F"), 1, ["R-------......n-", "--------.......n"])
        self.assertEqual([(n.t, n.d, name(n.p)) for n in p.notes], [(0, 2, "C2"), (3.5, 2.5, "F1"), (7.75, 0.25, "F1")])

    def test_slide(self):
        self.assertEqual([n.tag for n in bassline(self.part("C"), 1, "S---8-----------").notes], ["~", ""])

    def test_arp(self):
        p = arp(self.part("C | F"), 1, 2, cell=(0, 1, 2, 3), lo=60, hi=80, centre=67, pattern="xxx.")
        self.assertEqual(len(p.notes), 24)
        first = [n.p for n in p.notes[:3]]
        self.assertEqual(first, sorted(first))
        self.assertEqual(p.notes[3].t, 1)
        for n in p.notes:
            self.assertIn(n.p % 12, harmony.tones(p.section.chord_at(n.t)))
        whole = arp(self.part("C"), 1, 1, cell=(0, 1, 2, 3)).notes
        self.assertEqual(whole[3].p, whole[0].p + 12)           # a triad has no fourth voice: its first one, an octave up

    def test_tumble(self):
        self.assertEqual([name(n.p) for n in tumble(self.part("C:2 F:2"), 1, 6, "C6", beat=1).notes], "C6 G5 E5 C5 A4 F4".split())
        self.assertEqual([name(n.p) for n in tumble(self.part("C"), 1, 4, 60, up=True).notes], "C4 E4 G4 C5".split())


class MeterTests(Base):
    def test_three_four(self):
        p = self.part("C | F", meter=3)
        chords(p, 2, "..x...x.....")
        self.assertEqual(sorted({n.t for n in p.notes}), [3.5, 4.5])
        p = self.part("C | F", meter=3)
        self.assertEqual([(n.t, name(n.p)) for n in bassline(p, 1, ["R.........a-", "R-----------"]).notes], [(0, "C2"), (2.5, "E1"), (3, "F1")])
        self.assertEqual(max(n.t + n.d for n in hold(self.part("C | F", meter=3), 1, 2).notes), 6)
        self.assertEqual(len(arp(self.part("C | F", meter=3), 1, 2).notes), 24)
        self.assertEqual([n.t for n in drums(self.part("C | F", meter=3), 1, 2, 36, "X.....x.....").notes], [0, 1.5, 3, 4.5])

    def test_seven_eight_and_triplets(self):
        p = self.part("C | F", meter=3.5)
        self.assertEqual(sorted({n.t for n in chords(p, 1, ["x.............", "......x......."]).notes}), [0, 5])
        p = chords(self.part("C"), 1, "x.xx.xx.xx.x", step=1 / 3)
        self.assertAlmostEqual(sorted({n.t for n in p.notes})[1], 2 / 3)

    def test_drums(self):
        p = drums(self.part(), 1, 3, 38, ["....X.......X...", "........ ........ | ........ .......x"])
        self.assertEqual([n.t for n in p.notes], [1, 3, 7.875, 9, 11])


class MistakeTests(Base):
    def test_messages(self):
        for call, message in ((lambda p: chords(p, 1, "x..x..x."), "do not fill whole bars"),
                              (lambda p: chords(p, 1, ["x" * 15, "x" * 17]), "15 steps"),
                              (lambda p: chords(p, 1, "x..y............"), "'y' in"),
                              (lambda p: bassline(p, 1, "R..4............"), "'4' in"),
                              (lambda p: bassline(p, 4, ["R" * 16] * 2), r"no chord at beat 16 \(bar 5.00\)"),
                              (lambda p: drums(p, 1, 1, 36, "x...x..."), "not one bar"),
                              (lambda p: drums(p, 1, 1, 36, ""), "not one bar")):
            with self.assertRaisesRegex(ValueError, message):
                call(self.part())
        with self.assertRaisesRegex(ValueError, "no chord"):
            chords(Section("demo", bars=1, tempo=120).part("x", (0, 4)), 1, "x...............")

    def test_nothing_clashes(self):
        """A whole band over every kind of chord"""
        for q in harmony.Q.keys() - {"7b9"}:                     # the root and the flat ninth rub by nature
            s = Section("demo", bars=4, tempo=100, chart=harmony.shift(f"C{q} | F{q} | Bb{q} | Eb{q}", 2))
            add = lambda who: s.part(who, (0, 4))
            chords(add("ep"), 1, ["X-----x-----x---"] * 4), hold(add("pad"), 1, 4), arp(add("bell"), 1, 4)
            bassline(add("bass"), 1, ["R-------8-------"] * 4)
            self.assertEqual(listen.clashes(s), [], q)


if __name__ == "__main__":
    unittest.main()

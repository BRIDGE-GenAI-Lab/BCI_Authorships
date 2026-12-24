import io
import zipfile
from pathlib import Path

import pytest

from authorship.grid import SYMBOLS
from authorship.replay_text import (
    fold_to_grid,
    load_comm2,
    load_messages,
    load_messages_with_counts,
    random_strings,
    rare_names,
)


def test_fold_to_grid_rules():
    assert fold_to_grid("Don't  go, 0 café!") == "DONT GO CAFE"


def test_fold_to_grid_output_is_on_the_grid():
    folded = fold_to_grid("Ünï\tcode  straße: 10 + 20 = 30 “quote”\r\n")
    assert set(folded) <= set(SYMBOLS)
    assert "  " not in folded
    assert folded == folded.strip()
    # the sharp s upper-cases to SS, tabs / no-break spaces / newlines are whitespace
    assert folded == "UNI CODE STRASSE 1 2 3 QUOTE"


def test_fold_to_grid_whitespace_left_by_dropped_characters_collapses():
    # "0" and "," are dropped, which leaves three spaces that must become one
    assert fold_to_grid("go , 0 now") == "GO NOW"
    assert fold_to_grid("  ...  ") == ""
    assert fold_to_grid("") == ""


def test_load_messages_drops_short(tmp_path: Path):
    path = tmp_path / "messages.txt"
    path.write_text(
        "Hello there!\n"
        "I\n"          # one grid character: dropped
        "...\n"        # no grid characters: dropped
        "0 0 0\n"      # zero is not on the grid: dropped
        "\n"           # blank line is not a message and is not counted
        "ok\n"         # exactly two grid characters: kept
        "Don't  go, 0 café!\n",
        encoding="utf-8",
    )
    messages, n_dropped = load_messages_with_counts(path)
    assert messages == ["HELLO THERE", "OK", "DONT GO CAFE"]
    assert n_dropped == 3
    assert load_messages(path) == messages


def test_load_messages_reads_utf8_and_crlf(tmp_path: Path):
    path = tmp_path / "messages.txt"
    path.write_bytes("Café time\r\nsee you\r\n".encode("utf-8"))
    assert load_messages(path) == ["CAFE TIME", "SEE YOU"]


def test_load_messages_text_column_skips_the_id(tmp_path: Path):
    path = tmp_path / "comm.txt"
    path.write_text(
        "comm_1\tGood to see you!\n"
        "comm_2\tI\n"          # one grid character after folding: dropped
        "comm_3\tDon't  go, 0 caf\u00e9!\n",
        encoding="utf-8",
    )
    messages, n_dropped = load_messages_with_counts(path, text_column=1)
    assert messages == ["GOOD TO SEE YOU", "DONT GO CAFE"]
    assert n_dropped == 1
    # without the column the identifier would be folded into the message
    assert load_messages(path)[0] == "COMM1 GOOD TO SEE YOU"
    bad = tmp_path / "bad.txt"
    bad.write_text("no tab on this line\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_messages(bad, text_column=1)


def test_load_comm2_excludes_the_id_column(tmp_path: Path):
    path = tmp_path / "comm2.txt"
    path.write_text(
        "comm2_1\tGood to see you!\n"
        "comm2_10\tDad! I've earned $10 working from home.\n",
        encoding="utf-8",
    )
    # the identifiers (comm2_1, comm2_10) contribute no characters to either message
    assert load_comm2(path) == ["GOOD TO SEE YOU", "DAD IVE EARNED 1 WORKING FROM HOME"]


def _names_zip(path: Path, years: dict) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("NationalReadMe.pdf", b"not a names file")
        for year, rows in years.items():
            body = "".join(f"{name},{sex},{count}\n" for name, sex, count in rows)
            archive.writestr(f"yob{year}.txt", body)


def test_rare_names_beyond_rank_and_length(tmp_path: Path):
    archive = tmp_path / "names.zip"
    _names_zip(
        archive,
        {
            1990: [
                ("Mary", "F", 500), ("Mary", "M", 20),      # 520 in 1990
                ("James", "M", 400),
                ("Ann", "F", 300),                          # three letters
                ("Pat", "F", 5),
                ("Zelda", "F", 50),
                ("Brynlee", "F", 40),
                ("Alexandria", "F", 30),                    # ten letters
                ("Odell", "M", 20),
                ("Quentin", "M", 10),
                ("Ivor", "M", 8),
                ("Elwood", "M", 7),
                ("Wilhelmina", "F", 6),
            ],
            1991: [
                ("Mary", "F", 480),
                ("James", "M", 410),
                ("Zelda", "F", 45),
                ("Quentin", "M", 12),
                ("Ivor", "M", 6),
            ],
        },
    )
    # totals over years and both sexes: Mary 1000, James 810, Ann 300, Zelda 95,
    # Brynlee 40, Alexandria 30, Quentin 22, Odell 20, Ivor 14, Elwood 7, Wilhelmina 6, Pat 5
    # ranks: 1 Mary, 2 James, 3 Ann, 4 Zelda, 5 Brynlee, 6 Alexandria, 7 Quentin, 8 Odell,
    #        9 Ivor, 10 Elwood, 11 Wilhelmina, 12 Pat
    names = rare_names(archive, min_rank=4, n=5, seed=0)
    # rank > 4, four to eight letters: Brynlee, Quentin, Odell, Ivor, Elwood (not Zelda at
    # rank 4, not Ann / Pat / Alexandria / Wilhelmina by length)
    assert sorted(names) == ["BRYNLEE", "ELWOOD", "IVOR", "ODELL", "QUENTIN"]
    assert len(set(names)) == len(names)
    for name in names:
        assert 4 <= len(name) <= 8
        assert set(name) <= set(SYMBOLS)


def test_rare_names_sums_sexes_for_rank(tmp_path: Path):
    # Each sex alone would rank "Robin" below "Dale"; summed it ranks above.
    archive = tmp_path / "names.zip"
    _names_zip(
        archive,
        {2000: [("Dale", "M", 60), ("Robin", "F", 40), ("Robin", "M", 40), ("Moss", "M", 10)]},
    )
    # rank 1 = Robin (80), rank 2 = Dale (60), rank 3 = Moss (10)
    assert sorted(rare_names(archive, min_rank=1, n=2, seed=0)) == ["DALE", "MOSS"]
    assert rare_names(archive, min_rank=2, n=1, seed=0) == ["MOSS"]


def test_rare_names_sampling_is_reproducible_and_sized(tmp_path: Path):
    archive = tmp_path / "names.zip"
    rows = [
        (f"Zed{chr(97 + i // 26)}{chr(97 + i % 26)}x", "F", 1000 - i) for i in range(200)
    ]
    _names_zip(archive, {1980: rows})
    first = rare_names(archive, min_rank=20, n=30, seed=0)
    assert first == rare_names(archive, min_rank=20, n=30, seed=0)
    assert first != rare_names(archive, min_rank=20, n=30, seed=1)
    assert len(first) == 30 and len(set(first)) == 30
    with pytest.raises(ValueError):
        rare_names(archive, min_rank=20, n=500, seed=0)


def test_random_strings_reproducible():
    first = random_strings(n=50, length=6, seed=0)
    assert first == random_strings(n=50, length=6, seed=0)
    assert first != random_strings(n=50, length=6, seed=1)
    assert len(first) == 50
    assert len(set(first)) == 50
    for string in first:
        assert len(string) == 6
        assert set(string) <= set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert len(random_strings()) == 1000
    assert all(len(s) == 6 for s in random_strings())
    assert all(len(s) == 4 for s in random_strings(n=5, length=4, seed=3))

#!/usr/bin/env bash
# Fetch the openly licensed text sources for the closed-loop replay, each into its own new
# empty directory under data/replay_corpora/ (gitignored), with a SOURCE.txt that records the
# URL, retrieval date (US Eastern), SHA-256 and the licence statement quoted verbatim from the
# source page.
#
#   comm2       COMM2 test set of AAC-like communications (aactext.org/comm2), CC BY 4.0
#   imagine     Imagine AAC corpus, original human-written test split sent_test_aac.txt
#               (aactext.org/imagine), CC BY 4.0. The two files that page excludes from the
#               licence (lm_test_switch.txt, lm_test_comm.txt) and the 2025 multilingual
#               set are never downloaded.
#   ssa_names   Social Security Administration national names file (names.zip), CC0 1.0 as
#               stated on the data.gov catalogue page of the dataset.
#
# The licence statement is read from the source page BEFORE any data file is fetched. If the
# statement is not found on the page, that corpus is not downloaded and the script exits
# non-zero. A corpus directory that already holds files is never touched.
#
# Downloaded files are untrusted data: this script only hashes them and unpacks nothing; read
# them with `python -I`. Afterwards remove the AppleDouble (._*) sidecar files under data/replay_corpora.
#
# Usage: bash scripts/fetch_replay_corpora.sh [comm2] [imagine] [ssa_names]   (default: all)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$REPO/data/replay_corpora"
USER_AGENT="Mozilla/5.0 (compatible; replay-corpus-fetch; research use)"
# ssa.gov answers automated requests with HTTP 403. The Internet Archive holds the same file
# at a fixed timestamp; it is used only when the direct request is refused.
SSA_URL="https://www.ssa.gov/oact/babynames/names.zip"
SSA_WAYBACK="https://web.archive.org/web/20261127055533id_/https://www.ssa.gov/oact/babynames/names.zip"

fail() { echo "fetch_replay_corpora: $*" >&2; exit 1; }

now_eastern() { TZ=America/New_York date '+%Y-%m-%d %H:%M %Z'; }
sha256_of() { shasum -a 256 "$1" | awk '{print $1}'; }
bytes_of() { wc -c < "$1" | tr -d ' '; }

# licence_quote <page.html> <regex>: print the first match of <regex> in the page text (tags
# removed, entities decoded, whitespace collapsed); exit 1 when there is none.
licence_quote() {
  python3 -I - "$1" "$2" <<'PY'
import html, re, sys
raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
# block-level tags separate words; inline tags (links, emphasis) do not
raw = re.sub(r"(?i)</?(p|div|td|th|tr|li|ul|ol|dl|dt|dd|br|hr|table|h[1-6])\b[^>]*>", " ", raw)
text = html.unescape(re.sub(r"(?s)<[^>]+>", "", raw))
text = re.sub(r"\s+", " ", text)
match = re.search(sys.argv[2], text)
if not match:
    sys.exit(1)
print(match.group(0))
PY
}

new_dir() {  # <name>
  local dir="$ROOT/$1"
  if [ -d "$dir" ] && [ -n "$(ls -A "$dir")" ]; then
    fail "$dir already holds files; use a new empty directory"
  fi
  mkdir -p "$dir"
  echo "$dir"
}

fetch_page() {  # <url> <dest>; prints nothing, fails on a non-200 answer
  local code
  code="$(curl -sSL -m 120 -A "$USER_AGENT" -o "$2" -w '%{http_code}' "$1")" || return 1
  [ "$code" = "200" ]
}

fetch_file() {  # <url> <dest>
  fetch_page "$1" "$2" || fail "download failed: $1"
}

# source_header <dir> <name> <page_url> <page_file> <quote> <licence_label>
source_header() {
  {
    echo "corpus: $2"
    echo "retrieved (US Eastern): $(now_eastern)"
    echo "source page: $3"
    echo "source page SHA-256: $(sha256_of "$4")  (saved as $(basename "$4"))"
    echo "licence: $6"
    echo "licence statement quoted verbatim from the source page:"
    echo "  \"$5\""
  } > "$1/SOURCE.txt"
}

source_file() {  # <dir> <url> <file> [note]
  {
    echo "file: $3"
    echo "  url: $2"
    echo "  sha256: $(sha256_of "$1/$3")"
    echo "  bytes: $(bytes_of "$1/$3")"
    [ -z "${4:-}" ] || echo "  note: $4"
  } >> "$1/SOURCE.txt"
}

do_comm2() {
  local dir page quote readme_licence
  dir="$(new_dir comm2)"
  page="$dir/source_page.html"
  fetch_page "https://aactext.org/comm2/" "$page" || fail "comm2: cannot read the source page"
  quote="$(licence_quote "$page" 'The COMM2 collection is licensed under a licensed under a Creative Commons CC BY 4\.0 license\.')" \
    || { rm -f "$page"; fail "comm2: licence statement not found on the page; corpus not used"; }
  fetch_file "https://aactext.org/comm2/comm2/comm2.txt" "$dir/comm2.txt"
  fetch_file "https://aactext.org/comm2/comm2/readme.txt" "$dir/readme.txt"
  source_header "$dir" comm2 "https://aactext.org/comm2/" "$page" "$quote" \
    "Creative Commons CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
  source_file "$dir" "https://aactext.org/comm2/comm2/comm2.txt" comm2.txt "mixed-case COMM2 test set"
  source_file "$dir" "https://aactext.org/comm2/comm2/readme.txt" readme.txt
  # The readme shipped with the data carries its own licence line; keep it on record.
  readme_licence="$(grep -i 'licensed under' "$dir/readme.txt" | head -1 | tr -d '\r' || true)"
  if [ -n "$readme_licence" ]; then
    {
      echo "licence line found in the downloaded readme.txt (it differs from the page statement above):"
      echo "  \"$readme_licence\""
    } >> "$dir/SOURCE.txt"
  fi
  echo "comm2: done ($dir)"
}

do_imagine() {
  local dir page quote
  dir="$(new_dir imagine)"
  page="$dir/source_page.html"
  fetch_page "https://aactext.org/imagine/" "$page" || fail "imagine: cannot read the source page"
  quote="$(licence_quote "$page" 'With the exception of lm_test_switch\.txt and lm_test_comm\.txt, the resources listed below are licensed under a Creative Commons CC BY 4\.0 license\.')" \
    || { rm -f "$page"; fail "imagine: licence statement not found on the page; corpus not used"; }
  fetch_file "https://aactext.org/imagine/aac_comm/sent_test_aac.txt" "$dir/sent_test_aac.txt"
  fetch_file "https://aactext.org/imagine/aac_comm/readme.txt" "$dir/readme.txt"
  source_header "$dir" imagine "https://aactext.org/imagine/" "$page" "$quote" \
    "Creative Commons CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), except lm_test_switch.txt and lm_test_comm.txt, which are not used"
  source_file "$dir" "https://aactext.org/imagine/aac_comm/sent_test_aac.txt" sent_test_aac.txt \
    "test set of 563 crowd-written communications; the only data file used from this corpus"
  source_file "$dir" "https://aactext.org/imagine/aac_comm/readme.txt" readme.txt
  echo "imagine: done ($dir)"
}

do_ssa_names() {
  local dir page quote code origin note
  dir="$(new_dir ssa_names)"
  page="$dir/source_page.html"
  fetch_page "https://catalog.data.gov/dataset/baby-names-from-social-security-card-applications-national-data" "$page" \
    || fail "ssa_names: cannot read the data.gov catalogue page"
  quote="$(licence_quote "$page" 'License https://creativecommons\.org/publicdomain/zero/1\.0/')" \
    || { rm -f "$page"; fail "ssa_names: licence statement not found on the page; corpus not used"; }
  code="$(curl -sSL -m 300 -A "$USER_AGENT" -o "$dir/names.zip" -w '%{http_code}' "$SSA_URL" || true)"
  if [ "$code" = "200" ]; then
    origin="$SSA_URL"
    note="downloaded directly from ssa.gov"
  else
    note="ssa.gov refused the direct request (HTTP $code); this is the Internet Archive copy of the same URL, snapshot 2026-11-27"
    origin="$SSA_WAYBACK"
    fetch_file "$SSA_WAYBACK" "$dir/names.zip"
  fi
  python3 -I - "$dir/names.zip" <<'PY' || fail "ssa_names: names.zip is not a valid archive of yobYYYY.txt files"
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive:
    assert archive.testzip() is None
    members = [n for n in archive.namelist() if n.startswith("yob") and n.endswith(".txt")]
    assert len(members) > 100, len(members)
PY
  source_header "$dir" ssa_names \
    "https://catalog.data.gov/dataset/baby-names-from-social-security-card-applications-national-data" \
    "$page" "$quote" "Creative Commons CC0 1.0 Universal (https://creativecommons.org/publicdomain/zero/1.0/)"
  source_file "$dir" "$origin" names.zip "$note; dataset downloadURL on the catalogue page: $SSA_URL"
  echo "ssa_names: done ($dir)"
}

mkdir -p "$ROOT"
targets=("$@")
[ "${#targets[@]}" -gt 0 ] || targets=(comm2 imagine ssa_names)
for target in "${targets[@]}"; do
  case "$target" in
    comm2) do_comm2 ;;
    imagine) do_imagine ;;
    ssa_names) do_ssa_names ;;
    *) fail "unknown corpus: $target" ;;
  esac
done
echo "now remove the AppleDouble (._*) sidecar files under $ROOT"

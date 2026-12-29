# Recorded pages and answers

`ollama/`: answers of a real Ollama server (see its README).

`www.federalreserve.gov/monetarypolicy/`: 34 pages of the Board of Governors of the Federal Reserve System, recorded byte for byte on 29 December 2026 by the `Record pages` workflow ([run 52458509971](https://github.com/aalemoro/fedspeak-bench/actions/runs/52458509971)) and checked against the SHA-256 that the job printed for each. They are in the layout of the cache (`<host>/<path>`), so `fedspeak-bench decisions --rebuild --offline --cache-dir tests/fixtures` reads them.

| Page | What is read from it |
| --- | --- |
| `openmarket.htm` | The table of changes of the target for the federal funds rate, 2003 to 2026 |
| `openmarket_archive.htm` | The same table, 1990 to 2002 |
| `fomccalendars.htm` | The meetings of 2021 to 2026, and those planned for 2027 |
| `fomchistorical1990.htm` to `fomchistorical2020.htm` | The meetings, conference calls and votes of each year |

Information on the Board's website is in the public domain unless otherwise indicated, and the Board asks to be cited as the source ([disclaimer](https://www.federalreserve.gov/disclaimer.htm)).

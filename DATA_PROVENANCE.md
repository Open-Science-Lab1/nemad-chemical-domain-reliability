# Data provenance

The analysis uses two processed regression cohorts from the public
[`sumanitani/NEMAD-MagneticML`](https://github.com/sumanitani/NEMAD-MagneticML)
repository, frozen at commit
`f543f18e2b7d1ee80a5e9deddbd52aad7477617e` (accessed 2026-08-09).

| Task | Upstream path | SHA-256 |
| --- | --- | --- |
| Curie temperature (TC) | `Dataset/FM_with_curie.csv` | `5a0dbfc3f38bd6f928cd95f75ec168a5f832ef08cb186b855a02c2822ba72854` |
| Neel temperature (TN) | `Dataset/AFM_with_Neel.csv` | `7d978c938ce8069c82fb8a11c880e0ae8de24fa50260a285b16b5fbd119c1295` |

The upstream CSV files are intentionally not redistributed in this repository.
Clone the source repository at the frozen commit and pass its location to
`run_full.py`. The workflow copies the two files into `data/raw/` only after
checking their size and SHA-256 digest.

The processed cohorts do not resolve polymorphs, measurement conditions, or
individual literature-source records. Consequently, this study uses
composition-level units and does not make structure- or provenance-level
claims.

Dataset licensing remains with the original provider. Confirm the upstream
redistribution terms before attaching the raw CSV files to any public archive.

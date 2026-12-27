# Source data and attribution

**Dataset**: Polish Companies Bankruptcy, Sebastian Tomczak (2016), UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5F600.

Official dataset and definitions: https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data

License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The included unmodified `raw/5year.arff` is the one-year prediction horizon file from the official distribution. Historical financial statements are from Polish companies; the UCI source describes the bankrupt and operating-company observation periods. The 5,910 historical rows are financial records, not verified unique firm IDs. Target `class=1` indicates bankruptcy within the source's one-year prediction horizon; `class=0` indicates no bankruptcy in that horizon.

Changes in the analytical outputs: exact duplicate records removed, descriptive variable aliases, four derived indicators, one ambiguously timed financial variable (Attr24) excluded, and deterministic stratified partitions. The data were not relabeled or fabricated. The source file remains unmodified. `SHA256SUMS` records the supplied file's integrity.

The labels describe historical bankruptcy, not loan default, probability of default, investment performance, or suitability for financing. No actual company identities are inferred.
